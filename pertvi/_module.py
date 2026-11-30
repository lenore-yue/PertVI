"""Causal-OT PertVI v0.5.5 Module (PertVIModule).

De-engineered first-principles Causal-OT PertVI architecture branched cleanly from v0.5.2:
  1. Structural causal mediation: S -> U in M_ctrl vs Z = T_S(U) vs V_ood ~ Student-t_4(0, I),
     with c_cycle-free BasalStateEncoder, u_act.detach() cross-subspace isolation, and 4D angular
     Dual-Euclidean pleiotropic cycle relief W_cyc_pleio (||P_dual||_2 == 1.0).
  2. Analytical batch-stratified Dunnett whitening + Srivastava unbiased Wishart G_eff + Johnstone
     2*sigma_TW MP bulk edge + monostable Kass-Wasserman Unit-Information CAVI shrinkage.
  3. Pure 4-harmonic O(D)-equivariant, eigh-free, degree-0 conditional independence & single
     conditioned batch independence (zero KMeans, zero kNN, zero RFF, zero pre-encoder scrubs).
"""

import math
from typing import Dict, Optional, Tuple, Union

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal
from torch.distributions import kl_divergence as kl
from scvi.distributions import NegativeBinomial
from scvi.module.base import BaseModuleClass, LossOutput, auto_move_data

from ._components import BifurcatedDecoder, PertVI_Inference, _soft_box_bound


# ==========================================
# O(D)-Equivariant Degree-0 Independence & Semi-Relaxed Pooled UOT Operators
# ==========================================
@torch.no_grad()
def _build_orth_anchor_basis(
    z_anc: Optional[torch.Tensor], n_rows: int, max_cols: int = 4
) -> Optional[torch.Tensor]:
    """Detached float64 centered orthonormal basis Q_Z (N, d_Z <= 4) spanning cycle-free Z_dom."""
    if z_anc is None or n_rows < 6 or z_anc.shape[1] == 0 or z_anc.shape[0] != n_rows:
        return None
    zc = z_anc.detach().to(torch.float64)
    zc = zc - zc.mean(dim=0, keepdim=True)
    zc = zc[:, : max(int(max_cols), 1)]
    u_z, s_z, _ = torch.linalg.svd(zc, full_matrices=False)
    if s_z.numel() == 0 or float(s_z[0].item()) <= 1e-10:
        return None
    keep = s_z > (1e-6 * s_z[0])
    return u_z[:, keep] if bool(keep.any()) else None


def _so_d_degree0_indep_loss(
    u: torch.Tensor,
    c_det: torch.Tensor,
    q_z: Optional[torch.Tensor] = None,
    col_weights: Optional[torch.Tensor] = None,
    tau_frac: float = 0.05,
) -> torch.Tensor:
    """Exact O(D)-equivariant Grassmannian tangent conditional independence loss (||U_perp^T grad_perp||_F == 0)."""
    n_b, d_u = int(u.shape[0]), int(u.shape[1])
    if n_b < 6 or d_u == 0 or c_det.shape[1] == 0:
        return (u * 0.0).sum()

    u64 = u.to(torch.float64)
    uc = u64 - u64.mean(dim=0, keepdim=True)
    u_perp = uc - q_z @ (q_z.t() @ uc) if q_z is not None else uc

    with torch.no_grad():
        cc = c_det.detach().to(torch.float64)
        cc = cc - cc.mean(dim=0, keepdim=True)
        if q_z is not None:
            cc = cc - q_z @ (q_z.t() @ cc)
        c_var = cc.pow(2).mean(dim=0)
        valid_c = c_var > 1e-8
        u_p_det = u_perp.detach()
        sig_sg = (u_p_det.t() @ u_p_det) / float(n_b)
        tr1 = float(torch.diagonal(sig_sg).sum().item())
        bail_zero = (not bool(valid_c.any())) or tr1 <= 1e-20
        if not bail_zero:
            c_tilde = cc[:, valid_c] / torch.sqrt(c_var[valid_c].unsqueeze(0) + 1e-12)
            tr2 = float(sig_sg.pow(2).sum().item())
            tau_sg = float(tau_frac) * (tr2 / max(tr1, 1e-30))
            eye_d = torch.eye(d_u, device=u.device, dtype=torch.float64)
            reg_sg = sig_sg + max(tau_sg, 1e-30) * eye_d
            gate_mat = torch.linalg.solve(reg_sg, sig_sg)
            d_eff_sq = (gate_mat * gate_mat.t()).sum()
            d_z = int(q_z.shape[1]) if q_z is not None else 0
            null_floor = d_eff_sq / max(float(n_b - 1 - d_z), 1.0)
            u_svd, s_svd, _ = torch.linalg.svd(u_p_det, full_matrices=False)
            keep_u = s_svd > (1e-12 * s_svd.max().clamp(min=1e-30))
            q_u = u_svd[:, keep_u]
    if bail_zero:
        return (u * 0.0).sum()

    proj_u = q_u @ (q_u.t() @ u_perp)
    u_grass = u_perp - proj_u + proj_u.detach()
    cross = (u_grass.t() @ c_tilde) / float(n_b)
    a_mat = torch.linalg.solve(reg_sg, cross)
    col_r2 = (u_grass @ a_mat).pow(2).mean(dim=0)

    excess = F.relu(col_r2 - null_floor)
    if col_weights is not None and col_weights.numel() == c_det.shape[1]:
        w_v = col_weights.to(device=u.device, dtype=torch.float64)[valid_c]
        return (w_v * excess).sum().to(dtype=u.dtype)
    return excess.mean().to(dtype=u.dtype)


def _median_active_ood_indep_loss(
    v_ood: torch.Tensor, y_det: torch.Tensor, tau_frac: float = 0.05
) -> torch.Tensor:
    """Heavy-tail-safe median-gated degree-0 independence loss for Student-t_4 v_ood."""
    n_b, d_v = int(v_ood.shape[0]), int(v_ood.shape[1])
    if n_b < 6 or d_v == 0 or y_det.shape[1] == 0:
        return (v_ood * 0.0).sum()
    with torch.no_grad():
        yc = y_det.detach().to(dtype=v_ood.dtype)
        yc = yc - yc.mean(dim=0, keepdim=True)
        y_var = yc.pow(2).mean(dim=0)
        valid_y = y_var > 1e-8
        has_y = bool(valid_y.any())
        if has_y:
            y_hat = yc[:, valid_y] / torch.sqrt(y_var[valid_y].unsqueeze(0) + 1e-12)
    if not has_y:
        return (v_ood * 0.0).sum()

    vc = v_ood - v_ood.mean(dim=0, keepdim=True)
    v_var_sg = vc.detach().pow(2).mean(dim=0)
    s_ref2 = torch.clamp(torch.median(v_var_sg), min=1e-4)
    gate_v = (v_var_sg / (v_var_sg + float(tau_frac) * s_ref2)).unsqueeze(0)
    r_live = torch.sqrt(vc.pow(2).mean(dim=0, keepdim=True) + 1e-12)
    v_hat = (vc / r_live) * gate_v
    corr_sq = ((v_hat.t() @ y_hat) / float(n_b)).pow(2)
    null_fl = (gate_v.pow(2)) / float(max(n_b - 1, 1))
    return F.relu(corr_sq - null_fl.t()).sum(dim=0).mean()


def _student_t_kl_per_cell(
    q_m: torch.Tensor, q_v: torch.Tensor, df: float = 4.0
) -> torch.Tensor:
    """Closed-form Jensen upper bound on KL(N(q_m, diag(q_v)) || Student-t_df(0, I_d)), shape (B,).

    Stationary variance at q_m = 0 is identically q_v = 1.0, and Hessian wrt q_m at (0, I_d) is I_d.
    """
    d = q_m.shape[-1]
    if d <= 0:
        return q_m.new_zeros((q_m.shape[0],))
    nu = float(df)
    c_const = (
        -0.5 * float(d) * (1.0 + math.log(2.0 * math.pi))
        - math.lgamma(0.5 * (nu + float(d)))
        + math.lgamma(0.5 * nu)
        + 0.5 * float(d) * math.log(nu * math.pi)
    )
    quad = q_m.pow(2).sum(dim=-1) + q_v.sum(dim=-1)
    log_tail = 0.5 * (nu + float(d)) * torch.log1p(quad / nu)
    half_log_det = 0.5 * torch.log(q_v.clamp(min=1e-12)).sum(dim=-1)
    return (c_const + log_tail - half_log_det).clamp(min=0.0)


@torch.no_grad()
def solve_semi_relaxed_sinkhorn(
    x_src: torch.Tensor,
    y_tgt: torch.Tensor,
    s_eff_sq: torch.Tensor,
    eps_ot: float = 0.05,
    tau_uot: float = 0.15,
    n_iters: int = 25,
    exclude_diag: bool = False,
) -> torch.Tensor:
    """Log-domain semi-relaxed KL-Sinkhorn solver returning row-conditional plan pi_{j|i} = N * Pi_{ij}.

    Strict source marginal: sum_j Pi_{ij} === 1 / N (so sum_j pi_{j|i} === 1.0 via final softmax).
    Relaxed target marginal: tau_uot * KL(Pi^T 1_N || (1 / M) 1_M).
    """
    x64 = x_src.detach().to(torch.float64)
    y64 = y_tgt.detach().to(torch.float64)
    n_src = x64.shape[0]
    m_tgt = y64.shape[0]
    s2 = float(max(float(s_eff_sq.item()), 1e-6))
    eps = float(max(eps_ot, 1e-4))
    tau = float(max(tau_uot, 1e-4))

    x_sq = x64.pow(2).sum(dim=-1, keepdim=True)
    y_sq = y64.pow(2).sum(dim=-1, keepdim=True).t()
    dist_sq = (x_sq + y_sq - 2.0 * torch.matmul(x64, y64.t())).clamp(min=0.0)
    cost = dist_sq / (2.0 * s2)
    if exclude_diag:
        if n_src == m_tgt and n_src >= 2:
            cost = cost.clone()
            cost.fill_diagonal_(1e6)
        elif m_tgt >= 2:
            cost = torch.where(dist_sq < 1e-7, torch.full_like(cost, 1e6), cost)

    log_a = -math.log(float(max(n_src, 1)))
    log_b = -math.log(float(max(m_tgt, 1)))
    shrink = (tau * eps) / (tau + eps)

    g = torch.zeros(m_tgt, device=x64.device, dtype=torch.float64)
    for _ in range(int(max(n_iters, 1))):
        # Strict row update f_i
        f = -eps * torch.logsumexp(log_b + (g.unsqueeze(0) - cost) / eps, dim=1)
        # Relaxed column KL update g_j
        g = -shrink * torch.logsumexp(log_a + (f.unsqueeze(1) - cost) / eps, dim=0)

    # Final exact row normalization guarantees sum_j pi_cond[i, j] === 1.0 to machine precision
    pi_cond = F.softmax((g.unsqueeze(0) - cost) / eps, dim=1)
    return pi_cond.to(x_src.dtype)


def compute_debiased_pooled_uot_loss(
    u_trt: torch.Tensor,
    u_ref: torch.Tensor,
    eps_ot: float = 0.05,
    tau_uot: float = 0.15,
    n_iters: int = 25,
    exclude_self_diag: bool = False,
) -> torch.Tensor:
    """Roy-Vetterli normalized & matched-solver debiased semi-relaxed Pooled UOT loss on u_act.

    Guarantees:
      1. Exact 0.0 value and 0.0 gradient when u_trt == u_ref (zero entropic/marginal bias).
      2. Preserves compositional enrichment (e.g. 90:10 vs 50:50 bimodal control) without cross-mode pull.
      3. Restores off-manifold drift linearly onto M_ctrl.
    """
    n_1 = u_trt.shape[0]
    m_ref = u_ref.shape[0]
    if n_1 == 0 or m_ref == 0:
        return u_trt.new_tensor(0.0)

    with torch.no_grad():
        y_sg = u_ref.detach()
        if m_ref >= 2:
            y_c = y_sg - y_sg.mean(dim=0, keepdim=True)
            cov_ref = torch.matmul(y_c.t(), y_c) / float(m_ref - 1)
            tr_cov = torch.trace(cov_ref).clamp(min=1e-4)
            fro_sq = cov_ref.pow(2).sum()
            s_eff_sq = (fro_sq / tr_cov) + 1e-4
        else:
            s_eff_sq = y_sg.new_tensor(1.0)

        x_sg = u_trt.detach()
        pi_cross = solve_semi_relaxed_sinkhorn(
            x_sg, y_sg, s_eff_sq, eps_ot=eps_ot, tau_uot=tau_uot, n_iters=n_iters
        )
        pi_self = solve_semi_relaxed_sinkhorn(
            x_sg,
            x_sg,
            s_eff_sq,
            eps_ot=eps_ot,
            tau_uot=tau_uot,
            n_iters=n_iters,
            exclude_diag=exclude_self_diag,
        )

        bary_cross = torch.matmul(pi_cross, y_sg)
        bary_self = torch.matmul(pi_self, x_sg)

        y_norm_sq = y_sg.pow(2).sum(dim=-1)
        x_norm_sq = x_sg.pow(2).sum(dim=-1)
        const_diff = torch.matmul(pi_cross, y_norm_sq) - torch.matmul(pi_self, x_norm_sq)

    # Algebraically exact expansion of sum_j Pi_cross C(u_i, y_j) - sum_k Pi_self C(u_i, sg(u_k))
    # Cancels +||u_i||^2 and -||u_i||^2 identically, yielding exact 0.0 loss & 0.0 grad at u_trt == u_ref
    bary_diff = bary_self - bary_cross
    per_cell_num = (u_trt * bary_diff).sum(dim=-1) + 0.5 * const_diff
    return per_cell_num.mean() / s_eff_sq


# ==========================================
# Causal-OT PertVI Module
# ==========================================
class PertVIModule(BaseModuleClass):
    """scvi-tools BaseModuleClass implementing Causal-OT PertVI v0.5.0."""

    def __init__(
        self,
        n_input: int,
        cycle_gene_mask: torch.Tensor,
        n_samples: int = 1,
        n_batch: int = 1,
        n_labels: int = 0,
        n_latent_cycle: int = 3,
        n_latent_state: int = 30,
        n_latent_act: int = 10,
        n_latent_ood: int = 8,
        rank_gamma_orth: int = 4,
        n_obs_total: int = 1,
        sample_counts: Optional[torch.Tensor] = None,
        is_control_sample: Optional[torch.Tensor] = None,
        state_exclude_mask: Optional[torch.Tensor] = None,
        ood_quarantine_mask: Optional[torch.Tensor] = None,
        pathway_mask: Optional[torch.Tensor] = None,
        cycle_encoder_mode: str = "go_pathway",
        cycle_decoder_mode: str = "go_cylindrical",
        direct_pathway_latent: bool = False,
        n_hidden_per_pathway: int = 16,
        harmonic_basis_mode: str = "saturating_rational",
        r0_smooth: float = 0.45,
        cycle_prior_mode: str = "anisotropic_normal",
        beta_cyc: float = 0.30,
        beta_cycle_null: float = 3.0,
        sigma_cycle_xy: float = 1.0,
        sigma_cycle_z: float = 0.03,
        beta_cycle_z: float = 1.0,
        beta_state: float = 1.0,
        beta_ood: float = 0.75,
        df_ood: float = 4.0,
        lambda_uot: float = 1.7,
        tau_uot: float = 0.15,
        eps_ot: float = 0.05,
        n_sinkhorn_iters: int = 25,
        m_ctrl_buf: int = 1024,
        lambda_supp: float = 12.0,
        indep_c1_weight: float = 1.50,
        lambda_monge: float = 1.0,
        lambda_monge_cycle: float = 0.40,
        lambda_indep: float = 40.0,
        lambda_batch: float = 18.0,
        lambda_go_pathway: float = 2.5,
        lambda_ribbon_2d: float = 45.0,
        lambda_pleio: float = 1e-4,
        active_var_tau_frac: float = 0.05,
        eb_c0: float = 0.005,
        eb_delta: float = 0.05,
        eb_rho: float = 0.05,
        stencil_rho: float = 0.02,
        ood_k_min: float = 40.0,
        **extra_kwargs,
    ):
        if len(extra_kwargs) > 0:
            raise TypeError(
                f"PertVIModule.__init__() got unexpected keyword arguments: {sorted(extra_kwargs.keys())}"
            )
        super().__init__()
        self.n_input = int(n_input)
        self.n_samples = int(max(n_samples, 1))
        self.n_batch = int(max(n_batch, 1))
        self.use_batch = bool(self.n_batch > 1)
        self.n_labels = int(n_labels)
        self.n_obs_total = int(max(n_obs_total, 1))

        self.n_latent_cycle = int(n_latent_cycle)
        self.n_latent_state = int(n_latent_state)
        self.n_latent_act = int(n_latent_act)
        self.n_latent_orth = int(self.n_latent_state - self.n_latent_act)
        if self.n_latent_orth < 1:
            raise ValueError(
                f"n_latent_state ({self.n_latent_state}) must exceed n_latent_act ({self.n_latent_act})."
            )
        self.n_latent_ood = int(n_latent_ood)
        self.rank_gamma_orth = int(rank_gamma_orth)

        self.cycle_encoder_mode = str(cycle_encoder_mode)
        self.cycle_decoder_mode = str(cycle_decoder_mode)
        self.harmonic_basis_mode = str(harmonic_basis_mode)
        self.r0_smooth = float(r0_smooth)
        self.cycle_prior_mode = str(cycle_prior_mode)

        self.beta_cyc = float(beta_cyc)
        self.beta_cycle_null = float(beta_cycle_null)
        self.sigma_cycle_xy = float(sigma_cycle_xy)
        self.sigma_cycle_z = float(sigma_cycle_z)
        self.beta_cycle_z = float(beta_cycle_z)
        self.beta_state = float(beta_state)
        self.beta_ood = float(beta_ood)
        self.df_ood = float(df_ood)

        self.lambda_uot = float(lambda_uot)
        self.tau_uot = float(tau_uot)
        self.eps_ot = float(eps_ot)
        self.n_sinkhorn_iters = int(n_sinkhorn_iters)
        self.m_ctrl_buf = int(max(m_ctrl_buf, 16))
        self.lambda_supp = float(lambda_supp)
        self.indep_c1_weight = float(indep_c1_weight)

        self.lambda_monge = float(lambda_monge)
        self.lambda_monge_cycle = float(lambda_monge_cycle)
        self.lambda_indep = float(lambda_indep)
        self.lambda_batch = float(lambda_batch)
        self.lambda_go_pathway = float(lambda_go_pathway)
        self.lambda_ribbon_2d = float(lambda_ribbon_2d)
        self.lambda_pleio = float(lambda_pleio)
        self.active_var_tau_frac = float(active_var_tau_frac)

        self.eb_c0 = float(eb_c0)
        self.eb_delta = float(eb_delta)
        self.eb_rho = float(eb_rho)
        self.stencil_rho = float(stencil_rho)
        self.ood_k_min = float(ood_k_min)

        cyc_m = torch.as_tensor(cycle_gene_mask, dtype=torch.float32).reshape(-1).clone()
        st_excl = (
            cyc_m.clone()
            if state_exclude_mask is None
            else torch.as_tensor(state_exclude_mask, dtype=torch.float32).reshape(-1).clone()
        )
        ood_quar = (
            cyc_m.clone()
            if ood_quarantine_mask is None
            else torch.as_tensor(ood_quarantine_mask, dtype=torch.float32).reshape(-1).clone()
        )
        if is_control_sample is None:
            ctrl_s = torch.zeros(self.n_samples, dtype=torch.float32)
        else:
            ctrl_s = torch.as_tensor(is_control_sample, dtype=torch.float32).reshape(-1).clone()
        if sample_counts is None:
            cnt_s = torch.ones(self.n_samples, dtype=torch.float32)
        else:
            cnt_s = (
                torch.as_tensor(sample_counts, dtype=torch.float32)
                .reshape(-1)
                .clamp(min=1.0)
                .clone()
            )

        # --- Persistent Stage-A / Stage-B Calibration & EB Buffers ---
        self.register_buffer("_stage_b_initialized", torch.tensor(False, dtype=torch.bool), persistent=True)
        self.register_buffer("is_control_sample", ctrl_s, persistent=True)
        self.register_buffer("sample_counts_train", cnt_s, persistent=True)
        n_ctrl_init = float(max(float((cnt_s * ctrl_s).sum().item()), 1.0))
        self.register_buffer("n_ctrl_train", torch.tensor(n_ctrl_init, dtype=torch.float32), persistent=True)
        self.register_buffer(
            "p_ctrl_batch", torch.full((self.n_batch, self.n_input), 1.0 / float(self.n_input), dtype=torch.float32), persistent=True
        )
        self.register_buffer("psi_ctrl", torch.ones(self.n_input, dtype=torch.float32), persistent=True)
        self.register_buffer("v0_cell", torch.tensor(1.0, dtype=torch.float32), persistent=True)
        self.register_buffer("v_emp_max", torch.tensor(1.0, dtype=torch.float32), persistent=True)
        self.register_buffer("l_bar_ctrl", torch.tensor(5000.0, dtype=torch.float32), persistent=True)
        self.register_buffer("v0_cyc_cell", torch.tensor(1.0, dtype=torch.float32), persistent=True)
        self.register_buffer("gf_cyc", cyc_m.clone() * (1.0 / float(self.n_input) + 1e-4), persistent=True)
        self.register_buffer("px_r_prior_loc", torch.full((self.n_input,), math.log(4.0), dtype=torch.float32), persistent=True)
        self.register_buffer("u_ctrl_mu2", torch.tensor(1.0, dtype=torch.float32), persistent=True)
        self.register_buffer("u_ctrl_nu_max", torch.tensor(1.0, dtype=torch.float32), persistent=True)

        # Control ring buffer for Pooled UOT reference & causal d-separated cycle-state independence
        self.register_buffer("U_ctrl_buf", torch.zeros((self.m_ctrl_buf, self.n_latent_act), dtype=torch.float32), persistent=True)
        n_ang_buf_dim = 4 if self.n_latent_cycle == 3 else max(self.n_latent_cycle, 1)
        self.register_buffer("C_ang_ctrl_buf", torch.zeros((self.m_ctrl_buf, n_ang_buf_dim), dtype=torch.float32), persistent=True)
        max_dom_dim = max(self.n_latent_act, 1)
        self.register_buffer("Z_dom_ctrl_buf", torch.zeros((self.m_ctrl_buf, max_dom_dim), dtype=torch.float32), persistent=True)
        self.register_buffer("v_ctrl_dom_w", torch.zeros((self.n_input, max_dom_dim), dtype=torch.float32), persistent=True)
        self.register_buffer("n_ctrl_dom", torch.tensor(0, dtype=torch.long), persistent=True)
        self.register_buffer("z_dom_sample_ema", torch.zeros((self.n_samples, max_dom_dim), dtype=torch.float32), persistent=True)
        self.register_buffer("u_ctrl_buf_ptr", torch.tensor(0, dtype=torch.long), persistent=True)
        self.register_buffer("u_ctrl_buf_valid", torch.zeros(self.m_ctrl_buf, dtype=torch.bool), persistent=True)

        # Unit-Information CAVI variance buffers tau_{blk, s}^2 & Matrix-Normal mode scales eta_k
        tau_init = (self.eb_c0 / max(self.eb_delta, 1e-4)) / cnt_s.clamp(min=1.0)
        self.register_buffer("eb_tau_orth_sq", tau_init.clone(), persistent=True)
        self.register_buffer("eb_tau_act_sq", tau_init.clone(), persistent=True)
        self.register_buffer("eb_tau_gamma_sq", tau_init.clone(), persistent=True)
        self.register_buffer("eb_tau_cycle_sq", tau_init.clone(), persistent=True)
        self.register_buffer("eb_eta_orth", torch.ones(self.n_latent_orth, dtype=torch.float32), persistent=True)
        self.register_buffer("eb_ell_orth", torch.zeros(self.n_latent_orth, dtype=torch.float32), persistent=True)
        n_eff_init = (1.0 - ctrl_s) * (cnt_s * n_ctrl_init) / (cnt_s + n_ctrl_init).clamp(min=1.0)
        self.register_buffer("n_eff_train", n_eff_init, persistent=True)
        self.register_buffer("eb_mp_edge_orth", torch.tensor(1.0, dtype=torch.float32), persistent=True)
        self.register_buffer("v_orth_modes", torch.ones(self.n_latent_orth, dtype=torch.float32), persistent=True)
        self.register_buffer("v_godambe_modes", torch.ones(self.n_latent_orth, dtype=torch.float32), persistent=True)
        self.register_buffer("ctrl_score_factor", torch.zeros((64, self.n_input), dtype=torch.float32), persistent=True)
        self.register_buffer("ctrl_score_diag_res", torch.ones(self.n_input, dtype=torch.float32), persistent=True)
        self.register_buffer("b_cp_ctrl_0", torch.zeros(self.n_input, dtype=torch.float32), persistent=True)
        self.register_buffer("s_ru_ctrl_cp", torch.zeros((self.n_input, self.n_latent_act), dtype=torch.float32), persistent=True)
        self.register_buffer("s_uu_ctrl_cp", torch.eye(self.n_latent_act, dtype=torch.float32), persistent=True)
        self.register_buffer("u_sample_ema", torch.zeros((self.n_samples, self.n_latent_act), dtype=torch.float32), persistent=True)
        n_c_cyc_dim = 6 if self.n_latent_cycle == 3 else max(self.n_latent_cycle, 1)
        n_endo_ema_dim = self.n_latent_act + self.n_latent_cycle + n_c_cyc_dim + 1
        self.register_buffer("c_ang_sample_ema", torch.zeros((self.n_samples, n_ang_buf_dim), dtype=torch.float32), persistent=True)
        self.register_buffer("ood_sample_ema", torch.zeros((self.n_samples, max(self.n_latent_ood, 1)), dtype=torch.float32), persistent=True)
        self.register_buffer("endo_sample_ema", torch.zeros((self.n_samples, n_endo_ema_dim), dtype=torch.float32), persistent=True)
        self.register_buffer("u_sample_ema_init", torch.zeros(self.n_samples, dtype=torch.bool), persistent=True)
        self.register_buffer("r_ood_ctrl_mean", torch.zeros(self.n_input, dtype=torch.float32), persistent=True)
        self.register_buffer("ctrl_cp_factor", torch.zeros((64, self.n_input), dtype=torch.float32), persistent=True)
        self.register_buffer("ctrl_cp_diag_res", torch.full((self.n_input,), 0.25, dtype=torch.float32), persistent=True)
        self.register_buffer("nu_cp_bar", torch.tensor(0.25, dtype=torch.float32), persistent=True)
        self.register_buffer("eb_noise_orth", torch.tensor(1.0, dtype=torch.float32), persistent=True)
        self.register_buffer("g_eff_ctrl_orth", torch.tensor(float(max(self.n_input, 1)), dtype=torch.float32), persistent=True)
        self.register_buffer("w_raw_stage_b", torch.zeros((self.n_input, self.n_latent_orth), dtype=torch.float32), persistent=True)

        # Smooth softplus-bounded gene dispersion parameter px_r
        self.px_r = nn.Parameter(
            torch.full((self.n_input,), math.log(4.0), dtype=torch.float32)
        )

        # --- Inference & Generative Networks ---
        self.inference_net = PertVI_Inference(
            n_input=self.n_input,
            n_samples=self.n_samples,
            n_batch=self.n_batch,
            n_latent_cycle=self.n_latent_cycle,
            n_latent_state=self.n_latent_state,
            n_latent_act=self.n_latent_act,
            n_latent_ood=self.n_latent_ood,
            rank_gamma_orth=self.rank_gamma_orth,
            cycle_gene_mask=cyc_m,
            state_exclude_mask=st_excl,
            ood_quarantine_mask=ood_quar,
            pathway_mask=pathway_mask,
            cycle_encoder_mode=self.cycle_encoder_mode,
            direct_pathway_latent=direct_pathway_latent,
            n_hidden_per_pathway=n_hidden_per_pathway,
            sample_counts=cnt_s,
            is_control_sample=ctrl_s,
            r0_smooth=self.r0_smooth,
            harmonic_basis_mode=self.harmonic_basis_mode,
            df_ood=self.df_ood,
        )

        self.generative_net = BifurcatedDecoder(
            n_genes=self.n_input,
            n_latent_cycle=self.n_latent_cycle,
            n_latent_state=self.n_latent_state,
            n_latent_act=self.n_latent_act,
            n_latent_ood=self.n_latent_ood,
            n_batch=self.n_batch,
            cycle_gene_mask=cyc_m,
            pathway_mask=pathway_mask,
            state_exclude_mask=st_excl,
            ood_quarantine_mask=ood_quar,
            cycle_decoder_mode=self.cycle_decoder_mode,
            harmonic_basis_mode=self.harmonic_basis_mode,
            r0_smooth=self.r0_smooth,
            ood_k_min=self.ood_k_min,
        )

    def get_dispersion(self) -> torch.Tensor:
        """Maps px_r smoothly to (1e-2, 1e3) via strictly monotone C^infty softplus barriers."""
        log_theta = _soft_box_bound(self.px_r, math.log(1e-2), math.log(1e3))
        return torch.exp(log_theta)

    @staticmethod
    def _to_dense_float32(arr_slice) -> torch.Tensor:
        if sp.issparse(arr_slice):
            return torch.from_numpy(arr_slice.toarray().astype(np.float32, copy=False))
        if isinstance(arr_slice, np.ndarray):
            return torch.from_numpy(np.array(arr_slice, dtype=np.float32, copy=True))
        if torch.is_tensor(arr_slice):
            return arr_slice.detach().cpu().to(torch.float32)
        return torch.from_numpy(np.array(arr_slice, dtype=np.float32, copy=True))

    @staticmethod
    def _bbp_roy_vetterli_scale(
        x_ctrl: torch.Tensor,
        mu_0: torch.Tensor,
        theta_0: torch.Tensor,
        batch_ctrl: Optional[torch.Tensor],
        n_batch: int,
        gene_mask: torch.Tensor,
        d_top: int,
        device: Optional[torch.device] = None,
    ) -> float:
        """Within-batch centered 5-step BBP spike inversion + Roy-Vetterli participation scale v0."""
        g_mask_cpu = gene_mask.detach().cpu().to(torch.float32)
        g_eff = float(max(float((g_mask_cpu > 0.5).sum().item()), 1.0))
        if float((g_mask_cpu > 0.5).sum().item()) < 1.0 or x_ctrl.shape[0] < 2:
            return 1.0

        denom = torch.sqrt(mu_0 * (1.0 + mu_0 / theta_0.unsqueeze(0)) + 1e-6)
        y_tilde = g_mask_cpu.unsqueeze(0) * ((x_ctrl - mu_0) / denom)

        if n_batch > 1 and batch_ctrl is not None:
            n_dof = 0
            b_cpu = batch_ctrl.detach().cpu().long().view(-1)
            for b in range(int(n_batch)):
                m_b = b_cpu == b
                cnt_b = int(m_b.sum().item())
                if cnt_b >= 2:
                    y_tilde[m_b] -= y_tilde[m_b].mean(dim=0, keepdim=True)
                    n_dof += cnt_b - 1
                elif cnt_b == 1:
                    y_tilde[m_b] = 0.0
            n_dof = max(n_dof, 1)
        else:
            y_tilde -= y_tilde.mean(dim=0, keepdim=True)
            n_dof = max(int(x_ctrl.shape[0]) - 1, 1)

        # Deterministic cap at 8192 control rows for fast thin SVD while preserving exact RMT aspect ratio
        if y_tilde.shape[0] > 8192:
            gen_sub = torch.Generator(device="cpu")
            gen_sub.manual_seed(20260505)
            perm = torch.randperm(y_tilde.shape[0], generator=gen_sub)[:8192]
            scale_sub = float(y_tilde.shape[0]) / 8192.0
            y_svd = y_tilde[perm]
            n_dof_eff = max(float(n_dof) / scale_sub, 1.0)
        else:
            y_svd = y_tilde
            n_dof_eff = float(n_dof)

        svd_dev = device if (device is not None and device.type == "cuda") else torch.device("cpu")
        y_dev = y_svd.to(device=svd_dev, dtype=torch.float32)
        _, s_vals, _ = torch.linalg.svd(y_dev, full_matrices=False)
        lam = (s_vals.to(torch.float64).pow(2)) / n_dof_eff
        r_max = int(lam.numel())
        k_top = min(int(max(d_top, 1)), r_max)
        gamma = g_eff / n_dof_eff

        total_lam = float(lam.sum().item())
        sigma_sq = max(total_lam / g_eff, 1e-6)
        ell = torch.zeros_like(lam)
        for _ in range(5):
            thresh = sigma_sq * ((1.0 + math.sqrt(gamma)) ** 2)
            delta = lam - sigma_sq * (1.0 + gamma)
            disc = torch.clamp(delta.pow(2) - 4.0 * gamma * (sigma_sq ** 2), min=0.0)
            ell = 0.5 * (delta + torch.sqrt(disc)) * (lam > thresh).to(torch.float64)
            top_signal = float(ell[:k_top].sum().item())
            sigma_sq = max((total_lam - top_signal) / g_eff, 1e-6)

        ell_top = ell[:k_top]
        sum_ell = float(ell_top.sum().item())
        sum_ell_sq = float(ell_top.pow(2).sum().item())
        return float(max(sum_ell_sq / max(sum_ell, 1e-6), 1.0))

    @torch.no_grad()
    def initialize_stage_b(
        self,
        x_train_raw,
        sample_train,
        batch_train=None,
    ) -> None:
        """Executes train_idx-only Stage-B Fisher/BBP calibration & pseudobulk SVD CAVI warm-start."""
        dev = self.px_r.device
        if torch.is_tensor(sample_train):
            s_tr = sample_train.detach().cpu().to(torch.long).reshape(-1).clone()
        else:
            s_tr = torch.from_numpy(
                np.array(sample_train, dtype=np.int64, copy=True)
            ).reshape(-1)
        n_train = int(s_tr.numel())
        if n_train == 0:
            self._stage_b_initialized.fill_(True)
            return

        if batch_train is not None and self.use_batch:
            if torch.is_tensor(batch_train):
                b_tr = batch_train.detach().cpu().to(torch.long).reshape(-1).clone()
            else:
                b_tr = torch.from_numpy(
                    np.array(batch_train, dtype=np.int64, copy=True)
                ).reshape(-1)
        else:
            b_tr = torch.zeros(n_train, dtype=torch.long)

        ctrl_flags_cpu = self.is_control_sample.detach().cpu()
        counts_s = torch.bincount(s_tr, minlength=self.n_samples).to(torch.float32)
        counts_s_safe = counts_s.clamp(min=1.0)
        self.sample_counts_train.copy_(counts_s_safe.to(dev))
        self.inference_net.split_film_transition.sample_counts.copy_(counts_s_safe.to(dev))

        ctrl_mask_np = (ctrl_flags_cpu[s_tr] > 0.5).numpy()
        if not bool(ctrl_mask_np.any()):
            ctrl_mask_np = np.ones(n_train, dtype=bool)
        ctrl_idx_np = np.where(ctrl_mask_np)[0]
        n_0_train = int(ctrl_idx_np.size)
        self.n_ctrl_train.fill_(float(max(n_0_train, 1)))

        x_ctrl = torch.clamp(self._to_dense_float32(x_train_raw[ctrl_idx_np]), min=0.0)
        b_ctrl = b_tr[ctrl_idx_np]
        lib_ctrl = x_ctrl.sum(dim=-1).clamp(min=1.0)
        l_bar_ctrl = float(torch.median(lib_ctrl).item())

        # 1. Cell-equal Jeffreys-smoothed control relative rates & Dirichlet-shrunk per-batch profiles
        rel_x_ctrl = x_ctrl / lib_ctrl.unsqueeze(1)
        sum_rel_ctrl = rel_x_ctrl.sum(dim=0)
        eps_j = 0.5 / max(l_bar_ctrl, 1.0)
        p_ctrl = (sum_rel_ctrl + eps_j) / (
            float(max(n_0_train, 1)) + eps_j * float(self.n_input)
        )
        p_ctrl = p_ctrl / p_ctrl.sum().clamp(min=1e-12)

        p_ctrl_batch = torch.zeros((self.n_batch, self.n_input), dtype=torch.float32)
        if self.use_batch:
            for b in range(self.n_batch):
                m_b = b_ctrl == b
                cnt_b = float(m_b.sum().item())
                if cnt_b >= 1.0:
                    srel_b = rel_x_ctrl[m_b].sum(dim=0)
                else:
                    srel_b = torch.zeros(self.n_input, dtype=torch.float32)
                p_b = (srel_b + p_ctrl) / (cnt_b + 1.0)
                p_ctrl_batch[b] = p_b / p_b.sum().clamp(min=1e-12)
            mu_0 = lib_ctrl.unsqueeze(1) * p_ctrl_batch[b_ctrl]
        else:
            p_ctrl_batch[0] = p_ctrl
            mu_0 = lib_ctrl.unsqueeze(1) * p_ctrl.unsqueeze(0)

        # 2. Within-batch MoM dispersion theta_{0,g} in [0.25, 100.0] & psi_ctrl,g
        mu_0_sq_sum = mu_0.pow(2).sum(dim=0).clamp(min=1e-8)
        excess_var_sum = ((x_ctrl - mu_0).pow(2) - mu_0).sum(dim=0)
        denom_mom = torch.maximum(excess_var_sum, 1e-2 * mu_0_sq_sum)
        theta_0 = torch.clamp(mu_0_sq_sum / denom_mom, min=0.25, max=100.0)

        psi_ctrl = (
            (mu_0 * theta_0.unsqueeze(0)) / (theta_0.unsqueeze(0) + mu_0).clamp(min=1e-8)
        ).mean(dim=0)
        psi_ctrl = torch.clamp(psi_ctrl, min=1e-8)

        # 3. Variance-stabilized CP10K log-expression pullback metric G_F = diag(J_0^2 + 1e-2)
        #    and within-batch centered control log1p(CP10K) PCs for active trajectory exclusion
        m_state_cpu = self.generative_net.m_state.detach().cpu()
        m_ood_cpu = self.generative_net.m_ood.detach().cpu()
        cyc_m_cpu = self.generative_net.cycle_gene_mask.detach().cpu()
        r_ctrl_supp = (sum_rel_ctrl > 0.0).to(torch.float32)
        if float((m_state_cpu * r_ctrl_supp).sum().item()) < float(max(self.n_latent_state + 4, 8)):
            r_ctrl_supp = torch.ones_like(m_state_cpu)
        m_supp_cpu = m_state_cpu * r_ctrl_supp
        m_supp_64 = m_supp_cpu.to(torch.float64)

        mu_bar_0_64 = 1e4 * p_ctrl.to(torch.float64)
        j0_64 = mu_bar_0_64 / (1.0 + mu_bar_0_64)
        gf_rate_64 = j0_64.pow(2) + 1e-2
        gf_sqrt_64 = m_supp_64 * torch.sqrt(gf_rate_64)
        gf_pinv_sqrt_64 = m_supp_64 / torch.sqrt(gf_rate_64)

        y_ctrl_all = torch.log1p(1e4 * rel_x_ctrl)
        y_ctrl_mean_global = y_ctrl_all.mean(dim=0)
        self.inference_net.y_ctrl_cp_0.copy_(
            (y_ctrl_mean_global * m_supp_cpu).to(device=dev, dtype=torch.float32)
        )
        b_cp_init = (y_ctrl_mean_global - torch.log1p(1e4 * p_ctrl)) * m_supp_cpu
        self.b_cp_ctrl_0.copy_(b_cp_init.to(device=dev, dtype=torch.float32))
        self.s_ru_ctrl_cp.zero_()
        self.s_uu_ctrl_cp.copy_(torch.eye(self.n_latent_act, device=dev, dtype=torch.float32))
        self.u_sample_ema.zero_()
        self.c_ang_sample_ema.zero_()
        self.ood_sample_ema.zero_()
        self.endo_sample_ema.zero_()
        self.z_dom_sample_ema.zero_()
        self.u_sample_ema_init.fill_(False)
        self.Z_dom_ctrl_buf.zero_()
        self.u_ctrl_buf_ptr.fill_(0)
        self.u_ctrl_buf_valid.fill_(False)
        self.r_ood_ctrl_mean.zero_()
        self.generative_net.W_denovo.data.zero_()
        self.generative_net.q_ctrl_ood.zero_()
        self.generative_net.v_bbp_cycfree.zero_()
        self.generative_net.k_bbp_cycfree.fill_(0)
        if hasattr(self.inference_net.encoder_ood, "u_ctrl_std"):
            self.inference_net.encoder_ood.u_ctrl_std.fill_(1.0)

        if self.use_batch:
            off_cp_mat = torch.zeros((self.n_batch, self.n_input), dtype=torch.float32)
            for b in range(self.n_batch):
                m_b = b_ctrl == b
                cnt_b_f = float(m_b.sum().item())
                if cnt_b_f >= 1.0:
                    w_b_off = cnt_b_f / (cnt_b_f + 10.0)
                    off_cp_mat[b] = w_b_off * (
                        y_ctrl_all[m_b].mean(dim=0) - y_ctrl_mean_global
                    )
            self.inference_net.batch_cp10k_offset.copy_(off_cp_mat.to(dev))
            if (
                self.generative_net.batch_embed is not None
                and self.generative_net.batch_gene_bias is not None
            ):
                raw_eta_b = torch.log(p_ctrl_batch.clamp(min=1e-12)) - torch.log(
                    p_ctrl.unsqueeze(0).clamp(min=1e-12)
                )
                raw_eta_b = raw_eta_b - (raw_eta_b * p_ctrl.unsqueeze(0)).sum(
                    dim=-1, keepdim=True
                )
                q_b_w = self.generative_net.batch_embed.weight.detach()
                self.generative_net.batch_gene_bias.bias.data.zero_()
                self.generative_net.batch_gene_bias.weight.data.copy_(
                    raw_eta_b.to(device=dev, dtype=q_b_w.dtype).t() @ q_b_w
                )
            if self.generative_net.batch_act_slope is not None:
                self.generative_net.batch_act_slope.data.zero_()

        y_ctrl_st = m_state_cpu.unsqueeze(0) * y_ctrl_all
        y_ctrl_nollo = m_state_cpu.unsqueeze(0) * y_ctrl_all
        y_ctrl_cyc = cyc_m_cpu.unsqueeze(0) * y_ctrl_all
        log_lib_ctrl = torch.log(lib_ctrl.clamp(min=1.0)).to(torch.float64)
        n_dof_y = 1
        if self.use_batch:
            n_dof_y = 0
            for b in range(self.n_batch):
                m_b = b_ctrl == b
                cnt_b = int(m_b.sum().item())
                if cnt_b >= 2:
                    y_ctrl_st[m_b] -= y_ctrl_st[m_b].mean(dim=0, keepdim=True)
                    y_ctrl_nollo[m_b] -= y_ctrl_nollo[m_b].mean(dim=0, keepdim=True)
                    y_ctrl_cyc[m_b] -= y_ctrl_cyc[m_b].mean(dim=0, keepdim=True)
                    ll_b = log_lib_ctrl[m_b] - log_lib_ctrl[m_b].mean()
                    ll_norm_sq = float(ll_b.pow(2).sum().item())
                    if ll_norm_sq > 1e-8 and cnt_b >= 3:
                        slope_b = (ll_b.unsqueeze(1) * y_ctrl_st[m_b].to(torch.float64)).sum(dim=0, keepdim=True) / ll_norm_sq
                        y_ctrl_st[m_b] = (
                            y_ctrl_st[m_b].to(torch.float64) - ll_b.unsqueeze(1) * slope_b
                        ).to(torch.float32) * m_state_cpu.unsqueeze(0)
                    n_dof_y += cnt_b - 1
                elif cnt_b == 1:
                    y_ctrl_st[m_b] = 0.0
                    y_ctrl_nollo[m_b] = 0.0
                    y_ctrl_cyc[m_b] = 0.0
            n_dof_y = max(n_dof_y, 1)
        else:
            if y_ctrl_st.shape[0] >= 2:
                y_ctrl_st -= y_ctrl_st.mean(dim=0, keepdim=True)
                y_ctrl_nollo -= y_ctrl_nollo.mean(dim=0, keepdim=True)
                y_ctrl_cyc -= y_ctrl_cyc.mean(dim=0, keepdim=True)
                ll_c = log_lib_ctrl - log_lib_ctrl.mean()
                ll_norm_sq = float(ll_c.pow(2).sum().item())
                if ll_norm_sq > 1e-8 and y_ctrl_st.shape[0] >= 3:
                    slope_c = (ll_c.unsqueeze(1) * y_ctrl_st.to(torch.float64)).sum(dim=0, keepdim=True) / ll_norm_sq
                    y_ctrl_st = (
                        y_ctrl_st.to(torch.float64) - ll_c.unsqueeze(1) * slope_c
                    ).to(torch.float32) * m_state_cpu.unsqueeze(0)
                n_dof_y = y_ctrl_st.shape[0] - 1
            else:
                y_ctrl_st.zero_()
                y_ctrl_nollo.zero_()
                y_ctrl_cyc.zero_()
                n_dof_y = 1

        if y_ctrl_st.shape[0] > 8192:
            gen_sub = torch.Generator(device="cpu")
            gen_sub.manual_seed(20260505)
            perm_ctrl = torch.randperm(y_ctrl_st.shape[0], generator=gen_sub)[:8192]
            scale_y = float(y_ctrl_st.shape[0]) / 8192.0
            y_ctrl_svd = y_ctrl_st[perm_ctrl]
            y_nollo_svd = y_ctrl_nollo[perm_ctrl]
            y_cyc_svd = y_ctrl_cyc[perm_ctrl]
            n_dof_y_eff = max(float(n_dof_y) / scale_y, 1.0)
        else:
            y_ctrl_svd = y_ctrl_st
            y_nollo_svd = y_ctrl_nollo
            y_cyc_svd = y_ctrl_cyc
            n_dof_y_eff = float(n_dof_y)

        g_eff_st = float(max(float((m_supp_cpu > 0.5).sum().item()), 1.0))
        svd_dev = dev if dev.type == "cuda" else torch.device("cpu")
        svd_dt_cf = torch.float64 if y_nollo_svd.shape[0] <= 2048 else torch.float32
        u_cy_cf_64 = None
        if y_cyc_svd.shape[0] >= 4 and float((cyc_m_cpu > 0.5).sum().item()) >= 2.0:
            u_cy, s_cy, _ = torch.linalg.svd(
                y_cyc_svd.to(device=svd_dev, dtype=svd_dt_cf), full_matrices=False
            )
            s_cy_64 = s_cy.detach().cpu().to(torch.float64)
            if s_cy_64.numel() > 0 and float(s_cy_64[0].item()) > 1e-6:
                tol_cy = max(1e-6 * float(s_cy_64[0].item()), 1e-8)
                k_cy_cf = min(6, int((s_cy_64 > tol_cy).sum().item()))
                if k_cy_cf > 0:
                    u_cy_cf_64, _ = torch.linalg.qr(
                        u_cy[:, :k_cy_cf].detach().cpu().to(torch.float64), mode="reduced"
                    )

        # Fix F2 & F12a: Cell-space cycle-residualized BBP state basis v_bbp_cycfree (k_cf <= 4)
        v_cf_64 = torch.zeros((self.n_input, 0), dtype=torch.float64)
        ell_cf_top = torch.zeros((0,), dtype=torch.float64)
        dom_cf = torch.zeros((0,), dtype=torch.bool)
        k_cf_actual = 0
        if y_nollo_svd.shape[0] >= 2 and g_eff_st >= 1.0:
            y_st_w_64 = y_nollo_svd.to(torch.float64) * gf_sqrt_64.unsqueeze(0)
            if u_cy_cf_64 is not None and u_cy_cf_64.shape[1] > 0:
                y_st_w_res_64 = y_st_w_64 - u_cy_cf_64 @ (u_cy_cf_64.t() @ y_st_w_64)
                n_dof_cf = max(n_dof_y_eff - float(u_cy_cf_64.shape[1]), 1.0)
            else:
                y_st_w_res_64 = y_st_w_64
                n_dof_cf = max(n_dof_y_eff, 1.0)
            _, s_cf_dev, vh_cf_dev = torch.linalg.svd(
                y_st_w_res_64.to(device=svd_dev, dtype=svd_dt_cf), full_matrices=False
            )
            k_cf_cap = min(4, int(s_cf_dev.numel()))
            if k_cf_cap > 0:
                lam_cf = (s_cf_dev.detach().cpu().to(torch.float64).pow(2)) / n_dof_cf
                gam_cf = g_eff_st / n_dof_cf
                tot_lam_cf = float(lam_cf.sum().item())
                sig_cf_sq = max(tot_lam_cf / g_eff_st, 1e-6)
                ell_cf = torch.zeros_like(lam_cf)
                thresh_cf = sig_cf_sq * ((1.0 + math.sqrt(gam_cf)) ** 2)
                for _ in range(5):
                    thresh_cf = sig_cf_sq * ((1.0 + math.sqrt(gam_cf)) ** 2)
                    d_cf = lam_cf - sig_cf_sq * (1.0 + gam_cf)
                    disc_cf = torch.clamp(d_cf.pow(2) - 4.0 * gam_cf * (sig_cf_sq ** 2), min=0.0)
                    ell_cf = (
                        0.5 * (d_cf + torch.sqrt(disc_cf)) * (lam_cf > thresh_cf).to(torch.float64)
                    )
                    sig_cf_sq = max(
                        (tot_lam_cf - float(ell_cf[:k_cf_cap].sum().item())) / g_eff_st, 1e-6
                    )
                n_bbp_cf = int((ell_cf[:k_cf_cap] > 0.0).sum().item())
                k_cf_try = min(n_bbp_cf, 4, int(vh_cf_dev.shape[0]))
                if k_cf_try > 0:
                    v_cf_raw = (
                        m_supp_64.unsqueeze(1)
                        * vh_cf_dev[:k_cf_try].detach().cpu().to(torch.float64).t()
                    )
                    v_cf_orth = self.generative_net._orth_cols_64(v_cf_raw)
                    k_cf_actual = int(v_cf_orth.shape[1])
                    if k_cf_actual > 0:
                        v_cf_64 = m_supp_64.unsqueeze(1) * v_cf_orth
                        ell_cf_top = ell_cf[:k_cf_actual]
                        rv_cf = float(ell_cf_top.pow(2).sum().item()) / max(
                            float(ell_cf_top.sum().item()), 1e-8
                        )
                        dom_cf = (ell_cf_top > thresh_cf) & (ell_cf_top >= rv_cf)
                        self.generative_net.v_bbp_cycfree[:, :k_cf_actual].copy_(
                            v_cf_64.to(device=dev, dtype=torch.float64)
                        )
                        self.generative_net.k_bbp_cycfree.fill_(int(k_cf_actual))

        v_ctrl_pc = torch.zeros((self.n_input, self.n_latent_act), dtype=torch.float64)
        v_ctrl_pc_dom = torch.zeros((self.n_input, 0), dtype=torch.float64)
        if y_ctrl_svd.shape[0] >= 2 and g_eff_st >= 1.0:
            y_ctrl_w_svd = y_ctrl_svd.to(torch.float64) * gf_sqrt_64.unsqueeze(0)
            _, s_ctrl_pc, vh_ctrl_pc = torch.linalg.svd(
                y_ctrl_w_svd.to(device=svd_dev, dtype=svd_dt_cf), full_matrices=False
            )
            k_pc = min(self.n_latent_act, int(s_ctrl_pc.numel()))
            if k_pc > 0:
                v_top_pc = vh_ctrl_pc[:k_pc].detach().cpu().to(torch.float64).t()
                v_ctrl_pc[:, :k_pc] = m_supp_64.unsqueeze(1) * v_top_pc
                lam_c = (s_ctrl_pc.detach().cpu().to(torch.float64).pow(2)) / n_dof_y_eff
                gam_c = g_eff_st / n_dof_y_eff
                tot_lam_c = float(lam_c.sum().item())
                sig_c_sq = max(tot_lam_c / g_eff_st, 1e-6)
                ell_c = torch.zeros_like(lam_c)
                thresh_c = sig_c_sq * ((1.0 + math.sqrt(gam_c)) ** 2)
                for _ in range(5):
                    thresh_c = sig_c_sq * ((1.0 + math.sqrt(gam_c)) ** 2)
                    delta_c = lam_c - sig_c_sq * (1.0 + gam_c)
                    disc_c = torch.clamp(delta_c.pow(2) - 4.0 * gam_c * (sig_c_sq ** 2), min=0.0)
                    ell_c = (
                        0.5 * (delta_c + torch.sqrt(disc_c)) * (lam_c > thresh_c).to(torch.float64)
                    )
                    sig_c_sq = max((tot_lam_c - float(ell_c[:k_pc].sum().item())) / g_eff_st, 1e-6)
                ell_top_c = ell_c[:k_pc]
                rv_mean_c = float(ell_top_c.pow(2).sum().item()) / max(
                    float(ell_top_c.sum().item()), 1e-8
                )
                dom_mask = (ell_top_c > thresh_c) & (ell_top_c >= rv_mean_c)
                if bool(dom_mask.any()):
                    v_ctrl_pc_dom = v_ctrl_pc[:, :k_pc][:, dom_mask]

        # Conditional control NB score & log1p(CP10K) variance sketches (orthogonal to cycle & active PCs)
        score_0 = (theta_0.unsqueeze(0) / (theta_0.unsqueeze(0) + mu_0).clamp(min=1e-8)) * (
            x_ctrl - mu_0
        )
        if self.use_batch:
            n_dof_sc = 0
            for b in range(self.n_batch):
                m_b = b_ctrl == b
                cnt_b = int(m_b.sum().item())
                if cnt_b >= 2:
                    score_0[m_b] -= score_0[m_b].mean(dim=0, keepdim=True)
                    n_dof_sc += cnt_b - 1
                elif cnt_b == 1:
                    score_0[m_b] = 0.0
            n_dof_sc = max(n_dof_sc, 1)
        else:
            if score_0.shape[0] >= 2:
                score_0 -= score_0.mean(dim=0, keepdim=True)
                n_dof_sc = score_0.shape[0] - 1
            else:
                score_0.zero_()
                n_dof_sc = 1

        endo_parts = [(y_ctrl_st.to(torch.float64) * gf_sqrt_64.unsqueeze(0)) @ v_ctrl_pc]
        if y_ctrl_cyc.shape[0] >= 2 and float((cyc_m_cpu > 0.5).sum().item()) >= 1.0:
            _, s_cyc_pc, vh_cyc_pc = torch.linalg.svd(
                y_ctrl_cyc.to(device=svd_dev, dtype=torch.float32), full_matrices=False
            )
            k_cyc_pc = min(self.n_latent_cycle, int(s_cyc_pc.numel()))
            if k_cyc_pc > 0:
                v_cyc_pc = vh_cyc_pc[:k_cyc_pc].detach().cpu().to(torch.float64).t()
                endo_parts_cyc = y_ctrl_cyc.to(torch.float64) @ v_cyc_pc
                endo_parts = [endo_parts[0], endo_parts_cyc]
            else:
                endo_parts = [endo_parts[0]]
        else:
            endo_parts = [endo_parts[0]]
        c_endo = torch.cat(endo_parts, dim=1)
        y_cp_res = y_ctrl_st.clone()
        n_dof_cp = n_dof_y
        if score_0.shape[0] > c_endo.shape[1] + 2:
            u_ce, s_ce, _ = torch.linalg.svd(c_endo, full_matrices=False)
            keep_ce = s_ce > 1e-8
            r_ce = int(keep_ce.sum().item())
            if r_ce > 0:
                q_ce = u_ce[:, keep_ce]
                sc_64 = score_0.to(torch.float64)
                score_0 = (sc_64 - q_ce @ (q_ce.t() @ sc_64)).to(torch.float32)
                n_dof_sc = max(n_dof_sc - r_ce, 1)
                cp_64 = y_cp_res.to(torch.float64)
                y_cp_res = (
                    (cp_64 - q_ce @ (q_ce.t() @ cp_64)).to(torch.float32)
                    * m_state_cpu.unsqueeze(0)
                )
                n_dof_cp = max(n_dof_y - r_ce, 1)

        if score_0.shape[0] > 8192:
            gen_sc = torch.Generator(device="cpu")
            gen_sc.manual_seed(20260504)
            perm_sc = torch.randperm(score_0.shape[0], generator=gen_sc)[:8192]
            scale_sc = float(score_0.shape[0]) / 8192.0
            score_svd_in = score_0[perm_sc]
            n_dof_sc_eff = max(float(n_dof_sc) / scale_sc, 1.0)
            y_cp_svd_in = y_cp_res[perm_sc]
            n_dof_cp_eff = max(float(n_dof_cp) / scale_sc, 1.0)
        else:
            score_svd_in = score_0
            n_dof_sc_eff = float(n_dof_sc)
            y_cp_svd_in = y_cp_res
            n_dof_cp_eff = float(n_dof_cp)

        score_factor_cpu = torch.zeros((64, self.n_input), dtype=torch.float32)
        tot_score_var = (score_svd_in.to(torch.float64).pow(2).sum(dim=0)) / n_dof_sc_eff
        if score_svd_in.shape[0] >= 2:
            _, s_sc, vh_sc = torch.linalg.svd(
                score_svd_in.to(device=svd_dev, dtype=torch.float32), full_matrices=False
            )
            k_sc = min(64, int(s_sc.numel()))
            if k_sc > 0:
                fac_top = (
                    (s_sc[:k_sc] / math.sqrt(n_dof_sc_eff)).unsqueeze(1) * vh_sc[:k_sc]
                ).detach().cpu()
                score_factor_cpu[:k_sc] = fac_top
        captured_var = score_factor_cpu.to(torch.float64).pow(2).sum(dim=0)
        score_diag_res_cpu = torch.clamp(tot_score_var - captured_var, min=1e-8).to(torch.float32)

        cp_factor_cpu = torch.zeros((64, self.n_input), dtype=torch.float32)
        y_cp_w = y_cp_svd_in * gf_sqrt_64.to(torch.float32).unsqueeze(0)
        tot_cp_var = (y_cp_w.to(torch.float64).pow(2).sum(dim=0)) / n_dof_cp_eff
        if y_cp_w.shape[0] >= 2:
            _, s_cp_v, vh_cp_v = torch.linalg.svd(
                y_cp_w.to(device=svd_dev, dtype=torch.float32), full_matrices=False
            )
            k_cp_v = min(64, int(s_cp_v.numel()))
            if k_cp_v > 0:
                fac_cp_top = (
                    (s_cp_v[:k_cp_v] / math.sqrt(n_dof_cp_eff)).unsqueeze(1)
                    * vh_cp_v[:k_cp_v]
                ).detach().cpu()
                cp_factor_cpu[:k_cp_v] = fac_cp_top
        captured_cp_var = cp_factor_cpu.to(torch.float64).pow(2).sum(dim=0)
        cp_diag_res_cpu = torch.clamp(tot_cp_var - captured_cp_var, min=1e-6).to(torch.float32)

        # Stage-2 OOD Fisher metric on Q^c with rare-gene count floor 0.10 (v0.5.1)
        psi_tilde_64 = psi_ctrl.to(torch.float64) + 0.10
        g_cell_ood_sqrt_64 = m_ood_cpu.to(torch.float64) * torch.sqrt(psi_tilde_64)
        g_cell_ood_pinv_sqrt_64 = m_ood_cpu.to(torch.float64) / torch.sqrt(psi_tilde_64)

        v0_cyc_cell = max(0.10 * float((cyc_m_cpu * psi_ctrl).sum().item()), 1.0)

        # 4. Sync persistent Fisher, guard, dispersion, score/CP10K sketch, and GO buffers
        self.l_bar_ctrl.fill_(float(max(l_bar_ctrl, 1.0)))
        self.p_ctrl_batch.copy_(p_ctrl_batch.to(dev))
        self.psi_ctrl.copy_(psi_ctrl.to(dev))
        self.ctrl_score_factor.copy_(score_factor_cpu.to(dev))
        self.ctrl_score_diag_res.copy_(score_diag_res_cpu.to(dev))
        self.ctrl_cp_factor.copy_(cp_factor_cpu.to(dev))
        self.ctrl_cp_diag_res.copy_(cp_diag_res_cpu.to(dev))
        self.v0_cyc_cell.fill_(float(v0_cyc_cell))
        self.gf_cyc.copy_(
            (cyc_m_cpu * psi_ctrl).to(device=dev, dtype=torch.float32)
        )

        log_theta_0 = torch.log(theta_0).to(dev)
        self.px_r_prior_loc.copy_(log_theta_0)
        self.px_r.data.copy_(log_theta_0)

        p_st_num = m_state_cpu * p_ctrl
        p_state_tilde = p_st_num / p_st_num.sum().clamp(min=1e-12)

        self.generative_net.p_ctrl.copy_(p_ctrl.to(dev))
        self.generative_net.r_ctrl_support.copy_(r_ctrl_supp.to(dev))
        self.inference_net.r_ctrl_support.copy_(r_ctrl_supp.to(dev))
        self.generative_net.p_state_tilde.copy_(p_state_tilde.to(dev))
        log_p_ctrl = torch.log(p_ctrl.clamp(min=1e-12)).to(dev)
        eta_ctrl_0 = self.generative_net._center_state_logits(log_p_ctrl.unsqueeze(0)).squeeze(0)
        self.generative_net.eta_ctrl_0.copy_(eta_ctrl_0)
        self.generative_net.gf_sqrt.copy_(gf_sqrt_64.to(dev))
        self.generative_net.gf_pinv_sqrt.copy_(gf_pinv_sqrt_64.to(dev))
        self.generative_net.g_cell_ood_sqrt.copy_(g_cell_ood_sqrt_64.to(dev))
        self.generative_net.g_cell_ood_pinv_sqrt.copy_(g_cell_ood_pinv_sqrt_64.to(dev))
        self.generative_net.refresh_projector_guards()

        if self.inference_net.use_go_cycle_encoder:
            b_off_ctrl = (
                self.inference_net.batch_cp10k_offset[
                    b_ctrl.to(self.inference_net.batch_cp10k_offset.device)
                ]
                if self.use_batch
                else None
            )
            self.inference_net.encoder_cycle.update_empirical_go_ema(
                x_ctrl.to(dev), initialize=True, batch_offset=b_off_ctrl
            )

        # 5. Chunked batch-matched log1p(CP10K) pseudobulk warm-start on train_idx
        n_b_eff = self.n_batch if self.use_batch else 1
        sum_y_sb = torch.zeros((self.n_samples, n_b_eff, self.n_input), dtype=torch.float64)
        cnt_sb = torch.zeros((self.n_samples, n_b_eff), dtype=torch.float64)

        chunk_sz = 4096
        for start in range(0, n_train, chunk_sz):
            end = min(start + chunk_sz, n_train)
            x_ch = torch.clamp(self._to_dense_float32(x_train_raw[start:end]), min=0.0).to(
                torch.float64
            )
            l_ch = x_ch.sum(dim=-1).clamp(min=1.0)
            y_ch = torch.log1p(1e4 * (x_ch / l_ch.unsqueeze(1)))
            s_ch = s_tr[start:end]
            b_ch = b_tr[start:end] if self.use_batch else torch.zeros_like(s_ch)
            flat_idx = s_ch * n_b_eff + b_ch
            sum_y_sb.view(-1, self.n_input).index_add_(0, flat_idx, y_ch)
            cnt_sb.view(-1).index_add_(
                0, flat_idx, torch.ones_like(l_ch, dtype=torch.float64)
            )

        p_ctrl_64 = p_ctrl.to(torch.float64)
        m_st_64 = m_state_cpu.to(torch.float64)
        y_ctrl_all_64 = y_ctrl_all.to(torch.float64)
        mean_y_ctrl_0 = y_ctrl_all_64.mean(dim=0)
        b_cp_init_64 = (mean_y_ctrl_0 - torch.log1p(1e4 * p_ctrl_64)) * m_supp_64
        self.b_cp_ctrl_0.copy_(b_cp_init_64.to(device=dev, dtype=torch.float32))
        cnt_ctrl_b = torch.zeros(n_b_eff, dtype=torch.float64)
        mean_y_ctrl_b = torch.zeros((n_b_eff, self.n_input), dtype=torch.float64)
        for b in range(n_b_eff):
            if self.use_batch:
                m_cb = b_ctrl == b
                n_cb = int(m_cb.sum().item())
                cnt_ctrl_b[b] = float(n_cb)
                mean_y_ctrl_b[b] = (
                    y_ctrl_all_64[m_cb].mean(dim=0) if n_cb >= 1 else mean_y_ctrl_0
                )
            else:
                cnt_ctrl_b[b] = float(n_0_train)
                mean_y_ctrl_b[b] = mean_y_ctrl_0

        delta_y = torch.zeros((self.n_samples, self.n_input), dtype=torch.float64)
        n_eff_s = torch.zeros(self.n_samples, dtype=torch.float64)
        w_tilde_sb = torch.zeros((self.n_samples, n_b_eff), dtype=torch.float64)

        for s in range(self.n_samples):
            if float(ctrl_flags_cpu[s].item()) > 0.5 or float(counts_s[s].item()) < 1.0:
                continue
            if not self.use_batch:
                n_s = float(cnt_sb[s, 0].item())
                if n_s >= 1.0:
                    mean_y_s = sum_y_sb[s, 0] / n_s
                    delta_y[s] = (mean_y_s - mean_y_ctrl_0) * m_st_64
                    n_eff_s[s] = (n_s * float(n_0_train)) / max(n_s + float(n_0_train), 1.0)
                    w_tilde_sb[s, 0] = 1.0
            else:
                w_tot = 0.0
                acc = torch.zeros(self.n_input, dtype=torch.float64)
                for b in range(n_b_eff):
                    n_sb = float(cnt_sb[s, b].item())
                    n_0b = float(cnt_ctrl_b[b].item())
                    if n_sb >= 1.0 and n_0b >= 1.0:
                        w_sb = (n_sb * n_0b) / (n_sb + n_0b)
                        mean_y_sb = sum_y_sb[s, b] / n_sb
                        dy_sb = (mean_y_sb - mean_y_ctrl_b[b]) * m_st_64
                        acc += w_sb * dy_sb
                        w_tot += w_sb
                        w_tilde_sb[s, b] = w_sb
                if w_tot > 0.0:
                    delta_y[s] = acc / w_tot
                    n_eff_s[s] = w_tot
                    w_tilde_sb[s] /= w_tot

        # Fix F2, F3 & F12a: Safe BBP exclusion + Dunnett whitening + Srivastava Wishart G_eff + 2*sigma_TW
        q0_cpu = self.generative_net.q0_state.detach().cpu().to(torch.float64)
        delta_y_w = delta_y * gf_sqrt_64.unsqueeze(0) * m_supp_64.unsqueeze(0)
        trt_rows = n_eff_s > 0.0
        self.n_eff_train.copy_(n_eff_s.to(device=dev, dtype=torch.float32))
        n_trt_groups = int(trt_rows.sum().item())
        inv_sqrt_dun = None
        if n_trt_groups >= 1:
            wt_trt = w_tilde_sb[trt_rows]
            cnt_trt_sb = cnt_sb[trt_rows]
            valid_sb = (cnt_trt_sb >= 1.0) & (cnt_ctrl_b.unsqueeze(0) >= 1.0)
            wt_safe = wt_trt * valid_sb.to(torch.float64)
            diag_dun = (wt_safe.pow(2) / cnt_trt_sb.clamp(min=1.0)).sum(dim=1)
            off_dun = (wt_safe / cnt_ctrl_b.clamp(min=1.0).unsqueeze(0)) @ wt_safe.t()
            sig_dun = 0.5 * (torch.diag(diag_dun) + off_dun + (torch.diag(diag_dun) + off_dun).t())
            ev_dun, v_dun = torch.linalg.eigh(sig_dun)
            inv_sqrt_dun = (v_dun * (1.0 / torch.sqrt(ev_dun.clamp(min=1e-12))).unsqueeze(0)) @ v_dun.t()

        v_dom_excl = v_cf_64[:, dom_cf] if bool(dom_cf.any()) else v_ctrl_pc_dom
        if k_cf_actual > 0:
            if bool(trt_rows.any()):
                max_dy_sq = (delta_y_w[trt_rows] @ v_cf_64).pow(2).max(dim=0).values
                safe_cf = dom_cf | (max_dy_sq <= 4.0 * ell_cf_top)
                v_ctrl_pc_safe = v_cf_64[:, safe_cf] if bool(safe_cf.any()) else v_dom_excl
            else:
                v_ctrl_pc_safe = v_cf_64
        else:
            v_ctrl_pc_safe = v_ctrl_pc_dom

        b_excl_raw = m_supp_64.unsqueeze(1) * torch.cat([q0_cpu, v_ctrl_pc_safe[:, :4]], dim=1)
        b_excl = m_supp_64.unsqueeze(1) * self.generative_net._orth_cols_64(b_excl_raw)
        dy_w_perp = (delta_y_w - (delta_y_w @ b_excl) @ b_excl.t()) * m_supp_64.unsqueeze(0)
        if inv_sqrt_dun is not None:
            m_for_svd = (inv_sqrt_dun @ dy_w_perp[trt_rows]) * m_supp_64.unsqueeze(0)
        else:
            m_for_svd = torch.sqrt(n_eff_s).unsqueeze(1) * dy_w_perp

        _, s_mp, vh_mp = torch.linalg.svd(m_for_svd, full_matrices=False)
        keep_mp = int((s_mp > 1e-8).sum().item()) if s_mp.numel() > 0 else 0
        r_svd = min(keep_mp, self.n_latent_orth, int(vh_mp.shape[0]))
        v_svd = (
            m_supp_64.unsqueeze(1) * vh_mp[:r_svd].t()
            if r_svd > 0
            else torch.zeros((self.n_input, 0), dtype=torch.float64)
        )

        # Apples-to-Apples Srivastava unbiased Wishart G_eff + 2*sigma_TW
        lam_mp = s_mp.pow(2)
        k_trt = int(lam_mp.numel())
        t1_perp = 0.0
        t2_sriv = 0.0
        if y_nollo_svd.shape[0] >= 2 and g_eff_st >= 1.0:
            y_nl_w_64 = y_nollo_svd.to(torch.float64) * gf_sqrt_64.unsqueeze(0)
            y_ctrl_perp = (
                (y_nl_w_64 - (y_nl_w_64 @ b_excl) @ b_excl.t()) * m_supp_64.unsqueeze(0)
                if b_excl.shape[1] > 0
                else y_nl_w_64 * m_supp_64.unsqueeze(0)
            )
            n_dof_p = max(n_dof_y_eff, 1.0)
            t1_perp = float(y_ctrl_perp.pow(2).sum().item()) / n_dof_p
            y_p_dev = y_ctrl_perp.to(device=svd_dev, dtype=torch.float64)
            gram_fro2 = float((y_p_dev @ y_p_dev.t()).pow(2).sum().item())
            t2_sriv = max(
                (gram_fro2 - n_dof_p * (t1_perp ** 2)) / (n_dof_p * (n_dof_p + 1.0)), 1e-12
            )

        g_eff_ctrl = float(max(self.n_input, 1))
        if k_trt >= 1 and t1_perp > 0.0:
            g_eff_ctrl = max((t1_perp ** 2) / max(t2_sriv, 1e-12), 1.0)
            k_eff_f = float(max(k_trt, 1))
            gam_eff = k_eff_f / g_eff_ctrl
            mp_base = t1_perp * ((1.0 + math.sqrt(gam_eff)) ** 2)
            sig2_u = t1_perp / g_eff_ctrl
            sig_tw = (
                sig2_u
                * (math.sqrt(g_eff_ctrl) + math.sqrt(k_eff_f))
                * (((1.0 / math.sqrt(g_eff_ctrl)) + (1.0 / math.sqrt(k_eff_f))) ** (1.0 / 3.0))
            )
            mp_edge_cp = max(mp_base + 2.0 * sig_tw, 1e-6)
        elif k_trt >= 1:
            mp_edge_cp = max(0.1 * float(lam_mp[-1].item()), 1e-6)
        else:
            mp_edge_cp = 1.0
        self.g_eff_ctrl_orth.fill_(float(g_eff_ctrl))
        self.eb_mp_edge_orth.fill_(float(mp_edge_cp))

        if r_svd > 0 and bool(trt_rows.any()):
            ell_mp = torch.clamp(lam_mp[:r_svd] - mp_edge_cp, min=0.0)
            fro_mp = float(torch.linalg.vector_norm(ell_mp, ord=2).item())
            exc_sum = float(ell_mp.sum().item())
            neff_tot = float(n_eff_s[trt_rows].sum().clamp(min=1.0).item())
            sig_part_bbp = math.sqrt(
                max(((fro_mp ** (2.0 / 3.0)) * (exc_sum ** (1.0 / 3.0))) / neff_tot, 0.05)
            )
            sigma_prog_val = float(max(sig_part_bbp, 0.25))
        else:
            sigma_prog_val = 1.0
        self.generative_net.u_act_reliability.fill_(1.0)
        self.generative_net.sigma_prog.fill_(float(sigma_prog_val))

        if r_svd < self.n_latent_orth:
            rem = self.n_latent_orth - r_svd
            gen_comp = torch.Generator(device="cpu")
            gen_comp.manual_seed(20260506)
            z_fill = gf_sqrt_64.unsqueeze(1) * torch.randn(
                (self.n_input, rem), generator=gen_comp, dtype=torch.float64
            )
            cur_basis = torch.cat([b_excl, v_svd], dim=1)
            if cur_basis.shape[1] > 0:
                z_fill = z_fill - cur_basis @ (cur_basis.t() @ z_fill)
            z_fill = m_supp_64.unsqueeze(1) * z_fill
            q_fill, _ = torch.linalg.qr(z_fill, mode="reduced")
            q_fill = m_supp_64.unsqueeze(1) * q_fill
            v_perp = torch.cat([v_svd, q_fill[:, :rem]], dim=1)
        else:
            v_perp = v_svd[:, : self.n_latent_orth]

        w_raw_warm = (gf_pinv_sqrt_64.unsqueeze(1) * v_perp).to(
            device=dev, dtype=self.generative_net.W_raw.dtype
        )
        self.generative_net.W_raw.data.copy_(w_raw_warm)
        self.w_raw_stage_b.copy_(
            w_raw_warm.to(device=self.w_raw_stage_b.device, dtype=torch.float32)
        )

        max_k_bbp = int(self.generative_net.b_ctrl_bbp_excl.shape[1])
        k_bbp_save = min(int(b_excl.shape[1]), max_k_bbp)
        self.generative_net.b_ctrl_bbp_excl.zero_()
        if k_bbp_save > 0:
            self.generative_net.b_ctrl_bbp_excl[:, :k_bbp_save].copy_(
                b_excl[:, :k_bbp_save].to(device=dev, dtype=torch.float64)
            )
        self.generative_net.n_ctrl_bbp_excl.fill_(int(k_bbp_save))

        # 6. Calibrate Stage-1B log1p(CP10K) precision & BBP Spiked-Basis Wiener g-prior warm-start
        w_orth_init_dev, w_orth_w_init_dev = self.generative_net.get_stiefel_basis(
            return_whitened=True
        )
        w_orth_init = w_orth_init_dev.detach().cpu().to(torch.float64)
        nu_bar_init, h_cp_init, j_cp_max_init = self._compute_orth_cp_precision(
            w_orth_w_init_dev.detach()
        )
        _, _, v_god_init = self._compute_orth_godambe_stats(w_orth_init_dev.detach())
        h_modes_64 = h_cp_init.detach().cpu().to(torch.float64)
        v_god_64 = v_god_init.detach().cpu().to(torch.float64)
        v0_mean = max(float(h_modes_64.mean().item()), 1e-4)
        v_god_mean = float(v_god_64.mean().clamp(min=1e-4).item())
        self.nu_cp_bar.copy_(nu_bar_init.detach())
        self.v_orth_modes.copy_(h_cp_init.detach())
        self.v_godambe_modes.copy_(v_god_init.detach())
        self.v0_cell.fill_(v0_mean)
        self.v_emp_max.fill_(float(j_cp_max_init.item()))

        k_trt_eff = max(float(int(trt_rows.sum().item())), 1.0)
        eb_noise_val = math.sqrt(
            max(k_trt_eff * float(nu_bar_init.item()) * float(mp_edge_cp), 1e-8)
        )
        self.eb_noise_orth.fill_(float(eb_noise_val))

        n_s_64 = counts_s_safe.to(torch.float64)
        v0_nb_act = self._bbp_roy_vetterli_scale(
            x_ctrl=x_ctrl,
            mu_0=mu_0,
            theta_0=theta_0,
            batch_ctrl=b_ctrl if self.use_batch else None,
            n_batch=self.n_batch,
            gene_mask=m_state_cpu,
            d_top=self.n_latent_act,
            device=dev,
        )
        v_act = max(float(v0_nb_act), 1.0)
        v_gam = v_act * max(float(self.u_ctrl_mu2.item()), 0.1)
        v_cyc = max(float(v0_cyc_cell), 0.5)

        tau_act_64 = 1.0 / (n_s_64 * v_act).clamp(min=1e-8)
        tau_gam_64 = 1.0 / (n_s_64 * v_gam).clamp(min=1e-8)
        tau_cyc_64 = 1.0 / (n_s_64 * v_cyc).clamp(min=1e-8)

        vj0_64 = j0_64.unsqueeze(1) * v_perp
        vj0_nrm2_64 = vj0_64.pow(2).sum(dim=0).clamp(min=1e-4)
        alpha_mle = (dy_w_perp @ vj0_64) / (
            max(sigma_prog_val, 1e-6) * vj0_nrm2_64.unsqueeze(0)
        )
        lam_modes = torch.zeros(self.n_latent_orth, dtype=torch.float64)
        if r_svd > 0:
            lam_modes[:r_svd] = lam_mp[:r_svd]

        mp_edge_safe = max(float(mp_edge_cp), 1e-6)
        ell_modes_64 = torch.clamp(lam_modes - mp_edge_safe, min=0.0)
        eta_raw_64 = torch.where(
            ell_modes_64 > 0.0,
            ell_modes_64 / (ell_modes_64 + mp_edge_safe),
            torch.zeros_like(ell_modes_64),
        )
        v_dom_src = v_cf_64 if k_cf_actual > 0 else v_ctrl_pc_dom
        max_k_dom = min(int(self.v_ctrl_dom_w.shape[1]), 4)
        k_dom_save = min(int(v_dom_src.shape[1]), max_k_dom)
        self.v_ctrl_dom_w.zero_()
        if k_dom_save > 0:
            v_dom_proj_64 = (
                m_supp_64.unsqueeze(1) * gf_sqrt_64.unsqueeze(1) * v_dom_src[:, :k_dom_save]
            )
            self.v_ctrl_dom_w[:, :k_dom_save].copy_(
                v_dom_proj_64.to(device=dev, dtype=torch.float32)
            )
        self.n_ctrl_dom.fill_(int(k_dom_save))

        eta_modes_64 = torch.clamp(eta_raw_64, min=0.0, max=1.0)

        d_eff_w_64 = float((eta_modes_64 * vj0_nrm2_64).sum().clamp(min=1e-4).item())
        nv_64 = (n_s_64 * v0_mean).clamp(min=1e-8)
        sig_m_64 = eta_modes_64 > 0.10
        if not bool(sig_m_64.any()):
            sig_m_64 = eta_modes_64 > 0.01
        if not bool(sig_m_64.any()):
            sig_m_64 = torch.ones_like(eta_modes_64, dtype=torch.bool)
        d_obs_64 = float(max(int(sig_m_64.sum().item()), 1))
        d_sub_64 = min(d_obs_64, k_trt_eff)
        mu_sub_64 = d_sub_64 / k_trt_eff
        sig_sub_64 = math.sqrt(
            2.0
            * d_sub_64
            * max(k_trt_eff - d_sub_64, 0.0)
            / ((k_trt_eff ** 2) * (k_trt_eff + 2.0))
            + (mu_sub_64 ** 2) * (2.0 / max(float(g_eff_ctrl), 1.0))
        )
        q_bar0_64 = min(mu_sub_64, 1.0) * mp_edge_safe
        sig_q0_64 = max(sig_sub_64 * mp_edge_safe, 1e-4)
        q_mle_64 = (
            n_eff_s
            * (sigma_prog_val ** 2)
            * (vj0_nrm2_64[sig_m_64].unsqueeze(0) * alpha_mle[:, sig_m_64].pow(2)).sum(dim=-1)
        )
        p_act_64 = torch.sigmoid(
            torch.clamp((q_mle_64 - (q_bar0_64 + 2.0 * sig_q0_64)) / sig_q0_64, min=-30.0, max=30.0)
        )
        c_orth_64 = 3.0 * self.eb_delta
        tau_orth_64 = torch.clamp(
            p_act_64
            * torch.clamp(q_mle_64 - q_bar0_64, min=0.0)
            / (n_eff_s.clamp(min=1.0) * (sigma_prog_val ** 2) * d_eff_w_64).clamp(min=1e-8)
            + c_orth_64 / nv_64,
            min=1e-12,
        )
        w_s_64 = (n_s_64.unsqueeze(1) * h_modes_64.unsqueeze(0)).clamp(min=1e-8) * tau_orth_64.unsqueeze(1)
        eta_amp_64 = torch.sqrt(eta_modes_64)
        f_bbp_64 = (w_s_64 / (1.0 + w_s_64)) * eta_amp_64.unsqueeze(0)
        alpha_shrunk = f_bbp_64 * alpha_mle

        non_ctrl_64 = (1.0 - ctrl_flags_cpu.to(torch.float64)).unsqueeze(1)
        st_film_init = self.inference_net.split_film_transition.state_film
        eb_act_mask = (eta_modes_64 > 0.0).to(device=dev, dtype=torch.float32)
        st_film_init.eb_active_orth.copy_(eb_act_mask)
        alpha_init = (alpha_shrunk * non_ctrl_64).to(
            device=dev, dtype=st_film_init.alpha_orth_table.dtype
        )
        st_film_init.alpha_orth_table.data.copy_(alpha_init * eb_act_mask.unsqueeze(0))
        st_film_init.gamma_orth_u.data.mul_(eb_act_mask.view(1, -1, 1))

        self.eb_ell_orth.copy_(ell_modes_64.to(device=dev, dtype=torch.float32))
        self.eb_eta_orth.copy_(eta_modes_64.to(device=dev, dtype=torch.float32))
        self.eb_tau_orth_sq.copy_(tau_orth_64.to(device=dev, dtype=torch.float32))
        self.eb_tau_act_sq.copy_(tau_act_64.to(device=dev, dtype=torch.float32))
        self.eb_tau_gamma_sq.copy_(tau_gam_64.to(device=dev, dtype=torch.float32))
        self.eb_tau_cycle_sq.copy_(tau_cyc_64.to(device=dev, dtype=torch.float32))

        if self.n_latent_orth > 0:
            a_in_init, a_out_init = self.generative_net.get_live_encoder_perp_projector(
                self.eb_eta_orth, w_orth_whitened_cached=w_orth_w_init_dev.detach()
            )
            if a_in_init is not None and a_out_init is not None:
                self.inference_net.w_enc_perp_in.copy_(
                    a_in_init.to(device=dev, dtype=torch.float32)
                )
                self.inference_net.w_enc_perp_out.copy_(
                    a_out_init.to(device=dev, dtype=torch.float32)
                )
                self.inference_net.has_enc_perp_proj.fill_(True)
            else:
                self.inference_net.w_enc_perp_in.zero_()
                self.inference_net.w_enc_perp_out.zero_()
                self.inference_net.has_enc_perp_proj.fill_(False)
        else:
            self.inference_net.w_enc_perp_in.zero_()
            self.inference_net.w_enc_perp_out.zero_()
            self.inference_net.has_enc_perp_proj.fill_(False)

        # 7. Calibrate train_idx control housekeeping exclusion & warm-start W_ood_raw / encoder_ood
        if self.n_latent_ood > 0 and self.generative_net.W_ood_raw is not None:
            m_od_64 = m_ood_cpu.to(torch.float64)
            if float((m_od_64 > 0.5).sum().item()) >= float(self.n_latent_ood):
                q0_od_cpu = self.generative_net.q0_ood.detach().cpu().to(torch.float64)
                w_ac_od = g_cell_ood_sqrt_64.unsqueeze(1) * (
                    gf_pinv_sqrt_64.unsqueeze(1) * v_ctrl_pc
                )
                w_or_od = g_cell_ood_sqrt_64.unsqueeze(1) * w_orth_init
                b_od_0 = m_od_64.unsqueeze(1) * torch.cat([q0_od_cpu, w_ac_od, w_or_od], dim=1)
                u_oe0, s_oe0, _ = torch.linalg.svd(b_od_0, full_matrices=False)
                if s_oe0.numel() > 0 and float(s_oe0[0].item()) > 1e-12:
                    b0_excl = m_od_64.unsqueeze(1) * u_oe0[:, s_oe0 > (1e-8 * s_oe0[0])]
                else:
                    b0_excl = torch.zeros((self.n_input, 0), dtype=torch.float64)

                # Extract up to 32 control housekeeping NB-score co-expression spikes strictly on train_idx controls
                x_ctrl_od = torch.clamp(x_ctrl, min=0.0)
                th_od_row = theta_0.unsqueeze(0)
                sc_ctrl_w = (
                    (th_od_row / (th_od_row + mu_0).clamp(min=1e-8))
                    * (x_ctrl_od - mu_0)
                    * g_cell_ood_pinv_sqrt_64.to(torch.float32).unsqueeze(0)
                )
                if sc_ctrl_w.shape[0] > 4096:
                    gen_hk = torch.Generator(device="cpu")
                    gen_hk.manual_seed(20260511)
                    sc_hk_in = sc_ctrl_w[torch.randperm(sc_ctrl_w.shape[0], generator=gen_hk)[:4096]]
                else:
                    sc_hk_in = sc_ctrl_w
                q_ctrl_buf = torch.zeros((self.n_input, 32), dtype=torch.float64)
                if sc_hk_in.shape[0] >= 4:
                    sc_hk_64 = sc_hk_in.to(torch.float64) - sc_hk_in.to(torch.float64).mean(
                        dim=0, keepdim=True
                    )
                    if b0_excl.shape[1] > 0:
                        sc_hk_64 = (sc_hk_64 - (sc_hk_64 @ b0_excl) @ b0_excl.t()) * m_od_64.unsqueeze(0)
                    _, s_hk, vh_hk = torch.linalg.svd(
                        sc_hk_64.to(device=svd_dev, dtype=torch.float64), full_matrices=False
                    )
                    lam_hk = (s_hk.detach().cpu().to(torch.float64).pow(2)) / max(
                        float(sc_hk_in.shape[0] - 1), 1.0
                    )
                    if lam_hk.numel() > 0:
                        k_hk = min(
                            32,
                            int(
                                (lam_hk > 1.5 * float(torch.median(lam_hk).item())).sum().item()
                            ),
                            int(vh_hk.shape[0]),
                        )
                        if k_hk > 0:
                            q_ctrl_buf[:, :k_hk] = (
                                m_od_64.unsqueeze(1)
                                * vh_hk[:k_hk].detach().cpu().to(torch.float64).t()
                            )
                self.generative_net.q_ctrl_ood.copy_(q_ctrl_buf.to(dev))

                b_od_raw = m_od_64.unsqueeze(1) * torch.cat([b0_excl, q_ctrl_buf], dim=1)
                u_oe, s_oe, _ = torch.linalg.svd(b_od_raw, full_matrices=False)
                if s_oe.numel() > 0 and float(s_oe[0].item()) > 1e-12:
                    b_od_excl = m_od_64.unsqueeze(1) * u_oe[:, s_oe > (1e-8 * s_oe[0])]
                else:
                    b_od_excl = torch.zeros((self.n_input, 0), dtype=torch.float64)

                # Stabilized detached NB score residual helper matching inference() identically
                r_supp_od_row = (r_ctrl_supp * m_ood_cpu).unsqueeze(0)
                r_supp_cnt = r_supp_od_row.sum().clamp(min=1.0)
                psi_ctrl_od_row = (psi_ctrl * m_ood_cpu).unsqueeze(0)
                l_bar_safe = max(float(l_bar_ctrl), 1.0)

                cap_ood_g = 2.0 * float(getattr(self.inference_net.encoder_ood, "df_ood", 4.0))

                def _stage_b_nb_res(x_in: torch.Tensor, mu_in: torch.Tensor, l_in: torch.Tensor) -> torch.Tensor:
                    s_nb_loc = (
                        (th_od_row / (th_od_row + mu_in).clamp(min=1e-8))
                        * (x_in - mu_in)
                        * r_supp_od_row
                    )
                    psi_ig_loc = (mu_in * th_od_row) / (th_od_row + mu_in).clamp(min=1e-8)
                    psi_ref_loc = psi_ctrl_od_row * (l_in / l_bar_safe)
                    r_loc = (s_nb_loc / torch.sqrt(psi_ref_loc + 0.25 * psi_ig_loc + 0.12)) * r_supp_od_row
                    r_loc = (cap_ood_g * torch.tanh(r_loc / cap_ood_g)) * r_supp_od_row
                    r_loc = (r_loc - (r_loc.sum(dim=-1, keepdim=True) / r_supp_cnt)) * r_supp_od_row
                    r_loc_64 = r_loc.to(torch.float64)
                    if b_od_excl.shape[1] > 0:
                        r_loc_64 = r_loc_64 - (r_loc_64 @ b_od_excl) @ b_od_excl.t()
                    return (r_loc_64 * m_od_64.unsqueeze(0)).to(torch.float32)

                r_ctrl_od = _stage_b_nb_res(x_ctrl_od, mu_0, lib_ctrl.unsqueeze(1))
                r_ctrl_mean = r_ctrl_od.mean(dim=0) * m_ood_cpu
                self.r_ood_ctrl_mean.copy_(r_ctrl_mean.to(device=dev, dtype=torch.float32))

                y_ctrl_w = (
                    (r_ctrl_od - r_ctrl_mean.unsqueeze(0)).to(torch.float64)
                    * m_od_64.unsqueeze(0)
                )

                # Differential Treated-minus-Control Tail SVD (MP-safe low-rank control subtraction)
                trt_idx_np = np.where(~ctrl_mask_np)[0]
                if trt_idx_np.size > 0:
                    if trt_idx_np.size > 8192:
                        gen_od = torch.Generator(device="cpu")
                        gen_od.manual_seed(20260507)
                        perm_t = torch.randperm(int(trt_idx_np.size), generator=gen_od)[:8192].numpy()
                        sub_idx = trt_idx_np[perm_t]
                    else:
                        sub_idx = trt_idx_np
                else:
                    sub_idx = ctrl_idx_np[: min(n_0_train, 4096)]

                x_od = torch.clamp(self._to_dense_float32(x_train_raw[sub_idx]), min=0.0)
                l_od = x_od.sum(dim=-1, keepdim=True).clamp(min=1.0)
                if self.use_batch:
                    mu_od = l_od * p_ctrl_batch[b_tr[sub_idx]]
                else:
                    mu_od = l_od * p_ctrl.unsqueeze(0)
                y_od_w = (
                    (_stage_b_nb_res(x_od, mu_od, l_od) - r_ctrl_mean.unsqueeze(0)).to(torch.float64)
                    * m_od_64.unsqueeze(0)
                )

                r_norms_c = torch.sqrt(y_ctrl_w.pow(2).sum(dim=1) + 1e-12)
                q90_c = torch.quantile(r_norms_c, 0.90)
                sig_c = torch.clamp(r_norms_c.std(unbiased=False), min=1e-4)
                w_tail_c = torch.sigmoid((r_norms_c - q90_c) / sig_c).unsqueeze(1)
                r_norms_t = torch.sqrt(y_od_w.pow(2).sum(dim=1) + 1e-12)
                w_tail_t = torch.sigmoid((r_norms_t - q90_c) / sig_c).unsqueeze(1)

                y_c_tail = (w_tail_c * y_ctrl_w).to(device=svd_dev, dtype=torch.float32)
                y_t_tail = (w_tail_t * y_od_w).to(device=svd_dev, dtype=torch.float32)
                if y_c_tail.shape[0] >= 4 and trt_idx_np.size > 0:
                    _, _, vh_yc = torch.linalg.svd(y_c_tail, full_matrices=False)
                    k_c_low = min(24, max(int(y_c_tail.shape[0]) // 16, 1), int(vh_yc.shape[0]))
                    v_c_top = vh_yc[:k_c_low].transpose(0, 1)
                    y_c_low = (y_c_tail @ v_c_top) @ v_c_top.transpose(0, 1)
                    cov_diff = (
                        (y_t_tail.transpose(0, 1) @ y_t_tail) / float(max(y_t_tail.shape[0], 1))
                        - (y_c_low.transpose(0, 1) @ y_c_low) / float(max(y_c_low.shape[0], 1))
                    )
                else:
                    cov_diff = (y_t_tail.transpose(0, 1) @ y_t_tail) / float(
                        max(y_t_tail.shape[0], 1)
                    )
                cov_diff = 0.5 * (cov_diff + cov_diff.transpose(0, 1))
                evals_od, evecs_od = torch.linalg.eigh(cov_diff)
                pos_cnt = int((evals_od.detach().cpu() > 1e-6).sum().item())
                k_od = min(pos_cnt, self.n_latent_ood, int(evecs_od.shape[1]))
                v_od_raw = (
                    m_od_64.unsqueeze(1)
                    * evecs_od[:, -k_od:].flip(1).detach().cpu().to(torch.float64)
                    if k_od > 0
                    else torch.zeros((self.n_input, 0), dtype=torch.float64)
                )
                if v_od_raw.shape[1] > 0 and b_od_excl.shape[1] > 0:
                    v_od_raw = m_od_64.unsqueeze(1) * (
                        v_od_raw - b_od_excl @ (b_od_excl.t() @ v_od_raw)
                    )
                if v_od_raw.shape[1] < self.n_latent_ood:
                    rem_od = self.n_latent_ood - v_od_raw.shape[1]
                    gen_of = torch.Generator(device="cpu")
                    gen_of.manual_seed(20260508)
                    z_of = g_cell_ood_sqrt_64.unsqueeze(1) * torch.randn(
                        (self.n_input, rem_od), generator=gen_of, dtype=torch.float64
                    )
                    cur_od = torch.cat([b_od_excl, v_od_raw], dim=1)
                    if cur_od.shape[1] > 0:
                        z_of = z_of - cur_od @ (cur_od.t() @ z_of)
                    v_od_all = m_od_64.unsqueeze(1) * torch.cat([v_od_raw, z_of], dim=1)
                else:
                    v_od_all = m_od_64.unsqueeze(1) * v_od_raw[:, : self.n_latent_ood]
                q_od_init, _ = torch.linalg.qr(v_od_all, mode="reduced")
                q_od_init = m_od_64.unsqueeze(1) * q_od_init[:, : self.n_latent_ood]
                w_ood_warm = (g_cell_ood_pinv_sqrt_64.unsqueeze(1) * q_od_init).to(
                    device=dev, dtype=self.generative_net.W_ood_raw.dtype
                )
                self.generative_net.W_ood_raw.data.copy_(w_ood_warm)
                self.generative_net.s_ood_raw.data.fill_(2.5)
                enc_ood_mod = self.inference_net.encoder_ood
                if hasattr(enc_ood_mod, "mean_in") and enc_ood_mod.mean_in.weight.shape[0] >= self.n_latent_ood:
                    enc_ood_mod.mean_in.weight.data[: self.n_latent_ood].copy_(
                        q_od_init.t().to(
                            device=enc_ood_mod.mean_in.weight.device,
                            dtype=enc_ood_mod.mean_in.weight.dtype,
                        )
                    )
                r_ctrl_cent = (r_ctrl_od - r_ctrl_mean.unsqueeze(0)).to(
                    device=dev, dtype=torch.float32
                )
                d_tot_model = float(
                    max(self.n_latent_cycle + self.n_latent_state + self.n_latent_ood, 1)
                )
                mp_dof_scale = 1.0 / max(
                    1.0 - math.sqrt(d_tot_model / max(float(n_0_train), 64.0)),
                    0.55,
                )
                if hasattr(enc_ood_mod, "update_ctrl_envelope_ema"):
                    enc_ood_mod.update_ctrl_envelope_ema(
                        r_ctrl_cent, dof_scale=mp_dof_scale, initialize=True
                    )
                elif hasattr(enc_ood_mod, "compute_preact_rms"):
                    rms_init = enc_ood_mod.compute_preact_rms(r_ctrl_cent)
                    enc_ood_mod.u_ctrl_std.copy_(rms_init.to(enc_ood_mod.u_ctrl_std.device))

        self._stage_b_initialized.fill_(True)

    @torch.no_grad()
    def _update_ctrl_ring_buffer(
        self,
        u_ctrl_live: torch.Tensor,
        c_ang_ctrl_live: Optional[torch.Tensor] = None,
        z_dom_ctrl_live: Optional[torch.Tensor] = None,
    ) -> None:
        n_0 = int(u_ctrl_live.shape[0])
        if n_0 <= 0:
            return
        u_det = u_ctrl_live.detach().to(device=self.U_ctrl_buf.device, dtype=self.U_ctrl_buf.dtype)
        c_det = None
        if (
            c_ang_ctrl_live is not None
            and c_ang_ctrl_live.shape[0] == n_0
            and c_ang_ctrl_live.shape[1] == self.C_ang_ctrl_buf.shape[1]
        ):
            c_det = c_ang_ctrl_live.detach().to(
                device=self.C_ang_ctrl_buf.device, dtype=self.C_ang_ctrl_buf.dtype
            )
        z_det = None
        if (
            z_dom_ctrl_live is not None
            and z_dom_ctrl_live.shape[0] == n_0
            and z_dom_ctrl_live.shape[1] == self.Z_dom_ctrl_buf.shape[1]
        ):
            z_det = z_dom_ctrl_live.detach().to(
                device=self.Z_dom_ctrl_buf.device, dtype=self.Z_dom_ctrl_buf.dtype
            )
        m_cap = self.m_ctrl_buf
        if n_0 >= m_cap:
            self.U_ctrl_buf.copy_(u_det[-m_cap:])
            if c_det is not None:
                self.C_ang_ctrl_buf.copy_(c_det[-m_cap:])
            if z_det is not None:
                self.Z_dom_ctrl_buf.copy_(z_det[-m_cap:])
            self.u_ctrl_buf_ptr.fill_(0)
            self.u_ctrl_buf_valid.fill_(True)
            return

        ptr = int(self.u_ctrl_buf_ptr.item())
        idx = (torch.arange(n_0, device=self.U_ctrl_buf.device) + ptr) % m_cap
        self.U_ctrl_buf.index_copy_(0, idx, u_det)
        if c_det is not None:
            self.C_ang_ctrl_buf.index_copy_(0, idx, c_det)
        if z_det is not None:
            self.Z_dom_ctrl_buf.index_copy_(0, idx, z_det)
        self.u_ctrl_buf_valid.index_fill_(0, idx, True)
        self.u_ctrl_buf_ptr.fill_((ptr + n_0) % m_cap)

    @torch.no_grad()
    def _get_recent_ctrl_ring_buffer(
        self, return_c_ang: bool = False, return_z_dom: bool = False
    ):
        """Returns the freshest M_cap valid control ring-buffer entries backward from u_ctrl_buf_ptr."""
        def _empty_ret():
            if return_c_ang and return_z_dom:
                return None, None, None
            if return_c_ang:
                return None, None
            return None

        n_valid = int(self.u_ctrl_buf_valid.sum().item())
        if n_valid <= 0:
            return _empty_ret()
        n_0_train = float(max(float(self.n_ctrl_train.item()), 1.0))
        m_dedup_cap = max(int(math.floor(0.85 * n_0_train)), 16)
        m_cap = min(n_valid, int(self.m_ctrl_buf), m_dedup_cap)
        if m_cap <= 0:
            return _empty_ret()
        p = int(self.u_ctrl_buf_ptr.item())
        m_buf = int(self.m_ctrl_buf)
        idx_recent = (
            p - 1 - torch.arange(m_cap, device=self.U_ctrl_buf.device, dtype=torch.long)
        ) % m_buf
        valid_mask = self.u_ctrl_buf_valid[idx_recent]
        if not bool(valid_mask.any()):
            return _empty_ret()
        idx_keep = idx_recent[valid_mask]
        u_recent = self.U_ctrl_buf[idx_keep].detach()
        if return_c_ang and return_z_dom:
            c_recent = self.C_ang_ctrl_buf[idx_keep].detach()
            z_recent = self.Z_dom_ctrl_buf[idx_keep].detach()
            return u_recent, c_recent, z_recent
        if return_c_ang:
            c_recent = self.C_ang_ctrl_buf[idx_keep].detach()
            return u_recent, c_recent
        return u_recent

    def compute_pooled_uot_loss(
        self, u_trt: torch.Tensor, u_ctrl_live: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Evaluates Roy-Vetterli debiased pooled UOT against [sg(u_ctrl_live); recent U_ctrl_buf]."""
        ref_parts = []
        if u_ctrl_live is not None and u_ctrl_live.shape[0] > 0:
            ref_parts.append(u_ctrl_live.detach())
        u_buf_recent = self._get_recent_ctrl_ring_buffer(return_c_ang=False)
        if u_buf_recent is not None and u_buf_recent.shape[0] > 0:
            ref_parts.append(u_buf_recent.to(device=u_trt.device, dtype=u_trt.dtype))
        if len(ref_parts) == 0 or u_trt.shape[0] == 0:
            return u_trt.new_tensor(0.0)
        u_ref = torch.cat(ref_parts, dim=0)
        return compute_debiased_pooled_uot_loss(
            u_trt=u_trt,
            u_ref=u_ref,
            eps_ot=self.eps_ot,
            tau_uot=self.tau_uot,
            n_iters=self.n_sinkhorn_iters,
        )

    def compute_support_envelope_loss(
        self,
        u_trt: torch.Tensor,
        u_ctrl_live: Optional[torch.Tensor] = None,
        batch_size: Optional[int] = None,
    ) -> torch.Tensor:
        """Self-calibrated exact-zero-interior-gradient C^2 cubic-over-linear exterior support barrier."""
        n_trt = int(u_trt.shape[0])
        if n_trt == 0 or u_trt.shape[1] == 0:
            return torch.zeros((), device=u_trt.device, dtype=u_trt.dtype)

        ref_parts = []
        if u_ctrl_live is not None and u_ctrl_live.shape[0] > 0:
            ref_parts.append(u_ctrl_live.detach())
        u_buf_recent = self._get_recent_ctrl_ring_buffer(return_c_ang=False)
        if u_buf_recent is not None and u_buf_recent.shape[0] > 0:
            ref_parts.append(u_buf_recent.to(device=u_trt.device, dtype=u_trt.dtype))
        if len(ref_parts) == 0:
            return torch.zeros((), device=u_trt.device, dtype=u_trt.dtype)

        u_ref = torch.cat(ref_parts, dim=0)
        m_ref = int(u_ref.shape[0])
        k_eff = min(15, max(m_ref // 4, 1))
        if m_ref < k_eff + 2:
            return torch.zeros((), device=u_trt.device, dtype=u_trt.dtype)

        with torch.no_grad():
            u_ref_64 = u_ref.detach().to(torch.float64)
            y_c = u_ref_64 - u_ref_64.mean(dim=0, keepdim=True)
            cov_ref = torch.matmul(y_c.t(), y_c) / float(max(m_ref - 1, 1))
            tr_cov = torch.trace(cov_ref).clamp(min=1e-4)
            fro_sq = cov_ref.pow(2).sum()
            s_eff = torch.sqrt((fro_sq / tr_cov) + 1e-4)

            ref_sq = u_ref_64.pow(2).sum(dim=-1, keepdim=True)
            dist_sq_ref = (
                ref_sq + ref_sq.t() - 2.0 * torch.matmul(u_ref_64, u_ref_64.t())
            ).clamp(min=0.0)
            self_mask = torch.eye(
                m_ref, dtype=torch.bool, device=u_ref_64.device
            ) | (dist_sq_ref < 1e-7)
            dist_sq_masked = dist_sq_ref.masked_fill(self_mask, 1e6)
            knn_ref_sq, _ = torch.topk(dist_sq_masked, k=k_eff, dim=1, largest=False)
            d_k_ref = torch.sqrt(knn_ref_sq.mean(dim=1) + 1e-8) / s_eff

            q90_val = float(torch.quantile(d_k_ref, 0.90).item())
            q97_val = float(torch.quantile(d_k_ref, 0.97).item())
            r_onset = max(q97_val + (q97_val - q90_val), 0.20)
            tau_u = max(2.0 * (q97_val - q90_val), 0.05 * r_onset)

            u_trt_64_sg = u_trt.detach().to(torch.float64)
            trt_sq_sg = u_trt_64_sg.pow(2).sum(dim=-1, keepdim=True)
            dist_sq_trt_sg = (
                trt_sq_sg + ref_sq.t() - 2.0 * torch.matmul(u_trt_64_sg, u_ref_64.t())
            ).clamp(min=0.0)
            _, nn_idx = torch.topk(dist_sq_trt_sg, k=k_eff, dim=1, largest=False)

        u_ref_det = u_ref.detach().to(device=u_trt.device, dtype=u_trt.dtype)
        nn_anchors = u_ref_det[nn_idx]
        diff_sq = (u_trt.unsqueeze(1) - nn_anchors).pow(2).sum(dim=-1)
        s_eff_t = u_trt.new_tensor(float(s_eff.item()))
        d_k_trt = torch.sqrt(diff_sq.mean(dim=1) + 1e-8) / s_eff_t
        e_i = torch.clamp(d_k_trt - float(r_onset), min=0.0)
        pen_per_trt = e_i.pow(4) / (float(tau_u * tau_u) + e_i.pow(2))
        b_denom = float(max(batch_size if batch_size is not None else n_trt, 1))
        return pen_per_trt.sum() / b_denom

    def _get_inference_input(self, tensors: Dict[str, torch.Tensor]) -> Dict[str, Optional[torch.Tensor]]:
        return {
            "x": tensors["X"],
            "sample_idx": tensors.get("sample"),
            "batch_index": tensors.get("batch"),
        }

    @auto_move_data
    def inference(
        self,
        x: torch.Tensor,
        sample_idx: Optional[torch.Tensor] = None,
        batch_index: Optional[torch.Tensor] = None,
        eta_on_det_override: Optional[torch.Tensor] = None,
    ) -> Dict[str, Optional[torch.Tensor]]:
        """Unified 5-step deterministic + variational inference pass (Causal-OT PertVI v0.5.2).

        Deterministic latent spaces (u_cycle, u_state, z_cycle, z_state, v_ood, z_final) are
        bit-exact identical between module.train() and module.eval() across all training steps.
        """
        mod_dev = self.px_r.device
        if x.device != mod_dev:
            x = x.to(mod_dev)
        b_sz = x.shape[0]
        if sample_idx is None:
            s_idx = torch.zeros(b_sz, dtype=torch.long, device=mod_dev)
        else:
            s_idx = sample_idx.long().view(-1).to(mod_dev)

        b_idx = (
            batch_index.long().view(-1).to(mod_dev)
            if (self.use_batch and batch_index is not None)
            else None
        )

        # Step (1): Single Stiefel retraction & guarded V_{ctrl,BBP}-safe live dual input shield
        w_orth, w_orth_whitened = self.generative_net.get_stiefel_basis(
            return_whitened=True
        )
        if bool(self._stage_b_initialized.item()) and self.n_latent_orth > 0:
            a_in_live, a_out_live = self.generative_net.get_live_encoder_perp_projector(
                self.eb_eta_orth,
                w_orth_whitened_cached=w_orth_whitened.detach(),
            )
        else:
            a_in_live, a_out_live = None, None

        # Step (2): Endogenous & FiLM encoding (100% sample_idx & is_treated free on u spaces)
        enc = self.inference_net.encode_endogenous_and_film(
            x,
            s_idx,
            batch_index=b_idx,
            a_in_live=a_in_live,
            a_out_live=a_out_live,
        )

        # Step (3): Deterministic Stage-1 on-manifold decoding
        eta_on_det, z_cycle_go, eta_base_det, eta_stage1a_det, eta_state_base_det = (
            self.generative_net.compute_on_manifold_logits(
                enc["z_cycle_det"],
                enc["z_state_det"],
                batch_index=b_idx,
                w_orth_cached=w_orth,
                w_orth_whitened_cached=w_orth_whitened,
                return_parts=True,
            )
        )
        u_cycle_go = (
            self.generative_net.compute_go_pathway_coordinates(enc["q_m_cycle"])
            if self.generative_net.has_pathway_mask
            else None
        )

        # Step (4): Detached library-size-invariant NB score residual & OOD encoder -> detached w_on
        eta_for_ood = (
            eta_on_det.detach()
            if eta_on_det_override is None
            else eta_on_det_override.detach().to(mod_dev)
        )
        lib_counts_sg = enc["lib_counts"].detach().clamp(min=1.0)
        p_on_det_sg = F.softmax(eta_for_ood, dim=-1)
        x_nonneg = torch.clamp(x, min=0.0)
        m_ood_row = self.generative_net.m_ood.to(device=x.device, dtype=x.dtype).unsqueeze(0)
        r_supp_ood = (
            (self.generative_net.r_ctrl_support * self.generative_net.m_ood)
            .to(device=x.device, dtype=x.dtype)
            .unsqueeze(0)
        )
        r_supp_cnt = r_supp_ood.sum().clamp(min=1.0)
        mu_on_sg = lib_counts_sg * p_on_det_sg
        theta_ood_sg = (
            self.get_dispersion().detach().to(device=x.device, dtype=x.dtype).unsqueeze(0)
        )
        s_nb = (
            (theta_ood_sg / (theta_ood_sg + mu_on_sg).clamp(min=1e-8))
            * (x_nonneg - mu_on_sg)
            * r_supp_ood
        )
        psi_ig = (mu_on_sg * theta_ood_sg) / (theta_ood_sg + mu_on_sg).clamp(min=1e-8)
        l_bar_ref = self.l_bar_ctrl.detach().clamp(min=1.0).to(device=x.device, dtype=x.dtype)
        psi_ref = (
            (self.psi_ctrl * self.generative_net.m_ood)
            .to(device=x.device, dtype=x.dtype)
            .unsqueeze(0)
            * (lib_counts_sg / l_bar_ref)
        )
        cap_ood_inf = 2.0 * float(getattr(self.inference_net.encoder_ood, "df_ood", 4.0))
        r_nb = (s_nb / torch.sqrt(psi_ref + 0.25 * psi_ig + 0.12)) * r_supp_ood
        r_nb = (cap_ood_inf * torch.tanh(r_nb / cap_ood_inf)) * r_supp_ood
        r_nb = (r_nb - (r_nb.sum(dim=-1, keepdim=True) / r_supp_cnt)) * r_supp_ood
        if self.n_latent_ood > 0:
            b_excl_od = self.generative_net.get_ood_excl_basis(
                w_orth_cached=w_orth.detach(),
                w_orth_whitened_cached=w_orth_whitened.detach(),
            ).to(device=x.device, dtype=x.dtype)
            if b_excl_od.shape[1] > 0:
                r_nb = (r_nb - (r_nb @ b_excl_od) @ b_excl_od.transpose(0, 1)) * m_ood_row
            r_nb_pre_center = r_nb
            r_ctrl_m = self.r_ood_ctrl_mean.detach().to(device=x.device, dtype=x.dtype).unsqueeze(0)
            r_gene = (r_nb_pre_center - r_ctrl_m) * m_ood_row
        else:
            r_nb_pre_center = r_nb * m_ood_row
            r_gene = r_nb_pre_center

        ctrl_flags_dev = self.is_control_sample.to(device=x.device, dtype=x.dtype)
        m_trt_ood = (1.0 - ctrl_flags_dev[s_idx]).clamp(min=0.0, max=1.0)
        (
            q_m_ood,
            q_v_ood,
            v_ood_sample,
            v_decode_det,
            v_decode_sample,
            q_m_ood_kl,
            r_z_sq_det,
            r99_sq_det,
        ) = self.inference_net.encoder_ood(
            r_gene,
            is_treated=m_trt_ood,
            return_decode=True,
            return_radius_stats=True,
        )

        if self.n_latent_ood <= 0:
            w_on = torch.ones((b_sz, 1), device=x.device, dtype=x.dtype)
        else:
            denom_ood = max(self.df_ood * float(max(self.n_latent_ood, 1)), 1.0)
            m_trt_col = m_trt_ood.reshape(-1, 1)
            excess_sq = torch.clamp(r_z_sq_det - r99_sq_det, min=0.0)
            w_on = (1.0 / (1.0 + m_trt_col * (excess_sq / denom_ood))).detach()

        # Step (5): Value-preserving Student-t Stage-1A routed logits (if training)
        if self.training:
            h_cycle_s, _ = self.generative_net.decode_cycle_logits(enc["z_cycle_sample"])
            h_cyc_pleio_s = self.generative_net.decode_cycle_pleio_logits(
                enc["z_cycle_sample"].detach(),
                w_orth_whitened_cached=w_orth_whitened.detach(),
            )
            u_act_s_raw = enc["u_act_sample"]
            u_act_routed = u_act_s_raw.detach() + w_on * (
                u_act_s_raw - u_act_s_raw.detach()
            )
            _, z_act_r, _ = self.inference_net.split_film_transition.state_film(
                u_act_routed, s_idx
            )
            h_z_sg, h_hid_sg = self.generative_net.decode_act_logits(
                z_act_r.detach(), return_hidden=True, w_orth_cached=w_orth
            )
            h_z_r = self.generative_net.decode_act_logits(
                z_act_r, return_hidden=False, w_orth_cached=w_orth
            )
            h_act_routed = h_z_r - (1.0 - w_on) * (h_z_sg - h_z_sg.detach())

            h_batch_s = self.generative_net.decode_batch_logits(
                b_idx,
                b_sz,
                x.device,
                x.dtype,
                z_act=z_act_r.detach(),
                h_act_hid=h_hid_sg.detach(),
                w_orth_cached=w_orth,
            )
            sig_p_s = self.generative_net.sigma_prog.to(
                device=w_orth.device, dtype=w_orth.dtype
            )
            eb_act_s1a = (
                self.inference_net.split_film_transition.state_film.eb_active_orth.detach()
                .to(w_orth.device, w_orth.dtype)
                .unsqueeze(0)
            )
            z_perp_s = eb_act_s1a * enc["delta_z_orth_sample"]
            w_dn_s = self.generative_net.get_denovo_weight().to(
                device=w_orth.device, dtype=w_orth.dtype
            )
            dh_perp_s = F.linear(z_perp_s, sig_p_s * w_orth)
            dh_dn_s = F.linear(z_perp_s.detach(), w_dn_s)
            dh_dn_routed = dh_dn_s.detach() + w_on * (dh_dn_s - dh_dn_s.detach())
            eta_base_sample = h_cycle_s + h_cyc_pleio_s + h_act_routed + h_batch_s
            eta_on_sample = eta_base_sample + dh_perp_s + dh_dn_routed
            eta_stage1a_sample = eta_base_sample + dh_perp_s.detach() + dh_dn_routed

            p_c_s = self.generative_net.p_ctrl.to(
                device=h_act_routed.device, dtype=h_act_routed.dtype
            ).clamp(min=1e-12)
            log_p_c_s = torch.log(p_c_s)
            p_st_s = self.generative_net.p_state_tilde.to(
                device=h_act_routed.device, dtype=h_act_routed.dtype
            )
            c0_st_s = (log_p_c_s * p_st_s).sum()
            eta_cyc_0_s = self.generative_net.cycle_gene_mask.to(
                device=h_act_routed.device, dtype=h_act_routed.dtype
            ) * (log_p_c_s - c0_st_s)
            eta_state_base_sample = (
                eta_cyc_0_s.unsqueeze(0) + h_cyc_pleio_s + h_act_routed + h_batch_s
            )
        else:
            eta_on_sample = eta_on_det
            eta_base_sample = eta_base_det
            eta_stage1a_sample = eta_stage1a_det
            eta_state_base_sample = eta_state_base_det

        u_cycle_det = enc["q_m_cycle"]
        u_state_det = enc["q_m_state"]
        z_cycle_det = enc["z_cycle_det"]
        z_state_det = enc["z_state_det"]
        z_shift = z_state_det - u_state_det
        z_base = torch.cat([z_cycle_det, z_state_det], dim=-1)
        z_final = torch.cat([z_cycle_det, z_state_det, q_m_ood], dim=-1)

        return {
            "sample_idx": s_idx,
            "batch_index": b_idx,
            "x_cp10k": enc["x_cp10k"],
            "x_state_shielded": enc["x_state_shielded"],
            "lib_counts": enc["lib_counts"],
            "library_log": enc["library_log"],
            "u_cycle": u_cycle_det,
            "u_cycle_src": u_cycle_det,
            "u_state": u_state_det,
            "u_state_src": u_state_det,
            "z_cycle": z_cycle_det,
            "z_state": z_state_det,
            "z_shift": z_shift,
            "z_base": z_base,
            "v_ood": q_m_ood,
            "q_m_ood_src": q_m_ood,
            "z_final": z_final,
            "q_m_cycle": u_cycle_det,
            "q_v_cycle": enc["q_v_cycle"],
            "q_m_act": enc["q_m_act"],
            "q_v_act": enc["q_v_act"],
            "q_m_state": u_state_det,
            "q_v_state": enc["q_v_state"],
            "q_m_ood": q_m_ood,
            "q_m_ood_kl": q_m_ood_kl,
            "q_v_ood": q_v_ood,
            "u_cycle_sample": enc["u_cycle_sample"],
            "u_act_sample": enc["u_act_sample"],
            "u_state_sample": enc["u_state_sample"],
            "z_cycle_sample": enc["z_cycle_sample"],
            "z_act_sample": enc["z_act_sample"],
            "z_state_sample": enc["z_state_sample"],
            "delta_z_orth_det": enc["delta_z_orth_det"],
            "delta_z_orth_sample": enc["delta_z_orth_sample"],
            "v_ood_sample": v_ood_sample,
            "v_decode_det": v_decode_det,
            "v_decode_sample": v_decode_sample,
            "c_cycle_det": enc["c_cycle_det"],
            "c_cycle_ang_det": enc["c_cycle_ang_det"],
            "u_cycle_go": u_cycle_go,
            "u_cycle_go_enc": enc["u_cycle_go_enc"],
            "z_cycle_go": z_cycle_go,
            "emp_go_scores": enc["emp_go_scores"],
            "emp_ribbon_2d": enc["emp_ribbon_2d"],
            "cycle_reliability_gate": enc["cycle_reliability_gate"],
            "eta_on_det": eta_on_det,
            "eta_on_sample": eta_on_sample,
            "eta_base_det": eta_base_det,
            "eta_base_sample": eta_base_sample,
            "eta_state_base_det": eta_state_base_det,
            "eta_state_base_sample": eta_state_base_sample,
            "eta_stage1a_sample": eta_stage1a_sample,
            "w_orth": w_orth,
            "w_orth_whitened": w_orth_whitened,
            "r_nb_pre_center": r_nb_pre_center,
            "r_gene": r_gene,
            "w_on": w_on,
        }

    def _get_generative_input(
        self, tensors: Dict[str, torch.Tensor], inference_outputs: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        return {
            "lib_counts": inference_outputs["lib_counts"],
            "eta_on_det": inference_outputs["eta_on_det"],
            "eta_on_sample": inference_outputs["eta_on_sample"],
            "eta_stage1a_sample": inference_outputs["eta_stage1a_sample"],
            "q_m_ood": inference_outputs["q_m_ood"],
            "v_ood_sample": inference_outputs["v_ood_sample"],
            "v_decode_det": inference_outputs["v_decode_det"],
            "v_decode_sample": inference_outputs["v_decode_sample"],
            "w_orth": inference_outputs["w_orth"],
            "w_orth_whitened": inference_outputs["w_orth_whitened"],
        }

    @auto_move_data
    def generative(
        self,
        lib_counts: torch.Tensor,
        eta_on_det: torch.Tensor,
        eta_on_sample: torch.Tensor,
        q_m_ood: torch.Tensor,
        v_ood_sample: torch.Tensor,
        w_orth: Optional[torch.Tensor] = None,
        w_orth_whitened: Optional[torch.Tensor] = None,
        eta_stage1a_sample: Optional[torch.Tensor] = None,
        w_ood: Optional[torch.Tensor] = None,
        v_decode_det: Optional[torch.Tensor] = None,
        v_decode_sample: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Evaluates Stage-1 causal on-manifold probabilities and Stage-2 OOD conditional probabilities."""
        px_scale_on_det = F.softmax(eta_on_det, dim=-1)
        eta_s1a = eta_on_sample if eta_stage1a_sample is None else eta_stage1a_sample
        px_scale_stage1a = F.softmax(eta_s1a, dim=-1)
        px_rate_on = lib_counts * px_scale_stage1a

        if w_ood is None:
            w_ood = self.generative_net.get_ood_basis(
                w_orth_cached=w_orth.detach() if w_orth is not None else None,
                w_orth_whitened_cached=(
                    w_orth_whitened.detach() if w_orth_whitened is not None else None
                ),
            )
        v_dec_s = v_ood_sample if v_decode_sample is None else v_decode_sample
        v_dec_d = q_m_ood if v_decode_det is None else v_decode_det
        px_scale_stage2_sample = self.generative_net.compute_stage2_probs(
            eta_on_det.detach(), v_dec_s, w_ood_cached=w_ood
        )
        px_scale_stage2_det = self.generative_net.compute_stage2_probs(
            eta_on_det.detach(), v_dec_d, w_ood_cached=w_ood
        )
        px_rate_stage2 = lib_counts * px_scale_stage2_sample
        theta = self.get_dispersion()

        return {
            "px_scale": px_scale_on_det,
            "px_scale_on": px_scale_on_det,
            "px_scale_stage2": px_scale_stage2_det,
            "px_rate_on": px_rate_on,
            "px_rate_stage2": px_rate_stage2,
            "px_r": theta,
            "w_ood": w_ood,
        }

    def _cavi_block_m_step(
        self,
        theta_table: torch.Tensor,
        tau_sq_buf: torch.Tensor,
        s_idx: torch.Tensor,
        non_ctrl_mask: torch.Tensor,
        mode_scale: Optional[torch.Tensor] = None,
        cell_weight: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Exact Unit-Information Conditional M-step with BBP Spiked-Basis Wiener mode scales eta_k."""
        if not bool(non_ctrl_mask.any()):
            return theta_table.new_tensor(0.0)
        s_trt = s_idx[non_ctrl_mask]
        theta_i = theta_table[s_trt]
        n_i = self.sample_counts_train[s_trt].detach().clone().clamp(min=1.0)
        tau_i = tau_sq_buf[s_trt].detach().clone().clamp(min=1e-12)
        if mode_scale is not None:
            eta_row = (
                mode_scale.detach()
                .clone()
                .to(device=theta_i.device, dtype=theta_i.dtype)
                .clamp(min=1e-4, max=1.0)
                .unsqueeze(0)
            )
            h_row = (
                self.v_orth_modes.detach()
                .clone()
                .to(device=theta_i.device, dtype=theta_i.dtype)
                .clamp(min=1e-4)
                .unsqueeze(0)
            )
            if cell_weight is not None:
                w_row = (
                    cell_weight[non_ctrl_mask]
                    .detach()
                    .to(device=theta_i.device, dtype=theta_i.dtype)
                    .clamp(min=1e-6, max=1.0)
                    .unsqueeze(-1)
                )
            else:
                w_row = 1.0
            prec_cell = 1.0 / ((n_i * tau_i).unsqueeze(-1) * eta_row).clamp(min=1e-12)
            prec_basis = w_row * h_row * ((1.0 - eta_row) / eta_row)
            per_cell = 0.5 * ((prec_cell + prec_basis) * theta_i.pow(2)).sum(dim=-1)
        else:
            quad_i = theta_i.pow(2).sum(dim=-1)
            per_cell = quad_i / (2.0 * n_i * tau_i)
        return per_cell.sum() / float(max(s_idx.shape[0], 1))

    @torch.no_grad()
    def _compute_orth_cp_precision(
        self, w_orth_whitened_det: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluates J0-consistent control log1p(CP10K) residual variance nu_cp_bar, Hessian H_cp, and J_cp_max."""
        wt_f32 = w_orth_whitened_det.detach().to(
            device=self.ctrl_cp_diag_res.device, dtype=torch.float32
        )
        p0_f32 = self.generative_net.p_ctrl.detach().to(
            device=wt_f32.device, dtype=torch.float32
        )
        j0_col = ((1e4 * p0_f32) / (1.0 + 1e4 * p0_f32)).unsqueeze(1)
        wt_j0 = j0_col * wt_f32
        sig_p_sq = self.generative_net.sigma_prog.to(
            device=wt_f32.device, dtype=torch.float32
        ).pow(2).clamp(min=1e-4)
        f_cp_proj = self.ctrl_cp_factor @ wt_j0
        nu_modes = torch.clamp(
            f_cp_proj.pow(2).sum(dim=0)
            + (self.ctrl_cp_diag_res.unsqueeze(1) * wt_j0.pow(2)).sum(dim=0),
            min=1e-4,
        )
        wt_nrm2 = wt_j0.pow(2).sum(dim=0).clamp(min=1e-4)
        nu_bar = (nu_modes / wt_nrm2).mean().clamp(min=1e-4)
        h_cp_modes = ((sig_p_sq * wt_nrm2) / nu_bar).clamp(min=1e-4)
        j_cp_max = torch.maximum(
            (sig_p_sq / nu_bar.pow(2)) * nu_modes.max(),
            h_cp_modes.max(),
        )
        return nu_bar, h_cp_modes, j_cp_max

    @torch.no_grad()
    def _compute_orth_godambe_stats(
        self, w_orth_det: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluates per-mode NB Fisher Hessian H_k, empirical score variance J_k, and Godambe H_k^2 / J_k."""
        w_f32 = w_orth_det.detach().to(device=self.psi_ctrl.device, dtype=torch.float32)
        sig_p_sq = self.generative_net.sigma_prog.to(
            device=w_f32.device, dtype=torch.float32
        ).pow(2).clamp(min=1e-4)
        h_modes = torch.clamp(
            sig_p_sq * (self.psi_ctrl.unsqueeze(1) * w_f32.pow(2)).sum(dim=0), min=0.25
        )
        f_proj = self.ctrl_score_factor @ w_f32
        v_emp_raw = sig_p_sq * (
            f_proj.pow(2).sum(dim=0)
            + (self.ctrl_score_diag_res.unsqueeze(1) * w_f32.pow(2)).sum(dim=0)
        )
        j_modes = torch.maximum(v_emp_raw, h_modes)
        v_god_modes = (h_modes.pow(2)) / j_modes.clamp(min=1e-8)
        return h_modes, j_modes, v_god_modes

    @torch.no_grad()
    def _cavi_orth_e_step_present(
        self,
        alpha_orth_table: torch.Tensor,
        uniq_trt_s: torch.Tensor,
    ) -> None:
        """BBP Spiked-Basis Wiener mode filter f_{s,k} = eta_k * w_s / (1 + w_s) + Haar-Beta active-subspace CAVI."""
        if uniq_trt_s.numel() == 0:
            return
        trt_mask = self.n_eff_train > 0.0
        if not bool(trt_mask.any()):
            return

        h_modes = self.v_orth_modes.clamp(min=1e-4)
        h_mean = h_modes.mean().clamp(min=1e-4)
        c_orth = 3.0 * self.eb_delta
        n_u = self.sample_counts_train[uniq_trt_s].clamp(min=1.0)
        tau_old_u = self.eb_tau_orth_sq[uniq_trt_s].clamp(min=1e-12)
        if not bool((self.eb_eta_orth > 1e-6).any()):
            tau_null_u = torch.clamp((0.02 * c_orth) / (n_u * h_mean).clamp(min=1e-8), min=1e-12)
            tau_new_null = (1.0 - self.eb_rho) * tau_old_u + self.eb_rho * tau_null_u
            self.eb_tau_orth_sq.index_copy_(0, uniq_trt_s, tau_new_null)
            return

        sig_p_sq = self.generative_net.sigma_prog.pow(2).clamp(min=1e-4)
        mp_edge = self.eb_mp_edge_orth.clamp(min=1e-6)

        eta_now = self.eb_eta_orth.clamp(min=1e-4, max=1.0)
        d_eff_f = eta_now.sum().clamp(min=1.0)
        s_trt_f = float(trt_mask.sum().clamp(min=1).item())
        sig_m = eta_now > 0.10
        if not bool(sig_m.any()):
            sig_m = eta_now > 0.01
        if not bool(sig_m.any()):
            sig_m = torch.ones_like(eta_now, dtype=torch.bool)
        d_obs_f = float(max(int(sig_m.sum().item()), 1))
        d_sub_f = min(d_obs_f, s_trt_f)
        mu_sub_f = d_sub_f / s_trt_f
        g_eff_f = max(float(self.g_eff_ctrl_orth.item()), 1.0)
        sig_sub_f = math.sqrt(
            2.0
            * d_sub_f
            * max(s_trt_f - d_sub_f, 0.0)
            / ((s_trt_f ** 2) * (s_trt_f + 2.0))
            + (mu_sub_f ** 2) * (2.0 / g_eff_f)
        )
        q_bar0 = min(mu_sub_f, 1.0) * mp_edge
        sig_q0 = torch.clamp(sig_sub_f * mp_edge, min=1e-4)

        wt_nrm2 = ((self.nu_cp_bar.clamp(min=1e-4) * h_modes) / sig_p_sq).clamp(min=1e-4)
        d_eff_w = (eta_now * wt_nrm2).sum().clamp(min=1e-4)
        n_eff_u = self.n_eff_train[uniq_trt_s].clamp(min=1.0)
        a_u = alpha_orth_table.detach()[uniq_trt_s]
        w_u = (n_u.unsqueeze(1) * h_modes.unsqueeze(0)).clamp(min=1e-8) * tau_old_u.unsqueeze(1)
        eta_amp_now = torch.sqrt(eta_now)
        f_u = (w_u / (1.0 + w_u)) * eta_amp_now.unsqueeze(0)
        a_mle_u = a_u / f_u.clamp(min=0.01)
        q_mle_u = (
            n_eff_u
            * sig_p_sq
            * (wt_nrm2[sig_m].unsqueeze(0) * a_mle_u[:, sig_m].pow(2)).sum(dim=-1)
        )
        p_act_u = torch.sigmoid(
            torch.clamp((q_mle_u - (q_bar0 + 2.0 * sig_q0)) / sig_q0, min=-30.0, max=30.0)
        )
        tau_cavi_u = torch.clamp(
            p_act_u
            * torch.clamp(q_mle_u - q_bar0, min=0.0)
            / (n_eff_u * sig_p_sq * d_eff_w).clamp(min=1e-8)
            + c_orth / (n_u * h_mean).clamp(min=1e-8),
            min=1e-12,
        )
        tau_new_u = (1.0 - self.eb_rho) * tau_old_u + self.eb_rho * tau_cavi_u
        self.eb_tau_orth_sq.index_copy_(0, uniq_trt_s, tau_new_u)

    @torch.no_grad()
    def _cavi_block_e_step_present(
        self,
        theta_table: torch.Tensor,
        tau_sq_buf: torch.Tensor,
        uniq_trt_s: torch.Tensor,
        v_blk_cell: torch.Tensor,
        dim_reliability: Optional[torch.Tensor] = None,
    ) -> None:
        """Present-only CAVI E-step update strictly for s in unique(s_B) \\ S_ctrl."""
        if uniq_trt_s.numel() == 0:
            return
        if dim_reliability is not None:
            r_sq = (
                dim_reliability.detach()
                .to(device=theta_table.device, dtype=theta_table.dtype)
                .clamp(min=0.0, max=1.0)
                .pow(2)
            )
            d_blk = float(r_sq.sum().clamp(min=1.0).item())
            sq_norm = (theta_table.detach()[uniq_trt_s].pow(2) * r_sq.unsqueeze(0)).sum(dim=-1)
        else:
            d_blk = float(theta_table.shape[1])
            sq_norm = theta_table.detach()[uniq_trt_s].pow(2).sum(dim=-1)
        n_s = self.sample_counts_train[uniq_trt_s].clamp(min=1.0)
        nv = (n_s * v_blk_cell).clamp(min=1e-8)
        tau_old = tau_sq_buf[uniq_trt_s].clamp(min=1e-12)

        two_a0 = float(self.n_latent_orth) * self.eb_delta
        denom = max(d_blk + two_a0, 1.0)
        post_var = d_blk / (nv + (1.0 / tau_old))
        prior_term = (d_blk * self.eb_c0) / nv
        tau_cavi = torch.clamp((sq_norm + post_var + prior_term) / denom, min=1e-12)
        tau_new = (1.0 - self.eb_rho) * tau_old + self.eb_rho * tau_cavi
        tau_sq_buf.index_copy_(0, uniq_trt_s, tau_new)

    def loss(
        self,
        tensors: Dict[str, torch.Tensor],
        inference_outputs: Dict[str, torch.Tensor],
        generative_outputs: Dict[str, torch.Tensor],
        kl_weight: Union[float, torch.Tensor] = 1.0,
    ) -> LossOutput:
        x_raw = torch.clamp(tensors["X"], min=0.0)
        b_sz = int(x_raw.shape[0])
        s_idx = inference_outputs["sample_idx"]

        ctrl_cell_bool = self.is_control_sample[s_idx] > 0.5
        trt_cell_bool = ~ctrl_cell_bool
        n_ctrl_b = int(ctrl_cell_bool.sum().item())

        # 1. Stage-1A NB Likelihood + Stage-1B Variance-Stabilized CP10K Isometry + Stage-2 OOD NB
        theta = generative_outputs["px_r"]
        theta_sg = theta.detach()
        px_rate_on = generative_outputs["px_rate_on"]
        px_theta_stage1 = (
            torch.where(
                ctrl_cell_bool.unsqueeze(1),
                theta.unsqueeze(0).expand_as(x_raw),
                theta_sg.unsqueeze(0).expand_as(x_raw),
            )
            if n_ctrl_b > 0
            else theta_sg.unsqueeze(0).expand_as(x_raw)
        )
        nll_stage1_per_cell = -NegativeBinomial(
            mu=px_rate_on, theta=px_theta_stage1
        ).log_prob(x_raw).sum(dim=-1)

        m_st_row = (
            self.generative_net.m_state.to(device=x_raw.device, dtype=x_raw.dtype).unsqueeze(0)
        )
        gf_sqrt_row = (
            self.generative_net.gf_sqrt.to(device=x_raw.device, dtype=x_raw.dtype).unsqueeze(0)
        )
        x_cp_obs = inference_outputs["x_cp10k"].detach()
        pred_state_cp = torch.log1p(
            1e4 * F.softmax(inference_outputs["eta_state_base_det"].detach(), dim=-1)
        )
        st_film_s1b = self.inference_net.split_film_transition.state_film
        u_act_det_s1b = inference_outputs["q_m_act"].detach()
        u_0_s1b = st_film_s1b.u_act_center.detach().to(device=x_raw.device, dtype=x_raw.dtype).unsqueeze(0)
        u_cent_s1b = u_act_det_s1b - u_0_s1b
        if self.n_latent_act > 0:
            with torch.no_grad():
                eye_s1b = torch.eye(self.n_latent_act, device=x_raw.device, dtype=torch.float64)
                b1_t_64 = torch.linalg.solve(
                    self.s_uu_ctrl_cp.to(device=x_raw.device, dtype=torch.float64) + 1e-3 * eye_s1b,
                    self.s_ru_ctrl_cp.to(device=x_raw.device, dtype=torch.float64).transpose(0, 1),
                )
                lin_cp_ctrl = (u_cent_s1b.to(torch.float64) @ b1_t_64).to(dtype=x_raw.dtype) * m_st_row
        else:
            lin_cp_ctrl = 0.0
        b_cp_0 = self.b_cp_ctrl_0.to(device=x_raw.device, dtype=x_raw.dtype).unsqueeze(0)
        r_act = gf_sqrt_row * (x_cp_obs - pred_state_cp - b_cp_0 - lin_cp_ctrl) * m_st_row

        _, _, z_perp_s1b = st_film_s1b(u_act_det_s1b, s_idx)
        w_orth_w = inference_outputs["w_orth_whitened"].detach()
        sig_p_orth = self.generative_net.sigma_prog.to(
            device=w_orth_w.device, dtype=w_orth_w.dtype
        )
        p0_s1b = self.generative_net.p_ctrl.detach().to(
            device=w_orth_w.device, dtype=w_orth_w.dtype
        )
        j0_s1b = ((1e4 * p0_s1b) / (1.0 + 1e4 * p0_s1b)).unsqueeze(1)
        pred_orth_cp = F.linear(z_perp_s1b, sig_p_orth * (j0_s1b * w_orth_w))
        nu_cp_denom = (
            self.nu_cp_bar.detach().to(device=x_raw.device, dtype=x_raw.dtype).clamp(min=1e-4)
        )
        w_on_s1b = torch.sqrt(
            inference_outputs["w_on"].detach().squeeze(-1).clamp(min=1e-6, max=1.0)
        )
        l_orth_per_cell = (
            0.5
            * w_on_s1b
            * ((r_act - pred_orth_cp) * m_st_row).pow(2).sum(dim=-1)
            / nu_cp_denom
        )
        l_orth_mean = l_orth_per_cell.mean()

        if self.n_latent_ood > 0:
            nll_stage2_per_cell = -NegativeBinomial(
                mu=generative_outputs["px_rate_stage2"],
                theta=theta_sg.unsqueeze(0).expand_as(x_raw),
            ).log_prob(x_raw).sum(dim=-1)
        else:
            nll_stage2_per_cell = nll_stage1_per_cell.detach()

        if n_ctrl_b > 0:
            disp_scale = float(n_ctrl_b) / (
                float(max(b_sz, 1)) * float(max(float(self.n_ctrl_train.item()), 1.0))
            )
            l_disp = disp_scale * (
                (self.px_r - self.px_r_prior_loc).pow(2) / (2.0 * (1.5 ** 2))
            ).sum()
        else:
            l_disp = x_raw.new_tensor(0.0)

        # 2. Variational KL Divergences: Cycle + Active State + Heavy-Tailed Student-t_4 OOD
        q_m_cycle = inference_outputs["q_m_cycle"]
        q_v_cycle = inference_outputs["q_v_cycle"]
        if self.cycle_prior_mode == "anisotropic_normal" and q_m_cycle.shape[1] == 3:
            gamma_gate = inference_outputs.get("cycle_reliability_gate")
            if gamma_gate is not None:
                g_val = torch.clamp(gamma_gate.detach(), min=0.0, max=1.0)
                sigma_xy_eff = self.sigma_cycle_xy * torch.sqrt(0.02 + 0.98 * g_val)
                beta_cyc_eff = self.beta_cyc + ((1.0 - g_val).pow(2)) * self.beta_cycle_null
            else:
                sigma_xy_eff = self.sigma_cycle_xy
                beta_cyc_eff = self.beta_cyc
            prior_xy = Normal(0.0, sigma_xy_eff)
            kl_xy = kl(Normal(q_m_cycle[:, :2], torch.sqrt(q_v_cycle[:, :2])), prior_xy).sum(dim=-1)
            sz2 = max(self.sigma_cycle_z ** 2, 1e-8)
            kl_z2 = (q_m_cycle[:, 2].pow(2)) / (2.0 * sz2) + 0.5 * (
                (q_v_cycle[:, 2] / sz2) - torch.log(q_v_cycle[:, 2] / sz2) - 1.0
            )
            kl_cycle_per_cell = (beta_cyc_eff * kl_xy) + (self.beta_cycle_z * kl_z2)
        else:
            prior_cyc = Normal(torch.zeros_like(q_m_cycle), torch.ones_like(q_v_cycle))
            kl_cycle_per_cell = self.beta_cyc * kl(
                Normal(q_m_cycle, torch.sqrt(q_v_cycle)), prior_cyc
            ).sum(dim=-1)

        q_m_act = inference_outputs["q_m_act"]
        q_v_act = inference_outputs["q_v_act"]
        w_on_kl = (
            inference_outputs["w_on"]
            .detach()
            .to(device=q_m_act.device, dtype=q_m_act.dtype)
            .reshape(-1, 1)
        )
        r_u_kl = (
            self.inference_net.split_film_transition.state_film.u_act_reliability.detach()
            .clamp(min=0.0, max=1.0)
            .pow(2)
            .to(device=q_m_act.device, dtype=q_m_act.dtype)
            .unsqueeze(0)
        )
        lam_kl_act = torch.clamp(r_u_kl * w_on_kl + (1.0 - r_u_kl), min=0.50)
        kl_state_per_cell = (
            0.5
            * self.beta_state
            * (
                lam_kl_act * q_m_act.pow(2)
                + q_v_act
                - torch.log(q_v_act.clamp(min=1e-12))
                - 1.0
            ).sum(dim=-1)
        )

        q_m_ood_kl_loss = inference_outputs.get("q_m_ood_kl", inference_outputs["q_m_ood"])
        kl_ood_raw_per_cell = _student_t_kl_per_cell(
            q_m_ood_kl_loss, inference_outputs["q_v_ood"], df=self.df_ood
        )
        kl_ood_per_cell = self.beta_ood * kl_ood_raw_per_cell

        kl_w = float(kl_weight.item()) if torch.is_tensor(kl_weight) else float(kl_weight)
        kl_w_eff = max(kl_w, 0.1)
        kl_local_per_cell = kl_w_eff * (kl_cycle_per_cell + kl_state_per_cell) + kl_ood_per_cell

        # 3. Roy-Vetterli Debiased Semi-Relaxed Pooled UOT & C^2 Exterior Support Envelope on u_act
        u_trt = q_m_act[trt_cell_bool]
        u_ctrl_live = q_m_act[ctrl_cell_bool]
        l_uot_raw = self.compute_pooled_uot_loss(u_trt=u_trt, u_ctrl_live=u_ctrl_live)
        l_uot = self.lambda_uot * l_uot_raw
        l_supp_raw = self.compute_support_envelope_loss(
            u_trt=u_trt, u_ctrl_live=u_ctrl_live, batch_size=b_sz
        )
        l_supp = self.lambda_supp * l_supp_raw

        # 4. Active & Cycle Brenier-Monge Least-Action Costs (v0_cell-normalized Fisher pullback)
        w_orth_cur = inference_outputs["w_orth"]
        u_act_s = inference_outputs["u_act_sample"]
        z_act_s = inference_outputs["z_act_sample"]
        h_act_u = self.generative_net.decode_act_logits(
            u_act_s, w_orth_cached=w_orth_cur
        )
        h_act_z = self.generative_net.decode_act_logits(
            z_act_s, w_orth_cached=w_orth_cur
        )
        psi_st_row = (
            (self.psi_ctrl * self.generative_net.m_state)
            .to(device=x_raw.device, dtype=x_raw.dtype)
            .unsqueeze(0)
        )
        monge_act_per_cell = (z_act_s - u_act_s).pow(2).sum(dim=-1) + (
            psi_st_row * (h_act_z - h_act_u).pow(2)
        ).sum(dim=-1)
        l_monge_state = 0.5 * self.lambda_monge * monge_act_per_cell.mean()

        u_cyc_s = inference_outputs["u_cycle_sample"]
        z_cyc_s = inference_outputs["z_cycle_sample"]
        h_cyc_u, _ = self.generative_net.decode_cycle_logits(u_cyc_s)
        h_cyc_z, _ = self.generative_net.decode_cycle_logits(z_cyc_s)
        gf_cyc_row = self.gf_cyc.to(dtype=x_raw.dtype).unsqueeze(0)
        s_xy_inv2 = 1.0 / max(self.sigma_cycle_xy ** 2, 1e-8)
        s_z_inv2 = 1.0 / max(self.sigma_cycle_z ** 2, 1e-8)
        if u_cyc_s.shape[1] == 3:
            cyc_lat_w = u_cyc_s.new_tensor([[s_xy_inv2, s_xy_inv2, s_z_inv2]])
        else:
            cyc_lat_w = u_cyc_s.new_full((1, u_cyc_s.shape[1]), s_xy_inv2)
        monge_cyc_per_cell = (cyc_lat_w * (z_cyc_s - u_cyc_s).pow(2)).sum(dim=-1) + (
            gf_cyc_row * (h_cyc_z - h_cyc_u).pow(2)
        ).sum(dim=-1)
        l_monge_cycle = 0.5 * self.lambda_monge_cycle * monge_cyc_per_cell.mean()

        # 5. Clean GO Pathway & Polar Ribbon Alignment (u_cycle anchored on M_ctrl, z_cycle fits treated expression)
        l_go = x_raw.new_tensor(0.0)
        emp_go = inference_outputs.get("emp_go_scores")
        if self.lambda_go_pathway > 0.0 and emp_go is not None:
            emp_go_tgt = emp_go.detach()
            go_acc = x_raw.new_tensor(0.0)
            if inference_outputs.get("z_cycle_go") is not None:
                go_acc = go_acc + F.mse_loss(inference_outputs["z_cycle_go"], emp_go_tgt)
            if n_ctrl_b >= 1:
                emp_go_ctrl = emp_go_tgt[ctrl_cell_bool]
                if inference_outputs.get("u_cycle_go") is not None:
                    go_acc = go_acc + F.mse_loss(
                        inference_outputs["u_cycle_go"][ctrl_cell_bool], emp_go_ctrl
                    )
                if inference_outputs.get("u_cycle_go_enc") is not None:
                    go_acc = go_acc + F.mse_loss(
                        inference_outputs["u_cycle_go_enc"][ctrl_cell_bool], emp_go_ctrl
                    )
            l_go = l_go + self.lambda_go_pathway * go_acc

        emp_rib = inference_outputs.get("emp_ribbon_2d")
        if self.lambda_ribbon_2d > 0.0 and emp_rib is not None and q_m_cycle.shape[1] == 3:
            rib_tgt = emp_rib.detach()
            rib_acc = (q_m_cycle[:, :2] - rib_tgt).pow(2).sum(dim=-1).mean()
            l_go = l_go + self.lambda_ribbon_2d * rib_acc

        # 6. Unit-Information CAVI Block Empirical-Bayes + Operator-Norm Nuclear-Norm Gamma_perp
        film_tr = self.inference_net.split_film_transition
        st_film = film_tr.state_film
        cyc_film = film_tr.cycle_film

        eb_act_eb = st_film.eb_active_orth.detach().to(
            device=st_film.alpha_orth_table.device, dtype=st_film.alpha_orth_table.dtype
        )
        l_eb_orth = self._cavi_block_m_step(
            st_film.alpha_orth_table * eb_act_eb.unsqueeze(0),
            self.eb_tau_orth_sq,
            s_idx,
            trt_cell_bool,
            mode_scale=torch.sqrt(self.eb_eta_orth.clamp(min=1e-4, max=1.0)),
            cell_weight=w_on_s1b,
        )
        l_eb_act = self._cavi_block_m_step(
            st_film.alpha_act_table, self.eb_tau_act_sq, s_idx, trt_cell_bool
        )
        l_eb_gam = self._cavi_block_m_step(
            st_film.gamma_act_table, self.eb_tau_gamma_sq, s_idx, trt_cell_bool
        )
        l_eb_cyc = self._cavi_block_m_step(
            cyc_film.xi_cycle_table, self.eb_tau_cycle_sq, s_idx, trt_cell_bool
        )

        if bool(trt_cell_bool.any()):
            s_trt = s_idx[trt_cell_bool]
            n_trt_s = self.sample_counts_train[s_trt].clamp(min=1.0)
            lam_gam_s = torch.sqrt(
                n_trt_s * self.v_emp_max * self.u_ctrl_nu_max.clamp(min=0.25)
            ) * (math.sqrt(float(self.n_latent_orth)) + math.sqrt(float(self.n_latent_act)))
            u_g = st_film.gamma_orth_u[s_trt]
            v_g = st_film.gamma_orth_v[s_trt]
            u_f = u_g.pow(2).sum(dim=(-2, -1))
            v_f = v_g.pow(2).sum(dim=(-2, -1))
            g_mat = torch.matmul(u_g, v_g.transpose(-1, -2))
            tau_orth_trt = (
                self.eb_tau_orth_sq[s_trt]
                .detach()
                .clamp(min=1e-12)
                .to(device=g_mat.device, dtype=g_mat.dtype)
            )
            eta_hered = torch.sqrt(
                self.eb_eta_orth.detach()
                .clamp(min=1e-4, max=1.0)
                .to(device=g_mat.device, dtype=g_mat.dtype)
            )
            alpha_trt_det = (
                st_film.alpha_orth_table[s_trt]
                .detach()
                .to(device=g_mat.device, dtype=g_mat.dtype)
            )
            v_orth_det = (
                self.v_orth_modes.detach()
                .clamp(min=1e-4)
                .to(device=g_mat.device, dtype=g_mat.dtype)
            )
            w_s1b_trt = (
                w_on_s1b[trt_cell_bool]
                .detach()
                .to(device=g_mat.device, dtype=g_mat.dtype)
                .unsqueeze(-1)
            )
            n_eff_orth_trt = w_s1b_trt * n_trt_s.unsqueeze(-1)
            prior_prec_alpha = (
                1.0 / (tau_orth_trt.unsqueeze(-1) * eta_hered.unsqueeze(0)).clamp(min=1e-12)
                + n_eff_orth_trt
                * v_orth_det.unsqueeze(0)
                * ((1.0 - eta_hered) / eta_hered).unsqueeze(0)
            )
            v_post_alpha = 1.0 / (
                n_eff_orth_trt * v_orth_det.unsqueeze(0) + prior_prec_alpha
            )
            d_act_mu2 = float(max(self.n_latent_act, 1)) * self.u_ctrl_mu2.detach().clamp(
                min=0.1
            ).to(device=g_mat.device, dtype=g_mat.dtype)
            tau_gam_hered = ((alpha_trt_det.pow(2) + v_post_alpha) / d_act_mu2).clamp(min=1e-8)
            l_hered = (
                (
                    g_mat.pow(2).sum(dim=-1)
                    / (2.0 * n_trt_s.unsqueeze(-1) * tau_gam_hered)
                ).sum(dim=-1)
            ).sum() / float(max(b_sz, 1))
            l_nuc = (
                ((lam_gam_s / (2.0 * n_trt_s)) * (u_f + v_f)).sum() / float(max(b_sz, 1))
                + l_hered
            )
        else:
            l_nuc = x_raw.new_tensor(0.0)

        l_eb_total = l_eb_orth + l_eb_act + l_eb_gam + l_eb_cyc + l_nuc

        # 7. Causal d-Separated Conditional Independence & Cross-Batch Marginal Alignment
        lib_log_det = inference_outputs["library_log"].detach()
        c_ang_det = inference_outputs["c_cycle_ang_det"].detach()
        cyc_feats_det = torch.cat(
            [q_m_cycle.detach(), inference_outputs["c_cycle_det"].detach()],
            dim=-1,
        )
        endo_feats_all = torch.cat(
            [q_m_act.detach(), cyc_feats_det, lib_log_det], dim=-1
        )
        has_ema_b = self.u_sample_ema_init[s_idx]
        u_mean_b = q_m_act.detach().mean(dim=0, keepdim=True)
        c_mean_b = c_ang_det.mean(dim=0, keepdim=True)
        mu_u_sg = torch.where(
            has_ema_b.unsqueeze(-1),
            self.u_sample_ema[s_idx].detach().to(device=q_m_act.device, dtype=q_m_act.dtype),
            u_mean_b.expand_as(q_m_act),
        )
        mu_c_sg = torch.where(
            has_ema_b.unsqueeze(-1),
            self.c_ang_sample_ema[s_idx].detach().to(device=c_ang_det.device, dtype=c_ang_det.dtype),
            c_mean_b.expand_as(c_ang_det),
        )
        u_within = q_m_act - mu_u_sg
        c_within = c_ang_det - mu_c_sg

        k_dom_live = int(
            min(max(int(self.n_ctrl_dom.item()), 0), int(self.v_ctrl_dom_w.shape[1]), 4)
        )
        z_dom_full = None
        z_dom_within = None
        if k_dom_live > 0 and inference_outputs.get("x_state_shielded") is not None:
            with torch.no_grad():
                x_sh = inference_outputs["x_state_shielded"].detach()
                m_st_dom = self.generative_net.m_state.to(device=x_sh.device, dtype=x_sh.dtype)
                y0_dom = (
                    self.inference_net.y_ctrl_cp_0.to(device=x_sh.device, dtype=x_sh.dtype)
                    * m_st_dom
                )
                v_dom_all = self.v_ctrl_dom_w.to(device=x_sh.device, dtype=x_sh.dtype)
                z_dom_full = (x_sh - y0_dom.unsqueeze(0)) @ v_dom_all
                z_dom_mean_b = z_dom_full.mean(dim=0, keepdim=True)
                mu_z_dom_sg = torch.where(
                    has_ema_b.unsqueeze(-1),
                    self.z_dom_sample_ema[s_idx]
                    .detach()
                    .to(device=z_dom_full.device, dtype=z_dom_full.dtype),
                    z_dom_mean_b.expand_as(z_dom_full),
                )
                z_dom_within = (z_dom_full - mu_z_dom_sg)[:, :k_dom_live]

        # Fix F4: Pure 4-harmonic O(D)-equivariant, eigh-free, degree-0 conditional independence
        w_harm = (
            c_within.new_tensor([self.indep_c1_weight, 1.50, 0.40, 0.40])
            if c_within.shape[1] == 4
            else None
        )
        q_z_within = _build_orth_anchor_basis(z_dom_within, b_sz, max_cols=4)
        l_indep_state = _so_d_degree0_indep_loss(
            u_within,
            c_within,
            q_z=q_z_within,
            col_weights=w_harm,
            tau_frac=self.active_var_tau_frac,
        )
        if n_ctrl_b >= 1:
            u_indep_parts = [q_m_act[ctrl_cell_bool]]
            c_indep_parts = [c_ang_det[ctrl_cell_bool]]
            z_indep_parts = (
                [z_dom_full[ctrl_cell_bool, :k_dom_live]]
                if (z_dom_full is not None and k_dom_live > 0)
                else []
            )
            u_buf_recent, c_buf_recent, z_buf_recent = self._get_recent_ctrl_ring_buffer(
                return_c_ang=True, return_z_dom=True
            )
            if u_buf_recent is not None and u_buf_recent.shape[0] > 0:
                u_indep_parts.append(u_buf_recent.to(device=q_m_act.device, dtype=q_m_act.dtype))
                c_indep_parts.append(c_buf_recent.to(device=c_ang_det.device, dtype=c_ang_det.dtype))
                if len(z_indep_parts) > 0 and z_buf_recent is not None:
                    z_indep_parts.append(
                        z_buf_recent[:, :k_dom_live].to(device=q_m_act.device, dtype=q_m_act.dtype)
                    )
            u_indep_pool = torch.cat(u_indep_parts, dim=0)
            c_indep_pool = torch.cat(c_indep_parts, dim=0)
            if u_indep_pool.shape[0] >= 6:
                z_indep_pool = torch.cat(z_indep_parts, dim=0) if len(z_indep_parts) > 0 else None
                q_z_pool = _build_orth_anchor_basis(
                    z_indep_pool, int(u_indep_pool.shape[0]), max_cols=4
                )
                pool_grad_scale = float(u_indep_pool.shape[0]) / float(max(b_sz, 1))
                l_indep_state = l_indep_state + pool_grad_scale * _so_d_degree0_indep_loss(
                    u_indep_pool,
                    c_indep_pool,
                    q_z=q_z_pool,
                    col_weights=w_harm,
                    tau_frac=self.active_var_tau_frac,
                )

        if self.n_latent_ood > 0 and b_sz >= 8:
            q_m_ood_all = inference_outputs.get("q_m_ood_kl", inference_outputs["q_m_ood"])
            ood_mean_b = q_m_ood_all.detach().mean(dim=0, keepdim=True)
            endo_mean_b = endo_feats_all.mean(dim=0, keepdim=True)
            mu_ood_sg = torch.where(
                has_ema_b.unsqueeze(-1),
                self.ood_sample_ema[s_idx]
                .detach()
                .to(device=q_m_ood_all.device, dtype=q_m_ood_all.dtype),
                ood_mean_b.expand_as(q_m_ood_all),
            )
            mu_endo_sg = torch.where(
                has_ema_b.unsqueeze(-1),
                self.endo_sample_ema[s_idx]
                .detach()
                .to(device=endo_feats_all.device, dtype=endo_feats_all.dtype),
                endo_mean_b.expand_as(endo_feats_all),
            )
            ood_within = q_m_ood_all - mu_ood_sg
            endo_within = endo_feats_all - mu_endo_sg
            l_indep_ood = 0.35 * _median_active_ood_indep_loss(
                ood_within, endo_within, tau_frac=self.active_var_tau_frac
            )
        else:
            l_indep_ood = x_raw.new_tensor(0.0)

        l_indep = self.lambda_indep * (l_indep_state + l_indep_ood)

        # Single O(D)-equivariant conditioned batch independence (zero l_b_uot Sinkhorn & triple HSIC)
        b_idx_loss = inference_outputs.get("batch_index")
        if self.use_batch and b_idx_loss is not None and self.lambda_batch > 0.0:
            b_oh_det = F.one_hot(b_idx_loss, num_classes=self.n_batch).to(dtype=q_m_act.dtype).detach()
            z_dom_b = (
                z_dom_full[:, :k_dom_live] if (z_dom_full is not None and k_dom_live > 0) else None
            )
            q_z_batch = _build_orth_anchor_basis(z_dom_b, b_sz, max_cols=4)
            l_b_cov = _so_d_degree0_indep_loss(
                q_m_act, b_oh_det, q_z=q_z_batch, col_weights=None, tau_frac=self.active_var_tau_frac
            )
            if self.n_latent_ood > 0:
                l_b_cov = l_b_cov + 0.5 * _median_active_ood_indep_loss(
                    inference_outputs.get("q_m_ood_kl", inference_outputs["q_m_ood"]),
                    b_oh_det,
                    tau_frac=self.active_var_tau_frac,
                )
            l_batch = self.lambda_batch * l_b_cov
        else:
            l_batch = x_raw.new_tensor(0.0)

        if self.lambda_pleio > 0.0:
            w_pleio = self.generative_net.get_cyc_pleio_weight(
                w_orth_whitened_cached=inference_outputs["w_orth_whitened"].detach()
            )
            w_pleio_w = (
                self.generative_net.gf_sqrt.to(device=w_pleio.device, dtype=w_pleio.dtype).unsqueeze(1)
                * w_pleio
            )
            l_pleio = self.lambda_pleio * (w_pleio_w.pow(2).sum() + w_pleio_w.abs().sum())
        else:
            l_pleio = x_raw.new_tensor(0.0)

        if self.n_latent_orth > 0:
            n_tot_tr = max(float(self.sample_counts_train.sum().item()), 1.0)
            w_prior_scale = 0.5 * float(max(self.n_latent_orth, 1)) / n_tot_tr
            l_w_orth = w_prior_scale * self.generative_net.get_denovo_weight().pow(2).sum()
        else:
            l_w_orth = x_raw.new_tensor(0.0)

        # Total scalar training objective (exact two-stage NB ELBO)
        nll_stage1_mean = nll_stage1_per_cell.mean()
        if self.n_latent_ood > 0:
            nll_s2_raw = nll_stage2_per_cell.mean()
            nll_stage2_mean = nll_s2_raw.detach() + kl_w * (
                nll_s2_raw - nll_s2_raw.detach()
            )
        else:
            nll_stage2_mean = x_raw.new_tensor(0.0)

        total_loss = (
            nll_stage1_mean
            + l_orth_mean
            + nll_stage2_mean
            + l_disp
            + kl_local_per_cell.mean()
            + l_uot
            + l_supp
            + l_monge_state
            + l_monge_cycle
            + l_go
            + l_eb_total
            + l_indep
            + l_batch
            + l_pleio
            + l_w_orth
        )

        # 8. Strictly end-of-loss() no_grad state updates (preserves train() == eval() everywhere)
        if self.training and torch.is_grad_enabled():
            with torch.no_grad():
                u_det_all = q_m_act.detach().to(
                    device=self.u_sample_ema.device, dtype=self.u_sample_ema.dtype
                )
                s_idx_ema = s_idx.to(device=self.u_sample_ema.device)
                ones_b = torch.ones(
                    b_sz, device=self.u_sample_ema.device, dtype=self.u_sample_ema.dtype
                )
                cnt_b_s = torch.zeros(
                    self.n_samples,
                    device=self.u_sample_ema.device,
                    dtype=self.u_sample_ema.dtype,
                )
                cnt_b_s.index_add_(0, s_idx_ema, ones_b)
                present_s = cnt_b_s > 0.5
                if bool(present_s.any()):
                    sum_u_s = torch.zeros_like(self.u_sample_ema)
                    sum_u_s.index_add_(0, s_idx_ema, u_det_all)
                    mean_u_s = sum_u_s[present_s] / cnt_b_s[present_s].unsqueeze(-1)
                    was_init = self.u_sample_ema_init[present_s]
                    rho_u_s = torch.where(
                        was_init,
                        0.15 * cnt_b_s[present_s] / (cnt_b_s[present_s] + 4.0),
                        torch.ones_like(cnt_b_s[present_s]),
                    ).unsqueeze(-1)
                    self.u_sample_ema[present_s] = (
                        (1.0 - rho_u_s) * self.u_sample_ema[present_s]
                        + rho_u_s * mean_u_s
                    )

                    c_det_all = c_ang_det.to(
                        device=self.c_ang_sample_ema.device, dtype=self.c_ang_sample_ema.dtype
                    )
                    sum_c_s = torch.zeros_like(self.c_ang_sample_ema)
                    sum_c_s.index_add_(0, s_idx_ema, c_det_all)
                    mean_c_s = sum_c_s[present_s] / cnt_b_s[present_s].unsqueeze(-1)
                    self.c_ang_sample_ema[present_s] = (
                        (1.0 - rho_u_s) * self.c_ang_sample_ema[present_s]
                        + rho_u_s * mean_c_s
                    )

                    e_det_all = endo_feats_all.to(
                        device=self.endo_sample_ema.device, dtype=self.endo_sample_ema.dtype
                    )
                    sum_e_s = torch.zeros_like(self.endo_sample_ema)
                    sum_e_s.index_add_(0, s_idx_ema, e_det_all)
                    mean_e_s = sum_e_s[present_s] / cnt_b_s[present_s].unsqueeze(-1)
                    self.endo_sample_ema[present_s] = (
                        (1.0 - rho_u_s) * self.endo_sample_ema[present_s]
                        + rho_u_s * mean_e_s
                    )

                    if self.n_latent_ood > 0:
                        o_det_all = (
                            inference_outputs.get("q_m_ood_kl", inference_outputs["q_m_ood"])
                            .detach()
                            .to(device=self.ood_sample_ema.device, dtype=self.ood_sample_ema.dtype)
                        )
                        sum_o_s = torch.zeros_like(self.ood_sample_ema)
                        sum_o_s.index_add_(0, s_idx_ema, o_det_all)
                        mean_o_s = sum_o_s[present_s] / cnt_b_s[present_s].unsqueeze(-1)
                        self.ood_sample_ema[present_s] = (
                            (1.0 - rho_u_s) * self.ood_sample_ema[present_s]
                            + rho_u_s * mean_o_s
                        )

                    if z_dom_full is not None:
                        z_dom_det_all = z_dom_full.detach().to(
                            device=self.z_dom_sample_ema.device,
                            dtype=self.z_dom_sample_ema.dtype,
                        )
                        sum_zd_s = torch.zeros_like(self.z_dom_sample_ema)
                        sum_zd_s.index_add_(0, s_idx_ema, z_dom_det_all)
                        mean_zd_s = sum_zd_s[present_s] / cnt_b_s[present_s].unsqueeze(-1)
                        self.z_dom_sample_ema[present_s] = (
                            (1.0 - rho_u_s) * self.z_dom_sample_ema[present_s]
                            + rho_u_s * mean_zd_s
                        )

                    self.u_sample_ema_init[present_s] = True

                if n_ctrl_b > 0:
                    self._update_ctrl_ring_buffer(
                        u_ctrl_live,
                        c_ang_det[ctrl_cell_bool],
                        z_dom_full[ctrl_cell_bool] if z_dom_full is not None else None,
                    )
                    # EMA calibration of Stage-1B affine control baseline (b_cp_ctrl_0, s_ru_ctrl_cp, s_uu_ctrl_cp)
                    res_c_raw = (x_cp_obs[ctrl_cell_bool] - pred_state_cp[ctrl_cell_bool]) * m_st_row
                    res_b_c = res_c_raw.mean(dim=0)
                    rho_b_c = 0.05 * (float(n_ctrl_b) / (float(n_ctrl_b) + 8.0))
                    self.b_cp_ctrl_0.mul_(1.0 - rho_b_c).add_(
                        rho_b_c * res_b_c.to(device=self.b_cp_ctrl_0.device, dtype=self.b_cp_ctrl_0.dtype)
                    )
                    if self.n_latent_act > 0:
                        res_c_cent = res_c_raw - self.b_cp_ctrl_0.to(device=res_c_raw.device, dtype=res_c_raw.dtype).unsqueeze(0)
                        u_c_cent = u_cent_s1b[ctrl_cell_bool]
                        cov_ru_b = (res_c_cent.transpose(0, 1) @ u_c_cent) / float(n_ctrl_b)
                        cov_uu_b = (u_c_cent.transpose(0, 1) @ u_c_cent) / float(n_ctrl_b)
                        self.s_ru_ctrl_cp.mul_(1.0 - rho_b_c).add_(
                            rho_b_c * cov_ru_b.to(device=self.s_ru_ctrl_cp.device, dtype=self.s_ru_ctrl_cp.dtype)
                        )
                        self.s_uu_ctrl_cp.mul_(1.0 - rho_b_c).add_(
                            rho_b_c * cov_uu_b.to(device=self.s_uu_ctrl_cp.device, dtype=self.s_uu_ctrl_cp.dtype)
                        )
                    if self.n_latent_ood > 0 and inference_outputs.get("r_nb_pre_center") is not None:
                        r_od_c = (
                            inference_outputs["r_nb_pre_center"][ctrl_cell_bool]
                            .detach()
                            .mean(dim=0)
                            * self.generative_net.m_ood.to(
                                device=self.r_ood_ctrl_mean.device,
                                dtype=self.r_ood_ctrl_mean.dtype,
                            )
                        )
                        self.r_ood_ctrl_mean.mul_(1.0 - rho_b_c).add_(
                            rho_b_c * r_od_c.to(dtype=self.r_ood_ctrl_mean.dtype)
                        )
                        enc_ood_live = self.inference_net.encoder_ood
                        if n_ctrl_b >= 4 and hasattr(enc_ood_live, "update_ctrl_envelope_ema"):
                            n_0_tr_eff = max(float(self.n_ctrl_train.item()), 64.0)
                            d_tot_live = float(
                                max(
                                    self.n_latent_cycle
                                    + self.n_latent_state
                                    + self.n_latent_ood,
                                    1,
                                )
                            )
                            mp_dof_live = 1.0 / max(
                                1.0 - math.sqrt(d_tot_live / n_0_tr_eff),
                                0.55,
                            )
                            enc_ood_live.update_ctrl_envelope_ema(
                                inference_outputs["r_gene"][ctrl_cell_bool].detach(),
                                dof_scale=mp_dof_live,
                                rho=rho_b_c,
                                initialize=False,
                            )
                        elif n_ctrl_b >= 4 and hasattr(enc_ood_live, "compute_preact_rms"):
                            rms_now = enc_ood_live.compute_preact_rms(
                                inference_outputs["r_gene"][ctrl_cell_bool].detach()
                            )
                            enc_ood_live.u_ctrl_std.mul_(1.0 - rho_b_c).add_(
                                rho_b_c * rms_now.to(enc_ood_live.u_ctrl_std.device)
                            )
                    if n_ctrl_b >= 4:
                        u_c_det = u_ctrl_live.detach()
                        v_c_det = q_v_act[ctrl_cell_bool].detach()
                        c_mean = u_c_det.mean(dim=0)
                        c_var_m = u_c_det.var(dim=0, unbiased=False)
                        c_mean_v = v_c_det.mean(dim=0)
                        r_u_b = (c_var_m / (c_var_m + c_mean_v + 1e-8)).clamp(min=0.0, max=1.0)
                        c_std = torch.clamp(torch.sqrt(c_var_m + 1e-8), min=0.25)
                        self.generative_net.u_ctrl_ema.mul_(1.0 - self.stencil_rho).add_(
                            self.stencil_rho * c_mean
                        )
                        st_film.u_act_center.copy_(self.generative_net.u_ctrl_ema)
                        st_film.u_act_reliability.mul_(0.95).add_(
                            0.05 * r_u_b.to(dtype=st_film.u_act_reliability.dtype)
                        )
                        self.generative_net.u_act_reliability.copy_(st_film.u_act_reliability)
                        self.generative_net.s_ctrl_ema.mul_(1.0 - self.stencil_rho).add_(
                            self.stencil_rho * c_std
                        )

                        sec_mom = u_c_det.pow(2).mean(dim=0)
                        mu2_b = torch.clamp(sec_mom.mean(), min=0.1)
                        u_c_cent = u_c_det - c_mean.unsqueeze(0)
                        nu_max_b = torch.clamp(
                            torch.linalg.matrix_norm(u_c_cent, ord=2).pow(2) / float(n_ctrl_b),
                            min=0.25,
                        )
                        self.u_ctrl_mu2.mul_(0.95).add_(0.05 * mu2_b)
                        self.u_ctrl_nu_max.mul_(0.95).add_(0.05 * nu_max_b)

                    if (
                        self.inference_net.use_go_cycle_encoder
                        and int(self.inference_net.encoder_cycle.ema_go_initialized.item()) == 0
                        and n_ctrl_b >= 8
                    ):
                        b_off_c = (
                            self.inference_net.batch_cp10k_offset[
                                b_idx_loss[ctrl_cell_bool].to(
                                    self.inference_net.batch_cp10k_offset.device
                                )
                            ]
                            if (self.use_batch and b_idx_loss is not None)
                            else None
                        )
                        self.inference_net.encoder_cycle.update_empirical_go_ema(
                            x_raw[ctrl_cell_bool].detach(), initialize=True, batch_offset=b_off_c
                        )

                if bool(trt_cell_bool.any()):
                    uniq_trt = torch.unique(s_idx[trt_cell_bool])
                    w_orth_det = w_orth_cur.detach()
                    w_orth_w_det = inference_outputs["w_orth_whitened"].detach()
                    nu_bar_now, h_cp_now, j_cp_max_now = self._compute_orth_cp_precision(
                        w_orth_w_det
                    )
                    _, _, v_god_now = self._compute_orth_godambe_stats(w_orth_det)
                    self.nu_cp_bar.mul_(1.0 - self.eb_rho).add_(self.eb_rho * nu_bar_now)
                    self.v_orth_modes.mul_(1.0 - self.eb_rho).add_(self.eb_rho * h_cp_now)
                    self.v_godambe_modes.mul_(1.0 - self.eb_rho).add_(self.eb_rho * v_god_now)
                    self.v0_cell.fill_(float(self.v_orth_modes.mean().item()))
                    self.v_emp_max.mul_(1.0 - self.eb_rho).add_(self.eb_rho * j_cp_max_now)
                    k_trt_live = float((self.n_eff_train > 0.0).sum().clamp(min=1).item())
                    eb_noise_now = torch.sqrt(
                        (
                            k_trt_live
                            * self.nu_cp_bar.clamp(min=1e-4)
                            * self.eb_mp_edge_orth.clamp(min=1e-6)
                        ).clamp(min=1e-8)
                    )
                    self.eb_noise_orth.copy_(eb_noise_now)

                    sig_p_sq_t = self.generative_net.sigma_prog.pow(2).clamp(min=1e-4)
                    v_god_mean_t = self.v_godambe_modes.mean().clamp(min=1e-4)
                    v_act_t = (v_god_mean_t / sig_p_sq_t).clamp(min=0.5)
                    v_gam_t = v_act_t * self.u_ctrl_mu2.clamp(min=0.1)
                    v_cyc_t = self.v0_cyc_cell.clamp(min=0.5)

                    self._cavi_orth_e_step_present(st_film.alpha_orth_table, uniq_trt)
                    self._cavi_block_e_step_present(
                        st_film.alpha_act_table, self.eb_tau_act_sq, uniq_trt, v_act_t, st_film.u_act_reliability
                    )
                    self._cavi_block_e_step_present(
                        st_film.gamma_act_table, self.eb_tau_gamma_sq, uniq_trt, v_gam_t, st_film.u_act_reliability
                    )
                    self._cavi_block_e_step_present(
                        cyc_film.xi_cycle_table, self.eb_tau_cycle_sq, uniq_trt, v_cyc_t
                    )

        extra_metrics = {
            "nll_stage1": nll_stage1_mean.detach(),
            "loss_orth_cp": l_orth_mean.detach(),
            "nll_stage2": nll_stage2_mean.detach(),
            "loss_uot": l_uot.detach(),
            "loss_supp": l_supp.detach(),
            "loss_monge_state": l_monge_state.detach(),
            "loss_monge_cycle": l_monge_cycle.detach(),
            "loss_eb": l_eb_total.detach(),
            "loss_indep": l_indep.detach(),
            "loss_batch": l_batch.detach(),
            "loss_pleio": l_pleio.detach(),
            "kl_cycle": kl_cycle_per_cell.mean().detach(),
            "kl_state": kl_state_per_cell.mean().detach(),
            "kl_ood": kl_ood_per_cell.mean().detach(),
        }

        return LossOutput(
            loss=total_loss,
            reconstruction_loss=nll_stage2_per_cell,
            kl_local=kl_local_per_cell,
            n_obs_minibatch=b_sz,
            extra_metrics=extra_metrics,
        )
