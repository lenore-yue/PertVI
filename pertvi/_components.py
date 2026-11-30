"""Core neural, Riemannian Polar-Stiefel, and Causal FiLM components for Causal-OT PertVI v0.5.1."""

import math
from typing import Dict, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


# ==========================================
# Smooth C^infty Range Guard & Fréchet Polar Inverse-Square-Root
# ==========================================
def _soft_box_bound(x: torch.Tensor, low: float, high: float) -> torch.Tensor:
    """Strictly monotone C^infty softplus range barrier mapping R -> (low, high).

    When low == -high, _soft_box_bound(0) == 0 identically and _soft_box_bound(-x) == -_soft_box_bound(x).
    """
    return float(low) + F.softplus(x - float(low)) - F.softplus(x - float(high))


class SafeSymInvSqrt(torch.autograd.Function):
    """Differentiable symmetric inverse square-root (M_sym + jitter * I)^{-1/2} in float64.

    Uses the exact subtraction-free Dalekii-Krein Fréchet divided-difference kernel:
        K_{ij} = -(lambda_i^{-1/2} * lambda_j^{-1/2}) / (sqrt(lambda_i) + sqrt(lambda_j)),
    which equals (lambda_i^{-1/2} - lambda_j^{-1/2}) / (lambda_i - lambda_j) for lambda_i != lambda_j
    and -0.5 * lambda_i^{-3/2} at exact eigenvalue collisions lambda_i == lambda_j with zero 0/0 risk.
    """

    @staticmethod
    def forward(ctx, M: torch.Tensor, jitter: float = 1e-12) -> torch.Tensor:
        orig_dtype = M.dtype
        M_64 = 0.5 * (M.to(torch.float64) + M.to(torch.float64).transpose(-1, -2))
        d = M_64.shape[-1]
        eye = torch.eye(d, device=M_64.device, dtype=torch.float64)
        M_reg = M_64 + float(jitter) * eye
        lam, V = torch.linalg.eigh(M_reg)
        lam_safe = torch.clamp(lam, min=float(jitter))
        sqrt_lam = torch.sqrt(lam_safe)
        inv_sqrt_lam = 1.0 / sqrt_lam
        Y_64 = (V * inv_sqrt_lam.unsqueeze(-2)) @ V.transpose(-1, -2)
        ctx.save_for_backward(V, sqrt_lam, inv_sqrt_lam)
        return Y_64.to(orig_dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        V, sqrt_lam, inv_sqrt_lam = ctx.saved_tensors
        G_sym = 0.5 * (
            grad_output.to(torch.float64) + grad_output.to(torch.float64).transpose(-1, -2)
        )
        G_eig = V.transpose(-1, -2) @ G_sym @ V
        K = -(inv_sqrt_lam.unsqueeze(-1) * inv_sqrt_lam.unsqueeze(-2)) / (
            sqrt_lam.unsqueeze(-1) + sqrt_lam.unsqueeze(-2)
        )
        grad_M_64 = V @ (K * G_eig) @ V.transpose(-1, -2)
        return grad_M_64.to(grad_output.dtype), None


class MaxColNorm(nn.Module):
    """Bounds each column norm of a Linear weight matrix: ||W[:, d]||_2 <= max_col_norm."""

    def __init__(self, max_col_norm: float = 2.0):
        super().__init__()
        self.max_col_norm = float(max_col_norm)

    def forward(self, W: torch.Tensor) -> torch.Tensor:
        col_norms = torch.sqrt(W.pow(2).sum(dim=0, keepdim=True) + 1e-12)
        bound = max(float(self.max_col_norm), 0.0)
        mult = (bound / col_norms.clamp(min=1e-6)).clamp(max=1.0)
        return W * mult


# ==========================================
# Cylindrical-Harmonic Feature Expansion
# ==========================================
def expand_cylindrical_harmonics(
    z_cycle: torch.Tensor,
    harmonic_2theta_scale: float = 0.75,
    z2_scale: float = 0.10,
    r0_smooth: float = 0.45,
    radial_amp_scale: float = 1.0,
    harmonic_basis_mode: str = "saturating_rational",
) -> torch.Tensor:
    """Expands 3D cylindrical cycle coordinates (z_0, z_1, z_2) into a smooth 6D harmonic basis."""
    if z_cycle.shape[-1] != 3:
        return z_cycle

    z0 = z_cycle[:, 0:1]
    z1 = z_cycle[:, 1:2]
    r2 = z0.pow(2) + z1.pow(2)

    if harmonic_basis_mode == "soft_unit_ribbon":
        r0_sq = max(float(r0_smooth) ** 2, 1e-4)
        z_xy = z_cycle[:, 0:2]
        z_sg = z_xy.detach()
        r2_sg = z_sg.pow(2).sum(dim=-1, keepdim=True)
        w_tan = r2_sg / (r2_sg + 0.04)
        rad_proj = w_tan * (((z_xy - z_sg) * z_sg).sum(dim=-1, keepdim=True) / (r2_sg + 1e-6))
        z_tan = z_xy - rad_proj * z_sg
        zt0 = z_tan[:, 0:1]
        zt1 = z_tan[:, 1:2]
        denom1 = torch.sqrt(r2_sg + r0_sq)
        denom2 = r2_sg + r0_sq
        c1_sat = zt0 / denom1
        s1_sat = zt1 / denom1
        r_sat = float(radial_amp_scale) * (r2_sg / denom2)
        c2_sat = float(harmonic_2theta_scale) * (zt0.pow(2) - zt1.pow(2)) / denom2
        s2_sat = float(harmonic_2theta_scale) * (2.0 * zt0 * zt1) / denom2
        return torch.cat(
            [c1_sat, s1_sat, float(z2_scale) * z_cycle[:, 2:3], r_sat, c2_sat, s2_sat],
            dim=-1,
        )

    if harmonic_basis_mode in ("saturating_rational", "default"):
        r0_sq = max(float(r0_smooth) ** 2, 1e-4)
        denom1 = torch.sqrt(r2 + r0_sq)
        denom2 = r2 + r0_sq
        c1_sat = z0 / denom1
        s1_sat = z1 / denom1
        r_sat = float(radial_amp_scale) * (r2 / denom2)
        c2_sat = float(harmonic_2theta_scale) * (z0.pow(2) - z1.pow(2)) / denom2
        s2_sat = float(harmonic_2theta_scale) * (2.0 * z0 * z1) / denom2
        return torch.cat(
            [c1_sat, s1_sat, float(z2_scale) * z_cycle[:, 2:3], r_sat, c2_sat, s2_sat],
            dim=-1,
        )

    r_quad = float(radial_amp_scale) * r2
    c2_poly = float(harmonic_2theta_scale) * (z0.pow(2) - z1.pow(2))
    s2_poly = float(harmonic_2theta_scale) * (2.0 * z0 * z1)
    return torch.cat(
        [z0, z1, float(z2_scale) * z_cycle[:, 2:3], r_quad, c2_poly, s2_poly],
        dim=-1,
    )


# ==========================================
# GO Pathway-Masked Cell-Cycle Encoder (LayerNorm + GELU, train() == eval())
# ==========================================
class PathwayCycleEncoder(nn.Module):
    """GO/Reactome Pathway-Masked Cell-Cycle Encoder (v0.5.0).

    Strictly deterministic posterior mean/variance (LayerNorm + GELU, zero BatchNorm/Dropout)
    with persistent GO pathway quantile/reliability buffers updated ONLY in Stage B and loss().
    """

    def __init__(
        self,
        n_input: int,
        pathway_mask: torch.Tensor,
        n_output: int = 3,
        n_hidden_per_pathway: int = 16,
        n_hidden: int = 128,
        direct_pathway_latent: bool = False,
        var_eps: float = 1e-4,
    ):
        super().__init__()
        M_path = torch.as_tensor(pathway_mask, dtype=torch.float32)
        if M_path.ndim != 2 or M_path.shape[1] != n_input:
            raise ValueError(
                f"pathway_mask must have shape (K, {n_input}), got {tuple(M_path.shape)}."
            )
        self.n_input = int(n_input)
        self.n_pathways = int(M_path.shape[0])
        self.n_output = int(n_output)
        self.n_hidden_per_pathway = int(n_hidden_per_pathway)
        self.n_hidden = int(n_hidden)
        self.direct_pathway_latent = bool(direct_pathway_latent) and (
            self.n_output == self.n_pathways
        )
        self.var_eps = float(var_eps)

        cyc_union = (M_path.sum(dim=0) > 0).float()
        g_cyc_total = cyc_union.sum().clamp(min=1.0)
        p_counts = M_path.sum(dim=1, keepdim=True).clamp(min=1.0)
        scaled_M_path = M_path * torch.sqrt(g_cyc_total / p_counts)
        expanded_mask = scaled_M_path.repeat_interleave(self.n_hidden_per_pathway, dim=0)

        self.register_buffer("pathway_mask", M_path, persistent=True)
        self.register_buffer("expanded_input_mask", expanded_mask, persistent=True)

        M_half_a, M_half_b = self._make_disjoint_split_halves(M_path)
        self.register_buffer("pathway_mask_half_a", M_half_a, persistent=True)
        self.register_buffer("pathway_mask_half_b", M_half_b, persistent=True)

        total_path_hid = self.n_pathways * self.n_hidden_per_pathway
        self.pathway_linear = nn.Linear(self.n_input, total_path_hid, bias=False)
        with torch.no_grad():
            self.pathway_linear.weight.mul_(expanded_mask > 0)

        self.pathway_norm = nn.LayerNorm(self.n_hidden_per_pathway, elementwise_affine=True)
        self.pathway_act = nn.GELU()

        self.pathway_score_weight = nn.Parameter(
            torch.randn(self.n_pathways, self.n_hidden_per_pathway)
            / math.sqrt(self.n_hidden_per_pathway)
        )
        self.pathway_score_bias = nn.Parameter(torch.zeros(self.n_pathways))

        if self.direct_pathway_latent:
            self.direct_mean_weight = nn.Parameter(
                torch.randn(self.n_pathways, self.n_hidden_per_pathway)
                / math.sqrt(self.n_hidden_per_pathway)
            )
            self.direct_mean_bias = nn.Parameter(torch.zeros(self.n_pathways))
            self.direct_var_weight = nn.Parameter(
                torch.zeros(self.n_pathways, self.n_hidden_per_pathway)
            )
            self.direct_var_bias = nn.Parameter(torch.full((self.n_pathways,), -2.0))
        else:
            self.loop_fc = nn.Sequential(
                nn.Linear(total_path_hid, self.n_hidden),
                nn.LayerNorm(self.n_hidden),
                nn.GELU(),
            )
            self.mean_encoder = nn.Linear(self.n_hidden, self.n_output)
            self.var_encoder = nn.Linear(self.n_hidden, self.n_output)
            nn.init.constant_(self.var_encoder.bias, -2.0)

        self.split_r_gate_tau: float = 0.35
        self.sig_res_gate_tau: float = 0.42
        self.register_buffer("ema_r_split", torch.tensor(0.85, dtype=torch.float32), persistent=True)
        self.register_buffer("ema_sig_res", torch.tensor(0.75, dtype=torch.float32), persistent=True)
        self.register_buffer("ema_q05", torch.zeros(self.n_pathways, dtype=torch.float32), persistent=True)
        self.register_buffer("ema_q95", torch.ones(self.n_pathways, dtype=torch.float32), persistent=True)
        self.register_buffer("ema_c_piv", torch.tensor(0.35, dtype=torch.float32), persistent=True)
        self.register_buffer("ema_tau_g0", torch.tensor(0.0, dtype=torch.float32), persistent=True)
        self.register_buffer("ema_s_g0", torch.tensor(0.08, dtype=torch.float32), persistent=True)
        cyc_union = (self.pathway_mask.sum(dim=0) > 0).to(torch.float32)
        self.register_buffer("ema_cyc_w", cyc_union / cyc_union.sum().clamp(min=1.0), persistent=True)
        self.register_buffer("ema_u_span", torch.tensor([0.0, 1.0], dtype=torch.float32), persistent=True)
        self.register_buffer("ema_core_mu", torch.zeros(2, dtype=torch.float32), persistent=True)
        self.register_buffer("ema_core_whiten", torch.eye(2, dtype=torch.float32), persistent=True)
        m_bg_init = 1.0 - cyc_union
        if float(m_bg_init.sum().item()) < 1.0:
            m_bg_init = torch.ones_like(cyc_union)
        bg_rate_init = m_bg_init / m_bg_init.sum().clamp(min=1.0)
        bg_share_init = (m_bg_init.sum() / float(max(self.n_input, 1))).clamp(min=0.10, max=1.0)
        self.register_buffer("m_bg_genes", m_bg_init, persistent=True)
        self.register_buffer("ema_bg_rate", bg_rate_init, persistent=True)
        self.register_buffer("ema_bg_share", torch.tensor(float(bg_share_init.item()), dtype=torch.float32), persistent=True)
        self.register_buffer("ema_go_initialized", torch.tensor(0, dtype=torch.long), persistent=True)

    def compute_robust_cp10k(self, x_nonneg: torch.Tensor) -> torch.Tensor:
        """Huber IRLS composition-bias-resistant CP10K (invariant to MYC/stress UMI surges)."""
        tot_raw = x_nonneg.sum(dim=-1, keepdim=True).clamp(min=1.0)
        if int(self.ema_go_initialized.item()) == 0:
            return torch.log1p(x_nonneg * (1e4 / tot_raw))
        bg_m = self.m_bg_genes.to(device=x_nonneg.device, dtype=x_nonneg.dtype).unsqueeze(0)
        p_bg = self.ema_bg_rate.detach().to(device=x_nonneg.device, dtype=x_nonneg.dtype).unsqueeze(0)
        bg_sh = self.ema_bg_share.detach().clamp(min=0.10, max=1.0).to(
            device=x_nonneg.device, dtype=x_nonneg.dtype
        )
        x_bg = x_nonneg * bg_m
        s_hat = x_bg.sum(dim=-1, keepdim=True).clamp(min=1.0)
        for _ in range(3):
            mu_bg = s_hat * p_bg
            sig_bg = torch.sqrt(mu_bg + 1.0)
            res_bg = (x_bg - mu_bg) / sig_bg
            w_bg = bg_m / torch.sqrt(1.0 + (res_bg / 2.0).pow(2))
            num_s = (w_bg * x_bg).sum(dim=-1, keepdim=True)
            den_s = (w_bg * p_bg).sum(dim=-1, keepdim=True).clamp(min=1e-6)
            s_hat = (num_s / den_s).clamp(min=1.0)
        lib_rob = (s_hat / bg_sh).clamp(min=1.0)
        return torch.log1p(x_nonneg * (1e4 / lib_rob))

    @staticmethod
    def _make_disjoint_split_halves(M_path: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        union_idx = torch.where(M_path.sum(dim=0) > 0)[0]
        M_half_a = torch.zeros_like(M_path)
        M_half_b = torch.zeros_like(M_path)
        if union_idx.numel() >= 2:
            M_half_a[:, union_idx[0::2]] = M_path[:, union_idx[0::2]]
            M_half_b[:, union_idx[1::2]] = M_path[:, union_idx[1::2]]
        else:
            M_half_a.copy_(M_path)
            M_half_b.copy_(M_path)
        return M_half_a, M_half_b

    @torch.no_grad()
    def update_empirical_go_ema(
        self,
        x_raw: torch.Tensor,
        initialize: bool = False,
        batch_offset: Optional[torch.Tensor] = None,
    ) -> None:
        """Updates persistent GO split-half reliability and quantile buffers (called ONLY in Stage B / loss())."""
        if x_raw.shape[0] < 8:
            return
        x_nonneg = torch.clamp(x_raw.float(), min=0.0)
        tot_counts = x_nonneg.sum(dim=-1, keepdim=True).clamp(min=1.0)

        do_init = bool(initialize) or (int(self.ema_go_initialized.item()) == 0)
        bg_m = self.m_bg_genes.to(device=x_nonneg.device, dtype=torch.float32)
        bg_sum_g = (x_nonneg * bg_m.unsqueeze(0)).sum(dim=0) + 1e-4 * bg_m
        bg_rate_b = bg_sum_g / bg_sum_g.sum().clamp(min=1e-8)
        bg_share_b = ((x_nonneg * bg_m.unsqueeze(0)).sum() / x_nonneg.sum().clamp(min=1.0)).clamp(min=0.10, max=1.0)
        for buf, val in [(self.ema_bg_rate, bg_rate_b), (self.ema_bg_share, bg_share_b)]:
            buf.copy_(val.to(buf.device)) if do_init else buf.mul_(0.95).add_(0.05 * val.to(buf.device))
        if do_init:
            self.ema_go_initialized.fill_(1)

        x_cp10k = self.compute_robust_cp10k(x_nonneg)
        if batch_offset is not None:
            x_cp10k = x_cp10k - batch_offset.to(device=x_cp10k.device, dtype=x_cp10k.dtype)

        M = self.pathway_mask.to(device=x_cp10k.device, dtype=torch.float32)
        s_f = torch.matmul(x_cp10k, M.t()) / M.sum(dim=1, keepdim=True).clamp(min=1.0).t()
        M_a = self.pathway_mask_half_a.to(device=x_cp10k.device, dtype=torch.float32)
        M_b = self.pathway_mask_half_b.to(device=x_cp10k.device, dtype=torch.float32)
        s_a = torch.matmul(x_cp10k, M_a.t()) / M_a.sum(dim=1, keepdim=True).clamp(min=1.0).t()
        s_b = torch.matmul(x_cp10k, M_b.t()) / M_b.sum(dim=1, keepdim=True).clamp(min=1.0).t()

        ll = torch.log(tot_counts)
        ll_z = (ll - ll.mean()) / (ll.std(unbiased=False) + 1e-6)
        B_lib = torch.cat([torch.ones_like(ll_z), ll_z, ll_z.pow(2)], dim=1)
        gram = torch.matmul(B_lib.t(), B_lib) + 1e-4 * torch.eye(3, device=B_lib.device, dtype=torch.float32)
        _res_quad = lambda Y: Y - torch.matmul(B_lib, torch.linalg.solve(gram, torch.matmul(B_lib.t(), Y)))
        r_a, r_b, r_f = _res_quad(s_a), _res_quad(s_b), _res_quad(s_f)

        r_ac = r_a - r_a.mean(dim=0, keepdim=True)
        r_bc = r_b - r_b.mean(dim=0, keepdim=True)
        valid_ab = (M_a.sum(dim=1) >= 1.0) & (M_b.sum(dim=1) >= 1.0)
        corr_num = (r_ac * r_bc).mean(dim=0)
        corr_den = torch.sqrt(r_ac.pow(2).mean(dim=0) * r_bc.pow(2).mean(dim=0) + 1e-10)
        se_null = 3.0 / math.sqrt(max(int(x_cp10k.shape[0]) - 4, 28))
        corrs = torch.clamp(corr_num / corr_den - se_null, min=0.0, max=1.0)
        if bool(valid_ab.any()):
            r_split_b = torch.sqrt(corrs[valid_ab].pow(2).mean())
        else:
            r_split_b = torch.tensor(0.0, device=s_f.device, dtype=torch.float32)

        k_half = max(self.n_pathways // 2, 1)
        load_r = r_f.mean(dim=-1)
        sd_r = r_f[:, :k_half].mean(dim=-1) - r_f[:, k_half:].mean(dim=-1)
        m_g1 = load_r <= torch.quantile(load_r, 0.15)
        m_s = sd_r >= torch.quantile(sd_r, 0.85)
        m_m = (-sd_r) >= torch.quantile(-sd_r, 0.85)
        p_g1 = r_f[m_g1].mean(dim=0) if bool(m_g1.any()) else r_f.mean(dim=0)
        p_s = r_f[m_s].mean(dim=0) if bool(m_s.any()) else r_f.mean(dim=0)
        p_m = r_f[m_m].mean(dim=0) if bool(m_m.any()) else r_f.mean(dim=0)
        mu_r = (p_g1 + p_s + p_m) / 3.0
        sig_res_b = torch.sqrt(
            (((p_g1 - mu_r).pow(2) + (p_s - mu_r).pow(2) + (p_m - mu_r).pow(2)) / 3.0).sum()
            + 1e-10
        )

        q05_b, q95_b = torch.quantile(s_f, 0.05, dim=0), torch.quantile(s_f, 0.95, dim=0)
        _, load_b_col, _, rho_pw_col, both_h_b = self._pathway_load_diff_rho(s_f, q05_b, q95_b)
        load_b, rho_pw = load_b_col.squeeze(-1), rho_pw_col.squeeze(-1)
        t_pw, f_pw, lo_i, val_i, hi_i = self._kde_valley_scan(rho_pw, 0.08, 0.04, 65)
        f_lo, f_hi, f_val = float(f_pw[lo_i].item()), float(f_pw[hi_i].item()), float(f_pw[val_i].item())
        has_valley = both_h_b and (lo_i < val_i < hi_i) and (f_lo >= 0.25 * f_hi) and (f_hi >= 0.04 * f_lo) and (f_val <= 0.88 * min(f_lo, f_hi))

        m_u = (M.sum(dim=0) > 0).to(dtype=torch.float32)
        vg = x_cp10k.var(dim=0, unbiased=False) * m_u
        w_u_b = (vg + 1e-5 * m_u) / (vg + 1e-5 * m_u).sum().clamp(min=1e-6)
        s_u = torch.matmul(x_cp10k, w_u_b)
        q05_u = torch.quantile(s_u, 0.05)
        sp_u = torch.clamp(torch.quantile(s_u, 0.95) - q05_u, min=0.25)
        rho_u_b = (s_u - q05_u) / sp_u
        s_g0_b = torch.clamp(0.014 * torch.clamp(torch.quantile(rho_u_b, 0.90), min=0.25), min=0.010)
        if has_valley:
            t_u, f_u, lo_u, _, hi_u = self._kde_valley_scan(rho_u_b, 0.065, 0.035, 129)
            sl_t, sl_f = (t_u[lo_u : hi_u + 1], f_u[lo_u : hi_u + 1]) if lo_u < hi_u else (t_pw[val_i : val_i + 1], f_pw[val_i : val_i + 1])
            w_sm = torch.softmax(-(sl_f - sl_f.min()) / (0.05 * sl_f.min().clamp(min=1e-4)), dim=0)
            tau_g0_b = (w_sm * sl_t).sum() - 4.65 * s_g0_b
        else:
            tau_g0_b = rho_u_b.new_tensor(-10.0)
        cyc_sel = rho_u_b > tau_g0_b
        load_pool = load_b[cyc_sel] if int(cyc_sel.sum().item()) >= 16 else load_b
        c_piv_b = 0.5 * (torch.quantile(load_pool, 0.15) + torch.quantile(load_pool, 0.85))
        c_raw = self._split_half_contrast_2d(s_a - s_b)
        g0_pool = c_raw[~cyc_sel] if int((~cyc_sel).sum().item()) >= 16 else c_raw
        c_mu_b = g0_pool.mean(dim=0)
        gc = (g0_pool - c_mu_b).to(torch.float64)
        ev_c, vec_c = torch.linalg.eigh(torch.matmul(gc.t(), gc) / float(max(gc.shape[0], 1)) + 1e-4 * torch.eye(2, device=gc.device, dtype=torch.float64))
        c_wh_b = torch.matmul(vec_c * ev_c.clamp(min=1e-4).rsqrt().unsqueeze(0), vec_c.t()).to(torch.float32)

        base_pairs = [(self.ema_r_split, r_split_b), (self.ema_sig_res, sig_res_b), (self.ema_q05, q05_b), (self.ema_q95, q95_b)]
        g0_pairs = [(self.ema_c_piv, c_piv_b), (self.ema_tau_g0, tau_g0_b), (self.ema_s_g0, s_g0_b), (self.ema_cyc_w, w_u_b), (self.ema_u_span, torch.stack([q05_u, sp_u])), (self.ema_core_mu, c_mu_b), (self.ema_core_whiten, c_wh_b)]
        for buf, val in (base_pairs + g0_pairs if do_init else base_pairs + (g0_pairs if x_raw.shape[0] >= 128 else [])):
            v_dev = val.to(buf.device)
            buf.copy_(v_dev) if do_init else buf.mul_(0.95).add_(0.05 * v_dev)
        if do_init:
            self.ema_go_initialized.fill_(1)

    @staticmethod
    def _kde_valley_scan(rho: torch.Tensor, bw_fac: float, bw_min: float, n_pts: int) -> Tuple[torch.Tensor, torch.Tensor, int, int, int]:
        q90 = torch.clamp(torch.quantile(rho, 0.90), min=0.25)
        t = torch.linspace(0.04, 0.88, n_pts, device=rho.device, dtype=rho.dtype) * q90
        f = torch.exp(-0.5 * ((rho.unsqueeze(1) - t.unsqueeze(0)) / torch.clamp(bw_fac * q90, min=bw_min)).pow(2)).mean(dim=0)
        lo_i = int(torch.where(t <= 0.38 * q90, f, f.new_full(f.shape, -1.0)).argmax().item())
        hi_i = int(torch.where(t >= 0.50 * q90, f, f.new_full(f.shape, -1.0)).argmax().item())
        val_i = lo_i + int(f[lo_i : hi_i + 1].argmin().item()) if lo_i < hi_i else lo_i
        return t, f, lo_i, val_i, hi_i

    @staticmethod
    def _split_half_contrast_2d(d_ab: torch.Tensor) -> torch.Tensor:
        if d_ab.shape[1] < 3:
            return d_ab.new_zeros((d_ab.shape[0], 2))
        k3 = max(d_ab.shape[1] // 3, 1)
        c1 = d_ab[:, 0::2].sum(dim=-1) - d_ab[:, 1::2].sum(dim=-1)
        c2 = d_ab[:, :k3].sum(dim=-1) + d_ab[:, -k3:].sum(dim=-1) - 2.0 * d_ab[:, k3 : 2 * k3].sum(dim=-1)
        return torch.stack([c1, c2], dim=-1)

    def _g0_gate_and_disk(
        self, x_cp10k: torch.Tensor, g_gate: torch.Tensor, both_h: bool
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if not (both_h and int(self.ema_go_initialized.item()) > 0):
            return x_cp10k.new_ones((x_cp10k.shape[0], 1)), x_cp10k.new_zeros((x_cp10k.shape[0], 2))
        w_u = self.ema_cyc_w.to(device=x_cp10k.device, dtype=x_cp10k.dtype)
        u_sp = self.ema_u_span.to(device=x_cp10k.device, dtype=x_cp10k.dtype)
        rho_u = ((torch.matmul(x_cp10k, w_u) - u_sp[0]) / u_sp[1].clamp(min=0.25)).unsqueeze(-1)
        tau_g0 = self.ema_tau_g0.to(device=x_cp10k.device, dtype=x_cp10k.dtype)
        s_g0 = self.ema_s_g0.to(device=x_cp10k.device, dtype=x_cp10k.dtype).clamp(min=0.010)
        g_act = torch.sigmoid((rho_u - tau_g0) / s_g0)
        M_a = self.pathway_mask_half_a.to(device=x_cp10k.device, dtype=x_cp10k.dtype)
        M_b = self.pathway_mask_half_b.to(device=x_cp10k.device, dtype=x_cp10k.dtype)
        s_a = torch.matmul(x_cp10k, M_a.t()) / M_a.sum(dim=1, keepdim=True).clamp(min=1.0).t()
        s_b = torch.matmul(x_cp10k, M_b.t()) / M_b.sum(dim=1, keepdim=True).clamp(min=1.0).t()
        z_core = torch.matmul(
            self._split_half_contrast_2d(s_a - s_b) - self.ema_core_mu.to(device=x_cp10k.device, dtype=x_cp10k.dtype),
            self.ema_core_whiten.to(device=x_cp10k.device, dtype=x_cp10k.dtype),
        )
        r_z = torch.sqrt(z_core.pow(2).sum(dim=-1, keepdim=True) + 1e-6)
        c_disk = (0.085 * g_gate * (1.0 - g_act.pow(2)) * torch.tanh(r_z / math.sqrt(2.0))) * (z_core / r_z)
        return g_act, c_disk

    def _pathway_load_diff_rho(
        self, s_f: torch.Tensor, q05: torch.Tensor, q95: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, bool]:
        act_p = (self.pathway_mask.sum(dim=1) > 0.5).to(device=s_f.device)
        kh = max(self.n_pathways // 2, 1)
        m_end = -1 if (self.n_pathways >= 6 and bool(act_p[kh:-1].any())) else None
        both_h = bool(act_p[:kh].any()) and bool(act_p[kh:m_end].any())
        raw_sp = torch.clamp(q95 - q05, min=0.05)
        d_max = torch.clamp(raw_sp[act_p].max() if bool(act_p.any()) else raw_sp.max(), min=0.75)
        span = torch.clamp(raw_sp, min=0.85 * d_max)
        a = (s_f - q05.unsqueeze(0)) / span.unsqueeze(0)
        if both_h:
            a_s = a[:, :kh][:, act_p[:kh]].mean(dim=-1, keepdim=True)
            a_m = a[:, kh:m_end][:, act_p[kh:m_end]].mean(dim=-1, keepdim=True)
        else:
            a_s = a[:, :kh].mean(dim=-1, keepdim=True)
            a_m = a[:, kh:].mean(dim=-1, keepdim=True)
        load = 0.5 * (a_s + a_m)
        diff_ms = a_m - a_s
        rho_cyc = 0.5 * (a_s + a_m + torch.sqrt(diff_ms.pow(2) + 1e-3))
        return a, load, diff_ms, rho_cyc, both_h

    def compute_empirical_go_targets(
        self, x_cp10k: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pure-functional evaluation of GO pathway coordinates & quiescent-origin annular ribbon."""
        M = self.pathway_mask.to(device=x_cp10k.device, dtype=x_cp10k.dtype)
        s_full = torch.matmul(x_cp10k, M.t()) / M.sum(dim=1, keepdim=True).clamp(min=1.0).t()
        r_sp = self.ema_r_split.to(device=s_full.device, dtype=s_full.dtype)
        s_rs = self.ema_sig_res.to(device=s_full.device, dtype=s_full.dtype)
        gamma_gate = (r_sp.pow(4) / (r_sp.pow(4) + (self.split_r_gate_tau ** 4))) * (
            s_rs.pow(4) / (s_rs.pow(4) + (self.sig_res_gate_tau ** 4))
        )
        q05 = self.ema_q05.to(device=s_full.device, dtype=s_full.dtype)
        q95 = self.ema_q95.to(device=s_full.device, dtype=s_full.dtype)
        c_piv = self.ema_c_piv.to(device=s_full.device, dtype=s_full.dtype)
        a, load, diff_ms, _, both_h = self._pathway_load_diff_rho(s_full, q05, q95)
        g_act, c_disk = self._g0_gate_and_disk(x_cp10k, gamma_gate, both_h)
        g_ring = gamma_gate * g_act.pow(2)
        p2 = torch.cat([1.60 * (load - c_piv), diff_ms], dim=-1)
        rho_p = torch.sqrt(p2.pow(2).sum(dim=-1, keepdim=True) + 1e-4)
        u_ribbon_2d = (g_ring * (0.78 + 0.16 * torch.tanh(rho_p / 0.35))) * (p2 / rho_p) + c_disk
        emp_go_6d = gamma_gate * (a - 0.5)
        return emp_go_6d, u_ribbon_2d, gamma_gate

    def forward(
        self,
        x_cp10k_cyc: torch.Tensor,
        emp_ribbon_2d: Optional[torch.Tensor] = None,
        cycle_rel_gate: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mask_exp = self.expanded_input_mask.to(device=x_cp10k_cyc.device, dtype=x_cp10k_cyc.dtype)
        masked_w = self.pathway_linear.weight * mask_exp
        h_flat = F.linear(x_cp10k_cyc, masked_w, None)
        h_path = h_flat.view(x_cp10k_cyc.shape[0], self.n_pathways, self.n_hidden_per_pathway)
        h_path = self.pathway_act(self.pathway_norm(h_path))

        u_cycle_go_enc = (h_path * self.pathway_score_weight.unsqueeze(0)).sum(dim=-1) + self.pathway_score_bias.unsqueeze(0)

        if self.direct_pathway_latent:
            q_m = (h_path * self.direct_mean_weight.unsqueeze(0)).sum(dim=-1) + self.direct_mean_bias.unsqueeze(0)
            lv = (h_path * self.direct_var_weight.unsqueeze(0)).sum(dim=-1) + self.direct_var_bias.unsqueeze(0)
            q_v = F.softplus(lv) + self.var_eps
        else:
            h_loop = self.loop_fc(h_path.reshape(x_cp10k_cyc.shape[0], -1))
            raw_m = self.mean_encoder(h_loop)
            q_v = F.softplus(self.var_encoder(h_loop)) + self.var_eps
            if self.n_output == 3:
                if emp_ribbon_2d is None or cycle_rel_gate is None:
                    _, emp_ribbon_2d, cycle_rel_gate = self.compute_empirical_go_targets(x_cp10k_cyc)
                g_gate = torch.clamp(cycle_rel_gate.to(device=raw_m.device, dtype=raw_m.dtype), min=0.0, max=1.0)
                act_p = self.pathway_mask.sum(dim=1) > 0.5
                kh = max(self.n_pathways // 2, 1)
                both_h = bool(act_p[:kh].any()) and bool(act_p[kh:].any())
                g_act, c_disk = self._g0_gate_and_disk(x_cp10k_cyc, g_gate, both_h)
                g_ring = g_gate * g_act.pow(2)
                rib_ring = emp_ribbon_2d.to(device=raw_m.device, dtype=raw_m.dtype) - c_disk
                w_dir = rib_ring + (0.30 * g_ring) * torch.tanh(raw_m[:, :2])
                u_w = w_dir / torch.sqrt(w_dir.pow(2).sum(dim=-1, keepdim=True) + 1e-8)
                raw_rad = torch.sqrt(raw_m[:, :2].pow(2).sum(dim=-1, keepdim=True) + 1e-6)
                r_ann = g_ring * (0.76 + 0.20 * torch.sigmoid(raw_rad - 0.5))
                q_m_xy = r_ann * u_w + c_disk.detach()
                q_m_z = (0.03 * g_ring) * torch.tanh(raw_m[:, 2:3])
                q_m = torch.cat([q_m_xy, q_m_z], dim=-1)
            else:
                q_m = raw_m

        if self.training:
            u_sample = q_m + torch.sqrt(q_v) * torch.randn_like(q_m)
        else:
            u_sample = q_m
        return q_m, q_v, u_sample, u_cycle_go_enc


class StandardCycleEncoder(nn.Module):
    """Fallback LayerNorm + GELU cycle encoder when pathway_mask is None."""

    def __init__(self, n_input: int, n_output: int = 3, n_hidden: int = 128, var_eps: float = 1e-4):
        super().__init__()
        self.var_eps = float(var_eps)
        self.net = nn.Sequential(
            nn.Linear(int(n_input), int(n_hidden)),
            nn.LayerNorm(int(n_hidden)),
            nn.GELU(),
            nn.Linear(int(n_hidden), int(n_hidden)),
            nn.LayerNorm(int(n_hidden)),
            nn.GELU(),
        )
        self.mean_encoder = nn.Linear(int(n_hidden), int(n_output))
        self.var_encoder = nn.Linear(int(n_hidden), int(n_output))
        nn.init.constant_(self.var_encoder.bias, -2.0)

    def forward(
        self, x_cp10k_cyc: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        h = self.net(x_cp10k_cyc)
        raw_m = self.mean_encoder(h)
        if raw_m.shape[-1] == 3:
            xy = raw_m[:, :2]
            q_m_xy = 2.0 * xy / torch.sqrt(4.0 + xy.pow(2).sum(dim=-1, keepdim=True))
            q_m_z = 0.03 * torch.tanh(raw_m[:, 2:3])
            q_m = torch.cat([q_m_xy, q_m_z], dim=-1)
        else:
            q_m = raw_m
        q_v = F.softplus(self.var_encoder(h)) + self.var_eps
        u_sample = q_m + torch.sqrt(q_v) * torch.randn_like(q_m) if self.training else q_m
        return q_m, q_v, u_sample, None


# ==========================================
# Basal State Encoder (u_act in R^{D_act}, zero-padded to u_state in R^{D_state})
# ==========================================
class BasalStateEncoder(nn.Module):
    """Strictly sample_idx-free LayerNorm + GELU encoder for endogenous cell state u_act."""

    def __init__(
        self,
        n_genes: int,
        n_cycle_shield: int = 0,
        n_latent_act: int = 10,
        n_latent_state: int = 30,
        n_hidden: int = 128,
        var_eps: float = 1e-4,
        n_batch_cov: int = 0,
    ):
        super().__init__()
        self.n_genes = int(n_genes)
        self.n_cycle_shield = 0
        self.n_latent_act = int(n_latent_act)
        self.n_latent_state = int(n_latent_state)
        self.n_latent_orth = int(self.n_latent_state - self.n_latent_act)
        self.n_batch_cov = int(max(n_batch_cov, 0))
        self.var_eps = float(var_eps)

        in_dim = self.n_genes + self.n_batch_cov
        self.net = nn.Sequential(
            nn.Linear(in_dim, int(n_hidden)),
            nn.LayerNorm(int(n_hidden)),
            nn.GELU(),
            nn.Linear(int(n_hidden), int(n_hidden)),
            nn.LayerNorm(int(n_hidden)),
            nn.GELU(),
        )
        if self.n_batch_cov > 0:
            with torch.no_grad():
                self.net[0].weight[:, -self.n_batch_cov :].zero_()
        self.mean_head = nn.Linear(int(n_hidden), self.n_latent_act)
        self.var_head = nn.Linear(int(n_hidden), self.n_latent_act)
        nn.init.constant_(self.var_head.bias, -2.0)

    def forward(
        self,
        x_cp10k_state: torch.Tensor,
        c_cycle: Optional[torch.Tensor] = None,
        b_cov: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.n_batch_cov > 0:
            if b_cov is None:
                b_cov = x_cp10k_state.new_zeros((x_cp10k_state.shape[0], self.n_batch_cov))
            inp = torch.cat([x_cp10k_state, b_cov], dim=-1)
        else:
            inp = x_cp10k_state
        h = self.net(inp)
        q_m_act = self.mean_head(h)
        q_v_act = F.softplus(self.var_head(h)) + self.var_eps
        if self.training:
            u_act_sample = q_m_act + torch.sqrt(q_v_act) * torch.randn_like(q_m_act)
        else:
            u_act_sample = q_m_act
        return q_m_act, q_v_act, u_act_sample


# ==========================================
# Pure Parametric Lie-Group & Stiefel FiLM Perturbation Encoders
# ==========================================
class CyclePerturbationResponseEncoder(nn.Module):
    """Orientation-preserving 6D Lie-group FiLM pushforward on u_cycle (det J > 0 everywhere)."""

    def __init__(self, n_samples: int, n_latent_cycle: int, is_control_sample: torch.Tensor):
        super().__init__()
        self.n_samples = int(max(n_samples, 1))
        self.n_latent_cycle = int(n_latent_cycle)
        ctrl = torch.as_tensor(is_control_sample, dtype=torch.float32).reshape(-1)
        self.register_buffer("is_control_sample", ctrl, persistent=True)
        self.param_dim = 6 if self.n_latent_cycle == 3 else 2 * self.n_latent_cycle
        self.xi_cycle_table = nn.Parameter(torch.zeros(self.n_samples, self.param_dim))

    def forward(
        self,
        u_cycle: torch.Tensor,
        sample_idx: torch.Tensor,
        cycle_rel_gate: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        m_trt = (1.0 - self.is_control_sample[sample_idx]).unsqueeze(-1).to(dtype=u_cycle.dtype)
        if cycle_rel_gate is not None:
            g_gate = torch.clamp(
                cycle_rel_gate.to(device=u_cycle.device, dtype=u_cycle.dtype), min=0.0, max=1.0
            )
            m_trt = m_trt * g_gate
        xi = self.xi_cycle_table[sample_idx].to(dtype=u_cycle.dtype)
        if self.n_latent_cycle == 3:
            a_safe = _soft_box_bound(xi[:, 0:1], -3.0, 3.0)
            b_ang = xi[:, 1:2]
            gz_safe = _soft_box_bound(xi[:, 2:3], -3.0, 3.0)
            tx, ty, tz = xi[:, 3:4], xi[:, 4:5], xi[:, 5:6]

            scale_xy = torch.exp(m_trt * a_safe)
            theta = m_trt * b_ang
            cos_t = torch.cos(theta)
            sin_t = torch.sin(theta)
            ux = u_cycle[:, 0:1]
            uy = u_cycle[:, 1:2]
            uz = u_cycle[:, 2:3]
            zx = scale_xy * (cos_t * ux - sin_t * uy) + m_trt * tx
            zy = scale_xy * (sin_t * ux + cos_t * uy) + m_trt * ty
            zz = torch.exp(m_trt * gz_safe) * uz + m_trt * (0.03 * tz)
            return torch.cat([zx, zy, zz], dim=-1)

        d = self.n_latent_cycle
        g_safe = _soft_box_bound(xi[:, :d], -3.0, 3.0)
        t_vec = xi[:, d:]
        return torch.exp(m_trt * g_safe) * u_cycle + m_trt * t_vec


class StatePerturbationResponseEncoder(nn.Module):
    """Pure parametric sample_idx FiLM table on R^{D_state} = A_{D_act} (+) A_{D_perp}^perp."""

    def __init__(
        self,
        n_samples: int,
        n_latent_state: int = 30,
        n_latent_act: int = 10,
        rank_gamma_orth: int = 4,
        is_control_sample: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.n_samples = int(max(n_samples, 1))
        self.n_latent_state = int(n_latent_state)
        self.n_latent_act = int(n_latent_act)
        self.n_latent_orth = int(self.n_latent_state - self.n_latent_act)
        if self.n_latent_orth < 1:
            raise ValueError(
                f"n_latent_state ({self.n_latent_state}) must exceed n_latent_act ({self.n_latent_act})."
            )
        self.rank_gamma_orth = int(min(max(rank_gamma_orth, 1), self.n_latent_act, self.n_latent_orth))

        if is_control_sample is None:
            ctrl = torch.zeros(self.n_samples, dtype=torch.float32)
        else:
            ctrl = torch.as_tensor(is_control_sample, dtype=torch.float32).reshape(-1)
        self.register_buffer("is_control_sample", ctrl, persistent=True)
        self.register_buffer(
            "u_act_center", torch.zeros(self.n_latent_act, dtype=torch.float32), persistent=True
        )
        self.register_buffer("u_act_reliability", torch.ones(self.n_latent_act, dtype=torch.float32), persistent=True)
        self.register_buffer("eb_active_orth", torch.ones(self.n_latent_orth, dtype=torch.float32), persistent=True)

        self.alpha_orth_table = nn.Parameter(torch.zeros(self.n_samples, self.n_latent_orth))
        self.alpha_act_table = nn.Parameter(torch.zeros(self.n_samples, self.n_latent_act))
        self.gamma_act_table = nn.Parameter(torch.zeros(self.n_samples, self.n_latent_act))

        # Non-control saddle-breaking N(0, 1e-6) initialization (std = 1e-3) so U = V = 0 is never a dead saddle
        gen = torch.Generator(device="cpu")
        gen.manual_seed(20260502)
        u_init = torch.randn(
            (self.n_samples, self.n_latent_orth, self.rank_gamma_orth),
            generator=gen,
            dtype=torch.float32,
        ) * 1e-3
        v_init = torch.randn(
            (self.n_samples, self.n_latent_act, self.rank_gamma_orth),
            generator=gen,
            dtype=torch.float32,
        ) * 1e-3
        non_ctrl_mask = (1.0 - ctrl).view(self.n_samples, 1, 1)
        self.gamma_orth_u = nn.Parameter(u_init * non_ctrl_mask)
        self.gamma_orth_v = nn.Parameter(v_init * non_ctrl_mask)

    def forward(
        self, u_act: torch.Tensor, sample_idx: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        m_trt = (1.0 - self.is_control_sample[sample_idx]).unsqueeze(-1).to(dtype=u_act.dtype)
        r_u = self.u_act_reliability.detach().clone().to(device=u_act.device, dtype=u_act.dtype).unsqueeze(0)
        gamma_safe = r_u * _soft_box_bound(
            self.gamma_act_table[sample_idx].to(dtype=u_act.dtype), -3.0, 3.0
        )
        alpha_act = r_u * self.alpha_act_table[sample_idx].to(dtype=u_act.dtype)
        z_act = torch.exp(m_trt * gamma_safe) * u_act + m_trt * alpha_act

        m_eb = self.eb_active_orth.detach().to(device=u_act.device, dtype=u_act.dtype).unsqueeze(0)
        alpha_orth = m_eb * self.alpha_orth_table[sample_idx].to(dtype=u_act.dtype)
        u_fac = self.gamma_orth_u[sample_idx].to(dtype=u_act.dtype)
        v_fac = self.gamma_orth_v[sample_idx].to(dtype=u_act.dtype)
        u_cent = u_act.detach() - self.u_act_center.detach().clone().to(device=u_act.device, dtype=u_act.dtype).unsqueeze(0)
        v_proj = torch.einsum("bdr,bd->br", v_fac, u_cent)
        cross_orth = m_eb * torch.einsum("bpr,br->bp", u_fac, v_proj)
        delta_z_orth = m_trt * (alpha_orth + cross_orth)

        z_state = torch.cat([z_act, delta_z_orth], dim=-1)
        return z_state, z_act, delta_z_orth


class SplitCausalFiLMTransition(nn.Module):
    """Unified wrapper holding CyclePerturbationResponseEncoder and StatePerturbationResponseEncoder.

    Guarantees bit-exact train() == eval() across all _train_prog values (zero post-hoc warps).
    """

    def __init__(
        self,
        n_samples: int,
        n_latent_cycle: int = 3,
        n_latent_state: int = 30,
        n_latent_act: int = 10,
        rank_gamma_orth: int = 4,
        sample_counts: Optional[torch.Tensor] = None,
        is_control_sample: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.film_mode = "v050_causal_ot"
        self.n_samples = int(max(n_samples, 1))
        self.u_cycle_dim = int(n_latent_cycle)
        self.u_state_dim = int(n_latent_state)
        self.n_latent_act = int(n_latent_act)
        self.n_latent_orth = int(n_latent_state - n_latent_act)

        if is_control_sample is None:
            ctrl = torch.zeros(self.n_samples, dtype=torch.float32)
        else:
            ctrl = torch.as_tensor(is_control_sample, dtype=torch.float32).reshape(-1)
        if sample_counts is None:
            cnts = torch.ones(self.n_samples, dtype=torch.float32)
        else:
            cnts = torch.as_tensor(sample_counts, dtype=torch.float32).reshape(-1).clamp(min=1.0)

        self.register_buffer("is_control_sample", ctrl, persistent=True)
        self.register_buffer("sample_counts", cnts, persistent=True)
        # Inert diagnostic progress tracker (NEVER consulted by any forward or latent method)
        self.register_buffer("_train_prog", torch.tensor(0.0, dtype=torch.float32), persistent=True)
        self._epoch0_step0 = False

        self.cycle_film = CyclePerturbationResponseEncoder(
            n_samples=self.n_samples,
            n_latent_cycle=self.u_cycle_dim,
            is_control_sample=ctrl,
        )
        self.state_film = StatePerturbationResponseEncoder(
            n_samples=self.n_samples,
            n_latent_state=self.u_state_dim,
            n_latent_act=self.n_latent_act,
            rank_gamma_orth=rank_gamma_orth,
            is_control_sample=ctrl,
        )

    def set_kl_warmup_progress(
        self, prog: float, train_progress: Optional[float] = None
    ) -> None:
        val = float(train_progress if train_progress is not None else prog)
        self._epoch0_step0 = val == 0.0
        self._train_prog.fill_(max(0.0, min(1.0, val)))

    def normalize_state_eval(self, u_state: torch.Tensor) -> torch.Tensor:
        return u_state

    def modulate_state_eval(
        self, u_state: torch.Tensor, sample_idx_val: Union[int, torch.Tensor]
    ) -> torch.Tensor:
        if isinstance(sample_idx_val, int):
            s_idx = torch.full(
                (u_state.shape[0],),
                int(sample_idx_val),
                dtype=torch.long,
                device=u_state.device,
            )
        else:
            s_idx = sample_idx_val.long().view(-1).to(u_state.device)
            if s_idx.numel() == 1 and u_state.shape[0] > 1:
                s_idx = s_idx.expand(u_state.shape[0])
        u_act = u_state[:, : self.n_latent_act]
        z_state, _, _ = self.state_film(u_act, s_idx)
        return z_state


# ==========================================
# Control-Centered Globe OOD Residual Encoder (v0.5.1)
# ==========================================
class OODResidualEncoder(nn.Module):
    """Sample_idx-free OOD encoder with R_{0.99,ctrl} envelope, direct Polar-Stiefel subspace,
    is_treated control locking, & decoupled O(1) latent globe vs. linear Stage-2 logit decoding.

    Projects detached gene-space NB score residuals on Q^c directly onto an orthonormal
    D_ood-dimensional subspace W_proj = (W_in W_in^T)^{-1/2} W_in (W_proj W_proj^T = I_{D_ood}),
    standardizes each channel by persistent control RMS u_ctrl_std so E_ctrl[z_d^2] = 1, and maps:
      - Unstressed / control cells onto a detached smooth bounded isotropic core ball
        r_core = core_radius * tanh(r_z / sqrt(D_ood)) along unit direction u_dir = z_ood / r_z,
        avoiding the degenerate Dirac point-mass at 0 while guaranteeing q_m_ood(0) === 0,
        exact odd symmetry q_m_ood(-r) === -q_m_ood(r), and identically zero control gradient on W_in;
      - Treated cells exceeding R_{0.99,ctrl} + 2*tau_r smoothly via a 4th-power Student-t_4 hinge
        onto a bounded O(1) asinh latent shell dr_rim_lat * u_dir (for globe UMAP geometry) and an
        unconstrained linear excess amplitude dr_dec * u_dir (for Stage-2 conditional NB logits).
    """

    def __init__(
        self,
        n_genes: int,
        n_latent_ood: int = 8,
        ood_quarantine_mask: Optional[torch.Tensor] = None,
        n_hidden: int = 64,
        df_ood: float = 4.0,
        core_radius: float = 0.25,
        ctrl_buf_size: int = 512,
        var_eps: float = 1e-4,
    ):
        super().__init__()
        self.n_genes = int(n_genes)
        self.n_latent_ood = int(n_latent_ood)
        d_ood_eff = max(self.n_latent_ood, 1)
        self.n_hidden = int(max(n_hidden, d_ood_eff))
        self.df_ood = float(df_ood)
        self.core_radius = float(core_radius)
        self.ctrl_buf_size = int(max(ctrl_buf_size, 64))
        self.var_eps = float(var_eps)

        # Student-t_{df_ood} Pareto regular-variation ratio R_{0.99}/R_{0.98} = (0.02/0.01)^{1/df_ood}
        wh_c = 2.0 / (9.0 * float(d_ood_eff))
        q99_chi = math.sqrt(float(d_ood_eff)) * ((1.0 - wh_c + 2.3263479 * math.sqrt(wh_c)) ** 1.5)
        self.chi_99_over_98 = float((0.02 / 0.01) ** (1.0 / max(self.df_ood, 1.0)))

        if ood_quarantine_mask is None:
            m_ood = torch.ones(self.n_genes, dtype=torch.float32)
        else:
            m_ood = 1.0 - torch.as_tensor(ood_quarantine_mask, dtype=torch.float32).reshape(-1)
        self.register_buffer("m_ood", m_ood, persistent=True)
        self.register_buffer(
            "u_ctrl_std", torch.ones(d_ood_eff, dtype=torch.float32), persistent=True
        )
        self.register_buffer(
            "r99_ctrl", torch.tensor(float(q99_chi), dtype=torch.float32), persistent=True
        )
        self.register_buffer(
            "u_ood_ctrl_buf",
            torch.zeros((self.ctrl_buf_size, d_ood_eff), dtype=torch.float32),
            persistent=True,
        )
        self.register_buffer(
            "u_ood_buf_ptr", torch.tensor(0, dtype=torch.long), persistent=True
        )
        self.register_buffer(
            "u_ood_buf_count", torch.tensor(0, dtype=torch.long), persistent=True
        )

        # Direct (D_ood, G) Polar-Stiefel projection + bounded O(1) latent gain + linear decode gain
        self.mean_in = nn.Linear(self.n_genes, d_ood_eff, bias=False)
        self.mean_gain = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.decode_gain = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))
        with torch.no_grad():
            self.mean_in.weight.mul_(m_ood.unsqueeze(0))

        # Positive variance branch anchored at q_v_ood(0) = 1.0 (Student-t_4 prior baseline)
        self.var_in = nn.Linear(self.n_genes, self.n_hidden, bias=True)
        self.var_ln = nn.LayerNorm(self.n_hidden)
        self.var_out = nn.Linear(self.n_hidden, d_ood_eff, bias=True)
        with torch.no_grad():
            self.var_in.weight.mul_(m_ood.unsqueeze(0))
            nn.init.zeros_(self.var_out.weight)
            nn.init.constant_(self.var_out.bias, math.log(math.expm1(1.0 - self.var_eps)))

    def get_latent_gain(self) -> torch.Tensor:
        """Smoothly bounded O(1) radial Student-t_4 latent gain in (0.50, 0.85) subset [0.50, 1.35]."""
        return torch.exp(
            _soft_box_bound(self.mean_gain, math.log(0.50), math.log(0.85))
        )

    def get_decode_gain(self) -> torch.Tensor:
        """Unconstrained positive linear Stage-2 logit decoding gain decoupled from bounded latent globe radius."""
        return self.get_latent_gain() * (0.50 + F.softplus(self.decode_gain))

    def _project_orth_subspace(self, r_masked: torch.Tensor, m_od: torch.Tensor) -> torch.Tensor:
        w_in_64 = (self.mean_in.weight * m_od.unsqueeze(0)).to(torch.float64)
        w_proj_orth = (
            SafeSymInvSqrt.apply(w_in_64 @ w_in_64.transpose(0, 1), 1e-12) @ w_in_64
        ).to(dtype=r_masked.dtype)
        return F.linear(r_masked, w_proj_orth)

    @torch.no_grad()
    def compute_preact_rms(self, r_gene: torch.Tensor) -> torch.Tensor:
        """Computes per-coordinate RMS of D_ood orthonormal pre-activations u_ood on control cells."""
        d_ood_eff = max(self.n_latent_ood, 1)
        if self.n_latent_ood <= 0 or r_gene.shape[0] == 0:
            return torch.ones(d_ood_eff, device=r_gene.device, dtype=torch.float32)
        m_od = self.m_ood.to(device=r_gene.device, dtype=r_gene.dtype)
        r_masked = r_gene * m_od.unsqueeze(0)
        u_ood = self._project_orth_subspace(r_masked, m_od)
        return torch.sqrt(u_ood.pow(2).mean(dim=0) + 1e-8).clamp(min=0.25).to(torch.float32)

    @torch.no_grad()
    def update_ctrl_envelope_ema(
        self,
        r_gene_ctrl: torch.Tensor,
        dof_scale: float = 1.0,
        rho: float = 0.05,
        initialize: bool = False,
    ) -> None:
        """Updates persistent true control RMS u_ctrl_std and finite-sample-calibrated R_{0.99,ctrl}."""
        if self.n_latent_ood <= 0 or r_gene_ctrl.shape[0] < 4:
            return
        m_od = self.m_ood.to(device=r_gene_ctrl.device, dtype=r_gene_ctrl.dtype)
        r_masked = r_gene_ctrl.detach() * m_od.unsqueeze(0)
        u_ctrl = self._project_orth_subspace(r_masked, m_od).to(
            device=self.u_ood_ctrl_buf.device, dtype=torch.float32
        )
        dof_f = max(float(dof_scale), 1.0)

        if initialize:
            std_new = torch.sqrt(u_ctrl.pow(2).mean(dim=0) + 1e-8).clamp(min=0.25)
            z_ctrl = u_ctrl / std_new.unsqueeze(0)
            rz_ctrl = torch.sqrt(z_ctrl.pow(2).sum(dim=-1) + 1e-12)
            r99_est = (
                float(torch.quantile(rz_ctrl, 0.98).item()) * self.chi_99_over_98 * dof_f
            )
            self.u_ctrl_std.copy_(std_new.to(device=self.u_ctrl_std.device, dtype=torch.float32))
            self.r99_ctrl.fill_(max(r99_est, 2.5))
            n_in = int(u_ctrl.shape[0])
            if n_in >= self.ctrl_buf_size:
                perm = torch.randperm(
                    n_in, generator=torch.Generator(device="cpu").manual_seed(20260511)
                )[: self.ctrl_buf_size].to(u_ctrl.device)
                self.u_ood_ctrl_buf.copy_(u_ctrl[perm])
                self.u_ood_buf_ptr.fill_(0)
                self.u_ood_buf_count.fill_(self.ctrl_buf_size)
            else:
                self.u_ood_ctrl_buf.zero_()
                self.u_ood_ctrl_buf[:n_in].copy_(u_ctrl)
                self.u_ood_buf_ptr.fill_(n_in % self.ctrl_buf_size)
                self.u_ood_buf_count.fill_(n_in)
            return

        n_b = int(u_ctrl.shape[0])
        b_cap = self.ctrl_buf_size
        if n_b >= b_cap:
            self.u_ood_ctrl_buf.copy_(u_ctrl[-b_cap:])
            self.u_ood_buf_ptr.fill_(0)
            self.u_ood_buf_count.fill_(b_cap)
        else:
            ptr = int(self.u_ood_buf_ptr.item())
            end_ptr = ptr + n_b
            if end_ptr <= b_cap:
                self.u_ood_ctrl_buf[ptr:end_ptr].copy_(u_ctrl)
            else:
                first = b_cap - ptr
                self.u_ood_ctrl_buf[ptr:].copy_(u_ctrl[:first])
                self.u_ood_ctrl_buf[: end_ptr - b_cap].copy_(u_ctrl[first:])
            self.u_ood_buf_ptr.fill_(end_ptr % b_cap)
            self.u_ood_buf_count.fill_(min(b_cap, int(self.u_ood_buf_count.item()) + n_b))

        n_valid = int(self.u_ood_buf_count.item())
        if n_valid < 16:
            return
        u_buf = self.u_ood_ctrl_buf[:n_valid]
        std_buf = torch.sqrt(u_buf.pow(2).mean(dim=0) + 1e-8).clamp(min=0.25)
        rho_eff = max(0.0, min(1.0, float(rho)))
        self.u_ctrl_std.mul_(1.0 - rho_eff).add_(
            rho_eff * std_buf.to(device=self.u_ctrl_std.device, dtype=torch.float32)
        )
        z_buf = u_buf / self.u_ctrl_std.to(device=u_buf.device, dtype=torch.float32).unsqueeze(0)
        rz_buf = torch.sqrt(z_buf.pow(2).sum(dim=-1) + 1e-12)
        r99_buf = max(
            float(torch.quantile(rz_buf, 0.98).item()) * self.chi_99_over_98 * dof_f,
            2.5,
        )
        self.r99_ctrl.mul_(1.0 - rho_eff).add_(rho_eff * r99_buf)

    def forward(
        self,
        r_gene: torch.Tensor,
        is_treated: Optional[torch.Tensor] = None,
        return_decode: bool = False,
        return_radius_stats: bool = False,
    ) -> Tuple[torch.Tensor, ...]:
        if self.n_latent_ood <= 0:
            z0 = r_gene.new_zeros((r_gene.shape[0], 0))
            if return_decode and return_radius_stats:
                r0 = r_gene.new_zeros((r_gene.shape[0], 1))
                r99_0 = r_gene.new_tensor(2.5 ** 2)
                return z0, z0, z0, z0, z0, z0, r0, r99_0
            if return_decode:
                return z0, z0, z0, z0, z0, z0
            if return_radius_stats:
                r0 = r_gene.new_zeros((r_gene.shape[0], 1))
                r99_0 = r_gene.new_tensor(2.5 ** 2)
                return z0, z0, z0, r0, r99_0
            return z0, z0, z0
        d_ood_eff = max(self.n_latent_ood, 1)
        m_od = self.m_ood.to(device=r_gene.device, dtype=r_gene.dtype)
        r_masked = r_gene * m_od.unsqueeze(0)

        u_ood = self._project_orth_subspace(r_masked, m_od)
        ctrl_scale = (
            self.u_ctrl_std.detach()
            .clamp(min=0.25)
            .to(device=u_ood.device, dtype=u_ood.dtype)
            .unsqueeze(0)
        )
        z_ood = u_ood / ctrl_scale
        r_z_sq = z_ood.pow(2).sum(dim=-1, keepdim=True)
        r_z = torch.sqrt(r_z_sq + 1e-12)
        u_dir = z_ood / r_z

        r99 = self.r99_ctrl.detach().clamp(min=2.5).to(device=z_ood.device, dtype=z_ood.dtype)
        r_z_sq_det = r_z_sq.detach()
        r99_sq_det = r99.pow(2).detach()
        sigma_chi = math.sqrt(float(d_ood_eff))
        r_core = self.core_radius * torch.tanh(r_z / sigma_chi)

        if is_treated is None:
            m_trt = torch.ones_like(r_z)
        else:
            m_trt = (
                is_treated.to(device=r_z.device, dtype=r_z.dtype)
                .reshape(-1, 1)
                .clamp(min=0.0, max=1.0)
            )

        # Shifted 4th-power Student-t_{df_ood} smooth hinge strictly above R_{0.99,ctrl}
        tau_r = r99 / (4.0 * self.df_ood)
        s_t = r99 / self.df_ood
        excess_r = tau_r * F.softplus((r_z - (r99 + 2.0 * tau_r)) / tau_r)
        e_pow2 = excess_r.pow(2)
        e_pow4 = e_pow2.pow(2)
        tau_pow4 = tau_r.pow(4)
        g_tail = e_pow4 / (tau_pow4 + e_pow4)

        gain_lat = self.get_latent_gain().to(device=r_z.device, dtype=r_z.dtype)
        dr_rim_lat = m_trt * gain_lat * g_tail * torch.asinh(excess_r / s_t)
        gain_dec = self.get_decode_gain().to(device=r_z.device, dtype=r_z.dtype)
        dr_dec = m_trt * gain_dec * g_tail * (excess_r / s_t)

        # Detach undecoded core ball so control cells impose identically zero gradient on mean_in
        core_vec = (r_core * u_dir).detach()
        q_m_ood_kl = dr_rim_lat * u_dir
        q_m_ood = core_vec + q_m_ood_kl
        v_decode_det = dr_dec * u_dir

        w_vin_m = self.var_in.weight * m_od.unsqueeze(0)
        w_vin_unit = w_vin_m / torch.sqrt(w_vin_m.pow(2).sum(dim=1, keepdim=True) + 1e-8)
        h_v = F.gelu(self.var_ln(F.linear(r_masked, w_vin_unit, self.var_in.bias)))
        q_v_ood = F.softplus(self.var_out(h_v)) + self.var_eps

        if self.training:
            eps_noise = torch.sqrt(q_v_ood) * torch.randn_like(q_m_ood)
            v_ood_sample = q_m_ood + eps_noise
            v_decode_sample = m_trt * (v_decode_det + g_tail * eps_noise)
        else:
            v_ood_sample = q_m_ood
            v_decode_sample = v_decode_det

        if return_decode and return_radius_stats:
            return (
                q_m_ood,
                q_v_ood,
                v_ood_sample,
                v_decode_det,
                v_decode_sample,
                q_m_ood_kl,
                r_z_sq_det,
                r99_sq_det,
            )
        if return_decode:
            return q_m_ood, q_v_ood, v_ood_sample, v_decode_det, v_decode_sample, q_m_ood_kl
        if return_radius_stats:
            return q_m_ood, q_v_ood, v_ood_sample, r_z_sq_det, r99_sq_det
        return q_m_ood, q_v_ood, v_ood_sample


# ==========================================
# Odd Smooth Residual Active-State Hidden Network
# ==========================================
class OddSmoothActHidden(nn.Module):
    """Bias-free strictly odd C^infty residual network (h(-z) === -h(z), monotone unbounded asinh).

    Eliminates LayerNorm radial norm erasure, GELU even-quadratic (z^2, z_j z_k) antipodal
    folding on A_{D_act}, and flat sigmoid saturation on high-dynamic-range continua. Uses
    strictly monotone unbounded 1-Lipschitz odd activation 2 * asinh(0.5 * u) with decoupled
    post-activation 1D unit-gain vectors (initialized at sqrt(3) and excluded from weight_decay
    via param.ndim == 1) so main_head preserves radial amplitude without inflating ||u_act||.
    """

    def __init__(self, n_in: int, n_hidden: int):
        super().__init__()
        init_gain = math.sqrt(3.0)
        self.in_scale = math.sqrt(3.0)
        self.res_scale = 1.0 / math.sqrt(2.0)
        self.fc1 = nn.Linear(int(n_in), int(n_hidden), bias=False)
        self.gain1 = nn.Parameter(torch.full((int(n_hidden),), init_gain, dtype=torch.float32))
        self.fc2 = nn.Linear(int(n_hidden), int(n_hidden), bias=False)
        self.gain2 = nn.Parameter(torch.full((int(n_hidden),), init_gain, dtype=torch.float32))

    @staticmethod
    def _odd_asinh(u: torch.Tensor) -> torch.Tensor:
        return 2.0 * torch.asinh(0.5 * u)

    def forward(self, z_act: torch.Tensor) -> torch.Tensor:
        a1 = self._odd_asinh(self.in_scale * self.fc1(z_act))
        a2 = self._odd_asinh(self.in_scale * self.fc2(a1))
        return self.res_scale * (
            self.gain1.unsqueeze(0) * a1 + self.gain2.unsqueeze(0) * a2
        )


# ==========================================
# Causal-OT PertVI Generative Decoder (BifurcatedDecoder)
# ==========================================
class BifurcatedDecoder(nn.Module):
    """Causal-OT PertVI v0.5.0 Decoder:
      1. Cycle branch: GO pathway cylindrical-harmonic decoder on cycle_gene_mask.
      2. Active state branch h_act: Odd C^infty asinh residual network on z_act (D_act=10),
         masked to empirical control support & m_state=1 and p_state_tilde-centered.
      3. Orthogonal state branch W_orth: Exact float64 Polar-Stiefel linear gene-program basis
         (W_orth^T G_F W_orth = I_{D_perp}, Q_act^T G_F W_orth = 0, p_ctrl^T W_orth = 0) anchored
         to the fixed control log-rate baseline on span(W_orth) and scaled by BBP boundary sigma_prog.
      4. OOD branch W_ood: Exact float64 Polar-projected linear OOD basis on Q^c right-scaled by
         sigmoid(s_ood) and row-capped at 1/sqrt(40), decoded via partition-preserving Stage-2
         conditional softmax on Q^c.
      5. Batch offset branch: Additive gene logits when use_batch == (n_batch > 1).
    """

    def __init__(
        self,
        n_genes: int,
        n_latent_cycle: int = 3,
        n_latent_state: int = 30,
        n_latent_act: int = 10,
        n_latent_ood: int = 8,
        n_batch: int = 1,
        cycle_gene_mask: Optional[torch.Tensor] = None,
        pathway_mask: Optional[torch.Tensor] = None,
        state_exclude_mask: Optional[torch.Tensor] = None,
        ood_quarantine_mask: Optional[torch.Tensor] = None,
        cycle_decoder_mode: str = "go_cylindrical",
        harmonic_basis_mode: str = "saturating_rational",
        r0_smooth: float = 0.45,
        n_hidden: int = 128,
        ood_k_min: float = 40.0,
    ):
        super().__init__()
        self.n_genes = int(n_genes)
        self.n_latent_cycle = int(n_latent_cycle)
        self.n_latent_state = int(n_latent_state)
        self.n_latent_act = int(n_latent_act)
        self.n_latent_orth = int(self.n_latent_state - self.n_latent_act)
        self.n_latent_ood = int(n_latent_ood)
        self.n_hidden = int(n_hidden)
        self.n_batch = int(n_batch)
        self.use_batch = bool(int(n_batch) > 1)
        self.split_ood_decoder = self.n_latent_ood > 0
        self.is_v050_stiefel = True
        self.ood_k_min = float(ood_k_min)
        self.cycle_decoder_mode = str(cycle_decoder_mode)
        self.harmonic_basis_mode = str(harmonic_basis_mode)
        self.r0_smooth = float(r0_smooth)

        cyc_m = (
            torch.zeros(self.n_genes, dtype=torch.float32)
            if cycle_gene_mask is None
            else torch.as_tensor(cycle_gene_mask, dtype=torch.float32).reshape(-1).clone()
        )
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
        m_state = (1.0 - st_excl).clamp(0.0, 1.0)
        m_ood = (1.0 - ood_quar).clamp(0.0, 1.0)

        self.register_buffer("cycle_gene_mask", cyc_m, persistent=True)
        self.register_buffer("state_exclude_mask", st_excl, persistent=True)
        self.register_buffer("ood_quarantine_mask", ood_quar, persistent=True)
        self.register_buffer("m_state", m_state, persistent=True)
        self.register_buffer("m_ood", m_ood, persistent=True)

        # --- 1. Cycle Head ---
        self.has_pathway_mask = pathway_mask is not None
        if self.has_pathway_mask:
            M_path = torch.as_tensor(pathway_mask, dtype=torch.float32).clone()
            self.n_pathways = int(M_path.shape[0])
            self.register_buffer("pathway_mask", M_path, persistent=True)
        else:
            self.n_pathways = 0
            self.register_buffer("pathway_mask", None, persistent=False)

        cyl_in_dim = 6 if self.n_latent_cycle == 3 else self.n_latent_cycle
        if self.cycle_decoder_mode == "go_cylindrical" and self.has_pathway_mask:
            self.cyl_to_go = nn.Linear(cyl_in_dim, self.n_pathways, bias=False)
            nn.init.normal_(self.cyl_to_go.weight, mean=0.0, std=0.1)
            self.go_gene_weight_raw = nn.Parameter(
                torch.full((self.n_genes, self.n_pathways), -1.0)
            )
            self.cycle_head = nn.Linear(cyl_in_dim, self.n_genes)
            with torch.no_grad():
                self.cycle_head.weight.mul_(cyc_m.unsqueeze(1))
        elif self.cycle_decoder_mode == "cylindrical_harmonic":
            self.cycle_head = nn.Linear(cyl_in_dim, self.n_genes)
            with torch.no_grad():
                self.cycle_head.weight.mul_(cyc_m.unsqueeze(1))
        else:
            self.cycle_head = nn.Linear(self.n_latent_cycle, self.n_genes)
            with torch.no_grad():
                self.cycle_head.weight.mul_(cyc_m.unsqueeze(1))

        # --- 2. Active State Decoder h_act (Odd smooth asinh residual, masked & p_state_tilde-centered) ---
        self.act_hidden = OddSmoothActHidden(self.n_latent_act, self.n_hidden)
        self.main_head = nn.Linear(self.n_hidden, self.n_genes)
        with torch.no_grad():
            self.main_head.weight.mul_(m_state.unsqueeze(1))
            self.main_head.bias.mul_(m_state)

        # --- 3. Polar-Stiefel Orthogonal Linear Basis W_orth (sigma_prog = max(sigma_tot_BBP, 0.25)) ---
        gen_w = torch.Generator(device="cpu")
        gen_w.manual_seed(20260503)
        w_init = (
            torch.randn((self.n_genes, self.n_latent_orth), generator=gen_w, dtype=torch.float32)
            * 0.02
            * m_state.unsqueeze(1)
        )
        self.W_raw = nn.Parameter(w_init, requires_grad=False)
        self.W_denovo = nn.Parameter(
            torch.zeros((self.n_genes, self.n_latent_orth), dtype=torch.float32)
        )
        n_pleio_dim = 4 if self.n_latent_cycle == 3 else max(self.n_latent_cycle, 1)
        self.W_cyc_pleio_raw = nn.Parameter(
            torch.zeros((self.n_genes, n_pleio_dim), dtype=torch.float32)
        )

        # --- 4. Polar Spectral+Row-Capped Linear OOD Basis W_ood ---
        if self.n_latent_ood > 0:
            gen_o = torch.Generator(device="cpu")
            gen_o.manual_seed(20260504)
            w_ood_init = (
                torch.randn((self.n_genes, self.n_latent_ood), generator=gen_o, dtype=torch.float32)
                * 0.02
                * m_ood.unsqueeze(1)
            )
            self.W_ood_raw = nn.Parameter(w_ood_init)
            self.s_ood_raw = nn.Parameter(torch.ones(self.n_latent_ood, dtype=torch.float32))
        else:
            self.register_parameter("W_ood_raw", None)
            self.register_parameter("s_ood_raw", None)

        # --- 5. Optional Technical Batch Bypass (strictly n_batch > 1) ---
        if self.use_batch:
            self.n_batch_embed_dim = int(max(16, self.n_batch))
            self.batch_embed = nn.Embedding(self.n_batch, self.n_batch_embed_dim)
            with torch.no_grad():
                gen_b = torch.Generator(device="cpu")
                gen_b.manual_seed(20260509)
                q_b, _ = torch.linalg.qr(
                    torch.randn(
                        (self.n_batch_embed_dim, self.n_batch),
                        generator=gen_b,
                        dtype=torch.float32,
                    ),
                    mode="reduced",
                )
                self.batch_embed.weight.copy_(q_b.t())
            self.batch_gene_bias = nn.Linear(self.n_batch_embed_dim, self.n_genes)
            nn.init.zeros_(self.batch_gene_bias.weight)
            nn.init.zeros_(self.batch_gene_bias.bias)
            gen_bs = torch.Generator(device="cpu")
            gen_bs.manual_seed(20260510)
            q_bs_list = []
            for _ in range(self.n_batch):
                q_bs_b, _ = torch.linalg.qr(
                    torch.randn(
                        (self.n_hidden, self.n_latent_act),
                        generator=gen_bs,
                        dtype=torch.float32,
                    ),
                    mode="reduced",
                )
                q_bs_list.append(q_bs_b)
            self.batch_act_proj = nn.Parameter(torch.stack(q_bs_list, dim=0))
            self.batch_act_slope = nn.Parameter(
                torch.zeros(
                    (self.n_batch, self.n_latent_act, self.n_genes), dtype=torch.float32
                )
            )
        else:
            self.n_batch_embed_dim = 0
            self.batch_embed = None
            self.batch_gene_bias = None
            self.register_parameter("batch_act_proj", None)
            self.register_parameter("batch_act_slope", None)

        # --- 6. Persistent Stage-A / Stage-B Fisher & Guard Buffers ---
        p_init = torch.full((self.n_genes,), 1.0 / float(self.n_genes), dtype=torch.float32)
        p_st_num = m_state * p_init
        p_st_tilde = p_st_num / p_st_num.sum().clamp(min=1e-12)
        rate_init_64 = p_init.to(torch.float64) + 1e-2
        gf_sqrt_init = m_state.to(torch.float64) * torch.sqrt(rate_init_64)
        gf_pinv_sqrt_init = m_state.to(torch.float64) / torch.sqrt(rate_init_64)
        ood_rate_init_64 = p_init.to(torch.float64) + 0.10
        ood_sqrt_init = m_ood.to(torch.float64) * torch.sqrt(ood_rate_init_64)
        ood_pinv_sqrt_init = m_ood.to(torch.float64) / torch.sqrt(ood_rate_init_64)

        self.register_buffer("p_ctrl", p_init, persistent=True)
        self.register_buffer("r_ctrl_support", torch.ones(self.n_genes, dtype=torch.float32), persistent=True)
        self.register_buffer("eta_ctrl_0", torch.zeros(self.n_genes, dtype=torch.float32), persistent=True)
        self.register_buffer("p_state_tilde", p_st_tilde, persistent=True)
        self.register_buffer("gf_sqrt", gf_sqrt_init, persistent=True)
        self.register_buffer("gf_pinv_sqrt", gf_pinv_sqrt_init, persistent=True)
        self.register_buffer("g_cell_ood_sqrt", ood_sqrt_init, persistent=True)
        self.register_buffer("g_cell_ood_pinv_sqrt", ood_pinv_sqrt_init, persistent=True)
        self.register_buffer("q0_state", torch.zeros((self.n_genes, 2), dtype=torch.float64), persistent=True)
        self.register_buffer("E_guard_state", torch.zeros((self.n_genes, self.n_latent_act), dtype=torch.float64), persistent=True)
        self.register_buffer("q0_ood", torch.zeros((self.n_genes, 2), dtype=torch.float64), persistent=True)
        self.register_buffer("E_guard_ood", torch.zeros((self.n_genes, self.n_latent_act), dtype=torch.float64), persistent=True)
        self.register_buffer("q_ctrl_ood", torch.zeros((self.n_genes, 32), dtype=torch.float64), persistent=True)
        self.register_buffer("u_ctrl_ema", torch.zeros(self.n_latent_act, dtype=torch.float32), persistent=True)
        self.register_buffer("s_ctrl_ema", torch.ones(self.n_latent_act, dtype=torch.float32), persistent=True)
        self.register_buffer("u_act_reliability", torch.ones(self.n_latent_act, dtype=torch.float32), persistent=True)
        self.register_buffer("sigma_prog", torch.tensor(1.0, dtype=torch.float32), persistent=True)
        self.register_buffer("b_ctrl_bbp_excl", torch.zeros((self.n_genes, self.n_latent_act + 2), dtype=torch.float64), persistent=True)
        self.register_buffer("n_ctrl_bbp_excl", torch.tensor(0, dtype=torch.long), persistent=True)
        self.register_buffer("v_bbp_cycfree", torch.zeros((self.n_genes, 4), dtype=torch.float64), persistent=True)
        self.register_buffer("k_bbp_cycfree", torch.tensor(0, dtype=torch.long), persistent=True)

        self.refresh_projector_guards()

    @torch.no_grad()
    def refresh_projector_guards(self) -> None:
        """Builds float64 whitened gauge bases Q0 and Fisher-weighted guard matrices E_guard."""
        dev = self.m_state.device
        m_st_64 = self.m_state.to(torch.float64)
        p_ctrl_64 = self.p_ctrl.to(torch.float64)

        # State Q0_tilde in R^{G x 2}
        b1_raw = m_st_64 * self.gf_sqrt
        b1 = b1_raw / b1_raw.norm().clamp(min=1e-12)
        b2_raw = m_st_64 * p_ctrl_64 * self.gf_pinv_sqrt
        b2 = b2_raw / b2_raw.norm().clamp(min=1e-12)
        U0, S0, _ = torch.linalg.svd(torch.stack([b1, b2], dim=1), full_matrices=False)
        keep_0 = S0 > (1e-6 * S0[0].clamp(min=1e-15))
        q0_st = m_st_64.unsqueeze(1) * (U0 * keep_0.to(torch.float64).unsqueeze(0))
        self.q0_state.copy_(q0_st)

        # State E_guard_state in R^{G x D_act} weighted by gf_sqrt and orthogonal to q0_state
        gen_s = torch.Generator(device="cpu")
        gen_s.manual_seed(20260500)
        Z_s = torch.randn(
            (self.n_genes, self.n_latent_act), generator=gen_s, dtype=torch.float64
        ).to(dev)
        Z_sm = self.gf_sqrt.unsqueeze(1) * Z_s
        Z_sp = m_st_64.unsqueeze(1) * (Z_sm - q0_st @ (q0_st.transpose(0, 1) @ Z_sm))
        Q_es, _ = torch.linalg.qr(Z_sp, mode="reduced")
        self.E_guard_state.copy_(m_st_64.unsqueeze(1) * Q_es)

        # OOD Q0_ood_tilde in R^{G x 2} and E_guard_ood weighted by g_cell_ood_sqrt on m_ood == 1
        m_od_64 = self.m_ood.to(torch.float64)
        b1_od_raw = m_od_64 * self.g_cell_ood_sqrt
        b1_od = b1_od_raw / b1_od_raw.norm().clamp(min=1e-12)
        b2_od_raw = m_od_64 * p_ctrl_64 * self.g_cell_ood_pinv_sqrt
        b2_od = b2_od_raw / b2_od_raw.norm().clamp(min=1e-12)
        U0_od, S0_od, _ = torch.linalg.svd(
            torch.stack([b1_od, b2_od], dim=1), full_matrices=False
        )
        keep_od = S0_od > (1e-6 * S0_od[0].clamp(min=1e-15))
        q0_od = m_od_64.unsqueeze(1) * (U0_od * keep_od.to(torch.float64).unsqueeze(0))
        self.q0_ood.copy_(q0_od)

        gen_o = torch.Generator(device="cpu")
        gen_o.manual_seed(20260501)
        Z_o = torch.randn(
            (self.n_genes, self.n_latent_act), generator=gen_o, dtype=torch.float64
        ).to(dev)
        Z_om = self.g_cell_ood_sqrt.unsqueeze(1) * Z_o
        Z_op = m_od_64.unsqueeze(1) * (Z_om - q0_od @ (q0_od.transpose(0, 1) @ Z_om))
        Q_eo, _ = torch.linalg.qr(Z_op, mode="reduced")
        self.E_guard_ood.copy_(m_od_64.unsqueeze(1) * Q_eo)

    def compute_go_pathway_coordinates(self, cycle_latent: torch.Tensor) -> torch.Tensor:
        phi = expand_cylindrical_harmonics(
            cycle_latent,
            r0_smooth=self.r0_smooth,
            harmonic_basis_mode=self.harmonic_basis_mode,
        )
        if self.cycle_decoder_mode == "go_cylindrical" and self.has_pathway_mask:
            return self.cyl_to_go(phi)
        return phi

    def decode_cycle_logits(
        self, z_cycle: torch.Tensor
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        cyc_mask_1d = self.cycle_gene_mask.to(device=z_cycle.device, dtype=z_cycle.dtype)
        if self.cycle_decoder_mode == "go_cylindrical" and self.has_pathway_mask:
            phi_cyl = expand_cylindrical_harmonics(
                z_cycle,
                r0_smooth=self.r0_smooth,
                harmonic_basis_mode=self.harmonic_basis_mode,
            )
            z_cycle_go = self.cyl_to_go(phi_cyl)
            M_path_t = self.pathway_mask.t().to(device=z_cycle.device, dtype=z_cycle.dtype)
            p_counts = M_path_t.sum(dim=1, keepdim=True).clamp(min=1.0)
            pos_go_weight = (F.softplus(self.go_gene_weight_raw) * M_path_t) / p_counts
            h_go = F.linear(z_cycle_go, pos_go_weight) * cyc_mask_1d.unsqueeze(0)

            masked_res_w = self.cycle_head.weight * cyc_mask_1d.unsqueeze(1)
            masked_res_b = self.cycle_head.bias * cyc_mask_1d
            h_res = F.linear(phi_cyl, masked_res_w, masked_res_b)
            return h_go + h_res, z_cycle_go
        if self.cycle_decoder_mode == "cylindrical_harmonic":
            phi_cyl = expand_cylindrical_harmonics(
                z_cycle,
                r0_smooth=self.r0_smooth,
                harmonic_basis_mode=self.harmonic_basis_mode,
            )
            masked_w = self.cycle_head.weight * cyc_mask_1d.unsqueeze(1)
            masked_b = self.cycle_head.bias * cyc_mask_1d
            return F.linear(phi_cyl, masked_w, masked_b), None

        masked_w = self.cycle_head.weight * cyc_mask_1d.unsqueeze(1)
        masked_b = self.cycle_head.bias * cyc_mask_1d
        z_eff = (
            torch.cat([z_cycle[:, :2], torch.zeros_like(z_cycle[:, 2:3])], dim=-1)
            if z_cycle.shape[-1] == 3
            else z_cycle
        )
        return F.linear(z_eff, masked_w, masked_b), None

    @staticmethod
    def _orth_cols_64(mat: torch.Tensor, rtol: float = 1e-8) -> torch.Tensor:
        if mat.numel() == 0 or mat.shape[1] == 0:
            return mat[:, :0]
        u_m, s_m, _ = torch.linalg.svd(mat, full_matrices=False)
        if s_m.numel() == 0 or float(s_m[0].item()) <= 1e-12:
            return mat[:, :0]
        return u_m[:, s_m > (rtol * s_m[0])]

    @torch.no_grad()
    def get_cyc_pleio_dual_basis(
        self, w_orth_whitened_cached: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Unit-condition Dual-Euclidean basis Q_dual = orth((m_st * r_supp * gf_sqrt) * [Q0, W_orth_w, V_cf])."""
        mask_64 = (self.m_state * self.r_ctrl_support).to(torch.float64).unsqueeze(1)
        w_orth_w_64 = (
            self.get_stiefel_basis(return_whitened=True)[1].detach().to(torch.float64)
            if w_orth_whitened_cached is None
            else w_orth_whitened_cached.detach().to(device=self.m_state.device, dtype=torch.float64)
        )
        parts = [self.q0_state, w_orth_w_64]
        k_cf = int(max(0, min(int(self.k_bbp_cycfree.item()), int(self.v_bbp_cycfree.shape[1]))))
        if k_cf > 0:
            parts.append(self.v_bbp_cycfree[:, :k_cf])
        b_excl = mask_64 * self._orth_cols_64(mask_64 * torch.cat(parts, dim=1))
        if b_excl.shape[1] == 0:
            return mask_64[:, :0]
        return mask_64 * self._orth_cols_64((mask_64 * self.gf_sqrt.unsqueeze(1)) * b_excl)

    def get_cyc_pleio_weight(
        self, w_orth_whitened_cached: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Projects W_cyc_pleio_raw via symmetric Dual-Euclidean projector I - Q_dual Q_dual^T (||P_dual||_2 == 1.0)."""
        q_dual_64 = self.get_cyc_pleio_dual_basis(w_orth_whitened_cached=w_orth_whitened_cached)
        mask_64 = (self.m_state * self.r_ctrl_support).to(torch.float64).unsqueeze(1)
        w_raw_64 = mask_64 * self.W_cyc_pleio_raw.to(torch.float64)
        if q_dual_64.shape[1] > 0:
            w_pleio_64 = mask_64 * (w_raw_64 - q_dual_64 @ (q_dual_64.transpose(0, 1) @ w_raw_64))
        else:
            w_pleio_64 = w_raw_64
        return w_pleio_64.to(dtype=self.W_cyc_pleio_raw.dtype)

    def decode_cycle_pleio_logits(
        self,
        z_cycle: torch.Tensor,
        w_orth_whitened_cached: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Evaluates 4D angular pleiotropic cycle relief logits h_cyc_pleio(z_cycle.detach())."""
        phi_cyl = expand_cylindrical_harmonics(
            z_cycle.detach(), r0_smooth=self.r0_smooth, harmonic_basis_mode=self.harmonic_basis_mode
        )
        c_cycle_ang = phi_cyl[:, [0, 1, 4, 5]] if self.n_latent_cycle == 3 else phi_cyl
        w_pleio = self.get_cyc_pleio_weight(w_orth_whitened_cached=w_orth_whitened_cached).to(
            device=c_cycle_ang.device, dtype=c_cycle_ang.dtype
        )
        return F.linear(c_cycle_ang, w_pleio)

    def _center_state_logits(self, h_raw: torch.Tensor) -> torch.Tensor:
        m_st = self.m_state.to(device=h_raw.device, dtype=h_raw.dtype).unsqueeze(0)
        p_st = self.p_state_tilde.to(device=h_raw.device, dtype=h_raw.dtype).unsqueeze(0)
        weighted_mean = (h_raw * p_st).sum(dim=-1, keepdim=True)
        return m_st * (h_raw - weighted_mean)

    def decode_act_hidden(self, z_act: torch.Tensor) -> torch.Tensor:
        return self.act_hidden(z_act)

    def decode_act_logits_raw(
        self, z_act: torch.Tensor, return_hidden: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        h_hid = self.act_hidden(z_act)
        dev, dt = h_hid.device, h_hid.dtype
        m_st = self.m_state.to(device=dev, dtype=dt).unsqueeze(0)
        m_supp = m_st * self.r_ctrl_support.to(device=dev, dtype=dt).unsqueeze(0)
        p_st = self.p_state_tilde.to(device=dev, dtype=dt).unsqueeze(0)
        p_supp = (m_supp * p_st) / (m_supp * p_st).sum(dim=-1, keepdim=True).clamp(min=1e-12)
        m_out = self.main_head(h_hid)
        dh_supp = m_supp * (m_out - (m_out * p_supp).sum(dim=-1, keepdim=True))
        eta_0 = self.eta_ctrl_0.to(device=dev, dtype=dt).unsqueeze(0)
        h_act_raw = m_st * (eta_0 + dh_supp)
        if return_hidden:
            return h_act_raw, h_hid
        return h_act_raw

    def decode_act_logits(
        self,
        z_act: torch.Tensor,
        return_hidden: bool = False,
        w_orth_cached: Optional[torch.Tensor] = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        h_act_raw, h_hid = self.decode_act_logits_raw(z_act, return_hidden=True)
        eta_0 = self.eta_ctrl_0.to(device=h_act_raw.device, dtype=h_act_raw.dtype).unsqueeze(0)
        w_orth_det = (
            self.get_stiefel_basis().detach()
            if w_orth_cached is None
            else w_orth_cached.detach()
        )
        gf_diag = self.gf_sqrt.pow(2).to(device=h_act_raw.device, dtype=h_act_raw.dtype)
        dh_raw = h_act_raw - eta_0
        proj_coeff = (dh_raw * gf_diag.unsqueeze(0)) @ w_orth_det
        h_act = h_act_raw - proj_coeff @ w_orth_det.transpose(0, 1)
        if return_hidden:
            return h_act, h_hid
        return h_act

    @torch.no_grad()
    def compute_secant_jacobian(self) -> torch.Tensor:
        """Evaluates the 2*D_act central-difference secant basis J_sec in R^{G x D_act}."""
        u0 = self.u_ctrl_ema.unsqueeze(0)
        s0 = torch.clamp(self.s_ctrl_ema, min=0.25)
        eye_act = torch.diag(s0)
        u_sten = torch.cat([u0 + eye_act, u0 - eye_act], dim=0)
        h_sten = self.decode_act_logits_raw(u_sten)
        d_act = self.n_latent_act
        h_plus = h_sten[:d_act]
        h_minus = h_sten[d_act:]
        j_sec = ((h_plus - h_minus) / (2.0 * s0.unsqueeze(1))).transpose(0, 1)
        return j_sec

    def get_stiefel_basis(
        self,
        return_q_act: bool = False,
        j_sec_override: Optional[torch.Tensor] = None,
        return_whitened: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, ...]]:
        """Computes W_orth in St_{G_F}(D_perp, G) via active-rank Q_act + float64 ordered QR."""
        m_st_64 = self.m_state.to(torch.float64).unsqueeze(1)
        r_supp_64 = self.r_ctrl_support.to(torch.float64).unsqueeze(1)
        m_supp_64 = m_st_64 * r_supp_64
        q0 = self.q0_state
        n_bbp = int(max(0, min(int(self.n_ctrl_bbp_excl.item()), int(self.b_ctrl_bbp_excl.shape[1]))))
        with torch.no_grad():
            b_ex = (
                m_supp_64 * self._orth_cols_64(m_supp_64 * torch.cat([q0, self.b_ctrl_bbp_excl[:, :n_bbp]], dim=1))
                if n_bbp > 0 else m_supp_64 * q0
            )
            j_sec_64 = (
                self.compute_secant_jacobian().to(torch.float64)
                if j_sec_override is None
                else j_sec_override.detach().to(device=self.W_raw.device, dtype=torch.float64)
            )
            r_u_64 = (
                self.u_act_reliability.detach()
                .to(device=j_sec_64.device, dtype=torch.float64)
                .clamp(min=0.0, max=1.0)
                .unsqueeze(0)
            )
            j_in = self.gf_sqrt.unsqueeze(1) * (r_supp_64 * (j_sec_64 * r_u_64))
            j_safe = m_supp_64 * (j_in - b_ex @ (b_ex.transpose(0, 1) @ j_in))
            u_j, s_j, _ = torch.linalg.svd(j_safe, full_matrices=False)
            if s_j.numel() > 0 and float(s_j[0].item()) > 1e-6:
                keep_j = (s_j > (0.05 * s_j[0])) & (s_j > 1e-6)
                q_act_tilde = m_supp_64 * u_j[:, keep_j]
            else:
                q_act_tilde = m_supp_64[:, :0]

        w0 = m_supp_64 * (self.gf_sqrt.unsqueeze(1) * self.W_raw.to(torch.float64))
        w1 = w0 - b_ex @ (b_ex.transpose(0, 1) @ w0)
        w2 = (
            w1 - q_act_tilde @ (q_act_tilde.transpose(0, 1) @ w1)
            if q_act_tilde.shape[1] > 0
            else w1
        )
        w_perp = m_supp_64 * w2
        col_nrm = torch.linalg.vector_norm(w_perp.detach(), dim=0, keepdim=True)
        if bool((col_nrm < 1e-10).any()) and w_perp.shape[1] > 0:
            with torch.no_grad():
                gen_g = torch.Generator(device="cpu")
                gen_g.manual_seed(20260507)
                z_g = torch.randn(
                    (self.n_genes, w_perp.shape[1]), generator=gen_g, dtype=torch.float64
                ).to(w_perp.device)
                z_g = m_supp_64 * (z_g - b_ex @ (b_ex.transpose(0, 1) @ z_g))
                if q_act_tilde.shape[1] > 0:
                    z_g = m_supp_64 * (z_g - q_act_tilde @ (q_act_tilde.transpose(0, 1) @ z_g))
                guard_add = 1e-10 * z_g * (col_nrm < 1e-10).to(torch.float64)
            w_perp = w_perp + guard_add
        q_w, r_w = torch.linalg.qr(w_perp, mode="reduced")
        d_sign = torch.where(torch.diagonal(r_w).detach() >= 0.0, 1.0, -1.0)
        w_orth_whitened = m_supp_64 * (q_w * d_sign.unsqueeze(0))
        w_orth = (m_supp_64 * self.gf_pinv_sqrt.unsqueeze(1) * w_orth_whitened).to(self.W_raw.dtype)

        if return_q_act and return_whitened:
            q_act = (self.gf_pinv_sqrt.unsqueeze(1) * q_act_tilde).to(self.W_raw.dtype)
            return w_orth, q_act, w_orth_whitened.to(self.W_raw.dtype)
        if return_q_act:
            q_act = (self.gf_pinv_sqrt.unsqueeze(1) * q_act_tilde).to(self.W_raw.dtype)
            return w_orth, q_act
        if return_whitened:
            return w_orth, w_orth_whitened.to(self.W_raw.dtype)
        return w_orth

    @torch.no_grad()
    def get_live_encoder_perp_projector(
        self,
        eb_eta_orth: torch.Tensor,
        w_orth_whitened_cached: Optional[torch.Tensor] = None,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Computes V_{ctrl,BBP}-preserving Euclidean log1p(CP10K) Tikhonov-Polar live input shield (||I - Q Q^T||_2 == 1)."""
        if self.n_latent_orth <= 0:
            return None, None
        w_orth_w_64 = (
            self.get_stiefel_basis(return_whitened=True)[1].detach().to(torch.float64)
            if w_orth_whitened_cached is None
            else w_orth_whitened_cached.detach().to(
                device=self.m_state.device, dtype=torch.float64
            )
        )
        m_supp_64 = (self.m_state * self.r_ctrl_support).to(torch.float64).unsqueeze(1)
        mu0_64 = 1e4 * self.p_ctrl.detach().to(device=w_orth_w_64.device, dtype=torch.float64)
        j0_col = ((mu0_64 / (1.0 + mu0_64)) * self.r_ctrl_support.to(torch.float64)).unsqueeze(1)
        w_cp = m_supp_64 * ((j0_col * self.gf_pinv_sqrt.unsqueeze(1)) * w_orth_w_64)
        k_bbp = int(
            max(0, min(int(self.n_ctrl_bbp_excl.item()), int(self.b_ctrl_bbp_excl.shape[1])))
        )
        k_cf = int(max(0, min(int(self.k_bbp_cycfree.item()), int(self.v_bbp_cycfree.shape[1]))))
        sh_parts = [self.b_ctrl_bbp_excl[:, :k_bbp] if k_bbp > 0 else self.q0_state]
        if k_cf > 0:
            sh_parts.append(self.v_bbp_cycfree[:, :k_cf])
        b_sh_cp = m_supp_64 * self._orth_cols_64(
            m_supp_64 * (self.gf_pinv_sqrt.unsqueeze(1) * torch.cat(sh_parts, dim=1))
        )
        w_cp_safe = m_supp_64 * (w_cp - b_sh_cp @ (b_sh_cp.transpose(0, 1) @ w_cp))

        gamma_tik = 1.0 / float(max(self.n_latent_act, 1))
        d_orth = int(w_cp_safe.shape[1])
        gram_reg = (
            w_cp_safe.transpose(0, 1) @ w_cp_safe
            + gamma_tik * torch.eye(d_orth, device=w_cp_safe.device, dtype=torch.float64)
        )
        eta_sqrt_64 = torch.sqrt(
            eb_eta_orth.detach()
            .to(device=w_cp_safe.device, dtype=torch.float64)
            .clamp(min=0.0, max=1.0)
        ).unsqueeze(0)
        w_cp_nrm = torch.sqrt(w_cp.pow(2).sum(dim=0, keepdim=True)).clamp(min=1e-8)
        col_surv_64 = (torch.sqrt(w_cp_safe.pow(2).sum(dim=0, keepdim=True)) / w_cp_nrm).clamp(
            min=0.0, max=1.0
        )
        q_cp_enc = (
            m_supp_64
            * (w_cp_safe @ SafeSymInvSqrt.apply(gram_reg, 1e-12))
            * (eta_sqrt_64 * col_surv_64)
        )
        a_live = q_cp_enc.to(dtype=self.W_raw.dtype)
        return a_live, a_live

    @torch.no_grad()
    def get_ood_excl_basis(
        self,
        w_orth_cached: Optional[torch.Tensor] = None,
        w_orth_whitened_cached: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Builds float64 orthonormal exclusion basis [Q0_ood, Q_act_ood, Q_orth_ood, Q_ctrl_ood, Q_pleio_ood] on Q^c."""
        j_sec_64 = self.compute_secant_jacobian().to(torch.float64)
        if w_orth_cached is None or w_orth_whitened_cached is None:
            w_orth_calc, w_orth_w_calc = self.get_stiefel_basis(
                j_sec_override=j_sec_64, return_whitened=True
            )
            w_orth_64 = (
                w_orth_calc.detach().to(torch.float64)
                if w_orth_cached is None
                else w_orth_cached.detach().to(device=self.W_raw.device, dtype=torch.float64)
            )
            w_orth_w_64 = (
                w_orth_w_calc.detach().to(torch.float64)
                if w_orth_whitened_cached is None
                else w_orth_whitened_cached.detach().to(device=self.W_raw.device, dtype=torch.float64)
            )
        else:
            w_orth_64 = w_orth_cached.detach().to(device=self.W_raw.device, dtype=torch.float64)
            w_orth_w_64 = w_orth_whitened_cached.detach().to(
                device=self.W_raw.device, dtype=torch.float64
            )
        m_od_64 = self.m_ood.to(torch.float64).unsqueeze(1)
        r_supp_64 = self.r_ctrl_support.to(torch.float64).unsqueeze(1)
        r_u_od_64 = (
            self.u_act_reliability.detach()
            .to(device=j_sec_64.device, dtype=torch.float64)
            .clamp(min=0.0, max=1.0)
            .unsqueeze(0)
        )
        q0_od = self.q0_ood
        j_in_od = self.g_cell_ood_sqrt.unsqueeze(1) * (r_supp_64 * (j_sec_64 * r_u_od_64))
        j_safe_od = m_od_64 * (j_in_od - q0_od @ (q0_od.transpose(0, 1) @ j_in_od))
        u_jo, s_jo, _ = torch.linalg.svd(j_safe_od, full_matrices=False)
        if s_jo.numel() > 0 and float(s_jo[0].item()) > 1e-6:
            keep_jo = (s_jo > (0.05 * s_jo[0])) & (s_jo > 1e-6)
            q_act_ood_tilde = m_od_64 * u_jo[:, keep_jo]
        else:
            q_act_ood_tilde = m_od_64[:, :0]

        w_orth_od_in = self.g_cell_ood_sqrt.unsqueeze(1) * w_orth_64
        w_orth_od_1 = w_orth_od_in - q0_od @ (q0_od.transpose(0, 1) @ w_orth_od_in)
        w_orth_od_perp = m_od_64 * (
            w_orth_od_1 - q_act_ood_tilde @ (q_act_ood_tilde.transpose(0, 1) @ w_orth_od_1)
            if q_act_ood_tilde.shape[1] > 0
            else w_orth_od_1
        )
        parts = [q0_od, q_act_ood_tilde]
        u_wo, s_wo, _ = torch.linalg.svd(w_orth_od_perp, full_matrices=False)
        keep_wo = s_wo > 1e-8
        if bool(keep_wo.any()):
            parts.append(m_od_64 * u_wo[:, keep_wo])

        q_ctrl_nrm = self.q_ctrl_ood.pow(2).sum(dim=0)
        keep_qc = q_ctrl_nrm > 1e-12
        if bool(keep_qc.any()):
            parts.append(m_od_64 * self.q_ctrl_ood[:, keep_qc])

        w_pleio_64 = self.get_cyc_pleio_weight(w_orth_whitened_cached=w_orth_w_64).detach().to(torch.float64)
        q_pleio_od = self._orth_cols_64(m_od_64 * (self.g_cell_ood_sqrt.unsqueeze(1) * w_pleio_64))
        if q_pleio_od.shape[1] > 0:
            parts.append(m_od_64 * q_pleio_od)

        q_b = self._orth_cols_64(m_od_64 * torch.cat(parts, dim=1))
        return m_od_64 * q_b if q_b.shape[1] > 0 else m_od_64[:, :0]

    def get_ood_basis(
        self,
        return_whitened: bool = False,
        w_orth_cached: Optional[torch.Tensor] = None,
        w_orth_whitened_cached: Optional[torch.Tensor] = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """Computes spectral-norm <= 1, row-capped (K_min=40) Polar OOD basis W_ood on Q^c."""
        if self.n_latent_ood <= 0 or self.W_ood_raw is None:
            empty = self.W_raw.new_zeros((self.n_genes, 0))
            return (empty, empty) if return_whitened else empty

        b_excl_64 = self.get_ood_excl_basis(
            w_orth_cached=w_orth_cached, w_orth_whitened_cached=w_orth_whitened_cached
        )
        m_od_64 = self.m_ood.to(torch.float64).unsqueeze(1)
        u0 = self.g_cell_ood_sqrt.unsqueeze(1) * self.W_ood_raw.to(torch.float64)
        if b_excl_64.shape[1] > 0:
            u_perp = m_od_64 * (u0 - b_excl_64 @ (b_excl_64.transpose(0, 1) @ u0))
        else:
            u_perp = m_od_64 * u0
        u_polar = u_perp @ SafeSymInvSqrt.apply(u_perp.transpose(0, 1) @ u_perp, 1e-12)

        s_gate = torch.sigmoid(self.s_ood_raw.to(torch.float64)).unsqueeze(0)
        w_ood_1 = u_polar * s_gate
        row_norms = torch.sqrt(w_ood_1.pow(2).sum(dim=1, keepdim=True) + 1e-24)
        r_max = 1.0 / math.sqrt(self.ood_k_min)
        d_cap = torch.clamp(r_max / torch.clamp(row_norms, min=1e-8), max=1.0)
        w_ood_whitened = m_od_64 * (d_cap * w_ood_1)
        w_ood = (self.g_cell_ood_pinv_sqrt.unsqueeze(1) * w_ood_whitened).to(self.W_ood_raw.dtype)

        if return_whitened:
            return w_ood, w_ood_whitened.to(self.W_ood_raw.dtype)
        return w_ood

    def get_denovo_weight(self) -> torch.Tensor:
        dev, dt = self.W_denovo.device, self.W_denovo.dtype
        m_dn = (self.m_state * (1.0 - self.r_ctrl_support)).to(device=dev, dtype=dt).unsqueeze(1)
        sig_p = self.sigma_prog.to(device=dev, dtype=dt)
        return (10.0 * sig_p * m_dn) * self.W_denovo

    def get_effective_state_head_weight(self) -> torch.Tensor:
        """Returns [W_act_proj, sigma_prog * W_orth + W_denovo_m] in R^{G x (n_hidden + D_perp)}."""
        dev = self.main_head.weight.device
        dt = self.main_head.weight.dtype
        m_st = self.m_state.to(device=dev, dtype=dt).unsqueeze(1)
        m_supp = m_st * self.r_ctrl_support.to(device=dev, dtype=dt).unsqueeze(1)
        p_st = self.p_state_tilde.to(device=dev, dtype=dt).unsqueeze(1)
        p_supp = (m_supp * p_st) / (m_supp * p_st).sum(dim=0, keepdim=True).clamp(min=1e-12)
        w_main = self.main_head.weight
        w_act_eff = m_supp * (w_main - (p_supp * w_main).sum(dim=0, keepdim=True))
        w_orth = self.get_stiefel_basis()
        gf_col = self.gf_sqrt.pow(2).to(device=dev, dtype=dt).unsqueeze(1)
        w_act_proj = w_act_eff - w_orth @ ((w_orth * gf_col).transpose(0, 1) @ w_act_eff)
        sig_p = self.sigma_prog.to(device=w_orth.device, dtype=w_orth.dtype)
        w_dn = self.get_denovo_weight().to(device=w_orth.device, dtype=w_orth.dtype)
        return torch.cat([w_act_proj, sig_p * w_orth + w_dn], dim=1)

    def decode_batch_logits(
        self,
        batch_index: Optional[torch.Tensor],
        n_cells: int,
        device,
        dtype,
        z_act: Optional[torch.Tensor] = None,
        h_act_hid: Optional[torch.Tensor] = None,
        w_orth_cached: Optional[torch.Tensor] = None,
    ) -> Union[torch.Tensor, float]:
        if self.use_batch and batch_index is not None and self.batch_embed is not None:
            b_idx = batch_index.long().view(-1).clamp(0, self.n_batch - 1)
            if b_idx.numel() == 1 and n_cells > 1:
                b_idx = b_idx.expand(n_cells)
            b_emb = self.batch_embed(b_idx)
            h_b0 = self.batch_gene_bias(b_emb).to(device=device, dtype=dtype)
            if (
                (h_act_hid is not None or z_act is not None)
                and self.batch_act_proj is not None
                and self.batch_act_slope is not None
            ):
                b_full = torch.bmm(self.batch_act_proj, self.batch_act_slope)
                b_slope_zero = b_full - b_full.mean(dim=0, keepdim=True)
                if h_act_hid is None:
                    with torch.no_grad():
                        h_hid_sg = self.act_hidden(z_act.detach()).to(
                            device=b_slope_zero.device, dtype=b_slope_zero.dtype
                        )
                else:
                    h_hid_sg = h_act_hid.detach().to(
                        device=b_slope_zero.device, dtype=b_slope_zero.dtype
                    )
                dh_b_raw = torch.einsum("bh,bhg->bg", h_hid_sg, b_slope_zero[b_idx]).to(
                    device=device, dtype=dtype
                )
                r_supp = self.r_ctrl_support.to(device=device, dtype=dtype).unsqueeze(0)
                dh_b_c = self._center_state_logits(r_supp * dh_b_raw)
                w_orth_sg = (
                    self.get_stiefel_basis().detach()
                    if w_orth_cached is None
                    else w_orth_cached.detach()
                ).to(device=device, dtype=dtype)
                gf_row = self.gf_sqrt.pow(2).to(device=device, dtype=dtype).unsqueeze(0)
                dh_b = (
                    dh_b_c
                    - ((dh_b_c * gf_row) @ w_orth_sg) @ w_orth_sg.transpose(0, 1)
                )
                return h_b0 + dh_b
            return h_b0
        return 0.0

    def decode_state_hidden(
        self, z_state: torch.Tensor, batch_index: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Union[torch.Tensor, float]]:
        """Returns concatenated [h_act_hidden, z_perp] in R^{N x (n_hidden + D_perp)} and batch logits."""
        z_act = z_state[:, : self.n_latent_act]
        z_perp = z_state[:, self.n_latent_act : self.n_latent_state]
        h_act_hid = self.act_hidden(z_act)
        h_eff = torch.cat([h_act_hid, z_perp], dim=-1)
        h_batch = self.decode_batch_logits(
            batch_index,
            z_state.shape[0],
            z_state.device,
            z_state.dtype,
            z_act=z_act,
            h_act_hid=h_act_hid,
        )
        return h_eff, h_batch

    def decode_state_logits(
        self,
        z_state: torch.Tensor,
        batch_index: Optional[torch.Tensor] = None,
        w_orth_cached: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Union[torch.Tensor, float]]:
        z_act = z_state[:, : self.n_latent_act]
        z_perp = z_state[:, self.n_latent_act : self.n_latent_state]
        w_orth = self.get_stiefel_basis() if w_orth_cached is None else w_orth_cached
        h_act, h_act_hid = self.decode_act_logits(
            z_act, return_hidden=True, w_orth_cached=w_orth
        )
        sig_p = self.sigma_prog.to(device=w_orth.device, dtype=w_orth.dtype)
        w_dn = self.get_denovo_weight().to(device=w_orth.device, dtype=w_orth.dtype)
        dh_perp = F.linear(z_perp, sig_p * w_orth) + F.linear(z_perp.detach(), w_dn)
        h_state = h_act + dh_perp
        h_batch = self.decode_batch_logits(
            batch_index,
            z_state.shape[0],
            z_state.device,
            z_state.dtype,
            z_act=z_act,
            h_act_hid=h_act_hid,
            w_orth_cached=w_orth,
        )
        return h_state, torch.cat([h_act_hid, z_perp], dim=-1), h_batch

    def decode_ood_logits(
        self, v_ood: torch.Tensor, w_ood_cached: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        if self.n_latent_ood <= 0 or v_ood.shape[-1] == 0:
            return v_ood.new_zeros((v_ood.shape[0], self.n_genes))
        w_ood = self.get_ood_basis() if w_ood_cached is None else w_ood_cached
        return F.linear(v_ood, w_ood)

    def compute_on_manifold_logits(
        self,
        z_cycle: torch.Tensor,
        z_state: torch.Tensor,
        batch_index: Optional[torch.Tensor] = None,
        w_orth_cached: Optional[torch.Tensor] = None,
        w_orth_whitened_cached: Optional[torch.Tensor] = None,
        return_parts: bool = False,
    ):
        """Computes total Stage-1 on-manifold logits eta_on = h_cycle + h_cyc_pleio + h_state + h_batch."""
        h_cycle, z_cycle_go = self.decode_cycle_logits(z_cycle)
        z_act = z_state[:, : self.n_latent_act]
        z_perp = z_state[:, self.n_latent_act : self.n_latent_state]
        if w_orth_cached is None or w_orth_whitened_cached is None:
            w_orth_calc, w_orth_w_calc = self.get_stiefel_basis(return_whitened=True)
            w_orth = w_orth_calc if w_orth_cached is None else w_orth_cached
            w_orth_w = w_orth_w_calc if w_orth_whitened_cached is None else w_orth_whitened_cached
        else:
            w_orth = w_orth_cached
            w_orth_w = w_orth_whitened_cached
        h_cyc_pleio = self.decode_cycle_pleio_logits(
            z_cycle.detach(), w_orth_whitened_cached=w_orth_w.detach()
        )
        h_act, h_act_hid = self.decode_act_logits(
            z_act,
            return_hidden=True,
            w_orth_cached=w_orth,
        )
        sig_p = self.sigma_prog.to(device=w_orth.device, dtype=w_orth.dtype)
        w_dn = self.get_denovo_weight().to(device=w_orth.device, dtype=w_orth.dtype)
        dh_perp = F.linear(z_perp, sig_p * w_orth)
        dh_dn = F.linear(z_perp.detach(), w_dn)
        h_batch = self.decode_batch_logits(
            batch_index,
            z_state.shape[0],
            z_state.device,
            z_state.dtype,
            z_act=z_act,
            h_act_hid=h_act_hid,
            w_orth_cached=w_orth,
        )
        eta_base = h_cycle + h_cyc_pleio + h_act + h_batch
        eta_on = eta_base + dh_perp + dh_dn
        if return_parts:
            eta_stage1a = eta_base + dh_perp.detach() + dh_dn
            p_c = self.p_ctrl.to(device=h_act.device, dtype=h_act.dtype).clamp(min=1e-12)
            log_p_c = torch.log(p_c)
            p_st = self.p_state_tilde.to(device=h_act.device, dtype=h_act.dtype)
            c0_st = (log_p_c * p_st).sum()
            eta_cyc_0 = self.cycle_gene_mask.to(device=h_act.device, dtype=h_act.dtype) * (
                log_p_c - c0_st
            )
            eta_state_base = eta_cyc_0.unsqueeze(0) + h_cyc_pleio + h_act + h_batch
            return eta_on, z_cycle_go, eta_base, eta_stage1a, eta_state_base
        return eta_on, z_cycle_go

    def compute_stage2_probs(
        self,
        eta_on_sg: torch.Tensor,
        v_ood: torch.Tensor,
        w_ood_cached: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Partition-preserving Stage-2 conditional softmax strictly on Q^c = {g : m_ood_g == 1}.

        Guarantees:
          1. sum_g p_stage2,ig === 1.0
          2. p_stage2(v_ood=0) === softmax(eta_on_sg)
          3. dp_stage2,ig / dv_ood,i === 0 identically for all quarantined genes g in Q.
        """
        p_on_sg = F.softmax(eta_on_sg, dim=-1)
        if self.n_latent_ood <= 0 or v_ood.shape[-1] == 0:
            return p_on_sg

        non_quar_bool = self.m_ood > 0.5
        if not bool(non_quar_bool.any()):
            return p_on_sg

        h_ood = self.decode_ood_logits(v_ood, w_ood_cached=w_ood_cached)
        qc_idx = torch.where(non_quar_bool)[0]
        p_on_qc = p_on_sg.index_select(1, qc_idx)
        mass_qc = p_on_qc.sum(dim=-1, keepdim=True)

        eta_qc = eta_on_sg.index_select(1, qc_idx) + h_ood.index_select(1, qc_idx)
        p_cond_qc = mass_qc * F.softmax(eta_qc, dim=-1)

        m_quar_row = (1.0 - self.m_ood.to(device=p_on_sg.device, dtype=p_on_sg.dtype)).unsqueeze(0)
        p_base = p_on_sg * m_quar_row
        p_stage2 = p_base.scatter(
            1, qc_idx.unsqueeze(0).expand(p_on_sg.shape[0], -1), p_cond_qc
        )
        return p_stage2


# ==========================================
# Unified Causal-OT PertVI Inference Network
# ==========================================
class PertVI_Inference(nn.Module):
    """Holds endogenous encoders (cycle, state), parametric FiLM pushforward, and OOD encoder."""

    def __init__(
        self,
        n_input: int,
        n_samples: int,
        n_batch: int = 1,
        n_latent_cycle: int = 3,
        n_latent_state: int = 30,
        n_latent_act: int = 10,
        n_latent_ood: int = 8,
        rank_gamma_orth: int = 4,
        cycle_gene_mask: Optional[torch.Tensor] = None,
        state_exclude_mask: Optional[torch.Tensor] = None,
        ood_quarantine_mask: Optional[torch.Tensor] = None,
        pathway_mask: Optional[torch.Tensor] = None,
        cycle_encoder_mode: str = "go_pathway",
        direct_pathway_latent: bool = False,
        n_hidden_per_pathway: int = 16,
        sample_counts: Optional[torch.Tensor] = None,
        is_control_sample: Optional[torch.Tensor] = None,
        r0_smooth: float = 0.45,
        harmonic_basis_mode: str = "saturating_rational",
        df_ood: float = 4.0,
    ):
        super().__init__()
        self.n_input = int(n_input)
        self.n_samples = int(max(n_samples, 1))
        self.n_batch = int(max(n_batch, 1))
        self.use_batch = self.n_batch > 1
        self.n_latent_cycle = int(n_latent_cycle)
        self.n_latent_state = int(n_latent_state)
        self.n_latent_act = int(n_latent_act)
        self.n_latent_orth = int(n_latent_state - n_latent_act)
        self.n_latent_ood = int(n_latent_ood)
        self.r0_smooth = float(r0_smooth)
        self.harmonic_basis_mode = str(harmonic_basis_mode)
        self.df_ood = float(df_ood)

        cyc_m = (
            torch.zeros(self.n_input, dtype=torch.float32)
            if cycle_gene_mask is None
            else torch.as_tensor(cycle_gene_mask, dtype=torch.float32).reshape(-1).clone()
        )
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
        self.register_buffer("cycle_gene_mask", cyc_m, persistent=True)
        self.register_buffer("m_state", (1.0 - st_excl).clamp(0.0, 1.0), persistent=True)
        self.register_buffer("m_ood", (1.0 - ood_quar).clamp(0.0, 1.0), persistent=True)
        self.register_buffer("r_ctrl_support", torch.ones(self.n_input, dtype=torch.float32), persistent=True)
        self.register_buffer(
            "batch_cp10k_offset",
            torch.zeros(self.n_batch, self.n_input, dtype=torch.float32),
            persistent=True,
        )
        self.register_buffer(
            "y_ctrl_cp_0",
            torch.zeros(self.n_input, dtype=torch.float32),
            persistent=True,
        )
        self.register_buffer(
            "w_enc_perp_in",
            torch.zeros(self.n_input, self.n_latent_orth, dtype=torch.float32),
            persistent=True,
        )
        self.register_buffer(
            "w_enc_perp_out",
            torch.zeros(self.n_input, self.n_latent_orth, dtype=torch.float32),
            persistent=True,
        )
        self.register_buffer(
            "has_enc_perp_proj",
            torch.tensor(False, dtype=torch.bool),
            persistent=True,
        )

        self.use_go_cycle_encoder = (cycle_encoder_mode == "go_pathway") and (
            pathway_mask is not None
        )
        if self.use_go_cycle_encoder:
            self.encoder_cycle = PathwayCycleEncoder(
                n_input=self.n_input,
                pathway_mask=pathway_mask,
                n_output=self.n_latent_cycle,
                n_hidden_per_pathway=n_hidden_per_pathway,
                n_hidden=128,
                direct_pathway_latent=direct_pathway_latent,
            )
        else:
            self.encoder_cycle = StandardCycleEncoder(
                n_input=self.n_input,
                n_output=self.n_latent_cycle,
                n_hidden=128,
            )

        self.encoder_state = BasalStateEncoder(
            n_genes=self.n_input,
            n_cycle_shield=0,
            n_latent_act=self.n_latent_act,
            n_latent_state=self.n_latent_state,
            n_hidden=128,
            n_batch_cov=0,
        )

        self.split_film_transition = SplitCausalFiLMTransition(
            n_samples=self.n_samples,
            n_latent_cycle=self.n_latent_cycle,
            n_latent_state=self.n_latent_state,
            n_latent_act=self.n_latent_act,
            rank_gamma_orth=rank_gamma_orth,
            sample_counts=sample_counts,
            is_control_sample=is_control_sample,
        )

        self.encoder_ood = OODResidualEncoder(
            n_genes=self.n_input,
            n_latent_ood=self.n_latent_ood,
            ood_quarantine_mask=ood_quar,
            n_hidden=64,
            df_ood=self.df_ood,
        )

    def encode_endogenous_and_film(
        self,
        x_raw: torch.Tensor,
        sample_idx: torch.Tensor,
        batch_index: Optional[torch.Tensor] = None,
        a_in_live: Optional[torch.Tensor] = None,
        a_out_live: Optional[torch.Tensor] = None,
    ) -> Dict[str, Optional[torch.Tensor]]:
        """Computes u_cycle, u_state, z_cycle, z_state (100% sample_idx-free on u spaces)."""
        x_nonneg = torch.clamp(x_raw, min=0.0)
        lib_counts = x_nonneg.sum(dim=-1, keepdim=True).clamp(min=1.0)
        library_log = torch.log(lib_counts)
        x_cp10k = torch.log1p(x_nonneg * (1e4 / lib_counts))

        cyc_mask = self.cycle_gene_mask.to(device=x_cp10k.device, dtype=x_cp10k.dtype)
        m_st = self.m_state.to(device=x_cp10k.device, dtype=x_cp10k.dtype)

        b_off = None
        if self.use_batch and batch_index is not None:
            b_idx = batch_index.reshape(-1).long().clamp(0, self.n_batch - 1)
            b_off = self.batch_cp10k_offset.to(device=x_cp10k.device, dtype=x_cp10k.dtype)[b_idx]

        emp_go_scores = None
        emp_ribbon_2d = None
        cycle_rel_gate = None
        if self.use_go_cycle_encoder:
            x_cp10k_cyc_full = self.encoder_cycle.compute_robust_cp10k(x_nonneg)
            if b_off is not None:
                x_cp10k_cyc_full = x_cp10k_cyc_full - b_off
            emp_go_scores, emp_ribbon_2d, cycle_rel_gate = (
                self.encoder_cycle.compute_empirical_go_targets(x_cp10k_cyc_full)
            )
            x_cyc = x_cp10k_cyc_full * cyc_mask.unsqueeze(0)
            q_m_cycle, q_v_cycle, u_cycle_sample, u_cycle_go_enc = self.encoder_cycle(
                x_cyc, emp_ribbon_2d=emp_ribbon_2d, cycle_rel_gate=cycle_rel_gate
            )
        else:
            x_cyc_cp = x_cp10k - b_off if b_off is not None else x_cp10k
            x_cyc = x_cyc_cp * cyc_mask.unsqueeze(0)
            q_m_cycle, q_v_cycle, u_cycle_sample, u_cycle_go_enc = self.encoder_cycle(x_cyc)

        # Detached 6D cylindrical harmonics for cycle decoder & OOD, and pure 4D angular
        # mitotic harmonics [c1_sat, s1_sat, c2_sat, s2_sat] (excluding radial r_sat & axial z2)
        # for BasalStateEncoder phase shielding so endogenous proliferation/state is preserved
        c_cycle_det = expand_cylindrical_harmonics(
            q_m_cycle.detach(),
            r0_smooth=self.r0_smooth,
            harmonic_basis_mode=self.harmonic_basis_mode,
        )
        c_cycle_ang_det = (
            c_cycle_det[:, [0, 1, 4, 5]] if self.n_latent_cycle == 3 else c_cycle_det
        )
        x_state_cp = x_cp10k - b_off if b_off is not None else x_cp10k
        m_supp = m_st * self.r_ctrl_support.to(device=x_cp10k.device, dtype=x_cp10k.dtype)
        x_state = x_state_cp * m_supp.unsqueeze(0)
        if self.n_latent_orth > 0 and (a_in_live is not None) and (a_out_live is not None):
            y0_st = self.y_ctrl_cp_0.to(device=x_state.device, dtype=x_state.dtype) * m_supp
            a_in = a_in_live.to(device=x_state.device, dtype=x_state.dtype)
            a_out = a_out_live.to(device=x_state.device, dtype=x_state.dtype)
            dy_st = x_state - y0_st.unsqueeze(0)
            x_state = (x_state - (dy_st @ a_in) @ a_out.transpose(0, 1)) * m_supp.unsqueeze(0)
        elif self.n_latent_orth > 0 and bool(self.has_enc_perp_proj.item()):
            y0_st = self.y_ctrl_cp_0.to(device=x_state.device, dtype=x_state.dtype) * m_supp
            a_in = self.w_enc_perp_in.to(device=x_state.device, dtype=x_state.dtype)
            a_out = self.w_enc_perp_out.to(device=x_state.device, dtype=x_state.dtype)
            dy_st = x_state - y0_st.unsqueeze(0)
            x_state = (x_state - (dy_st @ a_in) @ a_out.transpose(0, 1)) * m_supp.unsqueeze(0)
        q_m_act, q_v_act, u_act_sample = self.encoder_state(x_state)

        u_state_det = F.pad(q_m_act, (0, self.n_latent_orth), value=0.0)
        u_state_sample = F.pad(u_act_sample, (0, self.n_latent_orth), value=0.0)
        q_v_state = F.pad(q_v_act, (0, self.n_latent_orth), value=1e-6)

        z_cycle_det = self.split_film_transition.cycle_film(
            q_m_cycle, sample_idx, cycle_rel_gate=cycle_rel_gate
        )
        z_cycle_sample = (
            self.split_film_transition.cycle_film(
                u_cycle_sample, sample_idx, cycle_rel_gate=cycle_rel_gate
            )
            if self.training
            else z_cycle_det
        )

        z_state_det, z_act_det, delta_z_orth_det = self.split_film_transition.state_film(
            q_m_act, sample_idx
        )
        if self.training:
            z_state_sample, z_act_sample, delta_z_orth_sample = (
                self.split_film_transition.state_film(u_act_sample, sample_idx)
            )
        else:
            z_state_sample, z_act_sample, delta_z_orth_sample = (
                z_state_det,
                z_act_det,
                delta_z_orth_det,
            )

        return {
            "x_cp10k": x_cp10k,
            "x_state_shielded": x_state.detach(),
            "lib_counts": lib_counts,
            "library_log": library_log,
            "q_m_cycle": q_m_cycle,
            "q_v_cycle": q_v_cycle,
            "u_cycle_sample": u_cycle_sample,
            "u_cycle_go_enc": u_cycle_go_enc,
            "emp_go_scores": emp_go_scores,
            "emp_ribbon_2d": emp_ribbon_2d,
            "cycle_reliability_gate": cycle_rel_gate,
            "c_cycle_det": c_cycle_det,
            "c_cycle_ang_det": c_cycle_ang_det,
            "q_m_act": q_m_act,
            "q_v_act": q_v_act,
            "u_act_sample": u_act_sample,
            "q_m_state": u_state_det,
            "q_v_state": q_v_state,
            "u_state_sample": u_state_sample,
            "z_cycle_det": z_cycle_det,
            "z_cycle_sample": z_cycle_sample,
            "z_state_det": z_state_det,
            "z_state_sample": z_state_sample,
            "z_act_det": z_act_det,
            "z_act_sample": z_act_sample,
            "delta_z_orth_det": delta_z_orth_det,
            "delta_z_orth_sample": delta_z_orth_sample,
        }
