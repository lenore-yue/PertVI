"""scvi-tools Model & TrainingPlan for Causal-OT PertVI v0.5.0."""

from typing import Dict, List, Optional, Sequence, Union

import numpy as np
import pandas as pd
import scvi
import torch
from scvi.data import AnnDataManager
from scvi.data.fields import CategoricalObsField, LayerField, NumericalJointObsField
from scvi.dataloaders import DataSplitter
from scvi.model.base import BaseModelClass, RNASeqMixin, VAEMixin
from scvi.train import TrainRunner, TrainingPlan
from torch.optim.lr_scheduler import ReduceLROnPlateau

from ._components import _soft_box_bound
from ._go_mask import GO_PATHWAY_NAMES, build_go_cycle_and_quarantine_masks
from ._module import PertVIModule

_DEFAULT_CONTROL_TOKENS = {
    "ntc",
    "dmso",
    "control",
    "nt",
    "ctrl",
    "non-targeting",
    "vehicle",
    "unperturbed",
}


class PertVITrainingPlan(TrainingPlan):
    """TrainingPlan for Causal-OT PertVI v0.5.0.

    1. Executes train_idx-only Stage-B Fisher/BBP calibration & SVD CAVI warm-start in
       on_train_start iff not module._stage_b_initialized.
    2. Partitions trainable parameters into disjoint decay vs no_decay groups (zero weight
       decay on FiLM tables, Polar-retracted bases W_raw/W_ood_raw/s_ood_raw, px_r, LayerNorm,
       and biases) with an explicit id(p) disjointness and completeness assertion.
    """

    def __init__(
        self,
        module: PertVIModule,
        adata_manager: Optional[AnnDataManager] = None,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        eps: float = 1e-8,
        optimizer: str = "AdamW",
        n_epochs_kl_warmup: Optional[int] = 30,
        **kwargs,
    ):
        # Safely strip any legacy v0.4.x schedule kwargs if passed by external scripts
        for legacy_key in (
            "max_lambda_adv_state",
            "max_lambda_adv_ood",
            "max_lambda_ood",
            "floor_lambda_ood",
            "warmup_epochs",
            "anneal_epochs",
        ):
            kwargs.pop(legacy_key, None)

        super().__init__(
            module,
            lr=lr,
            weight_decay=weight_decay,
            eps=eps,
            optimizer=optimizer,
            n_epochs_kl_warmup=n_epochs_kl_warmup,
            **kwargs,
        )
        self._adata_manager_ref = adata_manager

    def on_train_start(self) -> None:
        super().on_train_start()
        if not bool(self.module._stage_b_initialized.item()):
            dm = getattr(self, "trainer", None)
            datamodule = getattr(dm, "datamodule", None) if dm is not None else None
            am = (
                getattr(datamodule, "adata_manager", None)
                if datamodule is not None
                else None
            ) or self._adata_manager_ref
            if am is not None:
                train_idx = (
                    getattr(datamodule, "train_idx", None)
                    if datamodule is not None
                    else None
                )
                if train_idx is None or len(train_idx) == 0:
                    train_idx = np.arange(am.adata.n_obs)
                train_idx = np.asarray(train_idx, dtype=np.int64)
                x_full = am.get_from_registry("X")
                s_full = np.asarray(am.get_from_registry("sample")).reshape(-1).astype(np.int64)
                b_full = np.asarray(am.get_from_registry("batch")).reshape(-1).astype(np.int64)
                self.module.initialize_stage_b(
                    x_train_raw=x_full[train_idx],
                    sample_train=s_full[train_idx],
                    batch_train=b_full[train_idx],
                )

    def training_step(self, batch, batch_idx):
        film_tr = getattr(
            getattr(self.module, "inference_net", None), "split_film_transition", None
        )
        if film_tr is not None and hasattr(film_tr, "set_kl_warmup_progress"):
            total_ep = float(getattr(self.trainer, "max_epochs", 200) or 200)
            n_batches = float(getattr(self.trainer, "num_training_batches", 1) or 1)
            if (not np.isfinite(n_batches)) or n_batches < 1.0:
                n_batches = 1.0
            ep_cont = float(self.current_epoch) + float(batch_idx) / n_batches
            prog = ep_cont / max(1.0, total_ep)
            film_tr.set_kl_warmup_progress(prog, train_progress=prog)
        return super().training_step(batch, batch_idx)

    def on_train_end(self) -> None:
        film_tr = getattr(
            getattr(self.module, "inference_net", None), "split_film_transition", None
        )
        if film_tr is not None and hasattr(film_tr, "set_kl_warmup_progress"):
            film_tr.set_kl_warmup_progress(1.0, train_progress=1.0)
        super().on_train_end()

    def build_param_groups(self) -> List[Dict[str, object]]:
        """Partitions requires_grad parameters into disjoint decay and no_decay groups."""
        decay_params: List[torch.nn.Parameter] = []
        no_decay_params: List[torch.nn.Parameter] = []

        for name, param in self.module.named_parameters():
            if not param.requires_grad:
                continue
            lname = name.lower()
            is_no_decay = (
                ("split_film_transition" in name)
                or name.endswith("W_raw")
                or name.endswith("W_cyc_pleio_raw")
                or name.endswith("W_ood_raw")
                or name.endswith("s_ood_raw")
                or ("encoder_ood.mean_" in name)
                or ("encoder_ood.decode_gain" in name)
                or ("encoder_ood.var_in" in name)
                or (name == "px_r")
                or name.endswith(".px_r")
                or name.endswith(".bias")
                or ("norm" in lname)
                or ("_ln" in lname)
                or (param.ndim <= 1)
            )
            if is_no_decay:
                no_decay_params.append(param)
            else:
                decay_params.append(param)

        all_trainable = [p for p in self.module.parameters() if p.requires_grad]
        decay_ids = {id(p) for p in decay_params}
        no_decay_ids = {id(p) for p in no_decay_params}
        all_ids = {id(p) for p in all_trainable}

        assert len(decay_ids & no_decay_ids) == 0, (
            "PertVITrainingPlan optimizer groups overlap!"
        )
        assert (decay_ids | no_decay_ids) == all_ids, (
            "PertVITrainingPlan optimizer groups do not match module trainable parameters!"
        )
        assert len(decay_params) + len(no_decay_params) == len(all_trainable), (
            "Duplicate parameter reference detected in optimizer groups!"
        )

        groups: List[Dict[str, object]] = []
        if len(decay_params) > 0:
            groups.append({"params": decay_params, "weight_decay": float(self.weight_decay)})
        if len(no_decay_params) > 0:
            groups.append({"params": no_decay_params, "weight_decay": 0.0})
        return groups

    def configure_optimizers(self):
        param_groups = self.build_param_groups()
        optimizer = self.get_optimizer_creator()(param_groups)
        config = {"optimizer": optimizer}
        if self.reduce_lr_on_plateau:
            scheduler = ReduceLROnPlateau(
                optimizer,
                patience=self.lr_patience,
                factor=self.lr_factor,
                threshold=self.lr_threshold,
                min_lr=self.lr_min,
                threshold_mode="abs",
            )
            config["lr_scheduler"] = {
                "scheduler": scheduler,
                "monitor": self.lr_scheduler_metric,
            }
        return config


class PertVI(RNASeqMixin, VAEMixin, BaseModelClass):
    """Causal-OT PertVI v0.5.5 Model."""

    def __init__(
        self,
        adata,
        n_latent_cycle: int = 3,
        n_latent_state: int = 30,
        n_latent_act: int = 10,
        n_latent_ood: int = 8,
        rank_gamma_orth: int = 4,
        cycle_gene_mask_key: str = "is_cycle_gene",
        control_groups: Optional[Union[str, Sequence[str]]] = None,
        train_indices: Optional[Sequence[int]] = None,
        cycle_encoder_mode: str = "go_pathway",
        cycle_decoder_mode: Optional[str] = None,
        two_tier_cycle_mask: bool = False,
        precomputed_go_masks: Optional[Dict[str, object]] = None,
        direct_pathway_latent: bool = False,
        harmonic_basis_mode: str = "saturating_rational",
        r0_smooth: float = 0.45,
        beta_cyc: float = 0.30,
        beta_cycle_null: float = 3.0,
        sigma_cycle_z: float = 0.03,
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
        **model_kwargs,
    ):
        super().__init__(adata)
        self.two_tier_cycle_mask = bool(two_tier_cycle_mask)

        cat_mapping = np.asarray(
            self.adata_manager.get_state_registry("sample").categorical_mapping
        )
        n_samples = len(cat_mapping)
        cat_str_set = {str(name) for name in cat_mapping}

        sample_codes = np.array(
            self.adata_manager.get_from_registry("sample"), dtype=np.int64, copy=True
        ).reshape(-1)

        if "is_treated" in self.adata_manager.data_registry:
            is_treated_arr = np.array(
                self.adata_manager.get_from_registry("is_treated"),
                dtype=np.float32,
                copy=True,
            ).reshape(-1)
        else:
            is_treated_arr = None

        counts_np = np.bincount(sample_codes, minlength=n_samples).astype(np.float32)
        sample_counts = torch.tensor(np.maximum(counts_np, 1.0), dtype=torch.float32)

        is_ctrl_np = np.zeros(n_samples, dtype=np.float32)
        if control_groups is not None:
            ctrl_targets = (
                {str(control_groups)}
                if isinstance(control_groups, str)
                else {str(g) for g in control_groups}
            )
            if len(ctrl_targets) == 0:
                raise ValueError(
                    "`control_groups` cannot be empty when explicitly provided."
                )
            missing_ctrls = sorted(ctrl_targets - cat_str_set)
            if len(missing_ctrls) > 0:
                examples = [str(c) for c in cat_mapping[:10]]
                raise ValueError(
                    f"Requested control_groups {missing_ctrls} not found in registered sample "
                    f"categories (total={n_samples}, examples={examples})."
                )
            for idx, name in enumerate(cat_mapping):
                if str(name) in ctrl_targets:
                    is_ctrl_np[idx] = 1.0
        else:
            for idx, name in enumerate(cat_mapping):
                if str(name).strip().lower() in _DEFAULT_CONTROL_TOKENS:
                    is_ctrl_np[idx] = 1.0
            if is_treated_arr is not None and is_treated_arr.size == sample_codes.size:
                untreated_codes = np.unique(sample_codes[is_treated_arr < 0.5])
                if len(untreated_codes) > 0:
                    is_ctrl_np[untreated_codes] = 1.0

        if float(is_ctrl_np.sum()) == 0.0:
            examples = [str(c) for c in cat_mapping[:10]]
            raise ValueError(
                "No control samples detected (`is_control_sample.sum() == 0`)! "
                f"Pass `control_groups=[...]` matching your sample column categories "
                f"(total={n_samples}, examples={examples})."
            )

        is_control_sample = torch.tensor(is_ctrl_np, dtype=torch.float32)
        n_obs_total = int(adata.n_obs)

        model_kwargs = dict(model_kwargs)
        if "cycle_encoder_architecture" in model_kwargs:
            arch_override = model_kwargs.pop("cycle_encoder_architecture")
            if arch_override is not None:
                cycle_encoder_mode = str(arch_override)

        use_go_arch = cycle_encoder_mode == "go_pathway"
        fixed_go_info = precomputed_go_masks
        saved_go_masks_serializable = None
        if use_go_arch:
            ctrl_cell_mask = is_ctrl_np[sample_codes] > 0.5
            if train_indices is not None:
                tr_arr = np.asarray(train_indices)
                if tr_arr.dtype == bool:
                    if tr_arr.size != n_obs_total:
                        raise ValueError(
                            f"Boolean `train_indices` length ({tr_arr.size}) != adata.n_obs ({n_obs_total})."
                        )
                    train_mask_np = tr_arr.reshape(-1)
                else:
                    tr_int = tr_arr.reshape(-1).astype(np.int64)
                    if tr_int.size > 0 and (
                        int(tr_int.min()) < 0 or int(tr_int.max()) >= n_obs_total
                    ):
                        raise ValueError(
                            f"`train_indices` out of bounds [0, {n_obs_total}) "
                            f"(min={int(tr_int.min())}, max={int(tr_int.max())})."
                        )
                    train_mask_np = np.zeros(n_obs_total, dtype=bool)
                    train_mask_np[tr_int] = True
                ctrl_cell_mask = ctrl_cell_mask & train_mask_np

            x_data_reg = self.adata_manager.data_registry["X"]
            if x_data_reg.get("attr_name") == "layers":
                x_layer = x_data_reg.get("attr_key")
            else:
                x_reg = self.adata_manager.get_state_registry("X")
                x_layer = (
                    x_reg.original_key
                    if getattr(x_reg, "attr_name", None) == "layers"
                    else None
                )

            go_info = (
                fixed_go_info
                if fixed_go_info is not None
                else build_go_cycle_and_quarantine_masks(
                    adata,
                    cycle_gene_mask_key=cycle_gene_mask_key,
                    control_cell_mask=ctrl_cell_mask,
                    layer=x_layer,
                )
            )
            tirosh_mask = torch.as_tensor(go_info["tirosh_mask"], dtype=torch.bool).detach().cpu()
            cycle_gene_mask = (
                torch.as_tensor(go_info["cycle_hard_mask"], dtype=torch.bool).detach().cpu()
            )
            ood_quarantine_mask = (
                torch.as_tensor(go_info["ood_quarantine_mask"], dtype=torch.bool).detach().cpu()
            )
            pathway_mask = (
                torch.as_tensor(go_info["pathway_mask"], dtype=torch.float32).detach().cpu()
            )
            state_exclude_mask = tirosh_mask if bool(two_tier_cycle_mask) else cycle_gene_mask
            self.go_pathway_names_ = list(go_info.get("pathway_names", GO_PATHWAY_NAMES))
            self.go_gene_audit_df_ = go_info.get("gene_audit_df", None)
            saved_go_masks_serializable = {
                "tirosh_mask": tirosh_mask.clone(),
                "cycle_hard_mask": cycle_gene_mask.clone(),
                "ood_quarantine_mask": ood_quarantine_mask.clone(),
                "pathway_mask": pathway_mask.clone(),
                "pathway_names": list(self.go_pathway_names_),
            }
        else:
            if cycle_gene_mask_key not in adata.var.columns:
                raise ValueError(f"Column '{cycle_gene_mask_key}' not found in adata.var.")
            cycle_mask_array = adata.var[cycle_gene_mask_key].values.astype(bool)
            cycle_gene_mask = torch.tensor(cycle_mask_array, dtype=torch.bool)
            state_exclude_mask = model_kwargs.pop("state_exclude_mask", cycle_gene_mask)
            ood_quarantine_mask = model_kwargs.pop("ood_quarantine_mask", cycle_gene_mask)
            pathway_mask = model_kwargs.pop("pathway_mask", None)
            self.go_pathway_names_ = list(GO_PATHWAY_NAMES) if pathway_mask is not None else []
            self.go_gene_audit_df_ = None

        if cycle_decoder_mode is None:
            cycle_decoder_mode = "go_cylindrical" if use_go_arch else "linear"

        self.module = PertVIModule(
            n_input=self.summary_stats.n_vars,
            n_batch=self.summary_stats.n_batch,
            n_samples=n_samples,
            n_latent_cycle=n_latent_cycle,
            n_latent_state=n_latent_state,
            n_latent_act=n_latent_act,
            n_latent_ood=n_latent_ood,
            rank_gamma_orth=rank_gamma_orth,
            n_obs_total=n_obs_total,
            sample_counts=sample_counts,
            is_control_sample=is_control_sample,
            cycle_gene_mask=cycle_gene_mask,
            state_exclude_mask=state_exclude_mask,
            ood_quarantine_mask=ood_quarantine_mask,
            pathway_mask=pathway_mask,
            cycle_encoder_mode=cycle_encoder_mode,
            cycle_decoder_mode=cycle_decoder_mode,
            direct_pathway_latent=direct_pathway_latent,
            harmonic_basis_mode=harmonic_basis_mode,
            r0_smooth=r0_smooth,
            beta_cyc=beta_cyc,
            beta_cycle_null=beta_cycle_null,
            sigma_cycle_z=sigma_cycle_z,
            beta_state=beta_state,
            beta_ood=beta_ood,
            df_ood=df_ood,
            lambda_uot=lambda_uot,
            tau_uot=tau_uot,
            eps_ot=eps_ot,
            n_sinkhorn_iters=n_sinkhorn_iters,
            m_ctrl_buf=m_ctrl_buf,
            lambda_supp=lambda_supp,
            indep_c1_weight=indep_c1_weight,
            lambda_monge=lambda_monge,
            lambda_monge_cycle=lambda_monge_cycle,
            lambda_indep=lambda_indep,
            lambda_batch=lambda_batch,
            lambda_go_pathway=lambda_go_pathway if use_go_arch else 0.0,
            lambda_ribbon_2d=lambda_ribbon_2d if use_go_arch else 0.0,
            lambda_pleio=lambda_pleio,
            active_var_tau_frac=active_var_tau_frac,
            **model_kwargs,
        )
        self._model_summary_string = (
            "Causal-OT PertVI with Polar-Stiefel Gene-Program Basis, Dual-Euclidean Pleiotropic Cycle Relief, "
            "O(D)-Equivariant Disentanglement, Control-Support Envelope & Globe Escape Hatch (v0.5.6)."
        )
        self.init_params_ = self._get_init_params(locals())
        if isinstance(self.init_params_, dict) and "non_kwargs" in self.init_params_:
            if "train_indices" in self.init_params_["non_kwargs"]:
                self.init_params_["non_kwargs"]["train_indices"] = None
            if saved_go_masks_serializable is not None:
                self.init_params_["non_kwargs"]["precomputed_go_masks"] = (
                    saved_go_masks_serializable
                )

    @classmethod
    def setup_anndata(
        cls,
        adata,
        layer: Optional[str] = None,
        batch_key: Optional[str] = None,
        sample_key: Optional[str] = None,
        treatment_mask_key: Optional[str] = "is_treated",
        **kwargs,
    ):
        setup_method_args = cls._get_setup_method_args(**locals())

        if treatment_mask_key is None or (
            treatment_mask_key == "is_treated" and treatment_mask_key not in adata.obs.columns
        ):
            trt_keys = None
        else:
            trt_keys = [treatment_mask_key]

        anndata_fields = [
            LayerField("X", layer, is_count_data=True),
            CategoricalObsField("batch", batch_key),
            CategoricalObsField("sample", sample_key),
            NumericalJointObsField("is_treated", trt_keys),
        ]
        adata_manager = AnnDataManager(fields=anndata_fields, setup_method_args=setup_method_args)
        adata_manager.register_fields(adata, **kwargs)
        cls.register_manager(adata_manager)

    def train(
        self,
        max_epochs: int = 200,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        n_epochs_kl_warmup: int = 30,
        train_size: float = 0.9,
        validation_size: Optional[float] = None,
        batch_size: int = 256,
        use_gpu: bool = True,
        accelerator: str = "auto",
        devices: Union[int, str] = "auto",
        early_stopping: bool = False,
        plan_kwargs: Optional[dict] = None,
        datasplitter_kwargs: Optional[dict] = None,
        **trainer_kwargs,
    ):
        plan_kwargs = dict(plan_kwargs or {})
        datasplitter_kwargs = dict(datasplitter_kwargs or {})

        # Safely discard any legacy v0.4.x kwargs if passed
        for legacy_kw in (
            "warmup_epochs",
            "anneal_epochs",
            "max_lambda_adv_state",
            "max_lambda_adv_ood",
            "max_lambda_ood",
            "floor_lambda_ood",
        ):
            trainer_kwargs.pop(legacy_kw, None)
            plan_kwargs.pop(legacy_kw, None)

        plan_kwargs.setdefault("lr", lr)
        plan_kwargs.setdefault("weight_decay", weight_decay)
        plan_kwargs.setdefault("n_epochs_kl_warmup", n_epochs_kl_warmup)

        if accelerator == "auto":
            accelerator = "gpu" if (use_gpu and torch.cuda.is_available()) else "cpu"
            devices = 1 if accelerator == "gpu" else "auto"

        data_splitter = DataSplitter(
            self.adata_manager,
            train_size=train_size,
            validation_size=validation_size,
            batch_size=batch_size,
            **datasplitter_kwargs,
        )

        self.module.train()
        training_plan = PertVITrainingPlan(
            self.module,
            adata_manager=self.adata_manager,
            **plan_kwargs,
        )

        if early_stopping:
            trainer_kwargs["early_stopping"] = True
            if "early_stopping_monitor" not in trainer_kwargs:
                trainer_kwargs["early_stopping_monitor"] = "reconstruction_loss_validation"

        runner = TrainRunner(
            self,
            training_plan=training_plan,
            data_splitter=data_splitter,
            max_epochs=max_epochs,
            accelerator=accelerator,
            devices=devices,
            **trainer_kwargs,
        )
        return runner()

    @torch.inference_mode()
    def get_film_diagnostics(self) -> Dict[str, Union[np.ndarray, pd.DataFrame, float]]:
        """Extracts learned Parametric FiLM modulators and Unit-Information CAVI posteriors."""
        was_training = self.module.training
        self.module.eval()
        try:
            sample_names = np.asarray(
                self.adata_manager.get_state_registry("sample").categorical_mapping
            )
            film = self.module.inference_net.split_film_transition
            st_film = film.state_film
            cyc_film = film.cycle_film

            is_ctrl_t = self.module.is_control_sample.detach()
            m_trt = (1.0 - is_ctrl_t).unsqueeze(-1)

            r_u_diag = st_film.u_act_reliability.detach().unsqueeze(0)
            alpha_orth = (m_trt * st_film.alpha_orth_table.detach()).cpu().numpy()
            alpha_act = (m_trt * r_u_diag * st_film.alpha_act_table.detach()).cpu().numpy()
            gamma_act_safe = (
                m_trt * r_u_diag * _soft_box_bound(st_film.gamma_act_table.detach(), -3.0, 3.0)
            ).cpu().numpy()
            gamma_orth_mat = (
                m_trt.unsqueeze(-1)
                * torch.matmul(
                    st_film.gamma_orth_u.detach(),
                    st_film.gamma_orth_v.detach().transpose(-1, -2),
                )
            ).cpu().numpy()

            alpha_state = np.concatenate([alpha_act, alpha_orth], axis=1)
            gamma_par_state = np.concatenate(
                [np.exp(gamma_act_safe) - 1.0, np.zeros_like(alpha_orth)], axis=1
            )
            gamma_perp_state = gamma_orth_mat.reshape(len(sample_names), -1)

            xi_cycle = (m_trt * cyc_film.xi_cycle_table.detach()).cpu().numpy()
            if xi_cycle.shape[1] == 6:
                gamma_par_cycle = xi_cycle[:, 0:3]
                alpha_cycle = xi_cycle[:, 3:6]
            else:
                d_c = film.u_cycle_dim
                gamma_par_cycle = xi_cycle[:, :d_c]
                alpha_cycle = xi_cycle[:, d_c:]

            is_ctrl_np = is_ctrl_t.cpu().numpy()
            counts_np = self.module.sample_counts_train.detach().cpu().numpy()
            tau_orth_np = self.module.eb_tau_orth_sq.detach().cpu().numpy()
            tau_act_np = self.module.eb_tau_act_sq.detach().cpu().numpy()
            tau_gam_np = self.module.eb_tau_gamma_sq.detach().cpu().numpy()
            tau_cyc_np = self.module.eb_tau_cycle_sq.detach().cpu().numpy()

            g_act_state = np.concatenate(
                [
                    np.ones(film.n_latent_act, dtype=np.float32),
                    np.zeros(film.n_latent_orth, dtype=np.float32),
                ]
            )
            g_act_cycle = np.ones(film.u_cycle_dim, dtype=np.float32)

            summary_df = pd.DataFrame(
                {
                    "is_control_sample": is_ctrl_np,
                    "sample_counts": counts_np,
                    "alpha_orth_norm": np.linalg.norm(alpha_orth, axis=1),
                    "alpha_act_norm": np.linalg.norm(alpha_act, axis=1),
                    "alpha_state_norm": np.linalg.norm(alpha_state, axis=1),
                    "gamma_act_norm": np.linalg.norm(gamma_act_safe, axis=1),
                    "gamma_orth_frob": np.linalg.norm(gamma_perp_state, axis=1),
                    "xi_cycle_norm": np.linalg.norm(xi_cycle, axis=1),
                    "eb_tau_orth_sq": tau_orth_np,
                    "eb_tau_act_sq": tau_act_np,
                },
                index=pd.Index(sample_names, name="sample"),
            )

            return {
                "sample_names": sample_names,
                "is_control_sample": is_ctrl_np,
                "sample_counts": counts_np,
                "snr_state": g_act_state.copy(),
                "g_act_state": g_act_state,
                "alpha_orth": alpha_orth,
                "alpha_act": alpha_act,
                "alpha_state": alpha_state,
                "gamma_act": gamma_act_safe,
                "gamma_orth_matrix": gamma_orth_mat,
                "gamma_par_state": gamma_par_state,
                "gamma_perp_state": gamma_perp_state,
                "shrunk_mu_state": np.zeros((len(sample_names), film.u_state_dim), dtype=np.float32),
                "snr_cycle": g_act_cycle.copy(),
                "g_act_cycle": g_act_cycle,
                "xi_cycle": xi_cycle,
                "gamma_par_cycle": gamma_par_cycle,
                "gamma_perp_cycle": np.zeros((len(sample_names), 0), dtype=np.float32),
                "alpha_cycle": alpha_cycle,
                "shrunk_mu_cycle": np.zeros((len(sample_names), film.u_cycle_dim), dtype=np.float32),
                "eb_tau_orth_sq": tau_orth_np,
                "eb_tau_act_sq": tau_act_np,
                "eb_tau_gamma_sq": tau_gam_np,
                "eb_tau_cycle_sq": tau_cyc_np,
                "v0_cell": float(self.module.v0_cell.item()),
                "v0_cyc_cell": float(self.module.v0_cyc_cell.item()),
                "summary_df": summary_df,
            }
        finally:
            self.module.train(was_training)

    @torch.inference_mode()
    def get_latent_representation(
        self,
        adata=None,
        indices=None,
        batch_size: Optional[int] = None,
    ) -> Dict[str, np.ndarray]:
        self._check_if_trained(warn=False)
        was_training = self.module.training
        self.module.eval()
        try:
            adata = self._validate_anndata(adata)
            scdl = self._make_data_loader(
                adata=adata, indices=indices, batch_size=batch_size
            )

            latent_spaces: Dict[str, list] = {
                "u_cycle": [],
                "u_state": [],
                "v_ood": [],
                "u_cycle_src": [],
                "u_state_src": [],
                "z_cycle": [],
                "z_state": [],
                "z_shift": [],
                "z_base": [],
                "z_final": [],
            }
            opt_keys = ("v_decode_det", "u_cycle_go", "z_cycle_go", "u_cycle_go_enc", "emp_go_scores")
            opt_buffers = {k: [] for k in opt_keys}

            for tensors in scdl:
                inference_inputs = self.module._get_inference_input(tensors)
                outputs = self.module.inference(**inference_inputs)

                for key in latent_spaces:
                    latent_spaces[key].append(outputs[key].cpu().numpy())

                for k in opt_keys:
                    if k in outputs and outputs[k] is not None:
                        opt_buffers[k].append(outputs[k].cpu().numpy())

            out_dict: Dict[str, np.ndarray] = {
                key: np.concatenate(vals, axis=0) for key, vals in latent_spaces.items()
            }
            for k in opt_keys:
                if len(opt_buffers[k]) > 0:
                    out_dict[k] = np.concatenate(opt_buffers[k], axis=0)
            return out_dict
        finally:
            self.module.train(was_training)

    @torch.inference_mode()
    def get_disentangled_latents(
        self,
        adata=None,
        indices=None,
        batch_size: Optional[int] = None,
        populate_obsm: bool = True,
        z_act_scale: float = 1.0,
        z_view_key: str = "X_z_state_view",
    ) -> Dict[str, np.ndarray]:
        """Extracts disentangled latent spaces and optionally builds `[z_act_scale * z_act, z_perp]`."""
        from .downstream import build_z_state_view

        target_adata = self._validate_anndata(adata)
        lats = self.get_latent_representation(
            adata=target_adata, indices=indices, batch_size=batch_size
        )
        view_arr = build_z_state_view(
            lats, z_act_scale=z_act_scale, n_latent_act=int(self.module.n_latent_act)
        )
        if float(z_act_scale) != 1.0:
            lats["z_state_view"] = view_arr
        if populate_obsm and indices is None:
            for k, arr in lats.items():
                target_adata.obsm[str(z_view_key) if k == "z_state_view" else f"X_{k}"] = arr
        return lats

    @torch.inference_mode()
    def get_basal_denoised_expression(
        self,
        adata=None,
        indices=None,
        genes: Optional[Sequence[str]] = None,
        batch_ref: Optional[int] = 0,
        return_log1p_cp10k: bool = True,
        target_sum: float = 10000.0,
        return_numpy: bool = False,
        batch_size: int = 1024,
    ) -> Union[pd.DataFrame, np.ndarray]:
        """Evaluates exact pure basal denoised expression on u_state (z_cycle = 0, z_perp = 0)."""
        self._check_if_trained(warn=False)
        was_training = self.module.training
        self.module.eval()
        try:
            adata = self._validate_anndata(adata)
            scdl = self._make_data_loader(adata=adata, indices=indices, batch_size=batch_size)
            gen = self.module.generative_net
            w_orth, w_orth_w = gen.get_stiefel_basis(return_whitened=True)
            gene_idx_t = None
            col_names = list(adata.var_names)
            if genes is not None:
                var_list = [str(g) for g in adata.var_names]
                upper_to_idx = {g.upper(): i for i, g in enumerate(var_list)}
                missing = [g for g in genes if str(g).upper() not in upper_to_idx]
                if len(missing) > 0:
                    raise ValueError(f"Requested genes not found in adata.var_names: {missing}")
                g_idx = [upper_to_idx[str(g).upper()] for g in genes]
                gene_idx_t = torch.tensor(g_idx, dtype=torch.long, device=w_orth.device)
                col_names = [str(g) for g in genes]

            chunks = []
            for tensors in scdl:
                inf_out = self.module.inference(**self.module._get_inference_input(tensors))
                u_st = inf_out["u_state"]
                z_cy0 = torch.zeros_like(inf_out["u_cycle"])
                b_idx = (
                    (
                        torch.full((u_st.shape[0],), int(batch_ref), dtype=torch.long, device=u_st.device)
                        if batch_ref is not None
                        else inf_out["batch_index"]
                    )
                    if self.module.use_batch
                    else None
                )
                eta_basal, _ = gen.compute_on_manifold_logits(
                    z_cy0, u_st, batch_index=b_idx, w_orth_cached=w_orth, w_orth_whitened_cached=w_orth_w
                )
                px_basal = torch.softmax(eta_basal, dim=-1)
                if gene_idx_t is not None:
                    px_basal = px_basal.index_select(1, gene_idx_t)
                val = (
                    torch.log1p(float(target_sum) * px_basal)
                    if bool(return_log1p_cp10k)
                    else float(target_sum) * px_basal
                )
                chunks.append(val.cpu().numpy().astype(np.float32))

            expr_arr = np.concatenate(chunks, axis=0)
            if bool(return_numpy):
                return expr_arr
            obs_names = adata.obs_names if indices is None else adata[indices].obs_names
            return pd.DataFrame(expr_arr, index=obs_names, columns=col_names)
        finally:
            self.module.train(was_training)

    @torch.inference_mode()
    def get_normalized_expression(
        self,
        adata=None,
        indices=None,
        transform_batch: Optional[str] = None,
        transform_sample: Optional[str] = None,
        include_ood: bool = False,
        target_sum: float = 10000.0,
        batch_size: int = 128,
    ) -> pd.DataFrame:
        """Computes normalized expression (defaults to causal Stage-1 on-manifold expression)."""
        self._check_if_trained(warn=False)
        was_training = self.module.training
        self.module.eval()
        try:
            adata = self._validate_anndata(adata)
            scdl = self._make_data_loader(adata=adata, indices=indices, batch_size=batch_size)

            target_batch_idx = None
            if transform_batch is not None:
                batch_mapping = self.adata_manager.get_state_registry("batch").categorical_mapping
                if transform_batch not in batch_mapping:
                    raise ValueError(f"Batch '{transform_batch}' not found.")
                target_batch_idx = int(np.where(batch_mapping == transform_batch)[0][0])

            target_sample_idx = None
            target_is_treated = None
            if transform_sample is not None:
                sample_mapping = self.adata_manager.get_state_registry("sample").categorical_mapping
                if transform_sample not in sample_mapping:
                    raise ValueError(f"Sample '{transform_sample}' not found.")
                target_sample_idx = int(np.where(sample_mapping == transform_sample)[0][0])
                target_is_treated = 1.0 - float(
                    self.module.is_control_sample[target_sample_idx].item()
                )

            exprs = []
            scale_key = "px_scale_stage2" if bool(include_ood) else "px_scale_on"
            for tensors in scdl:
                if target_sample_idx is not None:
                    tensors["sample"] = torch.full_like(tensors["sample"], target_sample_idx)
                    if "is_treated" in tensors and target_is_treated is not None:
                        tensors["is_treated"] = torch.full_like(
                            tensors["is_treated"], target_is_treated
                        )

                inference_inputs = self.module._get_inference_input(tensors)
                inference_outputs = self.module.inference(**inference_inputs)
                generative_inputs = self.module._get_generative_input(tensors, inference_outputs)
                if (
                    target_batch_idx is not None
                    and self.module.use_batch
                    and scvi.REGISTRY_KEYS.BATCH_KEY in tensors
                ):
                    tgt_b = torch.full_like(
                        tensors[scvi.REGISTRY_KEYS.BATCH_KEY].long().view(-1),
                        target_batch_idx,
                        device=inference_outputs["z_state"].device,
                    )
                    eta_on_tgt, _ = self.module.generative_net.compute_on_manifold_logits(
                        inference_outputs["z_cycle"],
                        inference_outputs["z_state"],
                        batch_index=tgt_b,
                        w_orth_cached=inference_outputs["w_orth"],
                        w_orth_whitened_cached=inference_outputs["w_orth_whitened"],
                    )
                    generative_inputs["eta_on_det"] = eta_on_tgt
                    generative_inputs["eta_on_sample"] = eta_on_tgt
                    generative_inputs["eta_stage1a_sample"] = eta_on_tgt
                generative_outputs = self.module.generative(**generative_inputs)

                exprs.append(generative_outputs[scale_key].cpu().numpy() * float(target_sum))

            exprs_array = np.concatenate(exprs, axis=0)
            obs_names = adata.obs_names if indices is None else adata[indices].obs_names
            return pd.DataFrame(exprs_array, index=obs_names, columns=adata.var_names)
        finally:
            self.module.train(was_training)
