"""
Downstream Analysis Module for PertVI Models.

This module provides tools for downstream analysis of trained PertVI models,
focusing on latent space perturbation geometry, empirical state displacements,
and condition-specific regulatory dynamics.
"""

from typing import Dict, List, Optional, Tuple, Union
import math
import warnings
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.spatial.distance import pdist, squareform
from scipy.stats import chi2
import torch
import torch.nn.functional as F


def _infer_n_latent_act(
    z_arr: np.ndarray,
    u_arr: Optional[np.ndarray] = None,
    model: Optional[object] = None,
) -> int:
    if model is not None and hasattr(getattr(model, "module", None), "n_latent_act"):
        return int(model.module.n_latent_act)
    if u_arr is not None and u_arr.ndim == 2:
        if u_arr.shape[1] < z_arr.shape[1]:
            return int(u_arr.shape[1])
        nz = np.where(np.any(u_arr != 0.0, axis=0))[0]
        return int(nz[-1]) + 1 if nz.size > 0 else 0
    return min(10, int(z_arr.shape[1]))


def build_z_state_view(
    data: Union[np.ndarray, Dict[str, np.ndarray], object],
    z_act_scale: float = 1.0,
    n_latent_act: Optional[int] = None,
    model: Optional[object] = None,
    state_key: str = "X_z_state",
    obsm_key_out: Optional[str] = None,
) -> np.ndarray:
    """Construct downstream visualization view ``[z_act_scale * z_act, z_perp]`` without retraining.

    Scales the leading ``n_latent_act`` basal coordinates (``z_act``) relative to the
    orthogonal perturbation-response coordinates (``z_perp``) for single-cell k-NN / UMAP
    visualization (``z_act_scale=1.0`` returns exact native ``z_state``; ``z_act_scale=0.5``
    lowers the Pythagorean k-NN detachment threshold while preserving basal manifold connectivity).
    """
    s = float(z_act_scale)
    if (not math.isfinite(s)) or s < 0.0:
        raise ValueError(f"z_act_scale must be a finite float >= 0.0, got {z_act_scale!r}.")
    u_arr: Optional[np.ndarray] = None
    if isinstance(data, np.ndarray):
        z_arr = data
    elif isinstance(data, dict):
        if "z_state" not in data:
            raise KeyError("Latent dict must contain 'z_state'.")
        z_arr = np.asarray(data["z_state"])
        u_arr = np.asarray(data["u_state"]) if "u_state" in data else None
    elif hasattr(data, "obsm"):
        if state_key not in data.obsm:
            raise KeyError(f"state_key '{state_key}' not found in adata.obsm.")
        z_arr = np.asarray(data.obsm[state_key])
        u_arr = np.asarray(data.obsm["X_u_state"]) if "X_u_state" in data.obsm else None
    else:
        raise TypeError("`data` must be a 2D np.ndarray, latent dict, or AnnData object.")
    d_act = _infer_n_latent_act(z_arr, u_arr, model) if n_latent_act is None else int(n_latent_act)
    if z_arr.ndim != 2 or d_act < 0 or d_act > z_arr.shape[1]:
        raise ValueError(f"Invalid z_state shape {z_arr.shape} or n_latent_act={d_act}.")
    out_dtype = z_arr.dtype if np.issubdtype(z_arr.dtype, np.floating) else np.float32
    z_view = np.array(z_arr, dtype=out_dtype, copy=True)
    if s != 1.0 and d_act > 0:
        z_view[:, :d_act] *= out_dtype.type(s)
    if obsm_key_out is not None and hasattr(data, "obsm"):
        data.obsm[str(obsm_key_out)] = z_view
    return z_view


def compute_elsd(
    adata,
    condition_key: str = "condition",
    pert_key: str = "perturbed_gene_name",
    control_group: Union[str, List[str]] = "NTC",
    control_name: Optional[Union[str, List[str]]] = None,
    control: Optional[Union[str, List[str]]] = None,
    latent_key: str = "X_u_state",
    conditions: Optional[List[str]] = None,
    perturbations: Optional[List[str]] = None,
    min_cells: int = 5,
) -> Dict[str, pd.DataFrame]:
    """
    Compute Empirical Latent State Displacement (ELSD) for each condition.

    The ELSD metric quantifies the perturbation effect as the empirical displacement
    of the perturbed cell population from the control cell population in a given
    representation space (latent or gene expression):

        d_p(c) = E_{i in Cells(p, c)} [v_i] - E_{j in Cells(control, c)} [v_j]

    Parameters
    ----------
    adata : AnnData
        Annotated single-cell dataset containing cell metadata and latent/gene representations.
    condition_key : str, default 'condition'
        Column name in adata.obs identifying experimental conditions / timepoints (e.g. 'Stim8hr', 'Stim48hr').
    pert_key : str, default 'perturbed_gene_name'
        Column name in adata.obs identifying genetic perturbations.
    control_group : str or list of str, default 'NTC'
        Identifier(s) for negative control / unperturbed cells in pert_key (e.g. 'NTC', 'control', ['NTC_1', 'NTC_2']).
    control_name : str or list of str, optional
        Alias for control_group for backwards compatibility.
    control : str or list of str, optional
        Convenience alias for control_group.
    latent_key : str, default 'X_u_state'
        Key in adata.obsm (e.g. 'X_u_state', 'X_z_state', 'X_z_final') or adata.layers
        (e.g. 'X_pertvi_log1p') to extract representation vectors.
    conditions : list of str, optional
        Specific conditions to analyze. If None, uses all unique conditions in adata.obs[condition_key].
    perturbations : list of str, optional
        Specific perturbations to compute. If None, uses all unique perturbations except control_group.
    min_cells : int, default 5
        Minimum number of cells required for a (perturbation, condition) pair to be computed.

    Returns
    -------
    dict of {str: pd.DataFrame}
        Dictionary mapping each condition name to a DataFrame of shape (n_features, n_perturbations),
        where each column represents the displacement vector d_p(c).
    """
    if condition_key not in adata.obs.columns:
        raise ValueError(f"condition_key '{condition_key}' not found in adata.obs.")
    if pert_key not in adata.obs.columns:
        raise ValueError(f"pert_key '{pert_key}' not found in adata.obs.")

    # Resolve control group identifier(s)
    if control is not None:
        control_group = control
    elif control_name is not None:
        control_group = control_name

    if isinstance(control_group, str):
        control_list = [control_group]
    else:
        control_list = list(control_group)

    # Retrieve representation data
    if latent_key in adata.obsm:
        rep_data = adata.obsm[latent_key]
        feature_names = [f"{latent_key}_{i}" for i in range(rep_data.shape[1])]
    elif latent_key in adata.layers:
        rep_data = adata.layers[latent_key]
        feature_names = list(adata.var_names)
    elif latent_key == "X":
        rep_data = adata.X
        feature_names = list(adata.var_names)
    else:
        raise KeyError(
            f"latent_key '{latent_key}' not found in adata.obsm, adata.layers, or adata.X."
        )

    all_conditions = adata.obs[condition_key].unique()
    if conditions is None:
        conditions = list(all_conditions)

    all_perts = adata.obs[pert_key].unique()
    if perturbations is None:
        perturbations = [p for p in all_perts if p not in control_list]

    elsd_by_condition: Dict[str, pd.DataFrame] = {}

    for cond in conditions:
        cond_mask = np.asarray(adata.obs[condition_key] == cond, dtype=bool)
        ctrl_mask = cond_mask & np.asarray(adata.obs[pert_key].isin(control_list), dtype=bool)

        if ctrl_mask.sum() < min_cells:
            raise ValueError(
                f"Condition '{cond}' has insufficient control cells ({ctrl_mask.sum()} < {min_cells}) "
                f"matching control group {control_list} in column '{pert_key}'."
            )

        ctrl_rep = rep_data[ctrl_mask]
        if sparse.issparse(ctrl_rep):
            ctrl_mean = np.array(ctrl_rep.mean(axis=0)).flatten()
        else:
            ctrl_mean = np.mean(ctrl_rep, axis=0)

        cond_disp: Dict[str, np.ndarray] = {}

        for p in perturbations:
            p_mask = cond_mask & np.asarray(adata.obs[pert_key] == p, dtype=bool)
            if p_mask.sum() < min_cells:
                continue

            p_rep = rep_data[p_mask]
            if sparse.issparse(p_rep):
                p_mean = np.array(p_rep.mean(axis=0)).flatten()
            else:
                p_mean = np.mean(p_rep, axis=0)

            disp_vec = p_mean - ctrl_mean
            cond_disp[p] = disp_vec

        df_disp = pd.DataFrame(cond_disp, index=feature_names)
        elsd_by_condition[cond] = df_disp

    return elsd_by_condition


def compute_pairwise_alignment(
    elsd_dict: Dict[str, pd.DataFrame],
    metric: str = "cosine",
) -> Dict[str, pd.DataFrame]:
    """
    Compute pairwise similarity or correlation matrices between perturbations for each condition.

    Parameters
    ----------
    elsd_dict : dict of {str: pd.DataFrame}
        Output from `compute_elsd`, mapping condition names to feature-by-perturbation DataFrames.
    metric : {'cosine', 'pearson', 'spearman', 'dot_product'}, default 'cosine'
        Alignment metric to evaluate between displacement vectors.

    Returns
    -------
    dict of {str: pd.DataFrame}
        Dictionary mapping each condition name to a symmetric (n_perts x n_perts) similarity matrix.
    """
    similarity_by_condition: Dict[str, pd.DataFrame] = {}

    for cond, df_disp in elsd_dict.items():
        perts = list(df_disp.columns)
        X = df_disp.values.T  # shape: (n_perts, n_features)

        if metric == "cosine":
            # Normalized cosine similarity: <u, v> / (||u|| * ||v||)
            norms = np.linalg.norm(X, axis=1, keepdims=True)
            norms[norms == 0] = 1e-12
            X_norm = X / norms
            sim_mat = np.dot(X_norm, X_norm.T)
        elif metric == "pearson":
            sim_mat = df_disp.corr(method="pearson").values
        elif metric == "spearman":
            sim_mat = df_disp.corr(method="spearman").values
        elif metric == "dot_product":
            sim_mat = np.dot(X, X.T)
        else:
            raise ValueError(f"Unsupported metric: '{metric}'. Use 'cosine', 'pearson', 'spearman', or 'dot_product'.")

        similarity_by_condition[cond] = pd.DataFrame(sim_mat, index=perts, columns=perts)

    return similarity_by_condition


def build_pathway_incidence_matrix(
    pathway_dict: Dict[str, List[str]],
    gene_names: List[str],
    normalize_rows: bool = True,
) -> Tuple[np.ndarray, List[str]]:
    """
    Construct a pathway-by-gene incidence matrix M in R^{K x G}.

    Parameters
    ----------
    pathway_dict : dict of {str: list of str}
        Dictionary mapping pathway names to lists of gene symbols.
    gene_names : list of str
        Ordered list of G gene symbols matching the model feature space.
    normalize_rows : bool, default True
        If True, each row is normalized by 1 / |G_k \cap genes| so that
        M @ Delta Y computes the mean gene displacement within each pathway.

    Returns
    -------
    M : np.ndarray
        Incidence matrix of shape (n_pathways, n_genes).
    pathway_names : list of str
        List of retained pathway names.
    """
    gene_to_idx = {g: i for i, g in enumerate(gene_names)}
    n_genes = len(gene_names)
    
    rows = []
    retained_names = []

    for name, gset in pathway_dict.items():
        indices = [gene_to_idx[g] for g in gset if g in gene_to_idx]
        if len(indices) == 0:
            continue
        
        row = np.zeros(n_genes, dtype=np.float32)
        if normalize_rows:
            row[indices] = 1.0 / len(indices)
        else:
            row[indices] = 1.0

        rows.append(row)
        retained_names.append(name)

    if len(rows) == 0:
        raise ValueError("None of the genes in pathway_dict overlap with gene_names.")

    M = np.stack(rows, axis=0)
    return M, retained_names


def calibrate_ncg_null(
    scores_df: pd.DataFrame,
    ncg_list: List[str],
    min_std: float = 1e-6,
) -> pd.DataFrame:
    """
    Standardize feature or pathway scores using negative control genes (NCGs).

    For each feature k:
        Z_p(k) = (S_p(k) - mu_NCG(k)) / sigma_NCG(k)

    This ensures that under the null hypothesis of no biological effect:
        E[Z_NCG] = 0 and Var(Z_NCG) = 1.

    Parameters
    ----------
    scores_df : pd.DataFrame
        DataFrame of shape (n_features, n_perturbations).
    ncg_list : list of str
        List of negative control gene identifiers present in scores_df.columns.
    min_std : float, default 1e-6
        Clipping floor for standard deviation to avoid division by zero.

    Returns
    -------
    pd.DataFrame
        Calibrated Z-score DataFrame of identical shape.
    """
    present_ncgs = [c for c in ncg_list if c in scores_df.columns]
    if len(present_ncgs) < 2:
        raise ValueError(
            f"Insufficient NCGs found in scores_df columns (found {len(present_ncgs)}, need at least 2)."
        )

    mu_ncg = scores_df[present_ncgs].mean(axis=1)
    std_ncg = scores_df[present_ncgs].std(axis=1).clip(lower=min_std)

    z_df = scores_df.sub(mu_ncg, axis=0).div(std_ncg, axis=0)
    return z_df


def calibrate_pool_null(
    scores_df: pd.DataFrame,
    min_std: float = 1e-6,
) -> pd.DataFrame:
    """
    Standardize feature or pathway scores using all perturbations in the pool.

    For each feature k:
        Z_p(k) = (S_p(k) - mu_pool(k)) / sigma_pool(k)

    Parameters
    ----------
    scores_df : pd.DataFrame
        DataFrame of shape (n_features, n_perturbations).
    min_std : float, default 1e-6
        Clipping floor for standard deviation to avoid division by zero.

    Returns
    -------
    pd.DataFrame
        Standardized Z-score DataFrame of identical shape.
    """
    mu_pool = scores_df.mean(axis=1)
    std_pool = scores_df.std(axis=1).clip(lower=min_std)
    z_df = scores_df.sub(mu_pool, axis=0).div(std_pool, axis=0)
    return z_df


def project_to_pathways(
    gene_disp_dict: Dict[str, pd.DataFrame],
    pathway_dict: Dict[str, List[str]],
    gene_names: Optional[List[str]] = None,
    calibrate_ncg: bool = True,
    ncg_list: Optional[List[str]] = None,
) -> Dict[str, pd.DataFrame]:
    """
    Project gene-level displacement vectors to pathway-level activation scores.

        P_p(c) = M @ Delta Y_p(c)

    Parameters
    ----------
    gene_disp_dict : dict of {str: pd.DataFrame}
        Output from `compute_elsd` on gene representations (shape: n_genes x n_perts).
    pathway_dict : dict of {str: list of str}
        Dictionary mapping pathway names to member genes.
    gene_names : list of str, optional
        Gene symbols. If None, inferred from gene_disp_dict index.
    calibrate_ncg : bool, default True
        If True, standardizes scores by NCG distribution using `calibrate_ncg_null`.
    ncg_list : list of str, optional
        List of NCG perturbation names. Required if calibrate_ncg is True.

    Returns
    -------
    dict of {str: pd.DataFrame}
        Dictionary mapping condition names to pathway score DataFrames (shape: n_pathways x n_perts).
    """
    first_cond = next(iter(gene_disp_dict.keys()))
    if gene_names is None:
        gene_names = list(gene_disp_dict[first_cond].index)

    M, pathway_names = build_pathway_incidence_matrix(
        pathway_dict=pathway_dict,
        gene_names=gene_names,
        normalize_rows=True,
    )

    pathway_by_condition: Dict[str, pd.DataFrame] = {}

    for cond, df_gene in gene_disp_dict.items():
        perts = list(df_gene.columns)
        # Compute P = M @ Delta Y (shape: n_pathways x n_perts)
        P = M @ df_gene.values
        df_path = pd.DataFrame(P, index=pathway_names, columns=perts)

        if calibrate_ncg:
            if ncg_list is None:
                raise ValueError("ncg_list must be provided when calibrate_ncg=True.")
            df_path = calibrate_ncg_null(df_path, ncg_list=ncg_list)

        pathway_by_condition[cond] = df_path

    return pathway_by_condition


def build_pathway_head_operator(
    model,
    pathway_dict: Dict[str, List[str]],
    gene_names: Optional[List[str]] = None,
) -> Tuple[np.ndarray, List[str]]:
    """
    Construct the direct Decoder Pathway Operator: W_pathway = M @ W_head.

    This linear operator projects 128-dimensional hidden decoder activations directly
    into K-dimensional pathway space, bypassing intermediate 10,004-dimensional gene space:
        P_p(c) = W_pathway @ Delta h_p(c)

    Parameters
    ----------
    model : PertVI
        Trained PertVI model instance.
    pathway_dict : dict of {str: list of str}
        Dictionary mapping pathway names to gene lists.
    gene_names : list of str, optional
        Gene names in model order. If None, extracted from model.adata_manager.

    Returns
    -------
    W_pathway : np.ndarray
        Array of shape (n_pathways, 128).
    pathway_names : list of str
        Retained pathway names.
    """
    if gene_names is None:
        if (
            hasattr(model, "adata_manager")
            and model.adata_manager is not None
            and "X_pertvi_log1p" in model.adata_manager.data_registry
        ):
            try:
                gene_names = list(model.adata_manager.get_state_registry("X_pertvi_log1p").column_names)
            except Exception:
                if hasattr(model, "adata") and model.adata is not None:
                    gene_names = list(model.adata.var_names)
                else:
                    raise ValueError("gene_names must be provided if model has no attached adata.")
        elif hasattr(model, "adata") and model.adata is not None:
            gene_names = list(model.adata.var_names)
        else:
            raise ValueError("gene_names must be provided if model has no attached adata.")

    M, pathway_names = build_pathway_incidence_matrix(
        pathway_dict=pathway_dict,
        gene_names=gene_names,
        normalize_rows=True,
    )

    # Extract W_head: (n_genes, 128 + D_perp) on v0.5.0 Stiefel or (n_genes, 128) legacy
    gen = model.module.generative_net
    if getattr(gen, "is_v050_stiefel", False):
        W_head = gen.get_effective_state_head_weight().detach().cpu().numpy()
    else:
        W_head = gen.main_head.weight.detach().cpu().numpy()
    W_pathway = M @ W_head

    return W_pathway, pathway_names


def compute_counterfactual_causal_score(
    adata,
    model,
    condition_key: str = "condition",
    pert_key: str = "perturbed_gene_name",
    control_group: Union[str, List[str]] = "NTC",
    control_name: Optional[Union[str, List[str]]] = None,
    control: Optional[Union[str, List[str]]] = None,
    latent_key: str = "X_u_state",
    conditions: Optional[List[str]] = None,
    perturbations: Optional[List[str]] = None,
    apply_layer_norm: bool = True,
    inject_film: Optional[bool] = None,
    film_mode: str = "perturbation",
    compute_pathways: bool = False,
    pathway_dict: Optional[Dict[str, List[str]]] = None,
    W_pathway: Optional[Union[np.ndarray, torch.Tensor]] = None,
    pathway_names: Optional[List[str]] = None,
    return_gene_scores: Optional[bool] = None,
    calibrate_ncg: bool = False,
    ncg_list: Optional[List[str]] = None,
    standardize: bool = True,
    batch_index: int = 0,
    ood_val: float = 0.0,
    min_cells: int = 5,
    return_hidden: bool = False,
    scale: str = "cp10k_log1p",
    debias_null: bool = True,
    include_cycle_pleio: bool = False,
    cycle_latent_key: str = "X_u_cycle",
    device: Optional[Union[str, torch.device]] = None,
) -> Union[
    Dict[str, pd.DataFrame],
    Tuple[Dict[str, pd.DataFrame], Dict[str, pd.DataFrame]],
    Tuple[Dict[str, pd.DataFrame], ...],
]:
    """
    Compute Counterfactual Causal Score (CCS) via Latent Generative Pushforward.

    Evaluates the counterfactual causal effect of genetic perturbations by intervening on the
    unperturbed control cell population P_NTC(c) in the latent state manifold R^d_u,
    bypassing observational selection bias, cell cycle imbalance, and technical nuisance.

    Supports both gene-level pushforward displacement Delta Y_p(c) in R^G and optional
    canonical pathway projections P_p(c) in R^K via direct linear operators.

    Mathematical Principles (Pearl SCM & Rubin Potential Outcomes):
    --------------------------------------------------------------
    1. Latent State Displacement:
           d_p(c) = E_{i in Cells(p, c)} [u_i] - E_{j in Cells(NTC, c)} [u_j] in R^30

    2. Counterfactual Intervention (Pearl's do-calculus):
       - Coupled-CCS / State-CCS: u_j^(cf) = u_j^(NTC) + d_p(c)   for u_j ~ P_NTC(c)
       - Direct-FiLM (film_mode='direct_film'): u_j^(cf) = u_j^(NTC)   (d_p(c) == 0)

    3. Latent Transduction Modulation (inject_film / film_mode):
       - 'perturbation' / 'coupled' or inject_film=True (Coupled-CCS):
           Applies perturbation Split-FiLM T_p to shifted u_j^(cf) = u_j^(NTC) + d_p(c),
           capturing the total on-manifold causal effect.
       - 'direct_film' / 'direct' / 'film_only' / 'orth_film' (Direct-FiLM CCS):
           Applies perturbation Split-FiLM T_p directly to unshifted control cells
           u_j^(cf) = u_j^(NTC) (d_p(c) == 0, without subtracting active-state sampling
           variance). Three-regime validity under PertVI v0.5.9:
             * Regime II (Off-manifold / W_orth + W_denovo_m / drug MoA / GxE): Valid &
               uniquely unconfounded by compositional or lineage shifts on scale='cp10k_log1p'.
             * Regime I (Pure endogenous u_act trajectory arrests/shifts): Blind by mathematical
               construction because W_orth is G_F-orthogonal to the control state basis; captured
               by State-CCS instead.
             * Regime III (Sub-MP-edge / low-N_s perturbations): Shrunk to 0 by CAVI FDR control.
           Always report the orthogonal triad (State-CCS, Direct-FiLM, Coupled-CCS) together.
       - 'control' / 'state' / 'pure' / 'none' or inject_film=False (State-CCS):
           Holds Split-FiLM at the control identity baseline on u_j^(cf) = u_j^(NTC) + d_p(c).

    4. Invariant Generative Pushforward:
           Delta h_p(c) = E_{u_j ~ P_NTC(c)} [ h(z_j^(cf)) - h(z_j^(NTC)) ] in R^128

    5. Gene-Level Pushforward Displacement (Delta Y_p):
           Delta Y_p(c) = W_head @ Delta h_p(c) in R^G

    6. Direct Pathway Operator Projection (P_p):
           P_p(c) = W_pathway @ Delta h_p(c) = (M @ W_head) @ Delta h_p(c) in R^K

    7. Pathway Standardization (NCG null or Pool null):
       - If calibrate_ncg=True:
           Z_p(k) = (P_p(k) - mu_NCG(k)) / sigma_NCG(k)
       - If calibrate_ncg=False:
           Z_p(k) = (P_p(k) - mu_pool(k)) / sigma_pool(k)
           (Significant cutoff is based on the distribution of all perturbations in the pool).

    Parameters
    ----------
    adata : AnnData
        Annotated single-cell dataset containing metadata and latent representation.
    model : PertVI
        Trained PertVI model instance.
    condition_key : str, default 'condition'
        Column in adata.obs identifying experimental conditions / timepoints.
    pert_key : str, default 'perturbed_gene_name'
        Column in adata.obs identifying genetic perturbations.
    control_group : str or list of str, default 'NTC'
        Identifier(s) for negative control / unperturbed cells in pert_key (e.g. 'NTC', 'control', ['NTC_1', 'NTC_2']).
    control_name : str or list of str, optional
        Alias for control_group for backwards compatibility.
    control : str or list of str, optional
        Convenience alias for control_group.
    latent_key : str, default 'X_u_state'
        Key in adata.obsm storing latent state coordinates.
    conditions : list of str, optional
        Specific conditions to analyze. Defaults to all unique conditions.
    perturbations : list of str, optional
        Specific perturbations to compute. Defaults to all perturbations except control_group.
    inject_film : bool, optional
        Convenience boolean flag for p-FiLM injection. If provided, overrides film_mode:
        - True: Coupled-CCS (applies perturbation-specific gamma_p, beta_p).
        - False: State-CCS (holds FiLM fixed at control gamma_NTC, beta_NTC).
    film_mode : {'perturbation', 'coupled', 'direct_film', 'control', 'state', 'none'}, default 'perturbation'
        Coupling mode for FiLM modulation:
        - 'perturbation' / 'coupled': Coupled-CCS (applies perturbation-specific FiLM on u_NTC + d_p).
        - 'direct_film' / 'direct' / 'film_only' / 'orth_film': Direct-FiLM CCS (applies perturbation FiLM on u_NTC with d_p = 0).
        - 'control' / 'state' / 'none': State-CCS (holds FiLM fixed at control baseline on u_NTC + d_p).
    compute_pathways : bool, default False
        Whether to project latent displacements to pathway space. Automatically set to True
        if pathway_dict or W_pathway is provided.
    pathway_dict : dict of {str: list of str}, optional
        Mapping of pathway names to member gene symbols. If provided, projects directly
        to K canonical pathways via W_pathway = M @ W_head.
    W_pathway : np.ndarray or torch.Tensor, optional
        Precomputed linear pathway operator of shape (K, 128). If provided, bypasses pathway_dict.
    pathway_names : list of str, optional
        Names of pathways corresponding to rows of W_pathway.
    return_gene_scores : bool, optional
        Whether to return gene-level CCS DataFrames. Defaults to True when compute_pathways is False,
        and False when compute_pathways is True. If both return_gene_scores=True and compute_pathways=True,
        returns a tuple of (gene_scores, pathway_scores).
    calibrate_ncg : bool, default False
        Whether to standardize pathway scores against Negative Control Genes (NCGs). For gene-level only
        computations, NCG calibration is not applied. For pathway-level results, if calibrate_ncg=False,
        a warning is raised and standardization / cutoffs are based on all perturbations in the pool.
    ncg_list : list of str, optional
        List of negative control gene identifiers present in perturbations. Required if calibrate_ncg=True.
    standardize : bool, default True
        Whether to standardize pathway scores (via NCG null if calibrate_ncg=True, or pool null if False).
    batch_index : int, default 0
        Target batch index passed to decoder batch embedding to hold technical context fixed.
    ood_val : float, default 0.0
        Out-of-distribution latent value passed to decoder (0.0 eliminates nuisance leakage).
    min_cells : int, default 5
        Minimum cell count required per (perturbation, condition) pair.
    return_hidden : bool, default False
        If True, also returns dictionary of 128-dimensional hidden representation deltas Delta h_p(c).
    device : str or torch.device, optional
        Computation device. Defaults to model parameter device.
    scale : {'cp10k_log1p', 'log_prob', 'logit'}, default 'cp10k_log1p'
        Readout scale ('cp10k_log1p' prevents rare-gene NB logit inflation).

    Returns
    -------
    results : dict or tuple of dicts
        - If only gene-level scores requested: dict of {condition: DataFrame(genes x perturbations)}.
        - If only pathway-level scores requested: dict of {condition: DataFrame(pathways x perturbations)}.
        - If both requested: tuple of (gene_scores_dict, pathway_scores_dict).
        - If return_hidden=True: appends hidden_deltas_dict to the returned tuple.
    """
    # 0. Resolve control group identifier(s)
    if control is not None:
        control_group = control
    elif control_name is not None:
        control_group = control_name

    if isinstance(control_group, str):
        control_list = [control_group]
    else:
        control_list = list(control_group)

    # 1. Resolve pathway calculation option
    if pathway_dict is not None or W_pathway is not None:
        compute_pathways = True

    # 2. Resolve return_gene_scores if not explicitly specified
    if return_gene_scores is None:
        if compute_pathways:
            return_gene_scores = False
        else:
            return_gene_scores = True

    if not return_gene_scores and not compute_pathways:
        raise ValueError("At least one of 'return_gene_scores' or 'compute_pathways' must be True.")

    if compute_pathways and (pathway_dict is None and W_pathway is None):
        raise ValueError(
            "compute_pathways=True requires either 'pathway_dict' or 'W_pathway' to be provided."
        )

    # 3. Check NCG option and warning for pathway analysis
    if compute_pathways:
        if calibrate_ncg:
            if ncg_list is None or len(ncg_list) < 2:
                raise ValueError("ncg_list with at least 2 negative controls must be provided when calibrate_ncg=True.")
        else:
            warnings.warn(
                "NCG calibration is disabled (calibrate_ncg=False). The significant cutoff will be based on all perturbations in the pool.",
                UserWarning,
                stacklevel=2,
            )

    # 4. Resolve FiLM modulation mode
    norm_mode = str(film_mode).lower().strip()
    is_direct_film = False
    if norm_mode in ("direct_film", "direct", "film_only", "orth_film"):
        if inject_film is not None and not bool(inject_film):
            raise ValueError("inject_film=False is incompatible with film_mode='direct_film'.")
        use_pert_film = True
        is_direct_film = True
    elif inject_film is not None:
        use_pert_film = bool(inject_film)
    elif norm_mode in ("perturbation", "coupled", "film", "p_film"):
        use_pert_film = True
    elif norm_mode in ("control", "state", "pure", "none", "ntc"):
        use_pert_film = False
    else:
        raise ValueError(
            f"Unsupported film_mode: '{film_mode}'. Use 'perturbation' (Coupled-CCS), "
            f"'direct_film' (Direct-FiLM), or 'control'/'state' (State-CCS)."
        )

    # 5. Model device and eval state
    model.module.eval()
    if device is None:
        device = next(model.module.parameters()).device
    else:
        device = torch.device(device)

    # 6. Extract & Normalize Latent State Representation, then Compute Displacements d_p(c)
    if condition_key not in adata.obs.columns:
        raise ValueError(f"condition_key '{condition_key}' not found in adata.obs.")
    if pert_key not in adata.obs.columns:
        raise ValueError(f"pert_key '{pert_key}' not found in adata.obs.")
    if latent_key not in adata.obsm:
        raise KeyError(f"latent_key '{latent_key}' not found in adata.obsm.")

    film = model.module.inference_net.split_film_transition
    is_m7 = getattr(film, "film_mode", "legacy_hadamard") in ("m7_block_tt", "v050_causal_ot")

    with torch.no_grad():
        u_raw_all = torch.tensor(adata.obsm[latent_key], dtype=torch.float32, device=device)
        if apply_layer_norm:
            if is_m7:
                u_state_all = film.normalize_state_eval(u_raw_all)
            else:
                u_state_all = film.norm_state(u_raw_all)
        else:
            u_state_all = u_raw_all

    all_conditions = list(adata.obs[condition_key].unique()) if conditions is None else list(conditions)
    all_obs_perts = adata.obs[pert_key].unique()
    cand_perts = [p for p in all_obs_perts if p not in control_list] if perturbations is None else list(perturbations)

    # 7. Extract FiLM parameter modulators / sample indices for all perturbations
    sample_registry = model.adata_manager.get_state_registry("sample")
    cat_mapping = sample_registry.categorical_mapping
    sample_idx_map: Dict[str, int] = {}
    films = {}

    with torch.no_grad():
        for p in cat_mapping:
            matches = np.where(cat_mapping == p)[0]
            if len(matches) == 0:
                continue
            idx = int(matches[0])
            sample_idx_map[p] = idx
            if not is_m7:
                t = torch.tensor([[idx]], dtype=torch.long, device=device)
                emb = model.module.inference_net.sample_embedding(t).squeeze(1)
                g = film.gamma_state(emb).detach()
                b = film.beta_state(emb).detach()
                films[p] = (g, b)

    ctrl_indices = [sample_idx_map[c] for c in control_list if c in sample_idx_map]
    if not ctrl_indices:
        raise KeyError(
            f"None of the control group identifiers {control_list} were found in the model categorical mapping."
        )
    if not is_m7:
        ctrl_films = [films[c] for c in control_list if c in films]
        g_ntc = torch.stack([cf[0] for cf in ctrl_films]).mean(dim=0)
        b_ntc = torch.stack([cf[1] for cf in ctrl_films]).mean(dim=0)

    # 8. Setup Gene-level Projection Operator (W_head)
    gen = model.module.generative_net
    if getattr(gen, "is_v050_stiefel", False):
        W_head_t = gen.get_effective_state_head_weight().detach().to(device)
    else:
        W_head_t = gen.main_head.weight.detach().to(device)  # (G, 128)
    if (
        hasattr(model, "adata_manager")
        and model.adata_manager is not None
        and "X_pertvi_log1p" in model.adata_manager.data_registry
    ):
        try:
            gene_names = list(model.adata_manager.get_state_registry("X_pertvi_log1p").column_names)
        except Exception:
            gene_names = list(adata.var_names)
    else:
        gene_names = list(adata.var_names)

    # 9. Setup Pathway-level Projection Operator (W_pathway) if requested
    norm_scale = str(scale).lower().strip()
    if norm_scale in ("cp10k_log1p", "cp10k", "log1p_cp10k"):
        use_cp10k_scale = True
        use_logprob_scale = False
    elif norm_scale in ("log_prob", "log_rate", "log_softmax", "logp"):
        use_cp10k_scale = True
        use_logprob_scale = True
    elif norm_scale in ("logit", "logits", "linear"):
        use_cp10k_scale = False
        use_logprob_scale = False
    else:
        raise ValueError(
            f"Unsupported scale='{scale}'. Use 'cp10k_log1p', 'logit', or 'log_prob'."
        )

    gen = model.module.generative_net
    use_cyc_pleio_cf = (
        bool(include_cycle_pleio)
        and use_pert_film
        and hasattr(gen, "decode_cycle_pleio_logits")
        and (cycle_latent_key in adata.obsm)
    )
    u_cyc_all = (
        torch.tensor(adata.obsm[cycle_latent_key], dtype=torch.float32, device=device)
        if use_cyc_pleio_cf
        else None
    )
    cyc_rel_gate = None
    if use_cyc_pleio_cf:
        if hasattr(model.module, "cycle_reliability_gate"):
            cyc_rel_gate = model.module.cycle_reliability_gate
        else:
            inf_net = getattr(model.module, "inference_net", None)
            enc_cyc = getattr(inf_net, "encoder_cycle", None)
            if (
                bool(getattr(inf_net, "use_go_cycle_encoder", False))
                and enc_cyc is not None
                and hasattr(enc_cyc, "ema_r_split")
                and hasattr(enc_cyc, "ema_sig_res")
            ):
                r_sp = enc_cyc.ema_r_split.detach().to(device=device, dtype=torch.float32)
                s_rs = enc_cyc.ema_sig_res.detach().to(device=device, dtype=torch.float32)
                cyc_rel_gate = (
                    r_sp.pow(4) / (r_sp.pow(4) + (float(enc_cyc.split_r_gate_tau) ** 4))
                ) * (
                    s_rs.pow(4) / (s_rs.pow(4) + (float(enc_cyc.sig_res_gate_tau) ** 4))
                )

    W_pathway_t = None
    M_pathway_t = None
    path_feature_names = None
    if compute_pathways:
        if W_pathway is not None:
            W_pathway_t = torch.as_tensor(W_pathway, dtype=torch.float32, device=device)
            path_feature_names = pathway_names if pathway_names is not None else [f"Pathway_{i}" for i in range(W_pathway_t.shape[0])]
        elif pathway_dict is not None:
            W_path_np, path_feature_names = build_pathway_head_operator(
                model=model,
                pathway_dict=pathway_dict,
                gene_names=gene_names,
            )
            W_pathway_t = torch.tensor(W_path_np, dtype=torch.float32, device=device)
        if (use_cyc_pleio_cf or use_cp10k_scale) and pathway_dict is not None:
            M_path_np, m_path_names = build_pathway_incidence_matrix(
                pathway_dict=pathway_dict, gene_names=gene_names, normalize_rows=True
            )
            if W_pathway is not None and pathway_names is not None and list(m_path_names) != list(pathway_names):
                idx_map = {nm: idx for idx, nm in enumerate(m_path_names)}
                if all(nm in idx_map for nm in pathway_names):
                    M_path_np = M_path_np[[idx_map[nm] for nm in pathway_names]]
            M_pathway_t = torch.tensor(M_path_np, dtype=torch.float32, device=device)

    # 10. Decoder nuisance embeddings: V_ood and batch_embed
    w_orth_ccs = None
    h_cy0_ccs = None
    m_st_ccs = None
    if getattr(gen, "is_v050_stiefel", False) or (
        getattr(gen, "split_ood_decoder", False) and getattr(gen, "n_latent_ood", 0) > 0
    ):
        b_idx_single = (
            torch.tensor([batch_index], dtype=torch.long, device=device) if gen.use_batch else None
        )
        if use_cp10k_scale:
            w_orth_ccs = gen.get_stiefel_basis().detach().to(device)
            h_cy0_ccs, _ = gen.decode_cycle_logits(
                torch.zeros((1, int(gen.n_latent_cycle)), device=device)
            )
            h_cy0_ccs = h_cy0_ccs.detach()
            m_st_ccs = gen.m_state.detach().to(device=device, dtype=torch.float32)

        def decode_hidden(z_input: torch.Tensor) -> torch.Tensor:
            h_hid, _ = gen.decode_state_hidden(z_input, batch_index=None)
            return h_hid
    else:
        b_idx_single = None
        z_state_dim = getattr(film, "u_state_dim", None) or film.gamma_state.out_features
        main_in_dim = gen.main_hidden[0].in_features
        batch_embed_dim = gen.batch_embed.embedding_dim if gen.use_batch else 0
        n_ood = max(0, main_in_dim - batch_embed_dim - z_state_dim)
        v_ood_tensor = torch.full((1, n_ood), fill_value=ood_val, device=device)

        if gen.use_batch:
            b_idx_t = torch.tensor([batch_index], dtype=torch.long, device=device)
            b_embed_0 = gen.batch_embed(b_idx_t)
        else:
            b_embed_0 = None

        def decode_hidden(z_input: torch.Tensor) -> torch.Tensor:
            n_c = z_input.shape[0]
            ood_expanded = v_ood_tensor.expand(n_c, -1)
            if b_embed_0 is not None:
                z_full = torch.cat([z_input, ood_expanded, b_embed_0.expand(n_c, -1)], dim=-1)
            else:
                z_full = torch.cat([z_input, ood_expanded], dim=-1)
            return gen.main_hidden(z_full)

    # 11. Execute Counterfactual Pushforward Iteration
    gene_ccs_by_cond: Dict[str, pd.DataFrame] = {}
    pathway_ccs_by_cond: Dict[str, pd.DataFrame] = {}
    hidden_deltas_by_cond: Dict[str, pd.DataFrame] = {}
    d_act_ccs = int(getattr(film, "n_latent_act", u_state_all.shape[1]))

    with torch.no_grad():
        for cond in all_conditions:
            cond_mask = np.asarray(adata.obs[condition_key] == cond, dtype=bool)
            ctrl_mask = cond_mask & np.asarray(adata.obs[pert_key].isin(control_list), dtype=bool)
            min_ctrl_cells = max(int(min_cells), 1)
            if int(ctrl_mask.sum()) < min_ctrl_cells:
                raise ValueError(
                    f"Condition '{cond}' has insufficient control cells ({int(ctrl_mask.sum())} < {min_ctrl_cells}) "
                    f"matching control group {control_list} in column '{pert_key}'."
                )
            u_ntc_t = u_state_all[ctrl_mask]
            n0_c = float(max(u_ntc_t.shape[0], 1))
            u_ntc_mean = u_ntc_t.mean(dim=0, keepdim=True)

            # Invariant unperturbed baseline hidden representation
            if is_m7:
                z_ntc_base = torch.stack(
                    [film.modulate_state_eval(u_ntc_t, c_idx) for c_idx in ctrl_indices], dim=0
                ).mean(dim=0)
            else:
                z_ntc_base = (1.0 + g_ntc) * u_ntc_t + b_ntc
            h_ntc_base = decode_hidden(z_ntc_base).mean(dim=0)

            u_cyc_ntc_t = u_cyc_all[ctrl_mask] if (use_cyc_pleio_cf and u_cyc_all is not None) else None
            h_cyc_ntc_cells = None
            h_cyc_ntc_base = None
            if u_cyc_ntc_t is not None:
                h_c0, _ = gen.decode_cycle_logits(u_cyc_ntc_t)
                h_cyc_ntc_cells = h_c0 + gen.decode_cycle_pleio_logits(u_cyc_ntc_t)
                h_cyc_ntc_base = h_cyc_ntc_cells.mean(dim=0)

            y_cp_base_mean = None
            unit_null_var_c = 0.0
            b_exp_0 = b_idx_single.expand(z_ntc_base.shape[0]) if b_idx_single is not None else None
            eta_cyc_0_use = h_cyc_ntc_cells if h_cyc_ntc_cells is not None else h_cy0_ccs
            if use_cp10k_scale and w_orth_ccs is not None and eta_cyc_0_use is not None:
                def _prob_readout_ccs(eta_t: torch.Tensor) -> torch.Tensor:
                    if use_logprob_scale:
                        return F.log_softmax(eta_t, dim=-1)
                    return torch.log1p(1e4 * F.softmax(eta_t, dim=-1))

                hst_0, _, hb_0 = gen.decode_state_logits(
                    z_ntc_base, batch_index=b_exp_0, w_orth_cached=w_orth_ccs
                )
                y_cp_base_mean = _prob_readout_ccs(eta_cyc_0_use + hst_0 + hb_0).mean(dim=0)
                if bool(debias_null) and (not is_direct_film) and u_ntc_t.shape[0] >= 2:
                    d_jac = min(d_act_ccs, int(z_ntc_base.shape[1]))
                    eps_j = 1e-3
                    j_mat = np.zeros((d_jac, len(gene_names)), dtype=np.float64)
                    m_j_np = (
                        m_st_ccs.detach().cpu().numpy().astype(np.float64)
                        if (m_st_ccs is not None and not use_cyc_pleio_cf)
                        else np.ones(len(gene_names), dtype=np.float64)
                    )
                    for d_i in range(d_jac):
                        du_j = torch.zeros_like(z_ntc_base)
                        du_j[:, d_i] = eps_j
                        hp_j, _, hbp_j = gen.decode_state_logits(z_ntc_base + du_j, batch_index=b_exp_0, w_orth_cached=w_orth_ccs)
                        hm_j, _, hbm_j = gen.decode_state_logits(z_ntc_base - du_j, batch_index=b_exp_0, w_orth_cached=w_orth_ccs)
                        yp_j = _prob_readout_ccs(eta_cyc_0_use + hp_j + hbp_j).mean(dim=0)
                        ym_j = _prob_readout_ccs(eta_cyc_0_use + hm_j + hbm_j).mean(dim=0)
                        j_mat[d_i] = (((yp_j - ym_j) / (2.0 * eps_j)).detach().cpu().numpy().astype(np.float64)) * m_j_np
                    cov_u0 = np.atleast_2d(np.cov(u_ntc_t[:, :d_jac].detach().cpu().numpy().astype(np.float64), rowvar=False))
                    unit_null_var_c = max(float(np.sum((cov_u0 @ j_mat) * j_mat)), 0.0)
            elif (not use_cp10k_scale) and bool(debias_null) and (not is_direct_film) and u_ntc_t.shape[0] >= 2:
                d_jac = min(d_act_ccs, int(z_ntc_base.shape[1]))
                eps_j = 1e-3
                j_mat = np.zeros((d_jac, len(gene_names)), dtype=np.float64)
                for d_i in range(d_jac):
                    du_j = torch.zeros_like(z_ntc_base)
                    du_j[:, d_i] = eps_j
                    dh_j = (decode_hidden(z_ntc_base + du_j).mean(dim=0) - decode_hidden(z_ntc_base - du_j).mean(dim=0)) / (2.0 * eps_j)
                    j_mat[d_i] = torch.matmul(W_head_t, dh_j).detach().cpu().numpy().astype(np.float64)
                cov_u0 = np.atleast_2d(np.cov(u_ntc_t[:, :d_jac].detach().cpu().numpy().astype(np.float64), rowvar=False))
                unit_null_var_c = max(float(np.sum((cov_u0 @ j_mat) * j_mat)), 0.0)

            cond_gene_scores: Dict[str, np.ndarray] = {}
            cond_path_scores: Dict[str, np.ndarray] = {}
            cond_deltas: Dict[str, np.ndarray] = {}

            for p in cand_perts:
                if p not in sample_idx_map:
                    continue
                p_mask = cond_mask & np.asarray(adata.obs[pert_key] == p, dtype=bool)
                np_cnt = int(p_mask.sum())
                min_pert_cells = int(min_cells) if is_direct_film else max(int(min_cells), 1)
                if np_cnt < min_pert_cells:
                    continue

                if is_direct_film:
                    u_cf = u_ntc_t
                else:
                    d_p_t = u_state_all[p_mask].mean(dim=0, keepdim=True) - u_ntc_mean
                    u_cf = u_ntc_t + d_p_t

                if is_m7:
                    if use_pert_film:
                        z_cf = film.modulate_state_eval(u_cf, sample_idx_map[p])
                    else:
                        z_cf = torch.stack(
                            [film.modulate_state_eval(u_cf, c_idx) for c_idx in ctrl_indices], dim=0
                        ).mean(dim=0)
                else:
                    if use_pert_film:
                        g_p, b_p = films[p]
                        z_cf = (1.0 + g_p) * u_cf + b_p
                    else:
                        z_cf = (1.0 + g_ntc) * u_cf + b_ntc

                h_cf = decode_hidden(z_cf).mean(dim=0)
                delta_h = h_cf - h_ntc_base

                eta_cyc_cf_cells = None
                delta_cyc_gene = None
                if u_cyc_ntc_t is not None and h_cyc_ntc_base is not None and u_cyc_all is not None:
                    if is_direct_film:
                        u_cyc_cf = u_cyc_ntc_t
                    else:
                        d_cyc_p = u_cyc_all[p_mask].mean(dim=0, keepdim=True) - u_cyc_ntc_t.mean(dim=0, keepdim=True)
                        u_cyc_cf = u_cyc_ntc_t + d_cyc_p
                    s_p_vec = torch.full((u_cyc_cf.shape[0],), int(sample_idx_map[p]), dtype=torch.long, device=device)
                    z_cyc_cf = film.cycle_film(u_cyc_cf, s_p_vec, cycle_rel_gate=cyc_rel_gate)
                    h_cp_cf, _ = gen.decode_cycle_logits(z_cyc_cf)
                    eta_cyc_cf_cells = h_cp_cf + gen.decode_cycle_pleio_logits(z_cyc_cf)
                    delta_cyc_gene = eta_cyc_cf_cells.mean(dim=0) - h_cyc_ntc_base

                gene_t = None
                if use_cp10k_scale and y_cp_base_mean is not None and w_orth_ccs is not None:
                    hst_cf, _, hb_cf = gen.decode_state_logits(z_cf, batch_index=b_exp_0, w_orth_cached=w_orth_ccs)
                    eta_cyc_cf_use = eta_cyc_cf_cells if eta_cyc_cf_cells is not None else eta_cyc_0_use
                    y_cp_cf_mean = _prob_readout_ccs(eta_cyc_cf_use + hst_cf + hb_cf).mean(dim=0)
                    gene_t = y_cp_cf_mean - y_cp_base_mean
                    if m_st_ccs is not None and not use_cyc_pleio_cf:
                        gene_t = gene_t * m_st_ccs
                elif return_gene_scores or bool(debias_null):
                    gene_t = torch.matmul(W_head_t, delta_h)
                    if delta_cyc_gene is not None:
                        gene_t = gene_t + delta_cyc_gene

                deb_scale = 1.0
                if bool(debias_null) and gene_t is not None and unit_null_var_c > 0.0:
                    en2 = ((1.0 / float(max(np_cnt, 1))) + (1.0 / n0_c)) * unit_null_var_c
                    raw_nrm2 = float(torch.sum(gene_t.to(torch.float64).pow(2)).item())
                    deb_scale = math.sqrt(max(raw_nrm2 - en2, 1e-8 * raw_nrm2) / max(raw_nrm2, 1e-16))
                    gene_t = gene_t * float(deb_scale)

                if return_gene_scores and gene_t is not None:
                    cond_gene_scores[p] = gene_t.cpu().numpy()

                if compute_pathways:
                    if use_cp10k_scale and gene_t is not None:
                        if M_pathway_t is not None:
                            path_t = torch.matmul(M_pathway_t, gene_t)
                        elif W_pathway_t is not None and W_pathway_t.shape[1] == gene_t.shape[0]:
                            path_t = torch.matmul(W_pathway_t, gene_t)
                        else:
                            path_t = torch.matmul(W_pathway_t, delta_h * float(deb_scale))
                    else:
                        path_t = torch.matmul(W_pathway_t, delta_h * float(deb_scale))
                        if delta_cyc_gene is not None and M_pathway_t is not None:
                            path_t = path_t + torch.matmul(M_pathway_t, delta_cyc_gene * float(deb_scale))
                    cond_path_scores[p] = path_t.cpu().numpy()

                cond_deltas[p] = (delta_h * float(deb_scale)).cpu().numpy()

            if return_gene_scores:
                gene_ccs_by_cond[cond] = pd.DataFrame(cond_gene_scores, index=gene_names)

            if compute_pathways:
                df_path = pd.DataFrame(cond_path_scores, index=path_feature_names)
                if standardize:
                    if calibrate_ncg:
                        df_path = calibrate_ncg_null(df_path, ncg_list=ncg_list)
                    else:
                        df_path = calibrate_pool_null(df_path)
                pathway_ccs_by_cond[cond] = df_path

            hidden_deltas_by_cond[cond] = pd.DataFrame(cond_deltas)

    # 12. Return packaging
    if return_gene_scores and compute_pathways:
        if return_hidden:
            return gene_ccs_by_cond, pathway_ccs_by_cond, hidden_deltas_by_cond
        return gene_ccs_by_cond, pathway_ccs_by_cond
    elif return_gene_scores:
        if return_hidden:
            return gene_ccs_by_cond, hidden_deltas_by_cond
        return gene_ccs_by_cond
    else:
        if return_hidden:
            return pathway_ccs_by_cond, hidden_deltas_by_cond
        return pathway_ccs_by_cond


def compute_state_ccs(adata, model, **kwargs):
    """Convenience wrapper evaluating State-CCS (film_mode='state', default scale='cp10k_log1p', debias_null=True)."""
    kwargs = dict(kwargs)
    kwargs["film_mode"] = "state"
    kwargs.pop("inject_film", None)
    return compute_counterfactual_causal_score(adata, model, **kwargs)


def compute_coupled_ccs(adata, model, **kwargs):
    """Convenience wrapper evaluating Coupled-CCS (film_mode='perturbation', default scale='cp10k_log1p', debias_null=True)."""
    kwargs = dict(kwargs)
    kwargs["film_mode"] = "perturbation"
    kwargs.pop("inject_film", None)
    return compute_counterfactual_causal_score(adata, model, **kwargs)


def compute_direct_film_ccs(adata, model, **kwargs):
    """Convenience wrapper evaluating Direct-FiLM CCS (film_mode='direct_film', d_p(c)=0, default scale='cp10k_log1p')."""
    kwargs = dict(kwargs)
    kwargs["film_mode"] = "direct_film"
    return compute_counterfactual_causal_score(adata, model, **kwargs)


# Formal functional aliases
compute_ccs = compute_counterfactual_causal_score
compute_css = compute_counterfactual_causal_score
compute_causal_pushforward = compute_counterfactual_causal_score


@torch.inference_mode(True)
def compute_momentum_score(
    adata,
    model,
    style: str = "linear",
    pert_key: str = "perturbed_gene_name",
    control_group: Union[str, List[str]] = "NTC",
    control_name: Optional[Union[str, List[str]]] = None,
    control: Optional[Union[str, List[str]]] = None,
    condition_key: Optional[str] = "condition",
    state_key: Optional[str] = None,
    start_state: Optional[str] = None,
    end_state: Optional[str] = None,
    dpt_key: Optional[str] = None,
    pseudotime_key: Optional[str] = None,
    latent_key: str = "X_u_state",
    perturbations: Optional[List[str]] = None,
    steps: int = 1000,
    n_bins: int = 100,
    n_waypoints: int = 50,
    n_substeps: int = 20,
    binning: str = "quantile",
    apply_layer_norm: bool = True,
    compute_pathways: bool = False,
    pathway_dict: Optional[Dict[str, List[str]]] = None,
    W_pathway: Optional[Union[np.ndarray, torch.Tensor]] = None,
    pathway_names: Optional[List[str]] = None,
    return_gene_scores: Optional[bool] = None,
    return_decomposition: bool = False,
    calibrate_ncg: bool = False,
    ncg_list: Optional[List[str]] = None,
    standardize: bool = False,
    batch_index: Optional[int] = None,
    ood_val: Optional[float] = None,
    device: Optional[Union[str, torch.device]] = None,
    scale: str = "cp10k_log1p",
) -> Union[pd.DataFrame, Tuple[pd.DataFrame, pd.DataFrame], Dict[str, pd.DataFrame]]:
    """
    Compute path-integrated PertVI perturbation momentum scores along latent transition trajectories.

    The Momentum Score quantifies the average causal transcriptional drive exerted by a genetic
    perturbation along a continuous latent state transition path P = {u_t}_{t=1}^T:

        M_p = (1 / T) * sum_{t=1}^T [ Decoder(z_p(u_t)) - Decoder(z_ctrl(u_t)) ]

    Because the PertVI generative head (W_head) is linear, the discrete path integration is
    factored into the 128-dimensional hidden representation space:

        M_p = W_head * ( (1 / T) * sum_{t=1}^T [ h(z_p(u_t)) - h(z_ctrl(u_t)) ] )

    This reduces computational FLOPs and peak VRAM requirements by over 900x while maintaining
    exact mathematical equivalence down to machine precision.

    Parameters
    ----------
    adata : AnnData
        Annotated single-cell dataset containing cell metadata and latent representations.
    model : PertVI
        Trained PertVI model instance.
    style : {'linear', 'trajectory-basic', 'trajectory-waypoint'}, default 'linear'
        Momentum trajectory construction style:
        - 'linear' (Algorithm A, default):
            Linear interpolation in normalized state space between start and end state centroids
            (u_start -> u_end) over `steps` uniform increments.
        - 'trajectory-basic' (Algorithm C):
            Empirical unperturbed control cell path ordered by continuous pseudotime (`dpt_key`),
            binned into `n_bins` quantile or equal-width centroid steps.
        - 'trajectory-waypoint' (Algorithm D):
            Anchor baseline centroid in `start_state` connected to `n_waypoints` condition-specific
            waypoints in `end_state` ordered by pseudotime, with `n_substeps` linear interpolation
            increments between adjacent nodes.
    pert_key : str, default 'perturbed_gene_name'
        Column name in adata.obs identifying genetic perturbations.
    control_group : str or list of str, default 'NTC'
        Identifier(s) for negative control / unperturbed cells in pert_key.
    control_name : str or list of str, optional
        Alias for control_group for backwards compatibility.
    control : str or list of str, optional
        Convenience alias for control_group.
    condition_key : str, optional, default 'condition'
        Column name in adata.obs identifying biological conditions or states.
    state_key : str, optional
        Alternative column name in adata.obs for state/condition identification (e.g. 'cell_state').
        Overrides condition_key if provided.
    start_state : str, optional
        Starting state identifier in adata.obs[condition_key] (e.g. 'Rest' or 'State1').
        Required for style='linear' and style='trajectory-waypoint'.
    end_state : str, optional
        End / destination state identifier in adata.obs[condition_key] (e.g. 'Stim8hr' or 'State3').
        Required for style='linear'. Optional for style='trajectory-waypoint' and style='trajectory-basic'.
    dpt_key : str, optional
        Column name in adata.obs containing continuous pseudotime coordinates (e.g. 'diff_pseudotime',
        'dpt_pseudotime'). Required for style='trajectory-basic' and style='trajectory-waypoint'.
    pseudotime_key : str, optional
        Alias for dpt_key.
    latent_key : str, default 'X_u_state'
        Key in adata.obsm storing unperturbed latent state coordinates.
    perturbations : list of str, optional
        Specific perturbations to compute. If None, evaluates all perturbations in the model
        categorical mapping excluding control identifiers.
    steps : int, default 1000
        Number of interpolation points for style='linear'.
    n_bins : int, default 100
        Number of empirical pseudotime bins for style='trajectory-basic'.
    n_waypoints : int, default 50
        Number of condition-specific waypoints for style='trajectory-waypoint'.
    n_substeps : int, default 20
        Number of linear interpolation increments between adjacent waypoints in style='trajectory-waypoint'.
    binning : {'quantile', 'equal_width'}, default 'quantile'
        Binning strategy for pseudotime trajectories. 'quantile' ensures equal cell counts per bin;
        'equal_width' matches uniform pseudotime discretization.
    apply_layer_norm : bool, default True
        If True, applies model.module.inference_net.split_film_transition.norm_state to raw u latents
        before computing centroids and waypoints.
    compute_pathways : bool, default False
        If True, projects momentum scores into pathway space via direct operator W_pathway.
    pathway_dict : dict of {str: list of str}, optional
        Dictionary mapping pathway names to member gene lists.
    W_pathway : np.ndarray or torch.Tensor, optional
        Precomputed pathway projection operator (shape: n_pathways x 128).
    pathway_names : list of str, optional
        Custom pathway names corresponding to rows of W_pathway.
    return_gene_scores : bool, optional
        If True, returns gene-level momentum scores. Defaults to True when compute_pathways=False,
        and False when compute_pathways=True unless explicitly requested.
    return_decomposition : bool, default False
        If True, returns a dictionary containing 'gene' (mean momentum), 'tiv' (trajectory interaction
        variance along the path), and 'ld' (landmark divergence between final and initial path points).
    calibrate_ncg : bool, default False
        If True, standardizes pathway scores against negative control genes (requires ncg_list).
    ncg_list : list of str, optional
        List of negative control gene identifiers for null calibration.
    standardize : bool, default False
        If True, standardizes pathway scores across perturbations.
    batch_index : int, optional
        Batch index for generative decoder batch embedding. If None, automatically infers the
        dominant batch among unperturbed control cells.
    ood_val : float, optional
        Nuisance value for the OOD latent dimension. If None, automatically uses the empirical mean
        of unperturbed control cells from adata.obsm['X_v_ood'] (or 0.0 if unavailable).
    device : str or torch.device, optional
        Computation device. Defaults to model parameter device.
    scale : {'cp10k_log1p', 'log_prob', 'logit'}, default 'cp10k_log1p'
        Readout scale along the trajectory ('cp10k_log1p' prevents rare-gene NB logit inflation).

    Returns
    -------
    results : pd.DataFrame, tuple of pd.DataFrame, or dict of pd.DataFrame
        - Default: pd.DataFrame of shape (n_genes, n_perturbations) containing gene-level momentum scores.
        - If compute_pathways=True and return_gene_scores=False: pd.DataFrame of shape (n_pathways, n_perturbations).
        - If both requested: tuple of (df_genes, df_pathways).
        - If return_decomposition=True: dict mapping keys ('gene', 'tiv', 'ld') to DataFrames.
    """
    # 1. Model device & eval state
    model.module.eval()
    if device is None:
        device = next(model.module.parameters()).device
    else:
        device = torch.device(device)

    # 2. Resolve Key Aliases & Columns
    cond_col = state_key if state_key is not None else condition_key
    if cond_col is None or cond_col not in adata.obs.columns:
        for cand in ("cell_state", "condition", "state", "cell_type"):
            if cand in adata.obs.columns:
                cond_col = cand
                break

    norm_style = style.lower().strip()
    if norm_style in ("linear", "trajectory-waypoint", "waypoint"):
        if cond_col is None or cond_col not in adata.obs.columns:
            raise KeyError(
                f"style='{style}' requires a valid condition/state column in adata.obs. "
                f"Available columns: {list(adata.obs.columns)}"
            )

    time_col = dpt_key if dpt_key is not None else pseudotime_key
    if time_col is None or time_col not in adata.obs.columns:
        for cand in ("diff_pseudotime", "dpt_pseudotime", "dpt_allcells", "pseudotime"):
            if cand in adata.obs.columns:
                time_col = cand
                break

    if norm_style in ("trajectory-basic", "trajectory-waypoint", "basic", "waypoint", "pseudotime"):
        if time_col is None or time_col not in adata.obs.columns:
            raise KeyError(
                f"style='{style}' requires a valid pseudotime column in adata.obs (specify via 'dpt_key'). "
                f"Available columns: {list(adata.obs.columns)}"
            )

    # Resolve Control Group Identifier(s)
    if control is not None:
        ctrl_list = [control] if isinstance(control, str) else list(control)
    elif control_name is not None:
        ctrl_list = [control_name] if isinstance(control_name, str) else list(control_name)
    else:
        ctrl_list = [control_group] if isinstance(control_group, str) else list(control_group)

    if pert_key not in adata.obs.columns:
        raise KeyError(f"pert_key '{pert_key}' not found in adata.obs.")

    ctrl_mask = np.asarray(adata.obs[pert_key].isin(ctrl_list), dtype=bool)
    if ctrl_mask.sum() == 0:
        raise ValueError(
            f"No control cells found matching control_group={ctrl_list} in adata.obs['{pert_key}']."
        )

    # 3. Latent Representation & LayerNorm Extraction
    if latent_key not in adata.obsm:
        raise KeyError(f"latent_key '{latent_key}' not found in adata.obsm.")
    u_raw_all = torch.tensor(adata.obsm[latent_key], dtype=torch.float32, device=device)

    film = getattr(model.module.inference_net, "split_film_transition", None)
    is_m7 = getattr(film, "film_mode", "legacy_hadamard") in ("m7_block_tt", "v050_causal_ot")
    if apply_layer_norm and film is not None:
        if is_m7:
            u_norm_all = film.normalize_state_eval(u_raw_all)
        elif hasattr(film, "norm_state"):
            u_norm_all = film.norm_state(u_raw_all)
        else:
            u_norm_all = u_raw_all
    else:
        u_norm_all = u_raw_all

    # 4. Construct Latent Transition Path
    if norm_style == "linear":
        if start_state is None or end_state is None:
            raise ValueError(
                f"style='linear' requires both 'start_state' and 'end_state'. "
                f"Found start_state={start_state}, end_state={end_state}."
            )
        m_start = ctrl_mask & np.asarray(adata.obs[cond_col] == start_state, dtype=bool)
        if m_start.sum() == 0:
            m_start = np.asarray(adata.obs[cond_col] == start_state, dtype=bool)
        if m_start.sum() == 0:
            raise ValueError(f"No cells found for start_state='{start_state}' in adata.obs['{cond_col}'].")

        m_end = ctrl_mask & np.asarray(adata.obs[cond_col] == end_state, dtype=bool)
        if m_end.sum() == 0:
            m_end = np.asarray(adata.obs[cond_col] == end_state, dtype=bool)
        if m_end.sum() == 0:
            raise ValueError(f"No cells found for end_state='{end_state}' in adata.obs['{cond_col}'].")

        u_start = u_norm_all[m_start].mean(dim=0, keepdim=True)
        u_end = u_norm_all[m_end].mean(dim=0, keepdim=True)
        alphas = torch.linspace(0, 1, steps=steps, device=device).unsqueeze(1)
        path_tensor = u_start + alphas * (u_end - u_start)  # (steps, d_u)

    elif norm_style in ("trajectory-basic", "basic", "pseudotime"):
        if start_state is not None and end_state is not None and cond_col in adata.obs.columns:
            c_mask = ctrl_mask & np.asarray(adata.obs[cond_col].isin([start_state, end_state]), dtype=bool)
            if c_mask.sum() == 0:
                c_mask = ctrl_mask
        else:
            c_mask = ctrl_mask

        pts = np.asarray(adata.obs.loc[c_mask, time_col], dtype=np.float64)
        u_sub = u_norm_all[c_mask]

        valid_idx = ~np.isnan(pts)
        if valid_idx.sum() == 0:
            raise ValueError(f"All values in pseudotime column '{time_col}' are NaN.")
        pts = pts[valid_idx]
        u_sub = u_sub[valid_idx]

        sort_idx = np.argsort(pts)
        pts_sorted = pts[sort_idx]
        u_sorted = u_sub[sort_idx]

        if binning == "quantile":
            bin_edges = np.percentile(pts_sorted, np.linspace(0, 100, n_bins + 1))
        else:
            bin_edges = np.linspace(pts_sorted.min(), pts_sorted.max(), n_bins + 1)

        waypoints = []
        for i in range(len(bin_edges) - 1):
            if i == len(bin_edges) - 2:
                b_mask = (pts_sorted >= bin_edges[i]) & (pts_sorted <= bin_edges[i + 1])
            else:
                b_mask = (pts_sorted >= bin_edges[i]) & (pts_sorted < bin_edges[i + 1])
            if b_mask.sum() > 0:
                waypoints.append(u_sorted[b_mask].mean(dim=0))
            elif len(waypoints) > 0:
                waypoints.append(waypoints[-1])

        if len(waypoints) == 0:
            raise ValueError(f"Could not construct any valid trajectory bins along '{time_col}'.")
        path_tensor = torch.stack(waypoints, dim=0)  # (n_valid_bins, d_u)

    elif norm_style in ("trajectory-waypoint", "waypoint"):
        if start_state is None:
            raise ValueError("style='trajectory-waypoint' requires 'start_state' to define the baseline anchor.")
        m_start = ctrl_mask & np.asarray(adata.obs[cond_col] == start_state, dtype=bool)
        if m_start.sum() == 0:
            m_start = np.asarray(adata.obs[cond_col] == start_state, dtype=bool)
        if m_start.sum() == 0:
            raise ValueError(f"No cells found for start_state='{start_state}' in adata.obs['{cond_col}'].")
        u_anchor = u_norm_all[m_start].mean(dim=0, keepdim=True)  # (1, d_u)

        if end_state is not None:
            m_end = ctrl_mask & np.asarray(adata.obs[cond_col] == end_state, dtype=bool)
            if m_end.sum() == 0:
                m_end = np.asarray(adata.obs[cond_col] == end_state, dtype=bool)
        else:
            m_end = ctrl_mask & np.asarray(adata.obs[cond_col] != start_state, dtype=bool)
            if m_end.sum() == 0:
                m_end = np.asarray(adata.obs[cond_col] != start_state, dtype=bool)

        if m_end.sum() == 0:
            raise ValueError("Insufficient destination cells found to construct waypoints.")

        pts_end = np.asarray(adata.obs.loc[m_end, time_col], dtype=np.float64)
        u_end_sub = u_norm_all[m_end]

        valid_idx = ~np.isnan(pts_end)
        if valid_idx.sum() == 0:
            raise ValueError(f"All values in destination cells for '{time_col}' are NaN.")
        pts_end = pts_end[valid_idx]
        u_end_sub = u_end_sub[valid_idx]

        sort_idx = np.argsort(pts_end)
        pts_sorted = pts_end[sort_idx]
        u_sorted = u_end_sub[sort_idx]

        if binning == "quantile":
            bin_edges = np.percentile(pts_sorted, np.linspace(0, 100, n_waypoints + 1))
        else:
            bin_edges = np.linspace(pts_sorted.min(), pts_sorted.max(), n_waypoints + 1)

        nodes = [u_anchor.squeeze(0)]
        for i in range(len(bin_edges) - 1):
            if i == len(bin_edges) - 2:
                b_mask = (pts_sorted >= bin_edges[i]) & (pts_sorted <= bin_edges[i + 1])
            else:
                b_mask = (pts_sorted >= bin_edges[i]) & (pts_sorted < bin_edges[i + 1])
            if b_mask.sum() > 0:
                nodes.append(u_sorted[b_mask].mean(dim=0))
            elif len(nodes) > 1:
                nodes.append(nodes[-1])

        sub_steps_list = []
        alphas = torch.linspace(0, 1, steps=n_substeps + 1, device=device)[:-1].unsqueeze(1)
        for i in range(len(nodes) - 1):
            seg = nodes[i] + alphas * (nodes[i + 1] - nodes[i])
            sub_steps_list.append(seg)
        sub_steps_list.append(nodes[-1].unsqueeze(0))
        path_tensor = torch.cat(sub_steps_list, dim=0)  # (T, d_u)
    else:
        raise ValueError(
            f"Unsupported style: '{style}'. Choose from 'linear', 'trajectory-basic', or 'trajectory-waypoint'."
        )

    # 5. Extract FiLM Parameter Modulators / Sample Indices
    sample_reg = model.adata_manager.get_state_registry("sample")
    cat_mapping = sample_reg.categorical_mapping
    all_perts = [p for p in cat_mapping if p not in ctrl_list] if perturbations is None else perturbations

    sample_idx_map: Dict[str, int] = {}
    film_dict = {}
    for p in cat_mapping:
        matches = np.where(cat_mapping == p)[0]
        if len(matches) == 0:
            continue
        idx = int(matches[0])
        sample_idx_map[p] = idx
        if not is_m7:
            t = torch.tensor([[idx]], dtype=torch.long, device=device)
            emb = model.module.inference_net.sample_embedding(t).squeeze(1)
            g = film.gamma_state(emb).detach()
            b = film.beta_state(emb).detach()
            film_dict[p] = (g, b)

    ctrl_indices = [sample_idx_map[c] for c in ctrl_list if c in sample_idx_map]
    if not ctrl_indices:
        raise KeyError(
            f"None of the control group identifiers {ctrl_list} were found in the model categorical mapping."
        )
    if not is_m7:
        ctrl_films = [film_dict[c] for c in ctrl_list if c in film_dict]
        g_ctrl = torch.stack([cf[0] for cf in ctrl_films]).mean(dim=0)
        b_ctrl = torch.stack([cf[1] for cf in ctrl_films]).mean(dim=0)

    # 6. Setup Decoder Nuisance Embeddings: V_ood and batch_embed
    gen = model.module.generative_net
    if gen.use_batch:
        if batch_index is None:
            batch_reg = model.adata_manager.get_state_registry("batch")
            batch_key = batch_reg.original_key
            batch_map = batch_reg.categorical_mapping
            if ctrl_mask.sum() > 0 and batch_key in adata.obs.columns:
                dominant_batch = adata.obs.loc[ctrl_mask, batch_key].mode()[0]
            else:
                dominant_batch = adata.obs[batch_key].mode()[0]
            batch_index = batch_map.tolist().index(dominant_batch)
        b_idx_t = torch.tensor([batch_index], dtype=torch.long, device=device)
        b_embed = gen.batch_embed(b_idx_t)
    else:
        b_idx_t = None
        b_embed = None

    if getattr(gen, "is_v050_stiefel", False) or (
        getattr(gen, "split_ood_decoder", False) and getattr(gen, "n_latent_ood", 0) > 0
    ):
        def decode_hidden(z_input: torch.Tensor) -> torch.Tensor:
            h_hid, _ = gen.decode_state_hidden(z_input, batch_index=None)
            return h_hid
    else:
        z_state_dim = getattr(film, "u_state_dim", None) or film.gamma_state.out_features
        main_in_dim = gen.main_hidden[0].in_features
        batch_embed_dim = gen.batch_embed.embedding_dim if gen.use_batch else 0
        n_ood = max(0, main_in_dim - batch_embed_dim - z_state_dim)

        if ood_val is not None:
            v_ood = torch.full((1, n_ood), fill_value=float(ood_val), device=device)
        elif "X_v_ood" in adata.obsm and ctrl_mask.sum() > 0:
            v_ood_np = adata.obsm["X_v_ood"][ctrl_mask].mean(axis=0, keepdims=True)
            v_ood = torch.tensor(v_ood_np, dtype=torch.float32, device=device)
        else:
            v_ood = torch.zeros((1, n_ood), device=device)

        def decode_hidden(z_input: torch.Tensor) -> torch.Tensor:
            n_c = z_input.shape[0]
            ood_exp = v_ood.expand(n_c, -1)
            if b_embed is not None:
                z_full = torch.cat([z_input, ood_exp, b_embed.expand(n_c, -1)], dim=-1)
            else:
                z_full = torch.cat([z_input, ood_exp], dim=-1)
            return gen.main_hidden(z_full)

    norm_mom_scale = str(scale).lower().strip()
    if norm_mom_scale in ("logit", "logits", "linear"):
        mom_scale_mode = "logit"
    elif norm_mom_scale in ("cp10k_log1p", "cp10k", "log1p_cp10k"):
        mom_scale_mode = "cp10k_log1p"
    elif norm_mom_scale in ("log_prob", "log_rate", "log_softmax", "logp"):
        mom_scale_mode = "log_prob"
    else:
        raise ValueError(
            f"Unsupported scale='{scale}'. Use 'logit', 'cp10k_log1p', or 'log_prob'."
        )

    # 7. Evaluate Control & Perturbation Paths
    if is_m7:
        z_ctrl_path = torch.stack(
            [film.modulate_state_eval(path_tensor, c_idx) for c_idx in ctrl_indices], dim=0
        ).mean(dim=0)
    else:
        z_ctrl_path = (1.0 + g_ctrl) * path_tensor + b_ctrl

    active_perts = [p for p in all_perts if p in sample_idx_map]
    if not active_perts:
        raise ValueError("None of the requested perturbations were found in the model categorical mapping.")

    if pathway_dict is not None or W_pathway is not None:
        compute_pathways = True
    if return_gene_scores is None:
        return_gene_scores = not compute_pathways

    if (
        hasattr(model, "adata_manager")
        and model.adata_manager is not None
        and "X_pertvi_log1p" in model.adata_manager.data_registry
    ):
        try:
            gene_names = list(model.adata_manager.get_state_registry("X_pertvi_log1p").column_names)
        except Exception:
            gene_names = list(adata.var_names)
    else:
        gene_names = list(adata.var_names)

    results: Dict[str, pd.DataFrame] = {}

    if mom_scale_mode == "logit":
        h_ctrl_path = decode_hidden(z_ctrl_path)
        delta_h_dict: Dict[str, torch.Tensor] = {}
        cov_h_dict: Dict[str, torch.Tensor] = {}
        ld_dict: Dict[str, torch.Tensor] = {}

        for p in active_perts:
            if is_m7:
                z_p_path = film.modulate_state_eval(path_tensor, sample_idx_map[p])
            else:
                g_p, b_p = film_dict[p]
                z_p_path = (1.0 + g_p) * path_tensor + b_p
            h_p_path = decode_hidden(z_p_path)
            diff_h = h_p_path - h_ctrl_path
            delta_h_dict[p] = diff_h.mean(dim=0)
            if return_decomposition:
                if diff_h.shape[0] >= 2:
                    dh_c = (diff_h - diff_h.mean(dim=0, keepdim=True)).to(torch.float64)
                    cov_h_dict[p] = (dh_c.transpose(0, 1) @ dh_c) / float(diff_h.shape[0] - 1)
                else:
                    cov_h_dict[p] = torch.zeros(
                        (diff_h.shape[1], diff_h.shape[1]), dtype=torch.float64, device=device
                    )
                ld_dict[p] = diff_h[-1] - diff_h[0]

        delta_h_mat = torch.stack([delta_h_dict[p] for p in active_perts], dim=1)

        if return_gene_scores or return_decomposition:
            if getattr(gen, "is_v050_stiefel", False):
                W_head = gen.get_effective_state_head_weight().detach().to(device)
            else:
                W_head = gen.main_head.weight.detach().to(device)
            gene_mom = torch.matmul(W_head, delta_h_mat).cpu().numpy()
            results["gene"] = pd.DataFrame(gene_mom, index=gene_names, columns=active_perts)
            if return_decomposition:
                W_head_64 = W_head.to(torch.float64)
                tiv_cols = [
                    ((W_head_64 @ cov_h_dict[p]) * W_head_64).sum(dim=1).clamp(min=0.0).to(torch.float32)
                    for p in active_perts
                ]
                ld_mat = torch.stack([ld_dict[p] for p in active_perts], dim=1)
                results["tiv"] = pd.DataFrame(
                    torch.stack(tiv_cols, dim=1).cpu().numpy(), index=gene_names, columns=active_perts
                )
                results["ld"] = pd.DataFrame(
                    torch.matmul(W_head, ld_mat).cpu().numpy(), index=gene_names, columns=active_perts
                )

        if compute_pathways:
            if W_pathway is not None:
                W_path_t = torch.as_tensor(W_pathway, dtype=torch.float32, device=device)
                p_names = (
                    pathway_names
                    if pathway_names is not None
                    else [f"Pathway_{i}" for i in range(W_path_t.shape[0])]
                )
            elif pathway_dict is not None:
                W_np, p_names = build_pathway_head_operator(model, pathway_dict, gene_names=gene_names)
                W_path_t = torch.tensor(W_np, dtype=torch.float32, device=device)
            else:
                raise ValueError("compute_pathways=True requires 'pathway_dict' or 'W_pathway' to be provided.")
            path_mom = torch.matmul(W_path_t, delta_h_mat).cpu().numpy()
            df_path = pd.DataFrame(path_mom, index=p_names, columns=active_perts)
    else:
        is_stief = getattr(gen, "is_v050_stiefel", False)
        w_orth_mom = gen.get_stiefel_basis().detach().to(device) if is_stief else None
        h_cy0_mom = (
            gen.decode_cycle_logits(torch.zeros((1, int(gen.n_latent_cycle)), device=device))[0].detach()
            if hasattr(gen, "decode_cycle_logits")
            else 0.0
        )
        m_st_mom = (
            gen.m_state.detach().to(device=device, dtype=torch.float32).unsqueeze(0)
            if is_stief
            else 1.0
        )

        def _decode_gene_scale(z_in: torch.Tensor) -> torch.Tensor:
            if is_stief:
                b_exp = b_idx_t.expand(z_in.shape[0]) if b_idx_t is not None else None
                hst, _, hb = gen.decode_state_logits(z_in, batch_index=b_exp, w_orth_cached=w_orth_mom)
                eta_tot = h_cy0_mom + hst + hb
            else:
                eta_tot = gen.main_head(decode_hidden(z_in))
            if mom_scale_mode == "cp10k_log1p":
                return torch.log1p(1e4 * F.softmax(eta_tot, dim=-1))
            return F.log_softmax(eta_tot, dim=-1)

        y_ctrl_path = _decode_gene_scale(z_ctrl_path)
        g_mom_cols: List[torch.Tensor] = []
        g_tiv_cols: List[torch.Tensor] = []
        g_ld_cols: List[torch.Tensor] = []
        for p in active_perts:
            if is_m7:
                z_p_path = film.modulate_state_eval(path_tensor, sample_idx_map[p])
            else:
                g_p, b_p = film_dict[p]
                z_p_path = (1.0 + g_p) * path_tensor + b_p
            diff_y = (_decode_gene_scale(z_p_path) - y_ctrl_path) * m_st_mom
            g_mom_cols.append(diff_y.mean(dim=0))
            if return_decomposition:
                g_tiv_cols.append(
                    diff_y.var(dim=0) if diff_y.shape[0] >= 2 else torch.zeros_like(diff_y[0])
                )
                g_ld_cols.append(diff_y[-1] - diff_y[0])

        gene_mom_t = torch.stack(g_mom_cols, dim=1)
        if return_gene_scores or return_decomposition:
            results["gene"] = pd.DataFrame(gene_mom_t.cpu().numpy(), index=gene_names, columns=active_perts)
            if return_decomposition:
                results["tiv"] = pd.DataFrame(
                    torch.stack(g_tiv_cols, dim=1).cpu().numpy(), index=gene_names, columns=active_perts
                )
                results["ld"] = pd.DataFrame(
                    torch.stack(g_ld_cols, dim=1).cpu().numpy(), index=gene_names, columns=active_perts
                )

        if compute_pathways:
            if pathway_dict is not None:
                M_np, p_names = build_pathway_incidence_matrix(
                    pathway_dict=pathway_dict, gene_names=gene_names, normalize_rows=True
                )
                M_path_t = torch.tensor(M_np, dtype=torch.float32, device=device)
            elif W_pathway is not None:
                M_path_t = torch.as_tensor(W_pathway, dtype=torch.float32, device=device)
                if M_path_t.shape[1] != gene_mom_t.shape[0]:
                    raise ValueError(
                        f"scale='{scale}' requires pathway_dict or gene-space W_pathway of shape (n_pathways, {gene_mom_t.shape[0]})."
                    )
                p_names = (
                    pathway_names
                    if pathway_names is not None
                    else [f"Pathway_{i}" for i in range(M_path_t.shape[0])]
                )
            else:
                raise ValueError("compute_pathways=True requires 'pathway_dict' or 'W_pathway' to be provided.")
            df_path = pd.DataFrame(
                torch.matmul(M_path_t, gene_mom_t).cpu().numpy(), index=p_names, columns=active_perts
            )

    if compute_pathways:
        if standardize:
            if calibrate_ncg:
                if ncg_list is None or len(ncg_list) < 2:
                    raise ValueError("ncg_list with at least 2 negative controls required when calibrate_ncg=True.")
                df_path = calibrate_ncg_null(df_path, ncg_list=ncg_list)
            else:
                df_path = calibrate_pool_null(df_path)
        results["pathway"] = df_path

    # 10. Packaging Returns
    if return_decomposition:
        return results
    if return_gene_scores and compute_pathways:
        return results["gene"], results["pathway"]
    return results["gene"] if return_gene_scores else results["pathway"]


# Momentum functional aliases
compute_momentum = compute_momentum_score


# ==============================================================================
# Out-of-Distribution (OOD) Analysis & Clean Signature Isolation
# ==============================================================================

def _pareto_tail_env_moments(
    g_lat: float = 0.85,
    df_ood: float = 4.0,
    p0: float = 0.01,
) -> Tuple[float, float]:
    """Closed-form H_0 Student-t_{df_ood} Pareto tail moments (mu_env,0, sigma_env,0) above R_{1-p0,ctrl}.

    Evaluates the exact first and second radial excess moments of OODResidualEncoder's tail map
    dr(t) = g_lat * g_tail(t) * asinh(df_ood * (t - 1 - 1/(2*df_ood))_+) under t ~ Pareto(df_ood, p0).
    """
    nu = max(float(df_ood), 1.0)
    u_grid = np.linspace(0.0, math.log(500.0), 2000)
    t_grid = np.exp(u_grid)
    tau_u = 1.0 / (4.0 * nu)
    s_u = 1.0 / nu
    x_sp = (t_grid - (1.0 + 2.0 * tau_u)) / tau_u
    ex = tau_u * np.where(x_sp > 35.0, x_sp, np.log1p(np.exp(np.clip(x_sp, -80.0, 35.0))))
    e2 = ex * ex
    e4 = e2 * e2
    g_tail = e4 / ((tau_u ** 4) + e4)
    dr = float(g_lat) * g_tail * np.arcsinh(ex / s_u)
    pdf_u = float(p0) * nu * (t_grid ** (-nu))
    du = np.diff(u_grid)
    f1 = dr * pdf_u
    f2 = (dr * dr) * pdf_u
    mu_env = float(np.sum(0.5 * (f1[:-1] + f1[1:]) * du))
    m2_env = float(np.sum(0.5 * (f2[:-1] + f2[1:]) * du))
    sig_env = math.sqrt(max(m2_env - mu_env * mu_env, 0.0))
    return mu_env, sig_env


def _invert_ood_globe_to_decode(
    v_ood_np: np.ndarray,
    ctrl_mask_np: np.ndarray,
    enc_ood: object,
    n_bisect: int = 50,
) -> np.ndarray:
    """Inverts OODResidualEncoder's strictly monotone radial map r_lat(r_z) -> r_dec(r_z)."""
    v64 = np.asarray(v_ood_np, dtype=np.float64)
    out = np.zeros_like(v64, dtype=np.float32)
    d_ood = int(getattr(enc_ood, "n_latent_ood", v64.shape[1]))
    if d_ood <= 0 or v64.shape[0] == 0:
        return out

    r_obs = np.linalg.norm(v64, axis=1)
    trt_idx = np.where((~np.asarray(ctrl_mask_np, dtype=bool)) & (r_obs > 1e-7))[0]
    if len(trt_idx) == 0:
        return out

    r_core = float(getattr(enc_ood, "core_radius", 0.25))
    df_ood = float(getattr(enc_ood, "df_ood", 4.0))
    r99 = max(float(enc_ood.r99_ctrl.detach().cpu().item()), 2.5)
    g_lat = float(enc_ood.get_latent_gain().detach().cpu().item())
    g_dec = float(enc_ood.get_decode_gain().detach().cpu().item())

    ro = r_obs[trt_idx]
    u_dir = v64[trt_idx] / np.maximum(ro[:, None], 1e-12)
    sig_chi = math.sqrt(float(max(d_ood, 1)))
    tau_r = r99 / (4.0 * df_ood)
    s_t = r99 / df_ood

    def _eval_map(rz: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        rc = r_core * np.tanh(rz / sig_chi)
        x = (rz - (r99 + 2.0 * tau_r)) / tau_r
        ex = tau_r * np.where(x > 40.0, x, np.log1p(np.exp(np.clip(x, -80.0, 40.0))))
        e2 = ex * ex
        e4 = e2 * e2
        gt = e4 / ((tau_r ** 4) + e4)
        return rc + g_lat * gt * np.arcsinh(ex / s_t), g_dec * gt * (ex / s_t)

    lo = np.zeros_like(ro)
    hi = np.full_like(ro, max(r99 * 4.0, 50.0))
    while True:
        rl_hi, _ = _eval_map(hi)
        need = rl_hi < ro
        if not np.any(need):
            break
        hi = np.where(need, hi * 2.0, hi)

    for _ in range(int(max(n_bisect, 30))):
        mid = 0.5 * (lo + hi)
        rl_mid, _ = _eval_map(mid)
        lo = np.where(rl_mid < ro, mid, lo)
        hi = np.where(rl_mid >= ro, mid, hi)

    _, r_dec = _eval_map(0.5 * (lo + hi))
    out[trt_idx] = (r_dec[:, None] * u_dir).astype(np.float32)
    return out


def _adata_has_valid_counts(adata, model) -> bool:
    """Checks whether adata holds non-empty registered count data compatible with model."""
    try:
        if int(adata.n_obs) <= 0 or int(adata.n_vars) != int(model.module.n_input):
            return False
        x_reg = model.adata_manager.data_registry["X"]
        attr_name = x_reg.attr_name
        attr_key = x_reg.attr_key
        mat = adata.X if attr_name == "X" else adata.layers.get(attr_key, None)
        if mat is None:
            return False
        if sparse.issparse(mat):
            return bool(mat.nnz > 0 and float(mat.data.max()) > 0.0)
        return bool(np.any(np.asarray(mat) > 0.0))
    except Exception:
        return False


def _resolve_pert_and_controls(
    adata,
    pert_key: str,
    control_group: Union[str, List[str]],
    control_name: Optional[Union[str, List[str]]],
    control: Optional[Union[str, List[str]]],
    model: Optional[object] = None,
) -> Tuple[str, List[str], np.ndarray, np.ndarray]:
    """Resolves pert_key, control_list, PyArrow-safe pert labels, and boolean ctrl_mask."""
    if pert_key not in adata.obs.columns:
        resolved = None
        if model is not None and hasattr(model, "adata_manager") and model.adata_manager is not None:
            try:
                cand_k = model.adata_manager.get_state_registry("sample").original_key
                if cand_k in adata.obs.columns:
                    resolved = cand_k
            except Exception:
                resolved = None
        if resolved is None:
            for cand_k in ("compound_name", "perturbation", "target_gene", "sample"):
                if cand_k in adata.obs.columns:
                    resolved = cand_k
                    break
        if resolved is None:
            raise KeyError(f"pert_key '{pert_key}' not found in adata.obs.")
        pert_key = resolved

    if control is not None:
        control_group = control
    elif control_name is not None:
        control_group = control_name
    control_list = [str(control_group)] if isinstance(control_group, str) else [str(c) for c in control_group]

    obs_perts = np.asarray(adata.obs[pert_key].astype(str), dtype=object)
    all_perts_in_obs = set(np.unique(obs_perts))
    if not any(c in all_perts_in_obs for c in control_list):
        model_ctrls: List[str] = []
        if model is not None and hasattr(model, "adata_manager") and model.adata_manager is not None:
            try:
                smap = model.adata_manager.get_state_registry("sample").categorical_mapping
                is_c = model.module.is_control_sample.detach().cpu().numpy() > 0.5
                model_ctrls = [str(smap[i]) for i in np.where(is_c)[0] if str(smap[i]) in all_perts_in_obs]
            except Exception:
                model_ctrls = []
        if model_ctrls:
            control_list = model_ctrls
        elif "DMSO" in all_perts_in_obs:
            control_list = ["DMSO"]
        elif "NTC" in all_perts_in_obs:
            control_list = ["NTC"]
        elif "non-targeting" in all_perts_in_obs:
            control_list = ["non-targeting"]
        elif "DMSO_TF|0.0" in all_perts_in_obs:
            control_list = ["DMSO_TF|0.0"]
        else:
            raise ValueError(f"Control identifier(s) {control_list} not found in adata.obs['{pert_key}'].")

    ctrl_mask = np.isin(obs_perts, control_list)
    if int(ctrl_mask.sum()) == 0:
        raise ValueError(f"No control cells found matching {control_list} in adata.obs['{pert_key}'].")
    return pert_key, control_list, obs_perts, ctrl_mask


def compute_ood_distance(
    adata,
    pert_key: str = "perturbed_gene_name",
    control_group: Union[str, List[str]] = "NTC",
    control_name: Optional[Union[str, List[str]]] = None,
    control: Optional[Union[str, List[str]]] = None,
    ood_key: str = "X_v_ood",
    perturbations: Optional[List[str]] = None,
    min_cells: int = 5,
    operational_threshold: Optional[float] = None,
    fit_gmm: bool = True,
    n_bootstraps_null: int = 1000,
    v_decode_key: str = "X_v_decode_det",
    core_radius: float = 0.25,
    alpha_null: float = 0.001,
    model: Optional[object] = None,
) -> pd.DataFrame:
    """
    Compute Out-of-Distribution (OOD) latent displacement metrics for perturbations.

    Under PertVI v0.5.x's bounded-core OODResidualEncoder, control cells (m_trt = 0) reside
    strictly inside the undecoded ball ||v_ood||_2 <= r_core (default 0.25), whereas treated
    cells exceeding the 99th-percentile Student-t_{df_ood} envelope add the Stage-2 rim vector
    beyond r_core:

        v_rim,i = max(||v_ood,i||_2 - r_core, 0) * v_ood,i / (||v_ood,i||_2 + eps),
        d_p     = || E_{i in Cells(p)}[v_rim,i] ||_2.

    Null calibration combines the closed-form Student-t_{df_ood} Pareto 99%-envelope skewness
    ceiling mu_env,0 with a matched-n_p Rademacher sign-symmetry quantile on active rim cells,
    eliminating both undecoded core drift and m_trt clamping asymmetry.

    Parameters
    ----------
    adata : AnnData
        Annotated single-cell dataset containing metadata and OOD latent representation.
    pert_key : str, default 'perturbed_gene_name'
        Column name in adata.obs identifying perturbations.
    control_group : str or list of str, default 'NTC'
        Identifier(s) for negative control / unperturbed cells (e.g. 'NTC', 'DMSO').
    control_name, control : str or list of str, optional
        Aliases for control_group.
    ood_key : str, default 'X_v_ood'
        Key in adata.obsm storing OOD latent representations (R^d_ood).
    perturbations : list of str, optional
        Specific perturbations to compute. If None, computes all perturbations except control.
    min_cells : int, default 5
        Minimum number of cells required to compute distance for a perturbation.
    operational_threshold : float, optional
        Operational distance cutoff defining off-manifold perturbations. When None (default),
        calibrated automatically on bounded-core v0.5.x models via the closed-form
        chi-square second-moment analytical envelope
        ``mu_env,0 + sqrt(chi2_{d_ood, 1-alpha_null} / d_ood) * sigma_env,0 / sqrt(median(n_p))``
        (or 0.30 on legacy unbounded models).
    fit_gmm : bool, default True
        If True, fits a 2-component Gaussian Mixture Model to estimate P(Off | d).
    n_bootstraps_null : int, default 1000
        Number of null draws used to calibrate the matched-n_p noise floor at level 1 - alpha_null.
    v_decode_key : str, default 'X_v_decode_det'
        Optional key in adata.obsm storing Stage-2 decoded OOD latents (adds 'decode_distance').
    core_radius : float, default 0.25
        Undecoded core ball radius of OODResidualEncoder (set <= 0 to disable rim extraction).
    alpha_null : float, default 0.001
        Family-wise / per-test upper tail probability for 'is_above_null' (default 99.9th pct).
    model : PertVI, optional
        Optional trained PertVI model to read exact (core_radius, df_ood, latent_gain).

    Returns
    -------
    pd.DataFrame
        DataFrame indexed by perturbation containing 'ood_distance', 'rank', 'n_cells',
        'is_off_manifold', 'is_tukey_outlier', 'gmm_prob_off', 'is_above_null', plus
        diagnostic columns ('rim_distance', 'raw_ood_distance', 'rim_cell_frac', 'null_threshold').
    """
    if ood_key not in adata.obsm:
        raise KeyError(f"ood_key '{ood_key}' not found in adata.obsm.")

    pert_key, control_list, obs_perts, ctrl_mask = _resolve_pert_and_controls(
        adata, pert_key, control_group, control_name, control, model=model
    )

    r_core = float(core_radius)
    df_ood = 4.0
    g_lat = 0.85
    if model is not None and hasattr(getattr(model, "module", None), "inference_net"):
        enc_ood = getattr(model.module.inference_net, "encoder_ood", None)
        if enc_ood is not None:
            if r_core == 0.25 and hasattr(enc_ood, "core_radius"):
                r_core = float(enc_ood.core_radius)
            df_ood = float(getattr(enc_ood, "df_ood", df_ood))
            if hasattr(enc_ood, "get_latent_gain"):
                g_lat = float(enc_ood.get_latent_gain().detach().cpu().item())

    v_ood_all = np.asarray(adata.obsm[ood_key], dtype=np.float64)
    v_ctrl = v_ood_all[ctrl_mask]
    c_ctrl = np.mean(v_ctrl, axis=0)
    r_all = np.linalg.norm(v_ood_all, axis=1)
    r_ctrl = r_all[ctrl_mask]
    is_bounded_core = (r_core > 0.0) and (float(np.max(r_ctrl)) <= r_core + 1e-4)

    if is_bounded_core:
        u_dir_all = v_ood_all / np.maximum(r_all[:, None], 1e-12)
        v_rim_all = np.maximum(r_all - r_core, 0.0)[:, None] * u_dir_all
        mu_env_0, sig_env_0 = _pareto_tail_env_moments(g_lat=g_lat, df_ood=df_ood, p0=0.01)
    else:
        v_rim_all = v_ood_all - c_ctrl[None, :]
        mu_env_0, sig_env_0 = 0.0, 0.0

    has_v_dec = (v_decode_key is not None) and (v_decode_key in adata.obsm)
    v_dec_all = np.asarray(adata.obsm[v_decode_key], dtype=np.float64) if has_v_dec else None

    if perturbations is None:
        seen_p: List[str] = []
        ctrl_set = set(control_list)
        for p_val in obs_perts:
            if p_val not in ctrl_set and p_val not in seen_p:
                seen_p.append(p_val)
        candidate_perts = seen_p
    else:
        ctrl_set = set(control_list)
        candidate_perts = [str(p) for p in perturbations if str(p) not in ctrl_set]

    q_null = float(np.clip(1.0 - float(alpha_null), 0.5, 1.0 - 1e-9))
    rng = np.random.default_rng(42)

    # Precompute legacy unbounded control bootstrap unit scale if needed
    legacy_unit_q = 0.0
    if (not is_bounded_core) and n_bootstraps_null > 0 and len(v_ctrl) >= 10:
        n_sub = max(min(500, len(v_ctrl) // 2), 2)
        fpc = max(1.0 - (float(n_sub) / float(len(v_ctrl))), 1e-6)
        b_dists = []
        for _ in range(int(n_bootstraps_null)):
            idx = rng.choice(len(v_ctrl), size=n_sub, replace=False)
            b_dists.append(float(np.linalg.norm(np.mean(v_ctrl[idx], axis=0) - c_ctrl)))
        legacy_unit_q = float(np.quantile(b_dists, q_null)) / math.sqrt(fpc / float(n_sub))

    records = []
    for p in candidate_perts:
        p_mask = obs_perts == p
        n_c = int(p_mask.sum())
        if n_c < min_cells:
            continue
        raw_d = float(np.linalg.norm(np.mean(v_ood_all[p_mask], axis=0) - c_ctrl))
        if is_bounded_core:
            w_p = v_rim_all[p_mask]
            rim_d = float(np.linalg.norm(np.mean(w_p, axis=0)))
            d_p = rim_d
            rim_frac = float(np.mean(r_all[p_mask] > r_core))
        else:
            w_p = None
            rim_d = raw_d
            d_p = raw_d
            rim_frac = float(np.mean(r_all[p_mask] > np.quantile(r_ctrl, 0.99)))

        rec = {
            "perturbation": p,
            "ood_distance": d_p,
            "n_cells": n_c,
            "rim_distance": rim_d,
            "raw_ood_distance": raw_d,
            "rim_cell_frac": rim_frac,
        }
        if v_dec_all is not None:
            rec["decode_distance"] = float(np.linalg.norm(np.mean(v_dec_all[p_mask], axis=0)))

        if n_bootstraps_null > 0:
            if is_bounded_core and w_p is not None:
                w_nz = w_p[np.sum(w_p * w_p, axis=1) > 0.0]
                if len(w_nz) >= 2:
                    signs = rng.choice([-1.0, 1.0], size=(int(n_bootstraps_null), len(w_nz)))
                    shot_q = float(np.quantile(np.linalg.norm(signs @ w_nz, axis=1) / float(n_c), q_null))
                elif len(w_nz) == 1:
                    shot_q = float(np.linalg.norm(w_nz[0]) / float(n_c))
                else:
                    shot_q = 0.0
                rec["null_threshold"] = float(mu_env_0 + shot_q)
            else:
                rec["null_threshold"] = float(
                    legacy_unit_q * math.sqrt((1.0 / float(n_c)) + (1.0 / float(max(len(v_ctrl), 1))))
                )
        records.append(rec)

    if not records:
        raise ValueError("No perturbations had sufficient cells to compute OOD distance.")

    df = pd.DataFrame(records).sort_values("ood_distance", ascending=False).reset_index(drop=True)
    df["rank"] = df.index + 1

    q1 = df["ood_distance"].quantile(0.25)
    q3 = df["ood_distance"].quantile(0.75)
    iqr = q3 - q1
    tukey_fence = float(q3 + 1.5 * iqr)
    df["is_tukey_outlier"] = df["ood_distance"] >= tukey_fence

    if n_bootstraps_null > 0 and "null_threshold" in df.columns:
        df["is_above_null"] = df["ood_distance"] > df["null_threshold"]
        df.attrs["null_noise_floor_999"] = float(df["null_threshold"].median())

    if operational_threshold is not None:
        op_thr = float(operational_threshold)
        df["is_off_manifold"] = df["ood_distance"] >= op_thr
    elif is_bounded_core:
        d_ood_eff = max(int(v_ood_all.shape[1]), 1)
        n_med = max(float(np.median(df["n_cells"].values)), 1.0)
        chi2_q = float(chi2.ppf(q_null, df=d_ood_eff))
        op_thr = float(
            mu_env_0 + math.sqrt(max(chi2_q, 0.0) / float(d_ood_eff)) * (sig_env_0 / math.sqrt(n_med))
        )
        if "is_above_null" in df.columns:
            df["is_off_manifold"] = (df["ood_distance"] >= op_thr) & df["is_above_null"]
        else:
            df["is_off_manifold"] = df["ood_distance"] >= op_thr
    else:
        op_thr = 0.30
        df["is_off_manifold"] = df["ood_distance"] >= op_thr

    if fit_gmm and len(df) >= 4:
        try:
            from sklearn.mixture import GaussianMixture

            X_d = df[["ood_distance"]].values
            if float(np.std(X_d)) > 1e-12:
                gmm = GaussianMixture(n_components=2, random_state=42)
                gmm.fit(X_d)
                off_comp = int(np.argmax(gmm.means_.ravel()))
                probs = gmm.predict_proba(X_d)
                df["gmm_prob_off"] = probs[:, off_comp]
                df.attrs["gmm_means"] = gmm.means_.ravel()
                df.attrs["gmm_weights"] = gmm.weights_.ravel()
            else:
                df["gmm_prob_off"] = 0.0
        except Exception as e:
            warnings.warn(f"GaussianMixture fitting skipped: {e}")

    col_order = ["ood_distance", "rank", "n_cells", "is_off_manifold", "is_tukey_outlier"]
    if "gmm_prob_off" in df.columns:
        col_order.append("gmm_prob_off")
    if "is_above_null" in df.columns:
        col_order.append("is_above_null")
    for extra_c in ("rim_distance", "raw_ood_distance", "rim_cell_frac", "null_threshold", "decode_distance"):
        if extra_c in df.columns:
            col_order.append(extra_c)
    df = df[["perturbation"] + col_order]

    df.attrs["operational_threshold"] = op_thr
    df.attrs["tukey_fence"] = tukey_fence
    df.attrs["is_bounded_core"] = bool(is_bounded_core)
    df.attrs["pareto_tail_env_mean"] = float(mu_env_0)
    df.attrs["pareto_tail_env_std"] = float(sig_env_0)
    df.set_index("perturbation", inplace=True)
    return df


def compute_ood_signature(
    adata,
    model,
    pert_key: str = "perturbed_gene_name",
    control_group: Union[str, List[str]] = "NTC",
    control_name: Optional[Union[str, List[str]]] = None,
    control: Optional[Union[str, List[str]]] = None,
    ood_key: str = "X_v_ood",
    state_key: str = "X_z_state",
    perturbations: Optional[List[str]] = None,
    method: str = "mco",
    batch_index: Optional[int] = None,
    chunk_size: int = 2048,
    return_tangent_operator: bool = False,
    device: Optional[Union[str, torch.device]] = None,
    scale: str = "cp10k_log1p",
    v_decode_key: str = "X_v_decode_det",
    cycle_key: str = "X_z_cycle",
    n_ctrl_ref: int = 256,
    max_rim_cells: int = 256,
) -> Union[pd.DataFrame, Tuple[pd.DataFrame, ...]]:
    """
    Compute clean, leakage-free gene-level Out-of-Distribution (OOD) signatures.

    Under PertVI v0.5.x's two-stage bifurcated decoder:
      1. Stage-2 OOD logits act strictly on decoded stress vectors ``v_decode_det`` (identically
         zero on all controls and unstressed core cells; exact ``g_dec`` logit gain on outer rim
         cells) and strictly on non-quarantined genes ``Q^c = {g : m_ood_g == 1}`` (exact 0.0 on
         quarantined cycle and protected pleiotropic genes ``Q``).
      2. ``method='mco'`` evaluates the nonlinear partition-preserving Stage-2 conditional softmax
         ``compute_stage2_probs(eta_on_0, v_decode_det)`` marginalized over the invariant control
         manifold ``P_0`` and averaged over perturbation ``p``'s active rim distribution on the
         requested readout ``scale`` (default ``'cp10k_log1p'``).
      3. ``method='clto'`` evaluates the exact first-order Stage-2 conditional-softmax Jacobian
         ``M_OOD @ E_{i in p}[v_decode_det,i]`` around ``v_decode = 0`` over ``P_0``.
    """
    norm_method = str(method).lower().strip()
    if norm_method not in ("mco", "clto", "both"):
        raise ValueError(f"Unsupported method='{method}'. Choose from 'mco', 'clto', or 'both'.")

    norm_scale = str(scale).lower().strip()
    if norm_scale in ("cp10k_log1p", "cp10k", "log1p_cp10k"):
        scale_mode = "cp10k_log1p"
    elif norm_scale in ("log_prob", "log_rate", "log_softmax", "logp"):
        scale_mode = "log_prob"
    elif norm_scale in ("logit", "logits", "linear"):
        scale_mode = "logit"
    else:
        raise ValueError(f"Unsupported scale='{scale}'. Use 'cp10k_log1p', 'log_prob', or 'logit'.")

    if device is None:
        device = model.device
    else:
        device = torch.device(device)

    was_training = model.module.training
    model.module.eval()
    try:
        gen = model.module.generative_net
        pert_key, control_list, obs_perts, ctrl_mask_np = _resolve_pert_and_controls(
            adata, pert_key, control_group, control_name, control, model=model
        )

        if (
            hasattr(model, "adata_manager")
            and model.adata_manager is not None
            and "X_pertvi_log1p" in model.adata_manager.data_registry
        ):
            try:
                gene_names = list(model.adata_manager.get_state_registry("X_pertvi_log1p").column_names)
            except Exception:
                gene_names = list(adata.var_names)
        else:
            gene_names = list(adata.var_names)

        if perturbations is None:
            seen_p: List[str] = []
            ctrl_set = set(control_list)
            for pv in obs_perts:
                if pv not in ctrl_set and pv not in seen_p:
                    seen_p.append(pv)
            candidate_perts = seen_p
        else:
            ctrl_set = set(control_list)
            candidate_perts = [str(p) for p in perturbations if str(p) not in ctrl_set]

        is_stiefel = bool(getattr(gen, "is_v050_stiefel", False)) and int(getattr(gen, "n_latent_ood", 0)) > 0

        if is_stiefel:
            v_dec_np: Optional[np.ndarray] = None
            eta_ctrl_inf: Optional[torch.Tensor] = None

            if v_decode_key is not None and v_decode_key in adata.obsm:
                v_dec_np = np.asarray(adata.obsm[v_decode_key], dtype=np.float32)
            elif _adata_has_valid_counts(adata, model):
                try:
                    scdl = model._make_data_loader(
                        adata=adata, batch_size=int(max(chunk_size, 256)), shuffle=False
                    )
                    vd_chunks: List[np.ndarray] = []
                    eta_c_chunks: List[torch.Tensor] = []
                    offset = 0
                    mod_dev = next(model.module.parameters()).device
                    with torch.no_grad():
                        for tensors in scdl:
                            t_dev = {
                                k: (v.to(mod_dev) if torch.is_tensor(v) else v)
                                for k, v in tensors.items()
                            }
                            inf_out = model.module.inference(**model.module._get_inference_input(t_dev))
                            vd_b = inf_out["v_decode_det"].detach().cpu().numpy().astype(np.float32)
                            b_len = vd_b.shape[0]
                            vd_chunks.append(vd_b)
                            if batch_index is None:
                                cm_b = ctrl_mask_np[offset : offset + b_len]
                                if np.any(cm_b):
                                    eta_c_chunks.append(
                                        inf_out["eta_on_det"][torch.as_tensor(cm_b, device=inf_out["eta_on_det"].device)]
                                        .detach()
                                        .to(device=device, dtype=torch.float32)
                                    )
                            offset += b_len
                    v_dec_np = np.concatenate(vd_chunks, axis=0)
                    if len(eta_c_chunks) > 0:
                        eta_ctrl_inf = torch.cat(eta_c_chunks, dim=0)
                except Exception:
                    v_dec_np = None
                    eta_ctrl_inf = None

            if v_dec_np is None:
                if ood_key not in adata.obsm:
                    raise KeyError(
                        f"Neither v_decode_key '{v_decode_key}' nor ood_key '{ood_key}' found in adata.obsm."
                    )
                enc_ood = getattr(model.module.inference_net, "encoder_ood", None)
                if enc_ood is not None and hasattr(enc_ood, "get_decode_gain"):
                    v_dec_np = _invert_ood_globe_to_decode(adata.obsm[ood_key], ctrl_mask_np, enc_ood)
                else:
                    v_dec_np = np.asarray(adata.obsm[ood_key], dtype=np.float32)
                    v_dec_np[ctrl_mask_np] = 0.0

            with torch.no_grad():
                w_orth, w_orth_w = gen.get_stiefel_basis(return_whitened=True)
                w_orth = w_orth.detach().to(device=device, dtype=torch.float32)
                w_orth_w = w_orth_w.detach().to(device=device, dtype=torch.float32)
                w_ood = gen.get_ood_basis(
                    w_orth_cached=w_orth, w_orth_whitened_cached=w_orth_w
                ).detach().to(device=device, dtype=torch.float32)
                non_quar = gen.m_ood.detach().to(device=device) > 0.5
                m_ood_np = non_quar.cpu().numpy().astype(np.float32)
                v_dim = int(w_ood.shape[1])

                # Resolve Stage-1 control reference logits eta_ctrl_ref on P_0
                eta_ctrl_ref: Optional[torch.Tensor] = None
                if scale_mode != "logit":
                    b_ctrl_np: Optional[np.ndarray] = None
                    if gen.use_batch:
                        if batch_index is not None:
                            b_ctrl_np = np.full(int(ctrl_mask_np.sum()), int(batch_index), dtype=np.int64)
                        elif "_scvi_batch" in adata.obs.columns:
                            b_ctrl_np = np.asarray(adata.obs["_scvi_batch"].values[ctrl_mask_np], dtype=np.int64)
                        elif hasattr(model, "adata_manager") and model.adata_manager is not None:
                            try:
                                b_reg = model.adata_manager.get_state_registry("batch")
                                b_orig = b_reg.original_key
                                if b_orig in adata.obs.columns:
                                    b_map = {str(k): idx for idx, k in enumerate(b_reg.categorical_mapping)}
                                    b_vals = np.asarray(adata.obs[b_orig].astype(str), dtype=object)[ctrl_mask_np]
                                    b_ctrl_np = np.array([b_map.get(str(x), 0) for x in b_vals], dtype=np.int64)
                            except Exception:
                                b_ctrl_np = None
                        if b_ctrl_np is None:
                            b_ctrl_np = np.zeros(int(ctrl_mask_np.sum()), dtype=np.int64)

                    if eta_ctrl_inf is not None and batch_index is None:
                        eta_ctrl_full = eta_ctrl_inf
                    else:
                        if state_key not in adata.obsm:
                            raise KeyError(f"state_key '{state_key}' not found in adata.obsm.")
                        z_ctrl_t = torch.tensor(
                            np.asarray(adata.obsm[state_key][ctrl_mask_np], dtype=np.float32),
                            device=device,
                            dtype=torch.float32,
                        )
                        if cycle_key in adata.obsm:
                            z_cyc_t = torch.tensor(
                                np.asarray(adata.obsm[cycle_key][ctrl_mask_np], dtype=np.float32),
                                device=device,
                                dtype=torch.float32,
                            )
                        elif "X_u_cycle" in adata.obsm:
                            z_cyc_t = torch.tensor(
                                np.asarray(adata.obsm["X_u_cycle"][ctrl_mask_np], dtype=np.float32),
                                device=device,
                                dtype=torch.float32,
                            )
                        else:
                            z_cyc_t = torch.zeros(
                                (z_ctrl_t.shape[0], int(gen.n_latent_cycle)), device=device, dtype=torch.float32
                            )
                        eta_parts: List[torch.Tensor] = []
                        n_c_tot = int(z_ctrl_t.shape[0])
                        for s_i in range(0, n_c_tot, int(max(chunk_size, 256))):
                            e_i = min(s_i + int(max(chunk_size, 256)), n_c_tot)
                            b_ch = (
                                torch.tensor(b_ctrl_np[s_i:e_i], dtype=torch.long, device=device)
                                if b_ctrl_np is not None
                                else None
                            )
                            eta_ch, _ = gen.compute_on_manifold_logits(
                                z_cyc_t[s_i:e_i],
                                z_ctrl_t[s_i:e_i],
                                batch_index=b_ch,
                                w_orth_cached=w_orth,
                                w_orth_whitened_cached=w_orth_w,
                            )
                            eta_parts.append(eta_ch.detach())
                        eta_ctrl_full = torch.cat(eta_parts, dim=0)

                    n_c_full = int(eta_ctrl_full.shape[0])
                    if n_ctrl_ref is not None and int(n_ctrl_ref) > 0 and n_c_full > int(n_ctrl_ref):
                        eta_norms = eta_ctrl_full.norm(dim=-1).cpu().numpy()
                        sort_key = (
                            np.lexsort((eta_norms, b_ctrl_np))
                            if b_ctrl_np is not None and len(b_ctrl_np) == n_c_full
                            else np.argsort(eta_norms)
                        )
                        sel_pos = np.linspace(0, n_c_full - 1, int(n_ctrl_ref), dtype=int)
                        ref_idx = torch.tensor(sort_key[sel_pos], dtype=torch.long, device=device)
                        eta_ctrl_ref = eta_ctrl_full.index_select(0, ref_idx)
                    else:
                        eta_ctrl_ref = eta_ctrl_full

                def _readout_probs(probs: torch.Tensor) -> torch.Tensor:
                    if scale_mode == "cp10k_log1p":
                        return torch.log1p(1e4 * probs)
                    return torch.log(probs.clamp(min=1e-12))

                df_mco: Optional[pd.DataFrame] = None
                if norm_method in ("mco", "both"):
                    mco_sigs: Dict[str, np.ndarray] = {}
                    y0_ref = (
                        _readout_probs(F.softmax(eta_ctrl_ref, dim=-1)).mean(dim=0)
                        if eta_ctrl_ref is not None
                        else None
                    )
                    n_ref = int(eta_ctrl_ref.shape[0]) if eta_ctrl_ref is not None else 0
                    c_sz = int(max(chunk_size, 256))

                    for p in candidate_perts:
                        p_mask = obs_perts == p
                        n_p = int(p_mask.sum())
                        if n_p == 0:
                            continue
                        vd_p = v_dec_np[p_mask]
                        if scale_mode == "logit":
                            vp_mean = torch.tensor(vd_p.mean(axis=0, keepdims=True), device=device, dtype=torch.float32)
                            h_p = gen.decode_ood_logits(vp_mean, w_ood_cached=w_ood).squeeze(0)
                            mco_sigs[p] = (h_p.cpu().numpy() * m_ood_np).astype(np.float32)
                        else:
                            rim_norms = np.linalg.norm(vd_p, axis=1)
                            rim_idx = np.where(rim_norms > 1e-7)[0]
                            k_rim = int(len(rim_idx))
                            if k_rim == 0 or eta_ctrl_ref is None or y0_ref is None:
                                mco_sigs[p] = np.zeros(len(gene_names), dtype=np.float32)
                                continue
                            if max_rim_cells is not None and int(max_rim_cells) > 0 and k_rim > int(max_rim_cells):
                                order_r = rim_idx[np.argsort(rim_norms[rim_idx])]
                                rim_use = order_r[np.linspace(0, k_rim - 1, int(max_rim_cells), dtype=int)]
                            else:
                                rim_use = rim_idx
                            vd_rim_t = torch.tensor(vd_p[rim_use], device=device, dtype=torch.float32)
                            k_use = int(vd_rim_t.shape[0])
                            tot_pairs = k_use * n_ref
                            y_acc = torch.zeros(len(gene_names), device=device, dtype=torch.float64)
                            rim_step = max(1, c_sz // max(n_ref, 1))
                            for r_s in range(0, k_use, rim_step):
                                r_e = min(r_s + rim_step, k_use)
                                b_r = r_e - r_s
                                eta_pair = eta_ctrl_ref.repeat(b_r, 1)
                                vd_pair = vd_rim_t[r_s:r_e].repeat_interleave(n_ref, dim=0)
                                p_s2 = gen.compute_stage2_probs(eta_pair, vd_pair, w_ood_cached=w_ood)
                                y_acc += _readout_probs(p_s2).to(torch.float64).sum(dim=0)
                            y_rim_mean = (y_acc / float(tot_pairs)).to(torch.float32)
                            delta_y = (float(k_rim) / float(n_p)) * (y_rim_mean - y0_ref)
                            mco_sigs[p] = (delta_y.cpu().numpy() * m_ood_np).astype(np.float32)
                    df_mco = pd.DataFrame(mco_sigs, index=gene_names)

                M_ood_df: Optional[pd.DataFrame] = None
                df_clto: Optional[pd.DataFrame] = None
                if norm_method in ("clto", "both") or return_tangent_operator:
                    M_ood = torch.zeros_like(w_ood)
                    qc_idx = torch.where(non_quar)[0]
                    if len(qc_idx) > 0:
                        W_qc = w_ood.index_select(0, qc_idx)
                        if scale_mode == "logit" or eta_ctrl_ref is None:
                            M_ood[qc_idx] = W_qc
                        else:
                            p0_ref = F.softmax(eta_ctrl_ref, dim=-1)
                            p0_qc = p0_ref.index_select(1, qc_idx)
                            mass_qc = p0_qc.sum(dim=-1, keepdim=True).clamp(min=1e-12)
                            ptilde_qc = p0_qc / mass_qc
                            if scale_mode == "log_prob":
                                mean_ptilde = ptilde_qc.mean(dim=0, keepdim=True)
                                M_ood[qc_idx] = W_qc - (mean_ptilde @ W_qc)
                            else:
                                w_cp_qc = (1e4 * p0_qc) / (1.0 + 1e4 * p0_qc)
                                proj_ref = ptilde_qc @ W_qc
                                term1 = w_cp_qc.mean(dim=0).unsqueeze(1) * W_qc
                                term2 = (w_cp_qc.transpose(0, 1) @ proj_ref) / float(p0_ref.shape[0])
                                M_ood[qc_idx] = term1 - term2

                    M_ood_df = pd.DataFrame(
                        M_ood.cpu().numpy(),
                        index=gene_names,
                        columns=[f"v_ood_{i}" for i in range(v_dim)],
                    )
                    if norm_method in ("clto", "both"):
                        clto_sigs: Dict[str, np.ndarray] = {}
                        for p in candidate_perts:
                            p_mask = obs_perts == p
                            if int(p_mask.sum()) == 0:
                                continue
                            dv_t = torch.tensor(
                                v_dec_np[p_mask].mean(axis=0), device=device, dtype=torch.float32
                            )
                            clto_sigs[p] = (torch.matmul(M_ood, dv_t).cpu().numpy() * m_ood_np).astype(np.float32)
                        df_clto = pd.DataFrame(clto_sigs, index=gene_names)

                if norm_method == "clto":
                    return (df_clto, M_ood_df) if return_tangent_operator else df_clto
                if norm_method == "both":
                    return (df_mco, df_clto, M_ood_df) if return_tangent_operator else (df_mco, df_clto)
                return (df_mco, M_ood_df) if (return_tangent_operator and M_ood_df is not None) else df_mco

        # Legacy pre-v0.5.0 fallback path
        if ood_key not in adata.obsm:
            raise KeyError(f"ood_key '{ood_key}' not found in adata.obsm.")
        if state_key not in adata.obsm:
            raise KeyError(f"state_key '{state_key}' not found in adata.obsm.")

        z_ctrl_all = torch.tensor(adata.obsm[state_key][ctrl_mask_np], device=device, dtype=torch.float32)
        v_ctrl_mean = torch.tensor(adata.obsm[ood_key][ctrl_mask_np], device=device, dtype=torch.float32).mean(
            dim=0, keepdim=True
        )
        n_ctrl = len(z_ctrl_all)
        is_split_ood = bool(getattr(gen, "split_ood_decoder", False)) and int(getattr(gen, "n_latent_ood", 0)) > 0

        if (not is_split_ood) and hasattr(gen, "batch_embed") and gen.batch_embed is not None:
            if batch_index is not None:
                b_idx_t = torch.tensor([batch_index], dtype=torch.long, device=device)
                b_embed_ctrl = gen.batch_embed(b_idx_t).expand(n_ctrl, -1)
            elif "_scvi_batch" in adata.obs:
                b_indices = torch.tensor(adata.obs["_scvi_batch"][ctrl_mask_np].values, dtype=torch.long, device=device)
                b_embed_ctrl = gen.batch_embed(b_indices)
            else:
                b_embed_ctrl = gen.batch_embed(torch.zeros(n_ctrl, dtype=torch.long, device=device))
        else:
            b_embed_ctrl = None

        def forward_main(z_st: torch.Tensor, v_ood: torch.Tensor, b_emb: Optional[torch.Tensor]) -> torch.Tensor:
            if is_split_ood:
                return gen.decode_ood_logits(v_ood)
            if b_emb is not None:
                full_x = torch.cat([z_st, v_ood, b_emb], dim=-1)
            else:
                full_x = torch.cat([z_st, v_ood], dim=-1)
            return gen.main_head(gen.main_hidden(full_x))

        with torch.no_grad():
            if is_split_ood:
                h_ctrl_ood = gen.decode_ood_logits(v_ctrl_mean).squeeze(0)
            else:
                h_ctrl_list = []
                for i in range(0, n_ctrl, chunk_size):
                    end_i = min(i + chunk_size, n_ctrl)
                    z_chunk = z_ctrl_all[i:end_i]
                    v_chunk = v_ctrl_mean.expand(end_i - i, -1)
                    b_chunk = b_embed_ctrl[i:end_i] if b_embed_ctrl is not None else None
                    h_ctrl_list.append(forward_main(z_chunk, v_chunk, b_chunk))
                h_ctrl = torch.cat(h_ctrl_list, dim=0)

        mco_sigs = {}
        if norm_method in ("mco", "both"):
            for p in candidate_perts:
                p_mask = obs_perts == p
                if int(p_mask.sum()) == 0:
                    continue
                v_p_mean = torch.tensor(adata.obsm[ood_key][p_mask], device=device, dtype=torch.float32).mean(
                    dim=0, keepdim=True
                )
                with torch.no_grad():
                    if is_split_ood:
                        h_p_ood = gen.decode_ood_logits(v_p_mean).squeeze(0)
                        delta_mco = (h_p_ood - h_ctrl_ood).cpu().numpy()
                    else:
                        h_p_list = []
                        for i in range(0, n_ctrl, chunk_size):
                            end_i = min(i + chunk_size, n_ctrl)
                            z_chunk = z_ctrl_all[i:end_i]
                            v_chunk = v_p_mean.expand(end_i - i, -1)
                            b_chunk = b_embed_ctrl[i:end_i] if b_embed_ctrl is not None else None
                            h_p_list.append(forward_main(z_chunk, v_chunk, b_chunk))
                        h_p = torch.cat(h_p_list, dim=0)
                        delta_mco = (h_p - h_ctrl).mean(dim=0).cpu().numpy()
                mco_sigs[p] = delta_mco
        df_mco = pd.DataFrame(mco_sigs, index=gene_names)

        M_ood_df = None
        if norm_method in ("clto", "both") or return_tangent_operator:
            with torch.no_grad():
                v_dim = v_ctrl_mean.shape[1]
                if is_split_ood:
                    v_all_t = torch.tensor(adata.obsm[ood_key], device=device, dtype=torch.float32)
                    a_ood = gen.ood_hidden[0](v_all_t)
                    p_active = (a_ood > 0).float().mean(dim=0)
                    if float(p_active.sum().item()) <= 1e-6:
                        p_active = torch.full_like(p_active, 0.5)
                    w_ood = gen.ood_hidden[0].weight.detach()
                    non_quar_mask = (1.0 - gen.ood_quarantine_mask.float()).unsqueeze(1)
                    w_head = gen.ood_head.weight.detach() * non_quar_mask
                    if getattr(gen, "gauge_fix_state", False):
                        n_non_quar = non_quar_mask.sum().clamp(min=1.0)
                        w_head_mean = (w_head * non_quar_mask).sum(dim=0, keepdim=True) / n_non_quar
                        w_head = (w_head - w_head_mean) * non_quar_mask
                    M_ood = torch.matmul(w_head * p_active.unsqueeze(0), w_ood)
                else:
                    n_sub = min(n_ctrl, 2048)
                    z_sub = z_ctrl_all[:n_sub]
                    v_sub = v_ctrl_mean.expand(n_sub, -1)
                    b_sub = b_embed_ctrl[:n_sub] if b_embed_ctrl is not None else None
                    full_sub = (
                        torch.cat([z_sub, v_sub, b_sub], dim=-1)
                        if b_sub is not None
                        else torch.cat([z_sub, v_sub], dim=-1)
                    )
                    a_ctrl = gen.main_hidden[1](gen.main_hidden[0](full_sub))
                    p_active = (a_ctrl > 0).float().mean(dim=0)
                    w1 = gen.main_hidden[0].weight.detach()
                    bn = gen.main_hidden[1]
                    bn_scale = bn.weight.detach() / torch.sqrt(bn.running_var.detach() + bn.eps)
                    w1_eff = w1 * bn_scale.unsqueeze(1)
                    z_dim = z_ctrl_all.shape[1]
                    w_ood = w1_eff[:, z_dim : z_dim + v_dim]
                    w_head = gen.main_head.weight.detach()
                    M_ood = torch.matmul(w_head * p_active.unsqueeze(0), w_ood)
                M_ood_df = pd.DataFrame(
                    M_ood.cpu().numpy(), index=gene_names, columns=[f"v_ood_{i}" for i in range(v_dim)]
                )

            clto_sigs = {}
            for p in candidate_perts:
                p_mask = obs_perts == p
                if int(p_mask.sum()) == 0:
                    continue
                v_p_mean = torch.tensor(adata.obsm[ood_key][p_mask], device=device, dtype=torch.float32).mean(
                    dim=0, keepdim=True
                )
                delta_v = (v_p_mean - v_ctrl_mean).squeeze()
                clto_sigs[p] = torch.matmul(M_ood, delta_v).cpu().numpy()
            df_clto = pd.DataFrame(clto_sigs, index=gene_names)

            if norm_method == "clto":
                return (df_clto, M_ood_df) if return_tangent_operator else df_clto
            if norm_method == "both":
                return (df_mco, df_clto, M_ood_df) if return_tangent_operator else (df_mco, df_clto)

        if return_tangent_operator and M_ood_df is not None:
            return df_mco, M_ood_df
        return df_mco
    finally:
        model.module.train(was_training)


# OOD Functional Aliases
compute_mco_ood_signature = compute_ood_signature
compute_clean_ood_signature = compute_ood_signature



