# PertVI: Disentangled Variational Inference for Perturbation Response

[![Release](https://img.shields.io/badge/version-v0.5.9-blue.svg)](https://github.com/lenore-yue/PertVI/tree/v0.5.9)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-brightgreen.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-orange.svg)](https://pytorch.org/)
[![scvi-tools](https://img.shields.io/badge/built%20with-scvi--tools-purple.svg)](https://scvi-tools.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

![PertVI architecture](assets/architecture.svg)

## Introduction

In dynamic, multi-condition single-cell perturbation screens, chemical or genetic interventions simultaneously alter cell-cycle and developmental state occupancy, remodel state-dependent gene programs, and trigger acute cellular stress across donors or batches. Conventional monolithic models compress these covarying signals into a single closed-world latent space, where proliferative oscillations fracture state trajectories and compositional shifts become entangled with transcriptional remodeling and cytotoxicity. **PertVI** is a deep generative model built on PyTorch and `scvi-tools` that resolves this variance entanglement through a biology-informed, multi-manifold architecture.

Specifically, PertVI uses three latent encoders operating without perturbation or batch labels to factorize each cell's transcriptome into a low-dimensional cell-cycle anchor (`u_cycle`) that recovers continuous mitotic progression, a baseline cellular state manifold (`u_state`), and an out-of-distribution anomaly subspace (`v_ood`). Perturbation identity enters only after encoding through Split Feature-wise Linear Modulation (Split-FiLM), which applies condition-specific affine transformations to `u_cycle` and `u_state` to form `z_cycle` and `z_state`. The `v_ood` subspace bypasses Split-FiLM entirely, with control cells anchored near its origin so treated cells can route nonlinear stress and toxicity off-manifold. Instead of adversarial discriminators that force the basal state to be completely perturbation-unaware, PertVI achieves disentanglement through perturbation-blind encoding, gene-masked bifurcated decoding, cross-covariance regularization, and post-encoding affine modulation. This allows the basal `u` spaces (`u_cycle` and `u_state`) to preserve genuine on-manifold compositional shifts while remaining perturbation-agnostic. From a single trained model, PertVI supports deconfounded proliferation and state-occupancy profiling on `u_cycle` and `u_state`, counterfactual expression and trajectory momentum inference in `z_state`, and off-manifold toxicity screening in `v_ood`.

## Installation

Install `pertvi` from source in Python >= 3.9 (requires `torch>=2.0`, `scvi-tools>=1.0`, `scanpy`, `numpy`, `pandas`, `scipy`, and `scikit-learn`):

```bash
git clone -b v0.5.9 https://github.com/lenore-yue/PertVI.git
cd PertVI
pip install -e .
```

## Quickstart

PertVI takes raw UMI counts (with GO cell-cycle pathway masking enabled automatically by default; optionally supplemented by a custom boolean `adata.var["is_cycle_gene"]` column) and registers perturbation/control groups directly via `PertVI.setup_anndata` and `control_groups`.

```python
import scanpy as sc
import pertvi
from pertvi import PertVI

adata = sc.read_h5ad("perturbation_screen.h5ad")

# 1. Register AnnData fields (raw UMI counts + optional donor/batch + perturbation key)
PertVI.setup_anndata(
    adata,
    layer="counts",
    batch_key="donor",
    sample_key="perturbation",
)

# 2. Initialize and train Causal-OT PertVI (universal 200-epoch defaults)
model = PertVI(
    adata,
    control_groups=["NTC"],
)
model.train(
    max_epochs=200,
    lr=1e-3,
    weight_decay=1e-4,
    n_epochs_kl_warmup=30,
    batch_size=256,
    early_stopping=False,
)

# 3. Extract disentangled latent spaces into adata.obsm["X_<key>"]
# Keys: "u_cycle", "u_state", "v_ood", "v_decode_det", "z_cycle", "z_state", "z_shift", "z_base", "z_final"
latents = model.get_disentangled_latents(adata, populate_obsm=True)

# Optional perturbation-focused view [0.5 * z_act, z_perp] for single-cell k-NN / UMAP
z_view = pertvi.build_z_state_view(
    adata,
    z_act_scale=0.5,
    obsm_key_out="X_z_state_view",
)

# Optional pure basal denoised expression on u_state (z_cycle = 0, z_perp = 0)
basal_expr = model.get_basal_denoised_expression(adata, return_log1p_cp10k=True)

model.save("pertvi_model/", overwrite=True)
```

## Downstream

From the learned baseline and post-intervention manifolds (`X_u_state`, `X_z_state`, `X_v_ood`, `X_v_decode_det`), `pertvi` computes condition-matched latent displacement (`compute_elsd`), the Counterfactual Causal Score triad (`compute_state_ccs`, `compute_direct_film_ccs`, `compute_coupled_ccs`), path-integrated perturbation momentum (`compute_momentum_score` on `log1p(CP10K)` scale), null-calibrated off-manifold rim displacement (`compute_ood_distance`), Stage-2 conditional-softmax stress signatures (`compute_ood_signature`), and batch-harmonized or counterfactual expression profiles (`model.get_normalized_expression`). Full mathematical derivations and API documentation are provided in [`docs/downstream.md`](docs/downstream.md), and a complete reference of abbreviations, metrics, and mathematical notations is provided in [`docs/abbreviations_and_notations.md`](docs/abbreviations_and_notations.md).

```python
import pertvi

# 1. Empirical latent state displacement and inter-perturbation alignment
elsd = pertvi.compute_elsd(
    adata,
    condition_key="condition",
    pert_key="perturbation",
    control_group="NTC",
    latent_key="X_u_state",
)
alignment = pertvi.compute_pairwise_alignment(elsd, metric="cosine")

# 2. Gene- and pathway-level Counterfactual Causal Score triad
#    (State-CCS: endogenous shift; Direct-FiLM: d_p=0 off-support/GxE; Coupled-CCS: total on-manifold)
ccs_coupled = pertvi.compute_coupled_ccs(
    adata,
    model,
    condition_key="condition",
    pert_key="perturbation",
    control_group="NTC",
)
ccs_state = pertvi.compute_state_ccs(
    adata,
    model,
    condition_key="condition",
    pert_key="perturbation",
    control_group="NTC",
)
ccs_direct_film = pertvi.compute_direct_film_ccs(
    adata,
    model,
    condition_key="condition",
    pert_key="perturbation",
    control_group="NTC",
)

pathway_dict = {"TCR_Signaling": ["CD3D", "ZAP70", "LAT"]}
ncg_list = ["NCG_1", "NCG_2"]
ccs_pathway = pertvi.compute_ccs(
    adata,
    model,
    condition_key="condition",
    pert_key="perturbation",
    control_group="NTC",
    pathway_dict=pathway_dict,
    calibrate_ncg=True,
    ncg_list=ncg_list,
)

# 3. Path-integrated perturbation momentum along a basal state trajectory (default scale="cp10k_log1p")
momentum = pertvi.compute_momentum_score(
    adata,
    model,
    style="trajectory-waypoint",  # or "linear", "trajectory-basic"
    pert_key="perturbation",
    control_group="NTC",
    condition_key="condition",
    start_state="Rest",
    end_state="Stim48hr",
    dpt_key="dpt_pseudotime",
    return_decomposition=True,    # returns {"gene": df, "tiv": df, "ld": df}
)

# 4. Counterfactual expression decoding and Stage-2 off-manifold (OOD) analysis
ntc_adata = adata[adata.obs["perturbation"] == "NTC"].copy()
cf_expr = model.get_normalized_expression(
    adata=ntc_adata,
    transform_sample="Pert_A",
    transform_batch="Donor_1",
)

ood_dist_df = pertvi.compute_ood_distance(
    adata,
    pert_key="perturbation",
    control_group="NTC",
    model=model,
)
ood_sig_df = pertvi.compute_ood_signature(
    adata,
    model,
    pert_key="perturbation",
    control_group="NTC",
    method="mco",
    scale="cp10k_log1p",
)
```

## Citation

Wang, Y., Zhao, Y., Li, S. & Yang, D. Disentangled generative modeling of single-cell perturbation responses across dynamic cellular states. *bioRxiv* (2026). [https://www.biorxiv.org/content/10.64898/2026.11.07.765083v1](https://www.biorxiv.org/content/10.64898/2026.11.07.765083v1)

```bibtex
@article{wang2026pertvi,
  title   = {Disentangled generative modeling of single-cell perturbation responses across dynamic cellular states},
  author  = {Wang, Yue and Zhao, Yueshan and Li, Sihan and Yang, Da},
  journal = {bioRxiv},
  year    = {2026},
  doi     = {10.64898/2026.11.07.765083},
  url     = {https://www.biorxiv.org/content/10.64898/2026.11.07.765083v1}
}
```
