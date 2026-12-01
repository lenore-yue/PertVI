# Methodological Framework: Generative Pushforward, Causal Subspace Triad, and Stage-2 Counterfactual Operators for Downstream Perturbation Analysis in PertVI

## Overview and Variational Generative Preliminaries

In high-throughput single-cell perturbation screens, including pooled CRISPR Perturb-seq, CROP-seq, inducible oncogene screens, and multiplexed small-molecule chemical transcriptomics, an observed UMI count vector $X_i \in \mathbb{N}_0^G$ across $G$ genes (with total UMI depth $L_i = \max(\sum_{g=1}^G X_{ig}, 1)$, perturbation sample index $s_i \in \{0, \dots, S-1\}$, experimental condition or harvest state $c_i \in \mathcal{C}$, and technical batch $b_i \in \{0, \dots, B-1\}$) arises from the superposition of endogenous cell-cycle progression, continuous developmental or activation state occupancy, structured on-manifold transcriptional remodeling, acute off-manifold cellular stress, and donor or plate batch effects.

PertVI resolves these coupled sources of variation through three sample-blind deterministic-eval encoders (`PertVI_Inference` in `pertvi/_components.py`), a parametric Split-FiLM interventional transition (`SplitCausalFiLMTransition`), and a two-stage gene-masked polar-Stiefel generative decoder (`BifurcatedDecoder`):

1. **Basal and Post-Intervention Cell-Cycle Coordinates ($u_{\mathrm{cycle}, i}, z_{\mathrm{cycle}, i} \in \mathbb{R}^{D_{\mathrm{cyc}}}$, default $D_{\mathrm{cyc}} = 3$):** `PathwayCycleEncoder` maps Huber-normalized expression across six structural GO/Reactome mitotic pathways onto a hollow planar annulus ($G_0$ interior origin vs. active $G_1 \to S \to G_2/M$ ring) gated by empirical split-half reliability $\gamma_{\mathrm{gate}} \in [0, 1]$. `CyclePerturbationResponseEncoder` applies an orientation-preserving Lie-group similarity and translation map gated by $\tilde{m}_i = m_{\mathrm{trt}, s_i}\gamma_{\mathrm{gate}}$ ($m_{\mathrm{trt}, s} = 1 - c_s \in \{0, 1\}$, where $c_s = 1$ denotes unperturbed control samples $\mathcal{S}_{\mathrm{ctrl}}$), guaranteeing exact identity $z_{\mathrm{cycle}, i} \equiv u_{\mathrm{cycle}, i}$ on all controls and whenever $\gamma_{\mathrm{gate}} = 0$.
2. **Basal and Post-Intervention Physiological State Coordinates ($u_{\mathrm{state}, i}, z_{\mathrm{state}, i} \in \mathbb{R}^{D_{\mathrm{state}}}$, default $D_{\mathrm{act}} = 10$, $D_{\perp} = 20$, $D_{\mathrm{state}} = D_{\mathrm{act}} + D_{\perp} = 30$):** Operating on batch-shrunk `log1p(CP10K)` expression restricted to expressed control support $m_{\mathrm{sup}} = m_{\mathrm{state}} \odot r_{\mathrm{supp}} \in \{0, 1\}^G$ and shielded by a unit-norm symmetric Euclidean projector $I_G - Q_{\mathrm{cp,enc}} Q_{\mathrm{cp,enc}}^\top$, `BasalStateEncoder` infers endogenous state coordinates $u_{\mathrm{act}, i} \in \mathbb{R}^{10}$ embedded as $u_{\mathrm{state}, i} = [u_{\mathrm{act}, i},\, \mathbf{0}_{20}] \in \mathbb{R}^{30}$. Given control active-dimension reliability $r_u \in [0, 1]^{10}$, control basal centroid $u_0 \in \mathbb{R}^{10}$, and Stage-B supercritical orthogonal mode gate $m_{\mathrm{eb}} \in \{0, 1\}^{20}$, `StatePerturbationResponseEncoder` defines the transition operator $T_{s_i}(u_{\mathrm{state}, i}) = z_{\mathrm{state}, i} = [z_{\mathrm{act}, i},\, z_{\perp, i}]$:

$$
\gamma_{\mathrm{safe}, s_i} = r_u \odot \mathcal{B}_{[-3, 3]}(\tilde{\gamma}_{\mathrm{act}, s_i}), \qquad \alpha_{\mathrm{act}, s_i} = r_u \odot \tilde{\alpha}_{\mathrm{act}, s_i}, \qquad z_{\mathrm{act}, i} = \exp\!\big(m_{\mathrm{trt}, s_i}\gamma_{\mathrm{safe}, s_i}\big) \odot u_{\mathrm{act}, i} + m_{\mathrm{trt}, s_i}\alpha_{\mathrm{act}, s_i},
$$

$$
z_{\perp, i} = m_{\mathrm{trt}, s_i}\, m_{\mathrm{eb}} \odot \Big(\alpha_{\perp, s_i} + U_{\Gamma, s_i}\big(V_{\Gamma, s_i}^\top (\operatorname{sg}[u_{\mathrm{act}, i}] - u_0)\big)\Big), \qquad \Gamma_{\perp, s_i} = U_{\Gamma, s_i} V_{\Gamma, s_i}^\top \in \mathbb{R}^{20 \times 10},
$$

where $R = 4$ is the $G \times E$ interaction rank and $\mathcal{B}_{[a, b]}(x) = a + \operatorname{softplus}(x - a) - \operatorname{softplus}(x - b)$. For every control sample ($c_s = 1 \implies m_{\mathrm{trt}, s} = 0$), $T_{\mathrm{ctrl}}(u_{\mathrm{state}, i}) \equiv [u_{\mathrm{act}, i},\, \mathbf{0}_{20}] \equiv u_{\mathrm{state}, i}$ identically.
3. **Perturbation-Blind Bounded-Core OOD Coordinates ($v_{\mathrm{ood}, i}, v_{\mathrm{dec,det}, i} \in \mathbb{R}^{D_{\mathrm{ood}}}$, default $D_{\mathrm{ood}} = 8$):** `OODResidualEncoder` projects detached Stage-1 Negative Binomial score residuals on supported non-quarantined genes $m_{\mathrm{sup,ood}} = r_{\mathrm{supp}} \odot m_{\mathrm{ood}}$ onto standardized Student-$t_{\nu_{\mathrm{ood}}}$ ($\nu_{\mathrm{ood}} = 4.0$) radius $r_{z, i}$ and unit direction $\hat{u}_{\mathrm{dir}, i}$. With core radius $r_{\mathrm{core}} = 0.25$, $99\text{th}$-percentile control score threshold $R_{0.99, \mathrm{ctrl}} \ge 2.5$, $\tau_r = R_{0.99, \mathrm{ctrl}} / (4\nu_{\mathrm{ood}})$, $s_t = R_{0.99, \mathrm{ctrl}} / \nu_{\mathrm{ood}}$, smooth excess $e_{r, i} = \tau_r \operatorname{softplus}((r_{z, i} - R_{0.99, \mathrm{ctrl}} - 2\tau_r) / \tau_r)$, fourth-order gate $g_{\mathrm{tail}, i} = e_{r, i}^4 / (\tau_r^4 + e_{r, i}^4)$, bounded latent gain $g_{\mathrm{lat}} \in [0.50, 0.85]$, and unconstrained Stage-2 decode gain $g_{\mathrm{dec}}$:

$$
v_{\mathrm{ood}, i} = \operatorname{sg}\!\left[r_{\mathrm{core}}\tanh\!\left(\frac{r_{z, i}}{\sqrt{D_{\mathrm{ood}}}}\right)\hat{u}_{\mathrm{dir}, i}\right] + m_{\mathrm{trt}, s_i} g_{\mathrm{lat}} g_{\mathrm{tail}, i}\operatorname{asinh}\!\left(\frac{e_{r, i}}{s_t}\right)\hat{u}_{\mathrm{dir}, i}, \qquad v_{\mathrm{dec,det}, i} = m_{\mathrm{trt}, s_i} g_{\mathrm{dec}} g_{\mathrm{tail}, i}\!\left(\frac{e_{r, i}}{s_t}\right)\hat{u}_{\mathrm{dir}, i}.
$$

Calling `model.get_disentangled_latents(adata, populate_obsm=True)` (or `model.get_latent_representation(adata)`) exports all deterministic representations (`u_cycle`, `u_state`, `z_cycle`, `z_state`, `v_ood`, `v_decode_det`, and `z_final` $= [z_{\mathrm{cycle}}, z_{\mathrm{state}}, v_{\mathrm{ood}}] \in \mathbb{R}^{41}$) directly into `adata.obsm['X_<key>']` with exact `train() == eval()` parity.

On the generative side (`BifurcatedDecoder`), Stage-1 on-manifold pre-softmax logits decompose additively across cycle, pleiotropic cycle relief, basal active state, technical batch, expressed-support orthogonal perturbation programs, and disjoint zero-control *de novo* perturbation programs:

$$
\eta_{\mathrm{on}, i} = h_{\mathrm{cycle}}(z_{\mathrm{cycle}, i}) + h_{\mathrm{cyc,pleio}}(z_{\mathrm{cycle}, i}) + h_{\mathrm{act}}(z_{\mathrm{act}, i}) + h_{\mathrm{batch}}(b_i, z_{\mathrm{act}, i}) + \Delta h_{\perp}(z_{\perp, i}) + \Delta h_{\mathrm{dn}}(z_{\perp, i}).
$$

Here $h_{\mathrm{act}}(z_{\mathrm{act}, i})$ maps $z_{\mathrm{act}, i} \in \mathbb{R}^{10}$ through a bias-free odd smooth `asinh` residual network `OddSmoothActHidden` ($h_{\mathrm{hid}}(z_{\mathrm{act}, i}) \in \mathbb{R}^{128}$) centered on $m_{\mathrm{sup}}$ and projected $G_F$-orthogonal to $W_{\mathrm{orth}}$; $\Delta h_{\perp}(z_{\perp, i}) = \sigma_{\mathrm{prog}} W_{\mathrm{orth}} z_{\perp, i}$ decodes expressed-support orthogonal shifts through the frozen Stage-B Fisher-Stiefel frame $W_{\mathrm{orth}} \in \mathrm{St}_{G_F}(20, G)$ ($W_{\mathrm{orth}}^\top G_F W_{\mathrm{orth}} = I_{20}$, $Q_{\mathrm{act}}^\top G_F W_{\mathrm{orth}} = \mathbf{0}$); and $\Delta h_{\mathrm{dn}}(z_{\perp, i}) = W_{\mathrm{denovo}, m}\operatorname{sg}[z_{\perp, i}]$ decodes zero-control *de novo* induction on $m_{\mathrm{denovo}} = m_{\mathrm{state}} \odot (\mathbf{1}_G - r_{\mathrm{supp}})$ via $W_{\mathrm{denovo}, m} = 10\sigma_{\mathrm{prog}}\operatorname{diag}(m_{\mathrm{denovo}}) W_{\mathrm{denovo}}$ ($\langle W_{\mathrm{orth}}, W_{\mathrm{denovo}, m}\rangle_F \equiv 0$). Stacking the $128$-dimensional active hidden vector and $20$-dimensional orthogonal coordinate into $h_{\mathrm{eff}}(z_{\mathrm{state}}) = [h_{\mathrm{hid}}(z_{\mathrm{act}}),\, z_{\perp}] \in \mathbb{R}^{148}$ (`decode_state_hidden`), all state and *de novo* logit contrasts factor through the combined effective state readout matrix (`get_effective_state_head_weight`):

$$
W_{\mathrm{head,eff}} = \big[W_{\mathrm{act,proj}},\, \sigma_{\mathrm{prog}} W_{\mathrm{orth}} + W_{\mathrm{denovo}, m}\big] \in \mathbb{R}^{G \times 148}, \qquad h_{\mathrm{act}}(z_{\mathrm{act}}) - h_{\mathrm{act}}(\mathbf{0}_{10}) + \Delta h_{\perp}(z_{\perp}) + \Delta h_{\mathrm{dn}}(z_{\perp}) = W_{\mathrm{head,eff}} h_{\mathrm{eff}}(z_{\mathrm{state}}).
$$

Behind a strict stop-gradient firewall on $\eta_{\mathrm{on}, i}$, Stage-2 off-manifold stress probabilities `compute_stage2_probs` act exclusively on non-quarantined genes $\mathcal{Q}^c = \{g : m_{\mathrm{ood}, g} = 1\}$ ($\mathcal{Q} = \{1, \dots, G\} \setminus \mathcal{Q}^c$) via polar-retracted, row-capped ($K_{\min} = 40$) $W_{\mathrm{ood}} \in \mathbb{R}^{G \times 8}$:

$$
p_{\mathrm{on}, i}^{\mathrm{sg}} = \operatorname{softmax}\!\big(\operatorname{sg}[\eta_{\mathrm{on}, i}]\big), \qquad M_{\mathcal{Q}^c, i} = \sum_{g \in \mathcal{Q}^c} p_{\mathrm{on}, ig}^{\mathrm{sg}}, \qquad p_{\mathrm{stage2}, ig} = \begin{cases} p_{\mathrm{on}, ig}^{\mathrm{sg}}, & g \in \mathcal{Q}, \\[6pt] M_{\mathcal{Q}^c, i} \dfrac{\exp\!\big(\operatorname{sg}[\eta_{\mathrm{on}, ig}] + (W_{\mathrm{ood}} v_{\mathrm{dec,det}, i})_g\big)}{\sum_{g' \in \mathcal{Q}^c} \exp\!\big(\operatorname{sg}[\eta_{\mathrm{on}, ig'}] + (W_{\mathrm{ood}} v_{\mathrm{dec,det}, i})_{g'}\big)}, & g \in \mathcal{Q}^c. \end{cases}
$$

Building on this generative structure, `pertvi/downstream.py` and `pertvi/_model.py` provide four families of closed-form downstream operators:
1. **Counterfactual Causal Score Triad (`compute_state_ccs`, `compute_direct_film_ccs`, `compute_coupled_ccs`, `compute_ccs`, `compute_elsd`, `compute_pairwise_alignment`)**
2. **Global Path-Integrated Perturbation Momentum Score (`compute_momentum_score` / `compute_momentum`)**
3. **Excess-Rim OOD Distance Screening and Stage-2 Marginalized Counterfactual Signatures (`compute_ood_distance`, `compute_ood_signature`)**
4. **Basal Denoised Expression, Counterfactual Normalization, and Multi-Resolution Perturbation State View (`get_basal_denoised_expression`, `get_normalized_expression`, `build_z_state_view`)**

---

## 1. Counterfactual Causal Score Triad (State-CCS, Direct-FiLM, and Coupled-CCS)

### 1.1 Mathematical Derivation

#### Empirical Latent State Displacement (`compute_elsd` and `compute_pairwise_alignment`)
Within each experimental condition $c \in \mathcal{C}$, let $\mathcal{I}_{p, c} = \{i : s_i = p,\, c_i = c\}$ ($N_p = |\mathcal{I}_{p, c}|$) denote the cells receiving perturbation $p$ in condition $c$, and let $\mathcal{I}_{\mathrm{ctrl}, c} = \{j : s_j \in \mathcal{S}_{\mathrm{ctrl}},\, c_j = c\}$ ($N_0 = |\mathcal{I}_{\mathrm{ctrl}, c}|$) denote the condition-matched unperturbed control cohort. Given normalized basal state coordinates $u_i \in \mathbb{R}^{30}$ (`normalize_state_eval`, which preserves $[u_{\mathrm{act}, i},\, \mathbf{0}_{20}]$), `compute_elsd` evaluates the condition-matched **Empirical Latent State Displacement**:

$$
d_p(c) = \frac{1}{N_p}\sum_{i \in \mathcal{I}_{p, c}} u_i - \frac{1}{N_0}\sum_{j \in \mathcal{I}_{\mathrm{ctrl}, c}} u_j \in \mathbb{R}^{30},
$$

whose orthogonal block $d_{p, \perp}(c) \equiv \mathbf{0}_{20}$ vanishes identically. `compute_pairwise_alignment` summarizes geometric concordance across perturbations within each condition via symmetric $(P \times P)$ similarity matrices under `metric = 'cosine'` (default), `'pearson'`, `'spearman'`, or `'dot_product'`.

#### Three-Mode Counterfactual Intervention Triad
Observational pseudobulk comparisons between $\mathcal{I}_{p, c}$ and $\mathcal{I}_{\mathrm{ctrl}, c}$ conflate compositional relocation along the endogenous state continuum, direct orthogonal/*de novo* regulatory remodeling, cell-cycle arrest, donor imbalance, and acute Stage-2 stress. PertVI disentangles on-manifold causal effects by pushing the empirical control ensemble $\{u_j\}_{j \in \mathcal{I}_{\mathrm{ctrl}, c}}$ forward under three distinct interventional regimes while holding technical batch fixed at reference index $b_0$ (`batch_index = 0`) and Stage-2 stress clamped at $v_{\mathrm{dec}} = \mathbf{0}_8$:

1. **`State-CCS` (`compute_state_ccs`, `film_mode = 'control'` or `'state'`)**: Transports control cells along the observed endogenous state shift $u_j^{(\mathrm{cf})} = u_j + d_p(c)$ under the control identity transition $z_j^{(\mathrm{cf,state})} = T_{\mathrm{ctrl}}(u_j + d_p(c)) = u_j + d_p(c)$, isolating the transcriptional consequence of relocating cells along the endogenous $u_{\mathrm{act}}$ manifold under unperturbed regulatory rules.
2. **`Direct-FiLM` (`compute_direct_film_ccs`, `film_mode = 'direct_film'`)**: Holds the endogenous control state distribution completely fixed ($d_p(c) = \mathbf{0}_{30}$, $u_j^{(\mathrm{cf})} = u_j$) while applying perturbation $p$'s learned Split-FiLM operator $z_j^{(\mathrm{cf,direct})} = T_p(u_j)$. This isolates expressed-support $W_{\mathrm{orth}}$ programs, disjoint zero-control *de novo* $W_{\mathrm{denovo}, m}$ induction, and state-dependent $G \times E$ slopes $\Gamma_{\perp, p}(u_{\mathrm{act}, j} - u_0)$ at fixed physiological occupancy, completely free of compositional selection drift.
3. **`Coupled-CCS` (`compute_coupled_ccs`, `film_mode = 'perturbation'`, default)**: Applies perturbation $p$'s Split-FiLM operator to the shifted basal population, $z_j^{(\mathrm{cf,coupled})} = T_p(u_j + d_p(c))$, capturing the total on-manifold causal response combining endogenous trajectory relocation and direct regulatory remodeling.

Against the unperturbed control baseline $z_j^{(0)} = T_{\mathrm{ctrl}}(u_j) = u_j$, when reliability-weighted CAVI shrinks active-subspace FiLM parameters $(\alpha_{\mathrm{act}, p}, \gamma_{\mathrm{safe}, p}) \to \mathbf{0}_{10}$, the latent interventional shifts satisfy the exact additive-interaction decomposition:

$$
z_j^{(\mathrm{cf,coupled})} - z_j^{(0)} = \underbrace{\big[d_{p, \mathrm{act}}(c),\, \mathbf{0}_{20}\big]}_{z_j^{(\mathrm{cf,state})} - z_j^{(0)} \text{ (State-CCS)}} + \underbrace{\Big[\mathbf{0}_{10},\, m_{\mathrm{eb}} \odot \big(\alpha_{\perp, p} + \Gamma_{\perp, p}(u_{\mathrm{act}, j} - u_0)\big)\Big]}_{z_j^{(\mathrm{cf,direct})} - z_j^{(0)} \text{ (Direct-FiLM)}} + \underbrace{\big[\mathbf{0}_{10},\, m_{\mathrm{eb}} \odot (\Gamma_{\perp, p} d_{p, \mathrm{act}}(c))\big]}_{\text{Displacement-by-}G\times E\text{ coupling}}.
$$

#### Readout Scales and First-Order Jacobian Null-Variance Debiasing
Let $\eta_0(z, b_0) = h_{\mathrm{cycle}}(\mathbf{0}_3) + h_{\mathrm{act}}(z_{\mathrm{act}}) + h_{\mathrm{batch}}(b_0, z_{\mathrm{act}}) + \Delta h_{\perp}(z_{\perp}) + \Delta h_{\mathrm{dn}}(z_{\perp})$ denote the default Stage-1 state logit vector (`include_cycle_pleio = False`), which excludes $W_{\mathrm{pleio}}$ identically ($h_{\mathrm{cyc,pleio}}(\mathbf{0}_3) = \mathbf{0}_G$). `compute_counterfactual_causal_score` supports three selectable readout scales via `scale`:
- **Variance-stabilized `log1p(CP10K)` (`scale = 'cp10k_log1p'`, default):** Evaluates $g_{\mathrm{cp}}(\eta) = \log(1 + 10^4 \operatorname{softmax}(\eta))$ on each control cell $j \in \mathcal{I}_{\mathrm{ctrl}, c}$ and masks by $m_{\mathrm{state}}$:

$$
\Delta y_p^{\mathrm{raw}}(c) = m_{\mathrm{state}} \odot \left(\frac{1}{N_0}\sum_{j \in \mathcal{I}_{\mathrm{ctrl}, c}} \Big[g_{\mathrm{cp}}\!\big(\eta_0(z_j^{(\mathrm{cf})}, b_0)\big) - g_{\mathrm{cp}}\!\big(\eta_0(z_j^{(0)}, b_0)\big)\Big]\right).
$$

- **Exact Negative Binomial log-rate (`scale = 'log_rate'`, aliased as `'log_prob'`):** Replaces $g_{\mathrm{cp}}(\eta)$ by $g_{\mathrm{lr}}(\eta) = \log \operatorname{softmax}(\eta)$, returning exact natural-log relative rate shifts on $m_{\mathrm{state}}$.
- **Pre-softmax linear logit (`scale = 'logit'`):** Factors through $h_{\mathrm{eff}}(z) \in \mathbb{R}^{148}$ via $\Delta h_p(c) = \frac{1}{N_0}\sum_{j \in \mathcal{I}_{\mathrm{ctrl}, c}}[h_{\mathrm{eff}}(z_j^{(\mathrm{cf})}) - h_{\mathrm{eff}}(z_j^{(0)})]$ and $\Delta y_p^{\mathrm{raw}}(c) = W_{\mathrm{head,eff}} \Delta h_p(c)$.

Under the null hypothesis $H_0$ where perturbation $p$ has zero true state shift ($\mathbb{E}[d_{p, \mathrm{act}}(c)] = \mathbf{0}_{10}$), finite sample sizes $(N_p, N_0)$ still induce sampling covariance $\operatorname{Cov}_{H_0}(d_{p, \mathrm{act}}(c)) = (N_p^{-1} + N_0^{-1})\Sigma_{u_0}$ in `State-CCS` and `Coupled-CCS`, inflating $\|\Delta y_p^{\mathrm{raw}}(c)\|_2^2$ by $(N_p^{-1} + N_0^{-1})\operatorname{tr}(\Sigma_{u_0} J_0 J_0^\top)$, where $J_0 \in \mathbb{R}^{D_{\mathrm{act}} \times G}$ is the central-difference Jacobian of the mean control readout with respect to $u_{\mathrm{act}}$ ($\varepsilon_J = 10^{-3}$). When `debias_null = True` (default) and $N_0 \ge 2$, PertVI applies norm-preserving Empirical-Bayes shrinkage in `State-CCS` and `Coupled-CCS`:

$$
\sigma_{\mathrm{null}, c}^2 = \left(\frac{1}{N_p} + \frac{1}{N_0}\right)\operatorname{tr}\!\big(\widehat{\Sigma}_{u_0} J_0 J_0^\top\big), \qquad s_{\mathrm{deb}} = \sqrt{\frac{\max\!\big(\|\Delta y_p^{\mathrm{raw}}(c)\|_2^2 - \sigma_{\mathrm{null}, c}^2,\, 10^{-8}\|\Delta y_p^{\mathrm{raw}}(c)\|_2^2\big)}{\max\!\big(\|\Delta y_p^{\mathrm{raw}}(c)\|_2^2,\, 10^{-16}\big)}}, \qquad \operatorname{CCS}_p(c) = s_{\mathrm{deb}}\,\Delta y_p^{\mathrm{raw}}(c).
$$

**Why `Direct-FiLM` omits active-state Jacobian null debiasing:** In `Direct-FiLM`, $u_j^{(\mathrm{cf})} \equiv u_j$ has identically zero partial derivative with respect to perturbed sample coordinates $\{u_{\mathrm{act}, i}\}_{i \in \mathcal{I}_{p, c}}$, so finite-$N_p$ centroid noise never enters $\Delta y_p^{\mathrm{raw}}(c)$, whereas $(\alpha_{\perp, p}, \Gamma_{\perp, p})$ are already shrunk to zero below the Dunnett-Wishart Marchenko-Pastur bulk edge during training. Accordingly, `Direct-FiLM` sets $\sigma_{\mathrm{null}, c}^2 = 0$ ($s_{\mathrm{deb}} = 1$) regardless of `debias_null`.

#### Causal Subspace Scope of the Three-Regime Triad
Because $W_{\mathrm{orth}} \perp_{G_F} (B_{\mathrm{ex}} \oplus Q_{\mathrm{act}})$ on $m_{\mathrm{sup}}$, $m_{\mathrm{denovo}} \odot m_{\mathrm{sup}} = \mathbf{0}$, and reliability-weighted CAVI shrinks $(\alpha_{\mathrm{act}, p}, \gamma_{\mathrm{safe}, p}) \approx \mathbf{0}$, the three operators partition perturbation biology into complementary causal regimes that should be reported jointly:

| Biological Perturbation Regime | `State-CCS` (`film_mode = 'state'`) | `Direct-FiLM` (`film_mode = 'direct_film'`) | `Coupled-CCS` (`film_mode = 'perturbation'`) |
| :--- | :--- | :--- | :--- |
| **Regime I: Pure endogenous trajectory arrest or acceleration** ($d_p(c) \neq \mathbf{0}$, $z_{\perp} \approx \mathbf{0}$) | Captures full causal trajectory shift | Near zero by subspace orthogonality (not a false negative) | Matches `State-CCS` |
| **Regime II: Orthogonal gene-program remodeling, zero-control *de novo* induction, drug MoA / salt replicates, and $G \times E$ slopes** | Captures only accompanying state drift | Unconfounded readout of $W_{\mathrm{orth}}$, $W_{\mathrm{denovo}, m}$, and $\Gamma_{\perp, p}$ at fixed $P_{\mathrm{ctrl}}(c)$ | Combines trajectory shift and `Direct-FiLM` remodeling |
| **Regime III: True null / sham controls** ($d_p(c) \approx \mathbf{0}$, $m_{\mathrm{eb}} \odot \alpha_{\perp, p} = \mathbf{0}$) | Shrunk to zero by Jacobian null debiasing | Shrunk to zero by Stage-B MP gate and CAVI | Shrunk to zero |

#### Optional Reliability-Gated Coupled Cycle-Pleiotropic Evaluation
By default (`include_cycle_pleio = False`), all three CCS modes satisfy $\partial \operatorname{CCS}_p(c) / \partial W_{\mathrm{cyc,pleio,raw}} \equiv \mathbf{0}$. When joint mitotic and state counterfactuals are desired (`include_cycle_pleio = True` in `Direct-FiLM` or `Coupled-CCS`), PertVI extracts control cycle latents $u_{\mathrm{cyc}, j}$ (`cycle_latent_key = 'X_u_cycle'`), sets $u_{\mathrm{cyc}, j}^{(\mathrm{cf})} = u_{\mathrm{cyc}, j}$ in `Direct-FiLM` or $u_{\mathrm{cyc}, j} + (\bar{u}_{\mathrm{cyc}, p}(c) - \bar{u}_{\mathrm{cyc,ctrl}}(c))$ in `Coupled-CCS`, and passes the model's empirical split-half reliability gate $\gamma_{\mathrm{gate}}$ (`None` when `cycle_encoder_mode = 'linear'`) to `film.cycle_film(u_cyc_cf, s_p_vec, cycle_rel_gate=cyc_rel_gate)` (with `cyc_rel_gate` $= \gamma_{\mathrm{gate}}$) before adding $h_{\mathrm{cycle}}(z_{\mathrm{cyc}}^{(\mathrm{cf})}) + h_{\mathrm{cyc,pleio}}(z_{\mathrm{cyc}}^{(\mathrm{cf})})$. Whenever $\gamma_{\mathrm{gate}} = 0$ on quiescent or shuffled negative controls, `cycle_film` reduces to the exact identity map with zero leakage from $\xi_{\mathrm{cycle}}$.

#### Pathway Incidence Operators and Null Standardization
Given $K$ gene sets $\{G_1, \dots, G_K\}$, `build_pathway_incidence_matrix` constructs row-normalized $M \in \mathbb{R}^{K \times G}$ with $M_{kg} = |G_k \cap \mathcal{G}|^{-1}\mathbb{I}[g \in G_k \cap \mathcal{G}]$. On `'cp10k_log1p'` and `'log_rate'` scales, pathway scores evaluate $P_p(c) = M\,\operatorname{CCS}_p(c) \in \mathbb{R}^K$; on `'logit'` scale, `build_pathway_head_operator` precomposes $W_{\mathrm{pathway}} = M W_{\mathrm{head,eff}} \in \mathbb{R}^{K \times 148}$ so $P_p(c) = W_{\mathrm{pathway}}(s_{\mathrm{deb}}\Delta h_p(c))$. When `standardize = True`, pathway scores are standardized into $Z$-scores either via `calibrate_ncg_null` (`calibrate_ncg = True` with `ncg_list` of $\ge 2$ negative-control perturbations) or via `calibrate_pool_null` (`calibrate_ncg = False`).

### 1.2 Analytical Goal and Methodological Options

```python
import pertvi

# Evaluate the three-regime Counterfactual Causal Score triad
ccs_state = pertvi.compute_state_ccs(
    adata, model, condition_key="condition", pert_key="perturbation", control_group="NTC"
)
ccs_direct = pertvi.compute_direct_film_ccs(
    adata, model, condition_key="condition", pert_key="perturbation", control_group="NTC"
)
ccs_coupled = pertvi.compute_coupled_ccs(
    adata, model, condition_key="condition", pert_key="perturbation", control_group="NTC"
)
```

- **Mode and Precedence Rules (`film_mode`, `inject_film`):** `film_mode` accepts `'perturbation'` / `'coupled'` (`Coupled-CCS`), `'direct_film'` / `'direct'` / `'film_only'` / `'orth_film'` (`Direct-FiLM`), or `'control'` / `'state'` (`State-CCS`). Passing `film_mode = 'direct_film'` takes precedence over `inject_film = True` (returning exact `Direct-FiLM`), whereas passing incompatible `film_mode = 'direct_film', inject_film = False` raises an explicit `ValueError`.
- **Minimum Cell Guards and Vacated Strata (`min_cells = 5`):** Every evaluated condition requires at least $\max(\text{int}(\texttt{min\_cells}), 1)$ control cells (`ValueError` otherwise). Setting `min_cells = 0` in `Direct-FiLM` enables counterfactual FiLM queries on perturbations whose cells vacated a condition ($N_p = 0$), while `State-CCS` and `Coupled-CCS` enforce $N_p \ge \max(\text{int}(\texttt{min\_cells}), 1)$ to prevent empty-slice division by zero.

---

## 2. Global Path-Integrated Perturbation Momentum Score

### 2.1 Mathematical Derivation

Rather than querying a single static condition, `compute_momentum_score` (aliased as `compute_momentum`) quantifies the directional transcriptional drive of perturbation $p$ integrated along an ordered $T$-point trajectory $\{u_t\}_{t=1}^T \subset \mathbb{R}^{30}$ embedded in normalized basal state space. At each waypoint $u_t$, comparing perturbation $p$'s state transition $z_{p, t} = T_p(u_t)$ against the averaged control transition $z_{\mathrm{ctrl}, t} = T_{\mathrm{ctrl}}(u_t)$ at modal control batch $b^*$ (`batch_index = None`) and $z_{\mathrm{cycle}} = \mathbf{0}_3$, $v_{\mathrm{dec}} = \mathbf{0}_8$ isolates state-mediated transcriptional remodeling across the continuum.

Under default **`scale = 'cp10k_log1p'`** ($g(\eta) = \log(1 + 10^4 \operatorname{softmax}(\eta))$, which eliminates $1$-UMI rare-gene Negative Binomial logit weight amplification) or **`scale = 'log_rate'`** (aliased as `'log_prob'`, $g(\eta) = \log \operatorname{softmax}(\eta)$), let $\Delta y_{p, t} = m_{\mathrm{state}} \odot \big[g(\eta_0(z_{p, t}, b^*)) - g(\eta_0(z_{\mathrm{ctrl}, t}, b^*))\big] \in \mathbb{R}^G$. PertVI decomposes the trajectory response (`return_decomposition = True`) into three exact gene-level summaries:

1. **Mean Transcriptional Drive ($M_p \in \mathbb{R}^G$):**

$$
M_p = \frac{1}{T}\sum_{t=1}^T \Delta y_{p, t}.
$$

2. **Trajectory Interaction Variance ($\operatorname{TIV}_p \in \mathbb{R}_{\ge 0}^G$):**

$$
\operatorname{TIV}_p = \begin{cases} \dfrac{1}{T - 1}\sum_{t=1}^T \big(\Delta y_{p, t} - M_p\big)^{\odot 2}, & T \ge 2, \\[8pt] \mathbf{0}_G, & T < 2. \end{cases}
$$

3. **Landmark Divergence ($\operatorname{LD}_p \in \mathbb{R}^G$):**

$$
\operatorname{LD}_p = \Delta y_{p, T} - \Delta y_{p, 1}.
$$

Under **`scale = 'logit'`**, linearity of $W_{\mathrm{head,eff}} \in \mathbb{R}^{G \times 148}$ factors all three quantities into the $148$-dimensional hidden state $\Delta h_{p, t} = h_{\mathrm{eff}}(z_{p, t}) - h_{\mathrm{eff}}(z_{\mathrm{ctrl}, t}) \in \mathbb{R}^{148}$ without materializing $(P \times T \times G)$ tensors:

$$
\overline{\Delta h}_p = \frac{1}{T}\sum_{t=1}^T \Delta h_{p, t}, \qquad \widehat{\Sigma}_{\Delta h, p} = \begin{cases} \dfrac{1}{T - 1}\sum_{t=1}^T \big(\Delta h_{p, t} - \overline{\Delta h}_p\big)\big(\Delta h_{p, t} - \overline{\Delta h}_p\big)^\top, & T \ge 2, \\[8pt] \mathbf{0}_{148 \times 148}, & T < 2, \end{cases}
$$

$$
M_p = W_{\mathrm{head,eff}} \overline{\Delta h}_p, \qquad \operatorname{TIV}_p = \operatorname{diag}\!\big(W_{\mathrm{head,eff}} \widehat{\Sigma}_{\Delta h, p} W_{\mathrm{head,eff}}^\top\big), \qquad \operatorname{LD}_p = W_{\mathrm{head,eff}}\big(\Delta h_{p, T} - \Delta h_{p, 1}\big),
$$

where $\widehat{\Sigma}_{\Delta h, p}$ and the quadratic diagonal pushforward `((W_head_64 @ cov_h) * W_head_64).sum(dim=1)` are evaluated in `float64`, matching $\operatorname{Var}_t(W_{\mathrm{head,eff}} \Delta h_{p, t})$ to machine precision while reducing memory and projection FLOPs by more than two orders of magnitude.

### 2.2 Analytical Goal and Methodological Options

`compute_momentum_score` supports three trajectory construction topologies via `style`:
1. **Linear Centroid Chord (`style = 'linear'`, default, `steps = 1000`):** Uniformly interpolates $u_t = \bar{u}_{\mathrm{start}} + \frac{t - 1}{T - 1}(\bar{u}_{\mathrm{end}} - \bar{u}_{\mathrm{start}})$ between control centroids in `start_state` and `end_state` (falling back to all cells in a state only if control cells are absent).
2. **Empirical Pseudotime Binning (`style = 'trajectory-basic'`, `n_bins = 100`):** Orders control cells along continuous pseudotime `dpt_key` (or `pseudotime_key`), partitions into `n_bins` quantile (`binning = 'quantile'`, default) or uniform (`binning = 'equal_width'`) intervals, and averages $u_i$ per bin (forward-filling internal empty bins).
3. **Waypoint-Anchored Piecewise Polygonal Arc (`style = 'trajectory-waypoint'`, `n_waypoints = 50`, `n_substeps = 20`):** Connects the control anchor $\bar{u}_{\mathrm{start}}$ in `start_state` to $W$ pseudotime-ordered control waypoints in `end_state` via $S$ linear sub-steps per segment ($T = W S + 1 = 1001$ points when all bins are populated).

Large $\operatorname{TIV}_p$ or $|\operatorname{LD}_p|$ relative to $|M_p|$ identifies context-gated regulators (mediated by $\Gamma_{\perp, p}(u_{\mathrm{act}, t} - u_0)$ and nonlinear `OddSmoothActHidden` curvature) whose transcriptional activity switches on or inverts at specific developmental stages.

---

## 3. Excess-Rim OOD Distance Screening and Stage-2 Marginalized Counterfactual Signatures

### 3.1 Mathematical Derivation

#### Part A: Excess-Rim OOD Displacement and Student-t Pareto Tail Calibration (`compute_ood_distance`)
In `OODResidualEncoder`, unperturbed control cells ($m_{\mathrm{trt}, s_i} = 0$) reside strictly inside the undecoded ball $\|v_{\mathrm{ood}, i}\|_2 = r_{\mathrm{core}}\tanh(r_{z, i} / \sqrt{D_{\mathrm{ood}}}) < r_{\mathrm{core}} = 0.25$ (`is_bounded_core = True`), whereas treated cells ($m_{\mathrm{trt}, s_i} = 1$) exceeding the $99\text{th}$-percentile control score threshold $R_{0.99, \mathrm{ctrl}}$ add the decoded radial excess $\Delta r_{\mathrm{rim}, i} = g_{\mathrm{lat}} g_{\mathrm{tail}, i}\operatorname{asinh}(e_{r, i} / s_t)$ outside $r_{\mathrm{core}}$. Raw Euclidean distance $\|\bar{v}_{\mathrm{ood}, p} - \bar{v}_{\mathrm{ood,ctrl}}\|_2$ would conflate harmless core drift inside $\|v_{\mathrm{ood}}\|_2 \le r_{\mathrm{core}}$ and asymmetric $m_{\mathrm{trt}}$ clamping with genuine Stage-2 stress. `compute_ood_distance` therefore extracts the **excess-rim vector** for every cell $i$:

$$
v_{\mathrm{rim}, i} = \max\!\big(\|v_{\mathrm{ood}, i}\|_2 - r_{\mathrm{core}},\, 0\big)\,\frac{v_{\mathrm{ood}, i}}{\max(\|v_{\mathrm{ood}, i}\|_2,\, 10^{-12})} \in \mathbb{R}^{D_{\mathrm{ood}}}, \qquad d_{\mathrm{ood}}(p) = \left\|\frac{1}{N_p}\sum_{i \in \mathcal{I}_p} v_{\mathrm{rim}, i}\right\|_2,
$$

which vanishes identically on all control cells ($v_{\mathrm{rim}, j} \equiv \mathbf{0}_{D_{\mathrm{ood}}}$ for $j \in \mathcal{I}_{\mathrm{ctrl}}$).

Under the null hypothesis $H_0$ on a treated sample of size $N_p$, standardized tail ratios $T = r_z / R_{1 - p_0, \mathrm{ctrl}}$ exceed $1$ with probability $p_0 = 0.01$ and follow the conditional Student-$t_{\nu_{\mathrm{ood}}}$ Pareto survival law $\Pr(T > t \mid T > 1) = t^{-\nu_{\mathrm{ood}}}$ ($\nu_{\mathrm{ood}} = 4.0$). Because Negative Binomial count skewness can induce a coherent tail direction among the top $1\%$ of unperturbed score residuals, $\|\mathbb{E}_{H_0}[v_{\mathrm{rim}, i}]\|_2$ is bounded above by the exact first radial tail moment $\mu_{\mathrm{env}, 0}$, while sample-mean fluctuations scale with the second moment $m_{2, \mathrm{env}}$ (`_pareto_tail_env_moments`, integrated via trapezoidal quadrature in $u = \log t \in [0, \log 500]$ with $\tau_u = 1 / (4\nu_{\mathrm{ood}})$ and $s_u = 1 / \nu_{\mathrm{ood}}$):

$$
e_u(t) = \tau_u \log\!\Big(1 + \exp\!\big((t - 1 - 2\tau_u) / \tau_u\big)\Big), \qquad \Delta r_{\mathrm{rim}}(t) = g_{\mathrm{lat}}\,\frac{e_u(t)^4}{\tau_u^4 + e_u(t)^4}\,\operatorname{asinh}\!\left(\frac{e_u(t)}{s_u}\right),
$$

$$
\mu_{\mathrm{env}, 0} = \int_0^\infty \Delta r_{\mathrm{rim}}(e^u)\, p_0 \nu_{\mathrm{ood}} e^{-\nu_{\mathrm{ood}} u}\,\mathrm{d}u, \qquad \sigma_{\mathrm{env}, 0} = \sqrt{\max\!\left(\int_0^\infty \Delta r_{\mathrm{rim}}(e^u)^2\, p_0 \nu_{\mathrm{ood}} e^{-\nu_{\mathrm{ood}} u}\,\mathrm{d}u - \mu_{\mathrm{env}, 0}^2,\, 0\right)}.
$$

At universal defaults ($g_{\mathrm{lat}} = 0.85$, $\nu_{\mathrm{ood}} = 4.0$, $p_0 = 0.01$), $(\mu_{\mathrm{env}, 0}, \sigma_{\mathrm{env}, 0}) = (0.004935, 0.078895)$. `compute_ood_distance` combines these closed-form moments with four statistical criteria (`alpha_null = 0.001`, $q_{\mathrm{null}} = 1 - \alpha_{\mathrm{null}} = 0.999$):
1. **Matched-$N_p$ Covariance-Preserving Rademacher Sign-Flip Null (`is_above_null`, `n_bootstraps_null = 1000`):** Let $\{w_r\}_{r=1}^{K_p} = \{v_{\mathrm{rim}, i} : i \in \mathcal{I}_p,\, \|v_{\mathrm{rim}, i}\|_2 > 0\}$ denote perturbation $p$'s active rim vectors. Drawing $B = 1000$ independent Rademacher sign matrices $\epsilon^{(b)} \in \{-1, +1\}^{K_p}$ preserves the exact empirical covariance $\frac{1}{N_p^2}\sum_{r=1}^{K_p} w_r w_r^\top$ while centering the mean at zero, yielding the per-perturbation threshold

$$
\tau_{\mathrm{null}}(p) = \mu_{\mathrm{env}, 0} + Q_{q_{\mathrm{null}}}\!\left(\left\{\frac{1}{N_p}\left\|\sum_{r=1}^{K_p} \epsilon_r^{(b)} w_r\right\|_2\right\}_{b=1}^B\right), \qquad \texttt{is\_above\_null}(p) = \mathbb{I}\!\big[d_{\mathrm{ood}}(p) > \tau_{\mathrm{null}}(p)\big].
$$

2. **Closed-Form $\chi^2_{D_{\mathrm{ood}},\, q_{\mathrm{null}}}$ Cohort-Median Analytical Envelope (`is_off_manifold`):** When `operational_threshold = None` (default), PertVI sets the cohort-level operational threshold without heuristic multipliers via the isotropic second-moment $\chi^2_{D_{\mathrm{ood}}}$ quantile at median perturbation size $N_{\mathrm{med}} = \max(\operatorname{median}_p N_p, 1)$:

$$
\tau_{\mathrm{op}} = \mu_{\mathrm{env}, 0} + \sqrt{\frac{\chi^2_{D_{\mathrm{ood}},\, q_{\mathrm{null}}}}{D_{\mathrm{ood}}}}\,\frac{\sigma_{\mathrm{env}, 0}}{\sqrt{N_{\mathrm{med}}}}, \qquad \texttt{is\_off\_manifold}(p) = \mathbb{I}\!\big[d_{\mathrm{ood}}(p) \ge \tau_{\mathrm{op}}\big] \land \texttt{is\_above\_null}(p).
$$

   Passing an explicit float `operational_threshold` overrides $\tau_{\mathrm{op}}$ directly with $\mathbb{I}[d_{\mathrm{ood}}(p) \ge \tau_{\mathrm{op}}]$.
3. **Non-Parametric Tukey Fence (`is_tukey_outlier`):** Flags perturbations satisfying $d_{\mathrm{ood}}(p) \ge Q_{0.75}(d_{\mathrm{ood}}) + 1.5\big(Q_{0.75}(d_{\mathrm{ood}}) - Q_{0.25}(d_{\mathrm{ood}})\big)$.
4. **Two-Component Gaussian Mixture Posterior (`gmm_prob_off`, `fit_gmm = True`):** Fits a two-component 1D Gaussian mixture to $\{d_{\mathrm{ood}}(p)\}$ (when $\ge 4$ perturbations are present) and reports the posterior probability of membership in the higher-mean component.

#### Part B: Three-Tier Resolution and Exact Monotone Radial Inversion of $v_{\mathrm{dec,det}}$
Stage-2 decoding in `BifurcatedDecoder` acts on $v_{\mathrm{dec,det}, i} = m_{\mathrm{trt}, s_i} g_{\mathrm{dec}} g_{\mathrm{tail}, i}(e_{r, i} / s_t)\hat{u}_{\mathrm{dir}, i}$ rather than the bounded visualization globe $v_{\mathrm{ood}, i}$ ($g_{\mathrm{lat}} \le 0.85$ vs. unconstrained $g_{\mathrm{dec}}$, plus undecoded $v_{\mathrm{core}, i}$). `compute_ood_signature` resolves $v_{\mathrm{dec,det}}$ across all cells via a three-tier hierarchy:
1. **Tier 1 (Cached `obsm` key):** Reads `adata.obsm[v_decode_key]` (`'X_v_decode_det'`, populated automatically by `get_disentangled_latents`).
2. **Tier 2 (Sequential count inference):** When `v_decode_key` is absent and `_adata_has_valid_counts(adata, model)` confirms non-empty positive counts in the registered `data_registry['X']` matrix or layer, runs sequential `model._make_data_loader(adata, batch_size = max(chunk_size, 256), shuffle = False)` through `model.module.inference` to extract exact `v_decode_det` and control `eta_on_det`.
3. **Tier 3 (Exact 1D monotone radial bisection on latent-only `AnnData`, `_invert_ood_globe_to_decode`):** On latent-only objects lacking count matrices, `v_dec` is identically $\mathbf{0}_8$ on all controls. On treated cells ($m_{\mathrm{trt}} = 1$) with $\|v_{\mathrm{ood}, i}\|_2 > 10^{-7}$, the radial map

$$
r_{\mathrm{lat}}(r_z) = r_{\mathrm{core}}\tanh\!\left(\frac{r_z}{\sqrt{D_{\mathrm{ood}}}}\right) + g_{\mathrm{lat}} g_{\mathrm{tail}}(r_z)\operatorname{asinh}\!\left(\frac{e_r(r_z)}{s_t}\right)
$$

has strictly positive derivative $r_{\mathrm{lat}}'(r_z) > 0$ on $[0, \infty)$ and $\lim_{r_z \to \infty} r_{\mathrm{lat}}(r_z) = \infty$. Doubling the upper bracket until $r_{\mathrm{lat}}(\mathrm{hi}) \ge \|v_{\mathrm{ood}, i}\|_2$ followed by $50$ vectorized bisection steps recovers $r_{z, i}^* = r_{\mathrm{lat}}^{-1}(\|v_{\mathrm{ood}, i}\|_2)$ to relative error $< 10^{-6}$ and maps $v_{\mathrm{dec,det}, i} = g_{\mathrm{dec}} g_{\mathrm{tail}}(r_{z, i}^*)(e_r(r_{z, i}^*) / s_t)(v_{\mathrm{ood}, i} / \|v_{\mathrm{ood}, i}\|_2)$.

#### Part C: Stage-2 Marginalized Counterfactual Operator (`method = 'mco'`)
Let $\{\eta_{\mathrm{on}, j}^{(0)}\}_{j=1}^{N_{\mathrm{ref}}}$ denote the Stage-1 on-manifold control reference logits representing the unperturbed baseline distribution $P_0$ (stratified across control batches and $\|\eta_{\mathrm{on}}\|_2$ quantiles up to `n_ctrl_ref = 256` cells when $N_{\mathrm{ctrl}} > 256$, or pinned to `batch_index` if specified). For each perturbation $p$ of size $N_p$, let $\mathcal{I}_{\mathrm{rim}, p} = \{i \in \mathcal{I}_p : \|v_{\mathrm{dec,det}, i}\|_2 > 10^{-7}\}$ ($N_{\mathrm{rim}, p} = |\mathcal{I}_{\mathrm{rim}, p}|$) denote its active rim cells (quantile-subsampled across $\|v_{\mathrm{dec,det}}\|_2$ to $\mathcal{R}_p$ of size $|\mathcal{R}_p| \le \texttt{max\_rim\_cells} = 256$ when $N_{\mathrm{rim}, p} > 256$). Because unstressed cells ($i \notin \mathcal{I}_{\mathrm{rim}, p}$) satisfy $v_{\mathrm{dec,det}, i} = \mathbf{0}_8 \implies p_{\mathrm{stage2}}(\eta_{\mathrm{on}, j}^{(0)}, \mathbf{0}_8) \equiv p_{\mathrm{on}, j}^{(0)}$, their Stage-2 contrast is identically zero, and the exact population expectation over all $N_p$ cells weights the active-rim conditional-softmax contrast by $N_{\mathrm{rim}, p} / N_p$:

$$
s_{\mathrm{MCO}}(p) = m_{\mathrm{ood}} \odot \left[\frac{N_{\mathrm{rim}, p}}{N_p} \left(\frac{1}{|\mathcal{R}_p| N_{\mathrm{ref}}} \sum_{i \in \mathcal{R}_p} \sum_{j=1}^{N_{\mathrm{ref}}} g\!\Big(p_{\mathrm{stage2}}\big(\eta_{\mathrm{on}, j}^{(0)},\, v_{\mathrm{dec,det}, i}\big)\Big) - \frac{1}{N_{\mathrm{ref}}}\sum_{j=1}^{N_{\mathrm{ref}}} g\!\big(p_{\mathrm{on}, j}^{(0)}\big)\right)\right],
$$

where $g(p) = \log(1 + 10^4 p)$ under default `scale = 'cp10k_log1p'` and $g(p) = \log \max(p, 10^{-12})$ under `scale = 'log_rate'` / `'log_prob'`; under `scale = 'logit'`, $s_{\mathrm{MCO}}(p) = m_{\mathrm{ood}} \odot (W_{\mathrm{ood}} \bar{v}_{\mathrm{dec,det}, p})$.

**Exact Quarantine and State-Shift Invariance:** For every quarantined cycle or pleiotropic gene $g \in \mathcal{Q}$ ($m_{\mathrm{ood}, g} = 0$), both `compute_stage2_probs` ($p_{\mathrm{stage2}, jg} \equiv p_{\mathrm{on}, jg}^{(0)}$) and the outer mask $m_{\mathrm{ood}, g} = 0$ enforce $s_{\mathrm{MCO}, g}(p) \equiv 0$. Furthermore, because $\{\eta_{\mathrm{on}, j}^{(0)}\}_{j=1}^{N_{\mathrm{ref}}}$ is constructed exclusively from unperturbed control cells $\mathcal{I}_{\mathrm{ctrl}}$, perturbation $p$'s shifted state distribution $\{z_{\mathrm{state}, i}\}_{i \in \mathcal{I}_p}$ never enters $P_0$, guaranteeing $\delta s_{\mathrm{MCO}}(p) / \delta P_p(z_{\mathrm{state}}) \equiv \mathbf{0}$.

#### Part D: Canonical Linear Tangent Operator (`method = 'clto'`)
Differentiating $g\big(p_{\mathrm{stage2}}(\eta_{\mathrm{on}, j}^{(0)}, \varepsilon v)\big)$ with respect to $\varepsilon$ at $\varepsilon = 0$ and averaging over $j = 1, \dots, N_{\mathrm{ref}}$ yields the closed-form **Canonical Linear Tangent Operator** $M_{\mathrm{OOD}} \in \mathbb{R}^{G \times D_{\mathrm{ood}}}$ (`M_ood_df` when `return_tangent_operator = True`), with $M_{\mathrm{OOD}, g, :} = \mathbf{0}_8^\top$ for all $g \in \mathcal{Q}$ and, on $\mathcal{Q}^c$ (writing $W_{\mathcal{Q}^c} = W_{\mathrm{ood}, \mathcal{Q}^c, :}$, $\tilde{p}_{jg} = p_{\mathrm{on}, jg}^{(0)} / \sum_{g' \in \mathcal{Q}^c} p_{\mathrm{on}, jg'}^{(0)}$, and $w_{\mathrm{cp}, jg} = \frac{10^4 p_{\mathrm{on}, jg}^{(0)}}{1 + 10^4 p_{\mathrm{on}, jg}^{(0)}}$):

$$
M_{\mathrm{OOD}, \mathcal{Q}^c, :} = \begin{cases} W_{\mathcal{Q}^c}, & \texttt{scale} = \texttt{'logit'}, \\[6pt] W_{\mathcal{Q}^c} - \mathbf{1}_{|\mathcal{Q}^c|} \left(\dfrac{1}{N_{\mathrm{ref}}}\sum_{j=1}^{N_{\mathrm{ref}}} \tilde{p}_j^\top\right) W_{\mathcal{Q}^c}, & \texttt{scale} = \texttt{'log\_rate'} \text{ / } \texttt{'log\_prob'}, \\[10pt] \operatorname{diag}\!\left(\dfrac{1}{N_{\mathrm{ref}}}\sum_{j=1}^{N_{\mathrm{ref}}} w_{\mathrm{cp}, j}\right) W_{\mathcal{Q}^c} - \dfrac{1}{N_{\mathrm{ref}}}\sum_{j=1}^{N_{\mathrm{ref}}} w_{\mathrm{cp}, j}\big(\tilde{p}_j^\top W_{\mathcal{Q}^c}\big), & \texttt{scale} = \texttt{'cp10k\_log1p'}. \end{cases}
$$

Applying $M_{\mathrm{OOD}}$ to the mean decode vector $\bar{v}_{\mathrm{dec,det}, p} = \frac{1}{N_p}\sum_{i \in \mathcal{I}_p} v_{\mathrm{dec,det}, i}$ gives $s_{\mathrm{CLTO}}(p) = M_{\mathrm{OOD}} \bar{v}_{\mathrm{dec,det}, p}$, which agrees identically with $s_{\mathrm{MCO}}$ to first order ($\lim_{\varepsilon \to 0^+} \varepsilon^{-1} s_{\mathrm{MCO}}(\varepsilon v) = M_{\mathrm{OOD}} v$) while `method = 'both'` returns `(df_mco, df_clto)` to audit nonlinear partition saturation on extreme-stress perturbations.

### 3.2 Analytical Goal and Methodological Options

```python
# 1. Screen perturbations for excess-rim Stage-2 OOD displacement
ood_dist = pertvi.compute_ood_distance(
    adata, pert_key="perturbation", control_group="NTC", model=model
)

# 2. Extract Stage-2 conditional-softmax stress signatures on log1p(CP10K) scale
ood_sig_mco, ood_sig_clto, M_ood = pertvi.compute_ood_signature(
    adata,
    model,
    pert_key="perturbation",
    control_group="NTC",
    method="both",
    scale="cp10k_log1p",
    return_tangent_operator=True,
)
```

- **Key Arguments in `compute_ood_distance`:** `ood_key = 'X_v_ood'`, `v_decode_key = 'X_v_decode_det'` (adds diagnostic `'decode_distance'` when present), `core_radius = 0.25` (read automatically from `model` when provided), `alpha_null = 0.001`, `n_bootstraps_null = 1000`, `operational_threshold = None` (auto-calibrated via $\tau_{\mathrm{op}}$), `fit_gmm = True`. Diagnostic columns `'rim_distance'`, `'raw_ood_distance'`, `'rim_cell_frac'`, and `'null_threshold'` are returned alongside `'ood_distance'`, `'rank'`, `'n_cells'`, `'is_off_manifold'`, `'is_tukey_outlier'`, `'gmm_prob_off'`, and `'is_above_null'`, while `df.attrs` stores `'operational_threshold'`, `'tukey_fence'`, `'is_bounded_core'`, `'pareto_tail_env_mean'`, and `'pareto_tail_env_std'`.
- **Total Transcriptional Shift Reconstruction for Dual On/Off-Manifold Perturbations:** When a perturbation triggers both Stage-1 transcriptional remodeling and Stage-2 cellular stress, Stage-1 `Coupled-CCS` and Stage-2 `compute_ood_signature(..., method = 'mco', scale = 'cp10k_log1p')` decompose the total `log1p(CP10K)` shift across $\mathcal{M}_{\mathrm{ctrl}} \oplus \operatorname{span}(W_{\mathrm{orth}}, W_{\mathrm{denovo}, m})$ and $\operatorname{span}(W_{\mathrm{ood}})$.

---

## 4. Basal Denoised Expression, Counterfactual Normalization, and Multi-Resolution Perturbation State View

### 4.1 Mathematical Formulation and API

1. **Pure Basal Denoised Expression (`model.get_basal_denoised_expression`):** Evaluates `compute_on_manifold_logits` at $(z_{\mathrm{cycle}} = \mathbf{0}_3,\, z_{\mathrm{state}} = u_{\mathrm{state}},\, b = b_{\mathrm{ref}})$ with Stage-2 stress excluded ($v_{\mathrm{dec}} = \mathbf{0}_8$), returning $\log(1 + \texttt{target\_sum} \cdot \operatorname{softmax}(\eta_{\mathrm{basal}}))$ (`return_log1p_cp10k = True`, default `target_sum = 10000.0`). Because $z_{\mathrm{cycle}} = \mathbf{0}_3 \implies h_{\mathrm{cyc,pleio}}(\mathbf{0}_3) = \mathbf{0}_G$ and $u_{\mathrm{state}} = [u_{\mathrm{act}}, \mathbf{0}_{20}] \implies \Delta h_{\perp} = \Delta h_{\mathrm{dn}} = \mathbf{0}_G$, this readout isolates continuous physiological marker trajectories along $u_{\mathrm{act}}$ free of mitotic oscillation, perturbation-specific orthogonal shifts, donor offsets, and acute toxicity.
2. **Batch-Harmonized and Counterfactual Sample Expression (`model.get_normalized_expression`):** Evaluates decoded rates `target_sum * px_scale` with optional counterfactual sample substitution `transform_sample` (which updates both `sample` and `is_treated` tensors prior to `inference()`), optional batch harmonization `transform_batch`, and selectable Stage-1 causal rates (`include_ood = False`, default `px_scale_on`) vs. full Stage-2 rates (`include_ood = True`, `px_scale_stage2`).
3. **Multi-Resolution Perturbation State View (`pertvi.build_z_state_view`):** Constructs $z_{\mathrm{view}}(s) = [s \cdot z_{\mathrm{act}},\, z_{\perp}] \in \mathbb{R}^{30}$ (`z_act_scale = s >= 0`) from a NumPy array, latent dictionary, or `AnnData` without retraining (defaults `state_key = 'X_z_state'` and `obsm_key_out = None`; pass an explicit key such as `obsm_key_out = 'X_z_state_view'` to store in `adata.obsm`). At $s = 1.0$, $z_{\mathrm{view}}(1.0) \equiv z_{\mathrm{state}}$; setting $s = 0.5$ lowers the Pythagorean $k$-nearest-neighbor detachment threshold $\|\delta_{\perp}\|_2 > s\sqrt{r_{k, \mathrm{pert}}(u_i)^2 - r_{k, \mathrm{ctrl}}(u_i)^2}$ by half so moderate-amplitude orthogonal programs form coherent visual clusters while preserving internal physiological progression along $z_{\mathrm{act}}$.

### 4.2 Comparative Summary of PertVI Downstream Operators

| Analytical Dimension | 1. Counterfactual Causal Score Triad (`compute_state_ccs`, `compute_direct_film_ccs`, `compute_coupled_ccs`) | 2. Global Momentum Score (`compute_momentum_score`) | 3. Excess-Rim OOD Screening & Signatures (`compute_ood_distance`, `compute_ood_signature`) | 4. Basal & Multi-Resolution Views (`get_basal_denoised_expression`, `build_z_state_view`) |
| :--- | :--- | :--- | :--- | :--- |
| **Primary Latent Subspace** | Condition-matched control $u_{\mathrm{state}} \in \mathbb{R}^{30}$, $d_p(c)$, and $z_{\mathrm{state}} = T_p(u^{(\mathrm{cf})}) \in \mathbb{R}^{30}$ | Trajectory $\{u_t\}_{t=1}^T \subset \mathbb{R}^{30}$ pushed through $T_p(u_t)$ vs. $T_{\mathrm{ctrl}}(u_t)$ | Excess-rim $v_{\mathrm{rim}, i} \in \mathbb{R}^8$ (`X_v_ood`) and Stage-2 $v_{\mathrm{dec,det}, i} \in \mathbb{R}^8$ (`X_v_decode_det`) | Basal $u_{\mathrm{state}} = [u_{\mathrm{act}}, \mathbf{0}_{20}]$ and scaled $[s \cdot z_{\mathrm{act}}, z_{\perp}] \in \mathbb{R}^{30}$ |
| **Reference Measure** | Empirical control cells $\mathcal{I}_{\mathrm{ctrl}, c}$ within each condition $c \in \mathcal{C}$ | $T$ discretized control waypoints (`linear`, `trajectory-basic`, `trajectory-waypoint`) | Stratified Stage-1 control logit ensemble $P_0$ ($\{\eta_{\mathrm{on}, j}^{(0)}\}_{j=1}^{N_{\mathrm{ref}}}$) | Per-cell posterior mean coordinates across evaluated cells |
| **Default Readout Scale** | `'cp10k_log1p'` (also `'log_rate'` / `'log_prob'`, `'logit'`) | `'cp10k_log1p'` (also `'log_rate'` / `'log_prob'`, `'logit'`) | Euclidean rim norm $d_{\mathrm{ood}}(p)$; `'cp10k_log1p'` for `MCO` / `CLTO` (also `'log_rate'`, `'logit'`) | `'cp10k_log1p'` expression or $30$-dimensional latent coordinates |
| **Null Calibration & Shrinkage** | Active-state Jacobian variance subtraction in `State`/`Coupled`; Stage-B MP + CAVI in `Direct-FiLM`; optional `calibrate_ncg_null` | Stage-B MP gate $m_{\mathrm{eb}}$ and reliability-weighted CAVI; optional `calibrate_ncg_null` | Student-$t_4$ Pareto moments $(\mu_{\mathrm{env}, 0}, \sigma_{\mathrm{env}, 0})$, matched-$N_p$ Rademacher sign-flip $\tau_{\mathrm{null}}(p)$, analytical $\chi^2_{D_{\mathrm{ood}}}$ $\tau_{\mathrm{op}}$ | Exact zero cycle ($z_{\mathrm{cycle}} = \mathbf{0}_3$), batch ($b_{\mathrm{ref}}$), and OOD ($v_{\mathrm{dec}} = \mathbf{0}_8$) clamping |
| **Exact Structural Invariances** | $\partial \operatorname{CCS} / \partial W_{\mathrm{pleio}} \equiv \mathbf{0}$ by default; $\partial \operatorname{CCS}_{\mathrm{direct}} / \partial \bar{u}_{\mathrm{act}, p} \equiv \mathbf{0}$; $v_{\mathrm{dec}} = \mathbf{0}_8$ | $\partial M_p / \partial W_{\mathrm{pleio}} \equiv \mathbf{0}$; exact `float64` quadratic `logit` `TIV` $\operatorname{diag}(W_{\mathrm{head,eff}} \widehat{\Sigma}_{\Delta h, p} W_{\mathrm{head,eff}}^\top)$ | $v_{\mathrm{rim}, j} \equiv \mathbf{0}_8$ on controls; $s_g(p) \equiv 0$ on $\mathcal{Q}$; $\delta s(p) / \delta P_p(z_{\mathrm{state}}) \equiv \mathbf{0}$; $\left.\frac{\mathrm{d}}{\mathrm{d}\varepsilon}\right|_0 \mathrm{MCO}(\varepsilon v) = \mathrm{CLTO}(v)$ | $h_{\mathrm{cyc,pleio}}(\mathbf{0}_3) \equiv \mathbf{0}_G$; $\Delta h_{\perp}(\mathbf{0}_{20}) = \Delta h_{\mathrm{dn}}(\mathbf{0}_{20}) \equiv \mathbf{0}_G$ |
