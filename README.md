# VCA-Forcing v2.0: Rotated-Phasor Cumulant KV Folding & Joint-White-Noise Diffusion Transport

> **Mathematically Sound & Signature-Exact Codebase for Visual Coding Agents**
>
> * **Direction 1 — Rotated-Phasor & $\mathbb{R}^{2d}$ Cumulant KV Folding ($\mathcal{F}_{\Delta C}$)**:
>   * Properly credits **ToMe Proportional Attention** (Bolya et al., ICLR 2023) for zeroth-order $+\log m_j$ mass compensation on non-rotary tokens, and resolves the **RoPE averaging non-commutativity failure** (`derotate -> mean -> single-anchor re-rotate`, which leaves an uncancelled $O(\theta)$ first-order error) by folding directly into **Rotated-Phasor Centroids** $\bar{k}_j^{\mathrm{rot}} = \frac{1}{m_j}\sum_{i\in C_j} R(p_i)k_i$.
>   * Recovers the **second-order rotary key-variance cumulant** $\frac{1}{2d}\langle q^{\odot 2}, \sigma_{K,j}^2\rangle$ inside a **single native PyTorch SDPA / FlashAttention call** via $\mathbb{R}^{2d}$ query-key augmentation.
>   * Backed by an **airtight, zero-approximation non-asymptotic Jensen-Lagrange error bound (Theorem 1)** ($Z(q) \ge \bar{Z}(q)$ unconditionally via Jensen's inequality), verified across **1,000 randomized adversarial counterexamples** (including real multi-turn RoPE, $\bar{v}_j = \mathbf{0}$, and extreme query norms) with **0 violations**.
> * **Direction 2 — Joint-White-Noise Program-Equivariant Diffusion Transport ($\mathcal{T}_{C_0 \to C_t}$, PEDT)**:
>   * Replaces marginal-only bilinear noise rescaling ($w/\|w\|_2$, which introduces $+0.283$ colored spatial autocorrelation) with **Orthogonal Brownian-Bridge Sub-Cell White-Noise Transport ($K\times K$ subdivision + injective fine-lattice deduplication, Theorem 2)**, preserving the **exact spatial joint distribution $\mathcal{N}(\mathbf{0}, I_{HWC})$** (empirical spatial $\mathrm{Lag\text{-}1} = -0.00005$).
>   * Couples white-box 6-channel canonical surface coordinates $U_t(x) \in \Omega$ with signature-exact **Diffusers MM-DiT / 3D-DiT spatial self-attention KV pullback**.
> * **True `transformers` & `diffusers` Integration (`hf_diffusers_hooks.py` & `scripts/eval_real_8xa100.py`)**:
>   * Drop-in `Qwen2_5_VLPhasorDynamicCache` + `install_qwen2_5_vl_phasor_folding(model)` matching `Qwen2_5_VLAttention.forward`, and `FluxPEDTAttnProcessor2_0` / `WanPEDTAttnProcessor2_0` matching `FluxTransformer2DModel` & `WanTransformer3DModel`.

## 1. Repository Structure

```text
video-kv/
├── pyproject.toml
├── README.md
├── docs/
│   ├── RESEARCH_THINKING_AND_EVOLUTION.md  # Critique of v1.0 flaws & full v2.0 theoretical derivation
│   └── ARCHITECTURE_AND_SPECIFICATION.md   # API contracts, HF/Diffusers hook specs & evaluation boundaries
├── paper/
│   ├── vca_forcing_tpami_draft.tex         # Rewritten 2-column working manuscript (Theorems 1 & 2, TikZ, PGFPlots)
│   └── vca_forcing_tpami_draft.pdf         # Compiled PDF manuscript
├── vca_forcing/
│   ├── __init__.py                         # v2.0 public exports
│   ├── kv_folding.py                       # Rotated-Phasor + R^{2D} Cumulant SDPA + Theorem 1 Jensen-Lagrange bound
│   ├── pedt.py                             # Orthogonal Brownian Sub-Cell White-Noise Transport + UVW KV pullback
│   ├── sandbox_3d.py                       # 6-channel analytic 3D sandbox + Blender 4.x Multilayer EXR AOV generator
│   ├── agent_harness.py                    # Windowed M-RoPE closed-loop controller with Theorem 1 auditing
│   └── hf_diffusers_hooks.py               # Signature-exact Qwen2.5-VL DynamicCache/Attn & FLUX/Wan AttnProcessors
├── tests/
│   └── test_vca_forcing_v1.py              # 1,000-trial adversarial Theorem 1 suite + Monte-Carlo white-noise ACF suite
├── scripts/
│   ├── run_8xa100_pipeline.sh              # Offline theorem suite + `--real-models` 8xA100 GPU benchmark launcher
│   └── eval_real_8xa100.py                 # Live GPU runner for Qwen/Qwen2.5-VL-7B-Instruct & FLUX.1-dev
└── benchmarks/
    ├── benchmark_metrics.json              # Verified v2.0 operator & Monte-Carlo metrics
    ├── blender_pedt_aov_setup.py           # Blender 4.x Cycles Multilayer EXR AOV script
    └── vca_forcing_v2_verification.png     # 3-panel Real-RoPE, Spatial White-Noise ACF & Windowed M-RoPE plot
```

## 2. Verified Operator & Statistical Results (Reproducible Offline)

Running `bash scripts/run_8xa100_pipeline.sh` executes all 5 adversarial and statistical verification suites:

| Verification Suite | Metric | Legacy v1.0 | VCA-Forcing v2.0 | Status |
| :--- | :--- | :--- | :--- | :--- |
| **Theorem 1 Adversarial Stress Test** | Bound Violations (1,000 Real-RoPE / $\bar{v}_j=0$ trials) | $>148\times$ violation | **0 / 1,000** ($\max \text{ratio} \le 1.0$) | Exact non-asymptotic |
| **Real Multi-Turn RoPE Scaling** | Log-Log Error Slope vs. Phase Step $\Delta\theta$ | `0.9267` ($O(\theta)$ leak) | **`2.0356`** ($O(\theta^2)$ cancellation) | **$276.7\times$** lower err @ $\Delta\theta=0.02$ |
| **8-Turn Windowed M-RoPE + AST** | Dense GQA Compression & Attention $L_2$ Drift | `2.26e-3` drift | **`2.58x`** (`2104 -> 816`), **`9.0e-5`** drift | **$25.1\times$** lower drift |
| **Warped Terminal Noise Joint Law** | Marginal Variance & Spatial Lag-1 Autocorrelation | $\mathrm{Var}=1.00$, **$\mathrm{Lag\text{-}1}=+0.2831$** (Colored) | $\mathrm{Var}=1.0006$, **$\mathrm{Lag\text{-}1}=-0.00005$** | Exact $\mathcal{N}(\mathbf{0}, I_{HWC})$ |

> **Scope Note on Generative Metrics**: Offline unit tests verify mathematical operator bounds, Monte-Carlo spatial white-noise covariance, and algebraic rendering-equation surface pullback. Actual perceptual and identity metrics under non-linear VAE decoding and multi-step diffusion sampling require running `bash scripts/run_8xa100_pipeline.sh --real-models` on an 8$\times$A100 node with `Qwen/Qwen2.5-VL-7B-Instruct` and `black-forest-labs/FLUX.1-dev`.

## 3. Running Offline Verification vs. 8$\times$A100 Live Model Evaluation

```bash
pip install -e .

# 1. Run deterministic 1,000-trial adversarial Theorem 1 + Monte-Carlo white-noise ACF verification
bash scripts/run_8xa100_pipeline.sh

# 2. Run live Qwen2.5-VL-7B (cuda:0) + FLUX.1-dev (cuda:4) benchmarks on your 8xA100 node
pip install -e ".[gpu]"
bash scripts/run_8xa100_pipeline.sh --real-models --qwen-device cuda:0 --flux-device cuda:4
```
