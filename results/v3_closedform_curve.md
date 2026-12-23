# Breakthrough #2: Closed-Form Initialization Speed–Accuracy Curve (MQuAKE-CF N=50)

- **Model:** `Qwen/Qwen2.5-3B` (100% frozen, `torch.bfloat16`, Layer 12/36)
- **Hardware:** Colab Tesla T4 GPU
- **Dataset:** MQuAKE-CF-3k filtered base-known 2-hop subset (`N = 50`) + `20` unedited locality controls (`SEED = 42`)

| Config | Write / Fact | Speedup vs. 48-st | Direct Edited | **0-Shot Multi-Hop** | Locality | Failures (PO / Drift / Other) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Closed-Form 0-Step (zero backprop) | `0.520s` | `23.8x` | `24.0% (12/50)` | **`66.0% (33/50)`** | `100.0%` | `9 / 8 / 0` |
| Closed-Form + 4-Step (`lr=0.10`) | `1.538s` | `8.0x` | `66.0% (33/50)` | **`86.0% (43/50)`** | `100.0%` | `1 / 6 / 0` |
| **Closed-Form + 8-Step (`lr=0.10`)** | **`2.552s`** | **`4.8x`** | `78.0% (39/50)` | **`88.0% (44/50)`** | `100.0%` | **`1 / 5 / 0`** |
| Random Init + 48-Step (`lr=0.25`) | `12.360s` | `1.0x` | **`96.0% (48/50)`** | `80.0% (40/50)` | `100.0%` | `3 / 7 / 0` |

## Key Finding
- A single closed-form residual offset $\mathbf{e}_0 = \mathbf{h}_{\text{target}} - \bar{\mathbf{h}}_{\text{entity}}^{(12)}$ with **zero gradient updates** achieves **66.0%** zero-shot 2-hop accuracy (`23.8x` faster than 48-step).
- Just **8 refinement steps** (`4.8x` faster) peak at **88.0% (44/50)** zero-shot multi-hop (+8.0 pp above the 48-step baseline) with Prior Override dropping to `1/50`.
- Extending optimization to 48 steps raises surface Direct recall (`78% -> 96%`) while reducing multi-hop (`88% -> 80%`), exposing a clear **surface-recall vs. latent-composition trade-off**.
