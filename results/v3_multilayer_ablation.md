# Breakthrough #3: Multi-Layer Injection (`L10 + L12 + L14`) vs. Single-Layer (`L12`)

- **Model:** `Qwen/Qwen2.5-3B` (100% frozen, Colab Tesla T4, `torch.bfloat16`)
- **Dataset:** MQuAKE-CF-3k (`N = 50` filtered base-known 2-hop + `20` locality)

| Configuration | Layers | Steps | Clamp | Write / Fact | Direct | 0-Shot MH | Prior Override | Bridge Drift | Other |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Single-Layer (CF+8) | `L12` | 8 | `1.0x` | `2.55s` | `78.0%` | **`88.0%`** | `1` | **`5`** | `0` |
| Single-Layer (Baseline) | `L12` | 48 | `1.0x` | `12.36s` | `96.0%` | `80.0%` | `3` | `7` | `0` |
| **Multi-Layer** | **`L10, L12, L14`** | 24 | `0.65x` | `6.78s` | `96.0%` | `76.0%` | **`0`** | `12` | `0` |

## Mechanistic Takeaway
- Spreading injection across `L10 + L12 + L14` **completely eliminated Prior Override (`3 -> 0`)**, validating that multi-layer reinforcement overcomes strong parametric priors.
- However, injecting at deeper `L14` shifted errors into **Granularity/Bridge Drift (`7 -> 12`)**, lowering net multi-hop from `80.0%` to `76.0%`. This directly confirms the depth trade-off: single-layer `L12` with Closed-Form + 8-step refinement provides the strongest overall operating point (`88.0%` multi-hop, `1` Prior Override, `5` Bridge Drift).
