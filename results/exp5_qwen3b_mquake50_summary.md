# Exp 5: Writable Engram v3 on MQuAKE-CF-3k (`Qwen/Qwen2.5-3B`, N=50)

- **Model:** `Qwen/Qwen2.5-3B` (`bfloat16`, 100% frozen)
- **Hook Layer:** `12/36` | **Hash Table:** `4` heads × `4096` buckets
- **Write Config:** `WRITE_STEPS=48`, `LR=0.25`, `0.10 * L_lm` (all tokens of `B_new`), `h_post` alignment

## Summary Table

| Metric | Score | Percentage |
| --- | :---: | :---: |
| Pre-Write Base Multi-Hop ($A \to C_{new}$) | 0/50 | 0.0% |
| Post-Write Direct Edited ($A \to B_{new}$) | 48/50 | 96.0% |
| **Post-Write Zero-Shot Multi-Hop ($A \to C_{new}$)** | **38/50** | **76.0%** |
| Hop-2 Retention ($B_{new} \to C_{new}$) | 50/50 | 100.0% |
| Unedited Locality Retention | 20/20 | 100.0% |
| Hash Collision Rate | — | 0.50% |
| Avg Write Time per Fact | — | 4.92s |

## Failure Breakdown
- **Multi-Hop Failures (12):** Prior Override = 4, Granularity/Bridge Drift = 8, Other = 0
- **Direct Edited Drifts:** 2/50
