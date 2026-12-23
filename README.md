# Writable Engram: Zero-Forgetting O(1) Conditional Memory and Zero-Shot Multi-Hop Reasoning in Frozen Transformers

**Status:** `Preprint v2.0 (cs.CL / cs.LG — Private Research Repo)`  
**Author:** Shamil Shamiyev  
**Paper:** [`paper/writable_engram_v2.tex`](paper/writable_engram_v2.tex) (v1.1 PDF: [`paper/Writable Engram Research Paper.pdf`](paper/Writable%20Engram%20Research%20Paper.pdf))

---

## Overview

**Writable Engram** decouples parametric reasoning from factual storage by keeping the Transformer backbone **100% frozen** and writing new entity-relation facts into a RAM-resident $O(1)$ multi-head hash table.

Key mechanisms:
1. **Zero-Forgetting Conditional Memory:** Only the hash buckets triggered by new facts are updated via localized 48-step writes; non-colliding weights experience `0.0%` forgetting.
2. **Relation-Aware Keying (`entity::relation`):** Isolates orthogonal attributes (e.g., `country` vs. `language`) into independent hash slots, eliminating multi-attribute interference.
3. **Position-0 Attention-Sink Avoidance:** Extracts target concept latents at position $> 0$ (e.g., `"The country is France"`, norm `38.02–41.79`) to avoid Qwen2.5-3B's position-0 outlier (`~3720.07`).
4. **Post-Injection Residual Alignment (`h_post`):** Aligns `h_post = h + clamp(e(k))` at early-to-mid depth (`Layer 12/36` in `Qwen2.5-3B`) with cosine + MSE + full multi-token LM supervision.

---

## Key Experimental Results

### Table 1: Synthetic Zero-Shot Multi-Hop (`experiments/exp2_synthetic_multihop.py`)
400 Old entities, 50 New entities (written ONLY as `A_new -> B`), 50 `B -> C` rules (`12.6s`, CPU `float32`):

| Method | Old Direct (400) | Old Multi-Hop (400) | New Direct (50) | New 0-Shot Multi-Hop (50) | Collision |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Base Model | 100.0% | 100.0% | 2.0% | 4.0% | - |
| Standard Fine-Tune | 22.2% | 16.8% | 54.0% | 6.0% | N/A |
| **Writable Engram** | **100.0%** | **100.0%** | **100.0%** | **88.0%** | **0.00%** |

### Table 2: Frozen Qwen2.5 Ablation (`exp3` 0.5B CPU -> `exp4` 3B RTX 4070 `bfloat16`)

| Variant | Layer | Dir Seen | Dir Unseen | Conflict Lang | 0-Shot Multi-Hop | Old Retention |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Frozen Base (`0.5B`) | - | 0/5 | 0/5 | 0/5 | 0/5 | 4/5 |
| v1 (`0.5B`, no clamp) | 4/24 | 5/5 | 5/5 | - | 1/5 | 4/5 |
| v2 (`0.5B`, `0.6x` clamp) | 1/24 | 5/5 | 5/5 | - | 1/5 | 4/5 |
| v3 (`0.5B`, Latent + `rel`) | 3/24 | 5/5 | 1/5 | **5/5** | 2/5 | 4/5 |
| **Exp 4 (`3B`, Latent + `rel`)** | **12/36** | **5/5** | 3/5 | **5/5** | **5/5 (100%)** | **5/5 (100%)** |

### Table 3: Official MQuAKE-CF-3k Benchmark (`experiments/exp5_qwen3b_mquake.py`, N=50)
Frozen `Qwen/Qwen2.5-3B` (`bfloat16`, `Layer 12/36`, `WRITE_STEPS=48`, `LR=0.25`, `495.24s` total):

| Metric | Score | Percentage |
| :--- | :---: | :---: |
| Pre-Write Base Multi-Hop ($A \to C_{new}$) | 0/50 | 0.0% |
| Post-Write Direct Edited ($A \to B_{new}$) | 48/50 | 96.0% |
| **Post-Write Zero-Shot Multi-Hop ($A \to C_{new}$)** | **38/50** | **76.0%** |
| Hop-2 Retention ($B_{new} \to C_{new}$) | 50/50 | 100.0% |
| Unedited Locality Retention | 20/20 | 100.0% |
| Hash Collision Rate / Avg Write Time | - | 0.50% / 4.92s |

### Table 4: Dynamic In-Place Overwriting (`experiments/exp6_qwen3b_dynamic_overwrite.py`)
*Status: Script ready; RTX 4070 CUDA verification pending (`[TBD]`).*

---

## Reproduction

```bash
pip install -r requirements.txt

# Synthetic PoC & Multi-Hop (CPU)
python experiments/exp1_synthetic_poc.py
python experiments/exp2_synthetic_multihop.py

# Qwen2.5-0.5B Ablations (CPU)
python experiments/exp3_qwen_v1_baseline.py
python experiments/exp3_qwen_v2_norm_clamping.py
python experiments/exp3_qwen_v3_latent_relation.py

# Qwen2.5-3B Scale-Up, MQuAKE-CF (N=50), & Dynamic Overwrite (CUDA bfloat16)
python experiments/exp4_qwen3b_v3_sanity.py
python experiments/exp5_qwen3b_mquake.py
python experiments/exp6_qwen3b_dynamic_overwrite.py
```

---

## Citation

```bibtex
@article{shamiyev2026writableengram,
  title={Writable Engram: Zero-Forgetting O(1) Conditional Memory and Zero-Shot Multi-Hop Reasoning in Frozen Transformers},
  author={Shamiyev, Shamil},
  journal={arXiv preprint (Preprint v2.0)},
  year={2026}
}
```

## License

MIT License — Copyright (c) 2026 Shamil Shamiyev. See [`LICENSE`](LICENSE).
