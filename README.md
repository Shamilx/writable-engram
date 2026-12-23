# Writable Engram: Zero-Forgetting O(1) Conditional Memory and Zero-Shot Multi-Hop Reasoning in Frozen Transformers

[![Preprint](https://img.shields.io/badge/arXiv-Preprint%20v2.0-b31b1b.svg)](paper/writable_engram_v2.pdf)
[![License: MIT](https://img.shields.io/badge/License-MIT-black.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11+-blue.svg)](requirements.txt)

Official companion repository for **"Writable Engram: Zero-Forgetting O(1) Conditional Memory and Zero-Shot Multi-Hop Reasoning in Frozen Transformers"** (Shamil Shamiyev, December 2026).

---

## Core Thesis

**Writable Engram** decouples factual storage from parametric reasoning. Rather than creating new reasoning abilities, it keeps **100% of the Transformer backbone frozen** (`requires_grad = False`) and writes new entity–relation facts into an external, CPU RAM-resident $O(1)$ multi-head hash table. During inference, the injected latent vector activates the frozen backbone's existing multi-hop reasoning circuits **zero-shot and without Chain-of-Thought (CoT) prompting**.

### Key Architectural Components

- **RAM-Resident $O(1)$ Multi-Head Hash Table:** Master table $M \in \mathbb{R}^{H \times B \times (d/H)}$ stored in `float32` precision ($H=4$ heads, $B \in \{4096, 8192\}$ buckets, deterministic `BLAKE2b` indexing), occupying `33.55 MB` (`float32`) or `16.78 MB` (`bf16`/`fp16`) for `Qwen2.5-3B` ($d=2048$). Guarantees **0.0% parametric forgetting** on frozen backbone weights.
- **Relation-Aware Keying (`entity::relation`):** Isolates orthogonal attributes (e.g., `country` vs. `language`) into independent hash buckets, eliminating *Entity Overwriting (Soft Aliasing)*.
- **Position-0 Attention-Sink Outlier Avoidance:** Probing 1-token prompts (`" France"`) in `Qwen2.5-3B` triggers a $\sim 65\times$ attention-sink norm spike ($\|\mathbf{h}^{(12)}_0\|_2 \approx 3720.07$ vs. $51.79\text{--}62.06$ at $\text{pos}>0$). Extracting target latents from neutral context templates at $\text{pos}>0$ (`"The country is France"`, norm $38.02\text{--}41.79$) eliminates this distortion.
- **Post-Injection Residual Alignment (`h_post`):** Forward hook at early-to-mid depth (`Layer 12/36` in `Qwen2.5-3B`) injects a norm-clamped vector ($\tau = 1.0$) and optimizes active hash slices for 48 AdamW steps (`lr=0.25`) under:
  $$\mathcal{L} = \mathcal{L}_{\cos}(\mathbf{h}_{\text{post}}, \mathbf{h}_{\text{target}}) + 0.05\,\mathcal{L}_{\text{MSE}}(\mathbf{h}_{\text{post}}, \mathbf{h}_{\text{target}}) + 0.10\,\mathcal{L}_{\text{LM}}$$
  with full multi-token supervision over $B_{\text{new}}$ and zero backpropagation through frozen backbone weights.

---

## Experimental Results

### 1. Synthetic Zero-Shot Multi-Hop (`experiments/exp2_synthetic_multihop.py`)
400 Old entities, 50 New entities (written ONLY as $A_{\text{new}} \to B$), 50 $B \to C$ rules (`<GENERIC_ENTITY>` masking, `12.6s`, CPU `float32`):

| Method | Old Direct (400) | Old Multi-Hop (400) | New Direct (50) | New 0-Shot Multi-Hop (50) | Hash Collision |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Base Model | 100.0% | 100.0% | 2.0% | 4.0% | — |
| Standard Fine-Tune | 22.2% | 16.8% | 54.0% | 6.0% | N/A |
| **Writable Engram** | **100.0%** | **100.0%** | **100.0%** | **88.0%** | **0.00%** |

### 2. Frozen `Qwen2.5` Ablation & Scale-Up (`exp3` 0.5B CPU $\to$ `exp4` 3B RTX 4070)
5 fictional agents (`Zorvax`, `Kelnor`, `Vexil`, `Tralon`, `Mirek`) with conflicting `language` attributes:

| Variant | Hook Layer | Direct Seen | Direct Unseen | Conflict Lang | 0-Shot Multi-Hop | Old Retention | Write Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Frozen Base (`0.5B`) | — | 0/5 | 0/5 | 0/5 | 0/5 | 4/5 | — |
| v1 (`0.5B`, no clamp) | 4/24 | 5/5 | 5/5 | — | 1/5 | 4/5 | 779.7s |
| v2 (`0.5B`, `0.6x` clamp) | 1/24 | 5/5 | 5/5 | — | 1/5 | 4/5 | 241.0s |
| v3 (`0.5B`, Latent + `rel`) | 3/24 | 5/5 | 1/5 | **5/5** | 2/5 | 4/5 | 418.7s |
| **Exp 4 (`3B`, Latent + `rel`)** | **12/36** | **5/5** | 3/5 | **5/5** | **5/5 (100%)** | **5/5 (100%)** | **44.04s** |

### 3. Official MQuAKE-CF-3k (`experiments/exp5_qwen3b_mquake.py`, N=50 — RTX 4070 Primary Run)
Evaluated on a **filtered, base-known 2-hop subset** ($N=50$ from 156 scanned candidates) + 20 unedited locality controls with explicit oracle `entity::relation` routing on frozen `Qwen/Qwen2.5-3B` (`bfloat16`, `Layer 12/36`). Pure write time is `246.0s` (`4.92s/fact`); total wall-clock (`495.24s`) includes model loading, 156-candidate filtering, writes, and full post-write evaluation:

| Metric | Score | Percentage |
| :--- | :---: | :---: |
| Pre-Write Base Multi-Hop ($A \to C_{\text{new}}$) | 0/50 | 0.0% |
| Post-Write Direct Edited ($A \to B_{\text{new}}$) | 48/50 | 96.0% |
| **Post-Write Zero-Shot Multi-Hop ($A \to C_{\text{new}}$)** | **38/50** | **76.0%** |
| Hop-2 Retention ($B_{\text{new}} \to C_{\text{new}}$) | 50/50 | 100.0% |
| Unedited Locality Retention | 20/20 | 100.0% |
| Hash Collision Rate | — | 0.50% |
| Pure Write Time / Total Wall-Clock | — | 4.92s/fact (246s) / 495.24s |

Failure breakdown (12/50 multi-hop failures): **Prior Override = 4**, **Granularity / Bridge Drift = 8**, **Other / Hallucination = 0** (Direct drifts: 2/50).

### 4. Dynamic In-Place Overwrite & Instant Delete (`results/exp6_qwen3b_dynamic_overwrite.json`)
Evaluated on frozen `Qwen/Qwen2.5-3B` (`float16`, Colab T4 GPU): overwriting `country` ($B_1 \to B_2$) for 3/5 agents while keeping `Tralon`, `Mirek`, and all `language` keys untouched, followed by instant $O(1)$ deletion of `Tralon::country`:

| Metric | Score | Notes |
| :--- | :---: | :--- |
| Overwritten Direct ($A \to B_2$) | **3/3 (100.0%)** | `Zorvax->Japan`, `Kelnor->Germany`, `Vexil->Spain` |
| Overwritten Zero-Shot Multi-Hop ($A \to C_2$) | **3/3 (100.0%)** | `Tokyo`, `Berlin`, `Madrid` |
| Stale $C_1$ Bleed | **0/3 (0.0%)** | Zero residual bleed from old targets |
| Same-Entity Untouched Attribute (`language`) | **3/3 (100.0%)** | `Japanese`, `Portuguese`, `Swahili` preserved |
| Untouched Entities (`Tralon`, `Mirek`) | **2/2 (100.0%)** | Zero collateral interference |
| Old World Knowledge Retention ($B \to C$) | **5/5 (100.0%)** | `0.0%` parametric forgetting |
| Instant $O(1)$ Delete (`Tralon::country`) | **Erased in 0.0861 ms** | `Vietnamese` (`Tralon::language`) stayed intact |
| Avg Overwrite Time / Collision Rate | **12.29s/fact / 0.00%** | Measured on Colab T4 (`bfloat16`) |

### 5. Mechanistic 5-Variant Ablation (`Qwen2.5-3B`, Colab T4, `Layer 12/36`, `N=5` Diagnostic)

| Variant | Dir Country | Conflict Lang | 0-Shot Multi-Hop | Time |
| :--- | :---: | :---: | :---: | :---: |
| **Full (Ours)** | **5/5** | **5/5** | **5/5** | 133.7s |
| No Relation Keying | 0/5 | 5/5 | 0/5 | 134.1s |
| No Latent Alignment | 5/5 | 5/5 | 2/5 | 133.4s |
| No LM Loss | 1/5 | 3/5 | 3/5 | 96.8s |
| Random Vector | 0/5 | 0/5 | 0/5 | 10.1s |

### 6. 2-Stage End-to-End Auto-Router on MQuAKE-CF (`N=50`, Colab T4 Session)
*Note: Re-executed on a Colab Tesla T4 (`40/50 = 80.0%` oracle vs. `38/50 = 76.0%` on the RTX 4070 primary run due to CUDA kernel / `bfloat16` accumulation variance across 48-step writes).* Stage 1A entity extraction achieves **48/50 (96.0%)** across all auto-routed variants (37 candidate Wikidata P-codes):

| Router Variant | Stage 1B (Relation) | Exact `entity::rel` Key | Stage 2 (0-Shot Multi-Hop) |
| :--- | :---: | :---: | :---: |
| Full-Question `bge-small-en-v1.5` | 19/50 (38.0%) | 18/50 (36.0%) | 14/50 (28.0%) |
| Zero-Shot LLM `P-code` Menu | 29/50 (58.0%) | 28/50 (56.0%) | 23/50 (46.0%) |
| **Hop-1 Clause + `bge-small-en-v1.5`** | **30/50 (60.0%)** | **30/50 (60.0%)** | **24/50 (48.0%)** |
| Oracle Upper-Bound (Colab T4) | 50/50 (100.0%) | 50/50 (100.0%) | 40/50 (80.0%) |

---

## Repository Structure

```text
writable-engram/
├── experiments/
│   ├── exp1_synthetic_poc.py               # Synthetic associative recall PoC (CPU)
│   ├── exp2_synthetic_multihop.py          # Synthetic zero-shot multi-hop (CPU)
│   ├── exp3_qwen_v1_baseline.py            # Qwen2.5-0.5B v1 (Layer 4, no clamp)
│   ├── exp3_qwen_v2_norm_clamping.py       # Qwen2.5-0.5B v2 (Layer 1, 0.6x clamp)
│   ├── exp3_qwen_v3_latent_relation.py     # Qwen2.5-0.5B v3 (Layer 3, Latent + relation)
│   ├── exp4_qwen3b_v3_sanity.py            # Qwen2.5-3B sanity check (Layer 12/36)
│   ├── exp5_qwen3b_mquake.py               # Official MQuAKE-CF-3k (N=50 + 20 locality)
│   └── exp6_qwen3b_dynamic_overwrite.py    # Dynamic overwrite (B1 -> B2)
├── notebooks/
│   └── colab_v2_experiments.ipynb          # Colab T4 notebook (Exp 6, Ablation, Auto-Router)
├── paper/
│   ├── writable_engram_v2.tex              # arXiv Preprint v2.0 LaTeX source
│   ├── writable_engram_v2.pdf              # Compiled arXiv Preprint v2.0 PDF
│   ├── generate_figures.py                 # Vector PDF figure generator
│   └── fig1..fig4_*.pdf                    # Vector figures embedded in paper
├── results/
│   ├── exp5_qwen3b_mquake50.json           # MQuAKE-CF N=50 raw outputs & failure breakdown
│   ├── exp5_qwen3b_mquake50_summary.md     # MQuAKE-CF N=50 summary table
│   ├── exp6_qwen3b_dynamic_overwrite.json  # Exp 6 Colab T4 raw results
│   ├── exp6_qwen3b_dynamic_overwrite_summary.md
│   └── summary_tables.md
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Reproduction

```bash
pip install -r requirements.txt

# Synthetic experiments (CPU, <20s total)
python experiments/exp1_synthetic_poc.py
python experiments/exp2_synthetic_multihop.py

# Pretrained Qwen2.5-0.5B ablations (CPU)
python experiments/exp3_qwen_v1_baseline.py
python experiments/exp3_qwen_v2_norm_clamping.py
python experiments/exp3_qwen_v3_latent_relation.py

# Pretrained Qwen2.5-3B experiments (CUDA bfloat16/float16)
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
