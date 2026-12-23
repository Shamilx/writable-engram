# Writable Engram: Zero-Forgetting O(1) Conditional Memory and Zero-Shot Multi-Hop Reasoning in Frozen Transformers

[![Preprint](https://img.shields.io/badge/arXiv-Preprint%20v3.0-b31b1b.svg)](paper/writable_engram_v3.pdf)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25570355.svg)](https://doi.org/10.5281/zenodo.25570355)
[![License: MIT](https://img.shields.io/badge/License-MIT-black.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11+-blue.svg)](requirements.txt)

Official companion repository for **"Writable Engram: Zero-Forgetting O(1) Conditional Memory and Zero-Shot Multi-Hop Reasoning in Frozen Transformers"** (Shamil Shamiyev, December 2026).

---

## Core Thesis

**Writable Engram** decouples factual storage from parametric reasoning. Rather than creating new reasoning abilities, it keeps **100% of the Transformer backbone frozen** (`requires_grad = False`) and writes new entity–relation facts into an external, CPU RAM-resident multi-head hash table with expected $O(1)$ average-case lookup. During inference, the injected latent vector activates the frozen backbone's existing multi-hop reasoning circuits **zero-shot and without Chain-of-Thought (CoT) prompting**.

### Key Architectural Components

- **RAM-Resident $O(1)$ Multi-Head Hash Table:** Master table $M \in \mathbb{R}^{H \times B \times (d/H)}$ stored in `float32` precision ($H=4$ heads, $B \in \{4096, 8192\}$ buckets, deterministic `BLAKE2b` indexing), occupying `33.55 MB` (`float32`) or `16.78 MB` (`bf16`/`fp16`) for `Qwen2.5-3B` ($d=2048$). Guarantees **0.0% parametric forgetting** on frozen backbone weights.
- **Relation-Aware Keying (`entity::relation`):** Isolates orthogonal attributes (e.g., `country` vs. `language`) into independent hash buckets, eliminating *Entity Overwriting (Soft Aliasing)*.
- **Position-0 Attention-Sink Outlier Avoidance:** Probing 1-token prompts (`" France"`) in `Qwen2.5-3B` triggers a $\sim 65\times$ attention-sink norm spike ($\|\mathbf{h}^{(12)}_0\|_2 \approx 3720.07$ vs. $51.79\text{--}62.06$ at $\text{pos}>0$). Extracting target latents from neutral context templates at $\text{pos}>0$ (`"The country is France"`, norm $38.02\text{--}41.79$) eliminates this distortion.
- **Closed-Form Residual Init + Post-Injection Alignment (`h_post`):** Initializing $\mathbf{e}_0 = \mathbf{h}_{\text{target}}^{(12)} - \bar{\mathbf{h}}_{\text{entity}}^{(12)}$ achieves **66.0% zero-shot multi-hop with zero backpropagation** (`0.52s/fact` on T4); adding just **8 local refinement steps** (`2.55s/fact`, `4.8x` faster than 48-step random init) peaks at **88.0% (44/50)** zero-shot multi-hop under:
  $$\mathcal{L} = \mathcal{L}_{\cos}(\mathbf{h}_{\text{post}}, \mathbf{h}_{\text{target}}) + 0.05\,\mathcal{L}_{\text{MSE}}(\mathbf{h}_{\text{post}}, \mathbf{h}_{\text{target}}) + 0.10\,\mathcal{L}_{\text{LM}}$$
  with full multi-token supervision over $B_{\text{new}}$ and zero backpropagation through frozen backbone weights.

---

## Experimental Results

### 1. Head-to-Head Baselines on MQuAKE-CF (`N = 50` + `20` Locality, Colab T4 `bfloat16`)
Evaluated on identical filtered, base-known 2-hop counterfactual edits (`N = 50`) + `20` unedited locality controls on frozen `Qwen/Qwen2.5-3B` (`Layer 12/36`, `SEED = 42`):

| Method | Direct | **0-Shot MH** | Hop-2 Ret. | Locality | Prompt Toks | Latency (ms) | Adapt Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Frozen Base LLM | 2.0% | 0.0% | 100.0% | 100.0% | 18.7 | 321.3 | 0.00 |
| In-Context RAG-1 (Oracle 1-Fact) | 92.0% | 64.0% | 100.0% | 100.0% | 33.6 | 431.3 | 0.00 |
| In-Context RAG-50 (All 50 Facts) | **98.0%** | 24.0% | 82.0% | 65.0% | 668.7 | 1987.8 | 0.00 |
| Online LoRA (`r=8`, 10 epochs)* | **98.0%** | 14.0% | 38.0% | 25.0% | 18.7 | 912.7* | 311.92 |
| Writable Engram (`L12`, CF 0-Step) | 24.0% | 66.0% | **100.0%** | **100.0%** | **18.7** | 299.4 | **25.99** |
| **Writable Engram (`L12`, CF+8-Step)** | 78.0% | **88.0%** | **100.0%** | **100.0%** | **18.7** | **294.5** | 127.60 |
| Writable Engram (`L12`, 48-Step) | 96.0% | 80.0% | **100.0%** | **100.0%** | **18.7** | 334.5 | 618.02 |
| Writable Engram (`L10+12+14`, 24-Step) | 96.0% | 76.0% | **100.0%** | **100.0%** | **18.7** | 323.7 | 338.76 |

*\*Online LoRA evaluated with unmerged PEFT adapter layers; merging eliminates inference latency overhead but does not alter its 14.0% multi-hop or 25.0% locality forgetting.*

### 2. Closed-Form Init Speed–Accuracy Curve & Multi-Layer Ablation (`MQuAKE-CF N = 50`, Colab T4)

| Config (Layers) | Write / Fact | Speedup | Direct | **0-Shot MH** | Failures (PO / Drift / Other) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Closed-Form 0-Step (`L12`, zero backprop) | `0.520s` | `23.8x` | 24.0% | 66.0% | `9 / 8 / 0` |
| Closed-Form + 4-Step (`L12`, `lr=0.10`) | `1.538s` | `8.0x` | 66.0% | 86.0% | `1 / 6 / 0` |
| **Closed-Form + 8-Step (`L12`, `lr=0.10`)** | **`2.552s`** | **`4.8x`** | 78.0% | **88.0%** | **`1 / 5 / 0`** |
| Random Init + 48-Step (`L12`, `lr=0.25`) | `12.360s` | `1.0x` | **96.0%** | 80.0% | `3 / 7 / 0` |
| Multi-Layer (`L10+12+14`, 24-st, `0.65x`) | `6.780s` | `1.8x` | **96.0%** | 76.0% | **`0` / 12 / 0** |

*Note: On the primary RTX 4070 Laptop GPU run (`experiments/exp5_qwen3b_mquake.py`, `bfloat16`), 48-step random init achieves `96.0%` Direct, `76.0% (38/50)` 0-Shot MH (`4` Prior Override / `8` Bridge Drift), `100.0%` Hop-2 & Locality, `0.50%` collision, and `4.92s/fact` pure write (`246s` pure write / `495.24s` total wall-clock).*

### 3. Synthetic Zero-Shot Multi-Hop (`experiments/exp2_synthetic_multihop.py`)
400 Old entities, 50 New entities (written ONLY as $A_{\text{new}} \to B$), 50 $B \to C$ rules (`<GENERIC_ENTITY>` masking, `12.6s`, CPU `float32`):

| Method | Old Direct (400) | Old Multi-Hop (400) | New Direct (50) | New 0-Shot Multi-Hop (50) | Hash Collision |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Base Model | 100.0% | 100.0% | 2.0% | 4.0% | — |
| Standard Fine-Tune | 22.2% | 16.8% | 54.0% | 6.0% | N/A |
| **Writable Engram** | **100.0%** | **100.0%** | **100.0%** | **88.0%** | **0.00%** |

### 4. Frozen `Qwen2.5` Ablation & Scale-Up (`exp3` 0.5B CPU $\to$ `exp4` 3B RTX 4070)

| Variant | Hook Layer | Direct Seen | Direct Unseen | Conflict Lang | 0-Shot Multi-Hop | Old Retention | Write Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Frozen Base (`0.5B`) | — | 0/5 | 0/5 | 0/5 | 0/5 | 4/5 | — |
| v1 (`0.5B`, no clamp) | 4/24 | 5/5 | 5/5 | — | 1/5 | 4/5 | 779.7s |
| v2 (`0.5B`, `0.6x` clamp) | 1/24 | 5/5 | 5/5 | — | 1/5 | 4/5 | 241.0s |
| v3 (`0.5B`, Latent + `rel`) | 3/24 | 5/5 | 1/5 | **5/5** | 2/5 | 4/5 | 418.7s |
| **Exp 4 (`3B`, Latent + `rel`)** | **12/36** | **5/5** | 3/5 | **5/5** | **5/5 (100%)** | **5/5 (100%)** | **44.04s** |

### 5. Dynamic In-Place Overwrite & Instant Delete (`results/exp6_qwen3b_dynamic_overwrite.json`)

| Metric | Score | Notes |
| :--- | :---: | :--- |
| Overwritten Direct ($A \to B_2$) | **3/3 (100.0%)** | `Zorvax->Japan`, `Kelnor->Germany`, `Vexil->Spain` |
| Overwritten Zero-Shot Multi-Hop ($A \to C_2$) | **3/3 (100.0%)** | `Tokyo`, `Berlin`, `Madrid` |
| Stale $C_1$ Bleed | **0/3 (0.0%)** | Zero residual bleed from old targets |
| Same-Entity Untouched Attribute (`language`) | **3/3 (100.0%)** | `Japanese`, `Portuguese`, `Swahili` preserved |
| Untouched Entities / Old World Retention | **2/2 / 5/5 (100.0%)** | Zero parametric forgetting |
| Instant $O(1)$ Delete (`Tralon::country`) | **Erased in 0.0861 ms** | `Vietnamese` (`Tralon::language`) stayed intact |

### 6. Mechanistic 5-Variant Ablation (`N = 5`) & Non-Oracle Routing (`MQuAKE-CF N = 50`, Colab T4)
- **5-Variant Mechanistic Ablation (`results/ablation_5variant.json`):** Full `5/5/5` (Country / Conflict Lang / 0-Shot MH), No Relation Keying `0/5/0`, No Latent Alignment `5/5/2`, No LM Loss `1/3/3`, Random Vector `0/0/0`.
- **Non-Oracle Routing (`N = 50`, Stage 1A Entity Extraction = `48/50 = 96.0%`):**

| Router Variant (Open 36–37 Relations) | Rel. Acc | Exact Key | 0-Shot MH |
| :--- | :---: | :---: | :---: |
| Residual-Space Prototypes (`L12 delta`, no ext.) | 12/50 (24.0%) | — | 7/50 (14.0%) |
| Residual-Space Prototypes (`L12 last`, no ext.) | 12/50 (24.0%) | — | 10/50 (20.0%) |
| Full-Question `bge-small-en-v1.5` | 19/50 (38.0%) | 18/50 (36.0%) | 14/50 (28.0%) |
| Zero-Shot LLM `P-code` Menu | 29/50 (58.0%) | 28/50 (56.0%) | 23/50 (46.0%) |
| **Hop-1 Clause + `bge-small-en-v1.5`** | **30/50 (60.0%)** | **30/50 (60.0%)** | **24/50 (48.0%)** |
| Oracle Upper-Bound (Colab T4, 48-step) | 50/50 (100.0%) | 50/50 (100.0%) | 40/50 (80.0%) |

*(On within-entity 2-attribute synthetic disambiguation, Layer-12 residual routing reaches `15/15 = 100.0%` routing accuracy.)*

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
│   ├── exp6_qwen3b_dynamic_overwrite.py    # Dynamic overwrite (B1 -> B2)
│   └── exp7_autorouter_embedding.py        # 2-stage embedding auto-router
├── notebooks/
│   ├── colab_v2_experiments.ipynb          # Colab T4: Exp 6, 5-Variant Ablation, Auto-Router
│   └── colab_v3_breakthroughs.ipynb        # Colab T4: Closed-Form, Residual Routing, Multi-Layer, RAG/LoRA Baselines
├── paper/
│   ├── writable_engram_v3.tex              # arXiv Preprint v3.0 LaTeX source (10 pages)
│   ├── writable_engram_v3.pdf              # Compiled arXiv Preprint v3.0 PDF
│   ├── generate_figures.py                 # Vector PDF figure generator (Figs 1-7)
│   └── fig1..fig7_*.pdf                    # Vector figures embedded in paper
├── results/
│   ├── exp5_qwen3b_mquake50.{json,md}      # Primary RTX 4070 MQuAKE-CF N=50
│   ├── exp6_qwen3b_dynamic_overwrite.{json,md}
│   ├── ablation_5variant.{json,md}
│   ├── autorouter_mquake50.{json,md}
│   ├── autorouter_embed_mquake50.json
│   ├── v3_closedform_curve.{json,md}       # Closed-Form Init speed-accuracy curve
│   ├── v3_residual_routing.{json,md}       # Residual-space contextual routing study
│   ├── v3_multilayer_ablation.{json,md}    # Multi-layer (L10+12+14) vs single-layer (L12)
│   ├── v3_head2head_baselines.{json,md}    # RAG-1, RAG-50, LoRA vs Writable Engram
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

# Full v3.0 GPU suite (Closed-Form Init, Residual Routing, Multi-Layer, RAG/LoRA Baselines):
# Run notebooks/colab_v3_breakthroughs.ipynb on a CUDA GPU (Colab T4 or higher)
```

---

## Citation

```bibtex
@article{shamiyev2026writableengram,
  title={Writable Engram: Zero-Forgetting O(1) Conditional Memory and Zero-Shot Multi-Hop Reasoning in Frozen Transformers},
  author={Shamiyev, Shamil},
  journal={Zenodo Preprint v3.0},
  year={2026},
  doi={10.5281/zenodo.25570355},
  url={https://doi.org/10.5281/zenodo.25570355}
}
```

## License

MIT License — Copyright (c) 2026 Shamil Shamiyev. See [`LICENSE`](LICENSE).
