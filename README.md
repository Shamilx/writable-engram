# Writable Engram: Zero-Forgetting O(1) Conditional Memory and Zero-Shot Multi-Hop Reasoning in Frozen Transformers

**Status:** `Preprint v1.1 (Work in Progress — Private Research Repo)`  
**Author:** Shamil Shamiyev  
**Paper:** [`paper/Writable Engram Research Paper.pdf`](paper/Writable%20Engram%20Research%20Paper.pdf)

---

## Overview

**Writable Engram** decouples parametric reasoning from factual storage by keeping the Transformer backbone **100% frozen** and writing new entity-relation facts into an external, CPU-resident $O(1)$ multi-head n-gram hash table at test time.

Key architectural mechanisms validated in this repository:
1. **Zero-Forgetting Conditional Memory:** Only the hash table rows triggered by new entities are updated via sparse gradient masking; non-colliding weights remain untouched (`0.0%` forgetting).
2. **Strict Memory-Logic Separation:** In synthetic multi-hop reasoning, the Transformer operates over `GENERIC_ENTITY` placeholders while entity identity is injected exclusively through the Engram residual stream, enabling zero-shot composition (`A -> B` written at test time composes with pretrained `B -> C` rules).
3. **Relation-Aware Keying (`entity::relation`):** Keying the 4-head hash table by `(entity, relation)` prevents multi-attribute interference when conflicting facts (e.g., `country` vs. `language`) are written for the same entity.
4. **Latent Space Alignment:** Aligning injected Engram vectors to the frozen LLM's internal concept states at an intermediate layer (`hook_layer = 3`) mitigates next-token logit over-steering observed in naive LM-only writes.

---

## Key Experimental Results

### Table 1: Synthetic Zero-Shot Multi-Hop (`experiments/exp2_synthetic_multihop.py`)

Evaluated on 400 Old entities, 50 New entities (trained ONLY on `A_new -> B`), and 50 `B -> C` rules (`12.6s` on CPU, `torch.float32`):

| Method | Old Direct (400) | Old Multi-Hop (400) | New Direct (50) | New 0-Shot Multi-Hop (50) | Hash Collision |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Base Model** | 100.0% | 100.0% | 2.0% | 4.0% | - |
| **Standard Fine-Tune** | 22.2% | 16.8% | 54.0% | 6.0% | N/A |
| **Writable Engram** | **100.0%** | **100.0%** | **100.0%** | **88.0%** | **0.00%** |

### Table 2: Frozen `Qwen/Qwen2.5-0.5B` Ablation Study (`v1 -> v2 -> v3`)

5 fictional agents (`Zorvax`, `Kelnor`, `Vexil`, `Tralon`, `Mirek`) mapped to countries (`B`) and capitals (`C`) with strict zero-shot isolation (no `"capital"` or capital city tokens during write):

| Variant | Hook Layer | Direct Seen | Direct Unseen | Conflict Language | 0-Shot Multi-Hop | Old Retention | Primary Diagnosis |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Frozen Base LLM** | - | 0/5 | 0/5 | 0/5 | 0/5 | 4/5 | Baseline (no entity knowledge) |
| **v1 (`exp3_qwen_v1_baseline.py`)** | 4 | 5/5 | 5/5 | - | 1/5 | 4/5 | Residual Over-Steering / Bridge Leakage (4/5 echoed country) |
| **v2 (`exp3_qwen_v2_norm_clamping.py`)** | 1 | 5/5 | 5/5 | - | 1/5 | 4/5 | Signal Collapse / attenuation under `0.6 * base_norm` at subword layer |
| **v3 (`exp3_qwen_v3_latent_relation.py`)** | 3 | 5/5 | 1/5 | **5/5** | **2/5** | 4/5 | Zero attribute interference; clean bridge activation confirms 0.5B capacity bottleneck |

---

## Reproduction

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Run any experiment on CPU (`torch.float32`):

```bash
# Experiment 1: Synthetic Associative Recall PoC (~7s)
python experiments/exp1_synthetic_poc.py

# Experiment 2: Synthetic Zero-Shot Multi-Hop (~13s)
python experiments/exp2_synthetic_multihop.py

# Experiment 3 (v1): Frozen Qwen2.5-0.5B Baseline Hook
python experiments/exp3_qwen_v1_baseline.py

# Experiment 3 (v2): Norm Clamping + Early Layer Hook
python experiments/exp3_qwen_v2_norm_clamping.py

# Experiment 3 (v3): Latent Alignment + Relation-Aware Keying
python experiments/exp3_qwen_v3_latent_relation.py
```

---

## Roadmap (Next Milestones)

- Scale the frozen LLM evaluation from `Qwen/Qwen2.5-0.5B` to `Qwen/Qwen2.5-3B` and `Qwen/Qwen2.5-7B` to isolate model capacity vs. latent alignment effects on multi-hop execution.
- Benchmark scale-up to 1,000+ concurrent entities in CPU RAM with collision analysis and quantized table storage.
- Automate relation routing via lightweight learned classifiers instead of keyword heuristics.

---

## License

MIT License — Copyright (c) 2026 Shamil Shamiyev. See [`LICENSE`](LICENSE).
