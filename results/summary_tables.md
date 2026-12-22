# Experimental Results Summary

All experiments were executed on CPU (`torch.float32`, PyTorch `2.13.0+cpu`, Transformers `5.27.1`).

## 1. Synthetic Associative Recall (`exp1_synthetic_poc.py`)
- Runtime: `6.7s` (CPU)
- Dataset: 200 Old Facts, 50 New Facts (`vocab=1000`, `d_model=64`, `nhead=4`, `num_layers=2`)

| Method | Old Acc | New Acc | Forgetting | Collision |
| :--- | :---: | :---: | :---: | :---: |
| Base Model | 100.0% | 0.0% | - | - |
| Standard Fine-Tune | 3.5% | 100.0% | +96.5% | N/A |
| Writable Engram | 100.0% | 30.0% | +0.0% | 1.00% |

## 2. Synthetic Zero-Shot Multi-Hop (`exp2_synthetic_multihop.py`)
- Runtime: `12.6s` (CPU)
- Dataset: 50 `B -> C` rules, 400 Old entities, 50 New entities (`table_size=8192`, `num_heads=4`)

| Method | Old Dir | Old Hop | New Dir | New 0-Shot Hop | Collision |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Base Model | 100.0% | 100.0% | 2.0% | 4.0% | - |
| Standard Fine-Tune | 22.2% | 16.8% | 54.0% | 6.0% | N/A |
| Writable Engram | 100.0% | 100.0% | 100.0% | 88.0% | 0.00% |

## 3. Frozen Qwen2.5-0.5B Ablation Study (`exp3_qwen_v1..v3`)

| Variant | Hook Layer | Write Objective / Constraint | Direct Seen | Direct Unseen | Conflict Language | 0-Shot Multi-Hop | Old Retention |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| Frozen Base LLM | - | No Engram | 0/5 | 0/5 | 0/5 | 0/5 | 4/5 |
| v1 (`exp3_qwen_v1_baseline.py`) | 4 | Direct LM loss (80 steps, no norm limit) | 5/5 | 5/5 | - | 1/5 | 4/5 |
| v2 (`exp3_qwen_v2_norm_clamping.py`) | 1 | Direct LM loss + `0.6 * base_norm` clamp (25 steps) | 5/5 | 5/5 | - | 1/5 | 4/5 |
| v3 (`exp3_qwen_v3_latent_relation.py`) | 3 | Latent Alignment (`L_cos + 0.05*L_mse + 0.15*L_lm`) + `agent::relation` (40 steps) | 5/5 | 1/5 | 5/5 | 2/5 | 4/5 |
