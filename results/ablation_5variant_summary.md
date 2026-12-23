# 5-Variant Ablation Study (`Qwen/Qwen2.5-3B`, Tesla T4 `bfloat16`, Layer `12/36`)

| Variant | Dir Country | Conflict Lang | 0-Shot Multi-Hop | Time |
| :--- | :---: | :---: | :---: | :---: |
| **Full (Ours)** | **5/5** | **5/5** | **5/5** | 133.7s |
| No Relation Keying | 0/5 | 5/5 | 0/5 | 134.1s |
| No Latent Alignment | 5/5 | 5/5 | 2/5 | 133.4s |
| No LM Loss | 1/5 | 3/5 | 3/5 | 96.8s |
| Random Vector | 0/5 | 0/5 | 0/5 | 10.1s |
