# 2-Stage End-to-End Auto-Router on MQuAKE-CF (`N=50`, `Qwen/Qwen2.5-3B`, Colab T4)

| Stage / Metric | Score | Percentage |
| :--- | :---: | :---: |
| Oracle Upper-Bound Multi-Hop | 40/50 | 80.0% |
| Stage 1A: Frozen-LLM Entity Extraction | 48/50 | 96.0% |
| Stage 1B: Zero-Shot Wikidata `P-code` Classification | 29/50 | 58.0% |
| Stage 1 Combined: Exact `entity::relation` Key Match | 28/50 | 56.0% |
| **Stage 2: End-to-End Auto-Routed Multi-Hop** | **23/50** | **46.0%** |
| Hash Collision Rate | — | 0.50% |
