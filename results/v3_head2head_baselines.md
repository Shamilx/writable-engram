# Breakthrough #4: Head-to-Head Baselines on MQuAKE-CF (`N = 50` + `20` Locality)

- **Model:** `Qwen/Qwen2.5-3B` (Colab Tesla T4, `torch.bfloat16`, `SEED = 42`)
- **Dataset:** Identical filtered base-known 2-hop MQuAKE-CF-3k subset (`N = 50`) + `20` unedited locality controls.

| Method | Direct | **0-Shot MH** | Hop-2 Ret | Locality | Prompt Toks | Latency (ms) | Adapt Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Frozen Base LLM | `2.0%` | `0.0%` | `100.0%` | `100.0%` | `18.7` | `321.3` | `0.00` |
| In-Context RAG-1 (Oracle) | `92.0%` | `64.0%` | `100.0%` | `100.0%` | `33.6` | `431.3` | `0.00` |
| In-Context RAG-50 (All 50) | `98.0%` | `24.0%` | `82.0%` | `65.0%` | `668.7` | `1987.8` | `0.00` |
| Online LoRA (`r=8`, 10 ep)* | `98.0%` | `14.0%` | `38.0%` | `25.0%` | `18.7` | `912.7` | `311.92` |
| Writable Engram (`L12`, CF 0-st) | `24.0%` | `66.0%` | `100.0%` | `100.0%` | `18.7` | `299.4` | `25.99` |
| **Writable Engram (`L12`, CF+8-st)** | `78.0%` | **`88.0%`** | **`100.0%`** | **`100.0%`** | **`18.7`** | **`294.5`** | `127.60` |
| Writable Engram (`L12`, 48-st) | **`96.0%`** | `80.0%` | `100.0%` | `100.0%` | `18.7` | `334.5` | `618.02` |
| Writable Engram (`L10+12+14`) | `96.0%` | `76.0%` | `100.0%` | `100.0%` | `18.7` | `323.7` | `338.76` |

*\*Online LoRA evaluated with unmerged PEFT adapter layers (`r=8`, `q_proj`/`v_proj`, 10 epochs on identical 50×2 direct training pairs); merging adapters removes inference latency overhead but does not alter LoRA's `14.0%` multi-hop or `25.0%` locality forgetting.*

## Key Empirical Findings
- **Beats Oracle In-Context RAG-1:** `CF+8-st` outperforms `RAG-1` by **+24.0 pp** on zero-shot multi-hop (`88.0%` vs. `64.0%`) with **44% fewer prompt tokens** (`18.7` vs. `33.6`) and **32% lower inference latency** (`294.5 ms` vs. `431.3 ms`). Even zero-backprop `CF 0-st` (`66.0%`) edges out `RAG-1` (`64.0%`).
- **Avoids RAG-50 Context Collapse:** Stuffing 50 facts into context expands prompts **35.8x** (`668.7` tokens), increases latency **6.7x** (`1987.8 ms`), and degrades multi-hop (`24.0%`), Hop-2 (`82.0%`), and locality (`65.0%`).
- **Eliminates LoRA Forgetting:** Online LoRA memorizes direct edits (`98.0%`) in `311.9s` (`2.4x` slower than `CF+8-st`), yet collapses to `14.0%` multi-hop, `38.0%` Hop-2 retention, and `25.0%` locality.
