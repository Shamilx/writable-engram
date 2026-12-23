# Breakthrough #1: Residual-Space Contextual Routing (Layer 12/36, Zero External Router)

- **Model:** `Qwen/Qwen2.5-3B` (100% frozen, Colab Tesla T4, `torch.bfloat16`)
- **Signatures tested:** `delta = norm(h_last^(12) - h_entity^(12))` and `last = norm(h_last^(12))`

## Part A: Conflicting Multi-Attribute Agents (`N = 5`, `country` vs. `language`)
| Signature Mode | Route: Direct Country | Route: Conflict Lang | Route: Unseen 0-Shot MH | E2E (C / L / MH, 16-step write) |
| :--- | :---: | :---: | :---: | :---: |
| `delta` (`h_last - h_entity`) | `5/5 (100%)` | `5/5 (100%)` | `5/5 (100%)` | `4/5`, `5/5`, `3/5` |
| `last` (`h_last`) | `5/5 (100%)` | `5/5 (100%)` | `5/5 (100%)` | `4/5`, `5/5`, `3/5` |

## Part B: MQuAKE-CF (`N = 50`, reusing 48-step memory, T4 Oracle = 80.0%)
| Benchmark Setting | Mode | Route Acc | E2E 0-Shot MH |
| :--- | :---: | :---: | :---: |
| 36-Way Entity-Disjoint Global Prototypes | `delta` | `12/50 (24.0%)` | `7/50 (14.0%)` |
| 36-Way Entity-Disjoint Global Prototypes | `last` | `12/50 (24.0%)` | `10/50 (20.0%)` |
| Per-Entity 3-Way Slot (write templates vs. 2 global distractors) | `delta` | `50/50 (100.0%)` | `40/50 (80.0%)` |
| Per-Entity 3-Way Slot (write templates vs. 2 global distractors) | `last` | `0/50 (0.0%)` | `0/50 (0.0%)` |

## Honest Diagnostic Takeaway
- **Strength:** Within-entity multi-attribute disambiguation (`country` vs. `language` on identical entities) achieves **100% routing accuracy** even on unseen multi-hop phrasings without any external embedder or P-code list.
- **Limitation:** For open 36-way entity-disjoint relation classification on complex multi-hop prompts, raw Layer-12 final-token representations shift toward the outer (Hop-2) question, yielding only **24.0%** routing accuracy—substantially below our v2.0 Hop-1 Clause Isolation + `bge-small` router (**60.0%** routing / **48.0%** E2E MH).
- **Methodological note:** On the per-entity 3-way test, `delta` reaches 100% while `last` drops to 0% because `last` is sensitive to prompt-format mismatch (`cloze` vs. `Q:/A:`), whereas `delta` also retains entity-specific residual alignment.
