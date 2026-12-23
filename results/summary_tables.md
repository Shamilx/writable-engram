# Experimental Results Summary

## 1. Synthetic Associative Recall (`exp1_synthetic_poc.py`, CPU 6.7s)
| Method | Old Acc | New Acc | Forgetting | Collision |
| :--- | :---: | :---: | :---: | :---: |
| Base Model | 100.0% | 0.0% | - | - |
| Standard Fine-Tune | 3.5% | 100.0% | +96.5% | N/A |
| Writable Engram | 100.0% | 30.0% | +0.0% | 1.00% |

## 2. Synthetic Zero-Shot Multi-Hop (`exp2_synthetic_multihop.py`, CPU 12.6s)
| Method | Old Dir | Old Hop | New Dir | New 0-Shot Hop | Collision |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Base Model | 100.0% | 100.0% | 2.0% | 4.0% | - |
| Standard Fine-Tune | 22.2% | 16.8% | 54.0% | 6.0% | N/A |
| Writable Engram | 100.0% | 100.0% | 100.0% | 88.0% | 0.00% |

## 3. Frozen Qwen2.5 Ablation (`exp3` 0.5B CPU -> `exp4` 3B RTX 4070)
| Variant | Layer | Dir Seen | Dir Unseen | Conflict Lang | 0-Shot Multi-Hop | Old Retention |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Frozen Base (`0.5B`) | - | 0/5 | 0/5 | 0/5 | 0/5 | 4/5 |
| v1 (`0.5B`) | 4/24 | 5/5 | 5/5 | - | 1/5 | 4/5 |
| v2 (`0.5B`) | 1/24 | 5/5 | 5/5 | - | 1/5 | 4/5 |
| v3 (`0.5B`) | 3/24 | 5/5 | 1/5 | 5/5 | 2/5 | 4/5 |
| **Exp 4 (`3B`)** | **12/36** | **5/5** | 3/5 | **5/5** | **5/5 (100%)** | **5/5 (100%)** |

## 4. MQuAKE-CF-3k (`exp5_qwen3b_mquake.py`, N=50)
See [`exp5_qwen3b_mquake50_summary.md`](exp5_qwen3b_mquake50_summary.md).
