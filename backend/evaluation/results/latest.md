| Strategy | Recall@5 | Hit@5 | MRR | Citation verification | Answer accuracy | Unanswerable abstention | False abstention | Mean latency | p95 latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BM25 only | 1.000 | 1.000 | 0.981 | 100.0% | 97.5% | 100.0% | 0.0% | 5 ms | 7 ms |
| Dense only | 1.000 | 1.000 | 0.940 | 100.0% | 97.5% | 100.0% | 0.0% | 11 ms | 13 ms |
| Hybrid + RRF | 1.000 | 1.000 | 0.988 | 100.0% | 100.0% | 100.0% | 0.0% | 13 ms | 17 ms |
| Hybrid + RRF + rerank | 1.000 | 1.000 | 1.000 | 100.0% | 100.0% | 100.0% | 0.0% | 149 ms | 170 ms |

Dataset: 48 questions over the synthetic public corpus. Answer mode: extractive (no LLM; evaluation is reproducible offline). Embeddings: BAAI/bge-small-en-v1.5.
