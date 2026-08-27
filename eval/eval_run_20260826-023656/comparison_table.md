# Evaluation results -- current full pipeline

System: Hybrid (BM25 + dense) + RRF -> Cross-encoder rerank -> Llama 3.1 8B -> Citation verification

| Metric | Value |
|---|---|
| Recall@5 | 0.96 |
| Recall@10 | 0.96 |
| Mean Precision@5 | 0.192 |
| Faithfulness (mean) | 0.9667 (n=12, 38 judge errors excluded) |
| Answer Relevancy (mean) | 0.9 (n=13, 37 judge errors excluded) |
| Answer Correctness (mean) | 0.7583 (n=12, 38 judge errors excluded) |
| Citation Index Validity rate | 1.0 |
| Citation Support rate | 0.7647 (n=17 cited sentences, 1 judge errors) |
| Retrieval latency (ms) | mean 43.232, median 38.427, p95 70.126 |
| Rerank latency (ms) | mean 147.545, median 206.639, p95 297.726 |
| Generation latency (ms) | mean 2362.367, median 120.239, p95 7307.06 |
| End-to-end latency (ms) | mean 2553.144, median 368.014, p95 7566.867 |

Note: Citation Index Validity and Citation Support are two separate metrics (see METHODOLOGY.md) -- Index Validity is not a correctness measure.