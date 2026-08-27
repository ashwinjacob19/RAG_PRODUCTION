# Evaluation Methodology

System under test: the current full pipeline —
`HybridRetriever` (BM25 + dense, RRF-fused) → `DocumentReranker` (cross-encoder)
→ `GroundedGenerator` (Llama 3.1 8B via Groq) → `CitationVerifier`.

No file under `src/` is modified by this framework. All code here lives under `eval/`.

## Corpus preparation

`eval/bootstrap_corpus.py` ingests `sample_data/Policy-Document.md` and
`data/uploaded_files/attention-is-all-you-need.pdf` into a **separate**
evaluation index (`eval/eval_index/`), using the exact same ingestion
classes and routing logic as `src/main.py`'s `POST /v1/ingest` (structure-aware
markdown chunking for `.md`, fixed-size sliding window otherwise; real
deduplication at cosine > 0.95). This never touches `data/chroma_db` or
`data/sparse_index.pkl`.

## Retrieval ground truth

`eval/build_gold_labels.py` proposes `gold_chunk_ids` for the 50 existing
golden questions via lexical (Jaccard) overlap between each question's
`reference_answer` and every chunk's text. Every record is written with
`mapping_confidence: "proposed"` or `"ambiguous"` (below a 0.25 overlap
threshold) — **none are treated as ground truth until manually reviewed**
and the file is re-saved with `mapping_confidence: "verified"`.
`eval/run_evaluation.py` warns loudly if it finds any label that isn't
`"verified"` and still runs, but retrieval metrics from an unreviewed run
should be treated as provisional.

## Metrics

**Retrieval**
- `Recall@5` / `Recall@10`: fraction of questions where at least one
  `gold_chunk_id` is present in the top-5 (post-rerank) / top-10 (pre-rerank,
  post-RRF) retrieved chunk IDs.
- `Precision@5`: fraction of the top-5 retrieved chunks that are gold
  chunks, averaged across questions.

**Generation** (LLM-judge, `llama-3.3-70b-versatile` via Groq, `temperature=0.0`, JSON mode)
- `Faithfulness`: is every claim in the generated answer supported by the
  context blocks the system actually used? Prompt copied verbatim from
  `src/evaluation/metrics_runner.py`'s `calculate_faithfulness()`.
- `Answer Relevancy`: does the answer directly address the query? Prompt
  copied verbatim from `calculate_answer_relevancy()`.
- `Answer Correctness` (new): does the generated answer match the factual
  content of the question's `reference_answer`? The reference answer is
  always the pre-existing value from `gold_labels.json`, sourced from the
  golden dataset before generation — **never the generated answer being scored.**

**Citations — two separate, non-conflated metrics**
- `citation_index_validity_rate`: reuses `CitationVerifier.verify_citations()`
  unmodified — checks only that every `[n]` in the answer points to an
  in-bounds, non-empty context block. This is **not** a correctness measure
  and is never referred to as "citation correctness" anywhere in this framework.
- `citation_support_rate`: **LLM-as-a-judge at the claim/sentence level**
  (`eval/citation_support.py`). For every sentence carrying a citation, the
  cited context block and the claim (citation marker stripped) are given to
  the judge (`llama-3.3-70b-versatile`, `temperature=0.0`, JSON mode), which
  returns `{"supported": true|false, "reason": "..."}`. A sentence with
  multiple citations counts as supported only if every cited block supports
  it. `citation_support_rate` = supported cited sentences ÷ total cited
  sentences, computed at the **sentence** level, not the question level, so
  the number is auditable against `claim_results` in the raw output.
  Out-of-bounds citations are scored `supported: false` by definition (no
  context exists to check against), independent of whatever
  `citation_index_validity` reports for the same case — the two metrics are
  computed independently and may disagree.

**Latency** (`time.perf_counter()`, evaluation code only)
- Retrieval (`HybridRetriever.retrieve()`), rerank (`DocumentReranker.rerank()`),
  generation (`GroundedGenerator.generate_answer()`), and end-to-end, each
  reported as mean / median / p95 / min / max over all questions. Judge calls
  and index/model load time are excluded from these numbers.

## Reused vs. new evaluation code

- Reused verbatim: judge prompts for faithfulness and relevancy, the
  "force JSON, default to 0.0, record the error" failure pattern, the
  golden 50-question dataset itself (read directly out of
  `src/evaluation/metrics_runner.py`, never retyped).
- Not reused: `RAGMetricsRunner.run_batch_evaluation()` (has a `config`
  `NameError` bug outside its own `__main__` context — worked around by
  reimplementing the loop in `eval/run_evaluation.py` with its own
  top-level `from src.config import config`; `metrics_runner.py` itself is
  never imported or modified).

## Reproducibility

Every run writes `config.json` (via `eval/config_snapshot.py`), reading
live values from `AppConfig` and from the actual default arguments in
`HybridRetriever.retrieve()` / `ChunkDeduplicator.deduplicate()` — nothing
is hand-typed, so the snapshot cannot silently drift from what actually ran.
Required: `GROQ_API_KEY` env var, network access to `huggingface.co`
(embedding + reranker model downloads) and `api.groq.com` (generation +
judge calls).

## Known limitations

- Retrieval gold labels are derived from lexical overlap and require manual
  review before being trustworthy; unreviewed labels are flagged, not hidden.
- The corpus is small (one 51-chunk policy document + one 34-chunk paper) —
  metrics here characterize this specific evaluation set, not the system's
  behavior on larger, more heterogeneous document collections.
- Citation support judgments are only as reliable as the judge model itself;
  `reason` fields are recorded per claim specifically so a human can audit
  disagreements rather than trusting the aggregate rate blindly.
- Groq does not guarantee bit-exact determinism across calls even at
  `temperature=0.0`; repeated runs should be expected to vary slightly.
