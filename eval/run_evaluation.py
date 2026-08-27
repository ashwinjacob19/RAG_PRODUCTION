"""
eval/run_evaluation.py

Main evaluation runner for the CURRENT FULL PIPELINE:
  HybridRetriever (BM25 + dense + RRF) -> DocumentReranker (cross-encoder)
  -> GroundedGenerator (generation model per eval/eval_config.py) -> CitationVerifier

NOTE ON GENERATION/JUDGE MODEL: this run uses eval/eval_config.py's model
override (openai/gpt-oss-20b as of this run), NOT the production default
llama-3.1-8b-instant, because the available GROQ_API_KEY does not have
access to the production model. See eval/eval_config.py for the full
rationale. This is recorded in every run's config.json.

No production code under src/ is modified or monkey-patched. Every class
used here is imported and called exactly as production does.

WHY THIS SCRIPT EXISTS INSTEAD OF REUSING RAGMetricsRunner.run_batch_evaluation():
That method references a bare `config` name that is never imported at
module or method scope in src/evaluation/metrics_runner.py -- it only works
by accident when that file is run as __main__, because the import happens
later in that same script, before the method is CALLED (not before it's
DEFINED). Calling RAGMetricsRunner().run_batch_evaluation(...) from any
other context raises NameError. Rather than patch src/evaluation/
metrics_runner.py (out of scope per your instructions), this script
reimplements the loop with its own top-level `from src.config import
config`, and reuses metrics_runner.py's judge PROMPTS verbatim (copied
below, unchanged) via its own judge-calling helper. metrics_runner.py
itself is never imported or executed by this script.

Optional dense-only baseline: NOT run by this script. Per the approved
design, the baseline is deferred for this first pass. See
eval/baseline_dense_only.py (not created in this pass) if/when you want it.

Run:
    export GROQ_API_KEY="gsk_..."
    python eval/bootstrap_corpus.py          # once
    python eval/build_gold_labels.py         # once, then manually review
    python eval/run_evaluation.py            # this script
"""
import os
import sys
import json
import time
import statistics
from typing import List, Dict, Any

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from groq import Groq

from src.config import config
from src.indexing.sparse import SparseBM25Index
from src.indexing.dense import DenseVectorIndex
from src.indexing.hybrid_retriever import HybridRetriever
from src.reranking.cross_encoder import DocumentReranker
from src.generation.generator import GroundedGenerator
from src.generation.verifier import CitationVerifier

from eval.citation_support import evaluate_citation_support
from eval.config_snapshot import write_config_snapshot
from eval import eval_config
from eval.validate_and_remap_gold_labels import ensure_gold_labels_current, DEFAULT_MASTER

EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
EVAL_INDEX_DIR = os.path.join(EVAL_DIR, "eval_index")
SPARSE_PATH = os.path.join(EVAL_INDEX_DIR, "sparse_index_eval.pkl")
CHROMA_DIR = os.path.join(EVAL_INDEX_DIR, "chroma_db_eval")
GOLD_LABELS_PATH = os.path.join(EVAL_DIR, "gold_labels.json")

RUN_TIMESTAMP = time.strftime("%Y%m%d-%H%M%S")
RUN_DIR = os.path.join(EVAL_DIR, f"eval_run_{RUN_TIMESTAMP}")

K_FINAL = config.RERANK_TOP_N     # 5 -- context size actually given to the LLM
K_RETRIEVAL = config.RETRIEVAL_TOP_K  # 10 -- pre-rerank candidate pool

# Model selection: see eval/eval_config.py for the full override rationale.
# These are NOT config.JUDGE_MODEL_NAME / config.GENERATION_MODEL_NAME
# (the production defaults) for this run -- the available GROQ_API_KEY does
# not have access to those models. Both roles use eval_config's override,
# recorded in every run's config.json alongside the production defaults.
JUDGE_MODEL = eval_config.EVAL_JUDGE_MODEL
GENERATION_MODEL = eval_config.EVAL_GENERATION_MODEL


# ---------------------------------------------------------------------------
# Judge prompts -- copied VERBATIM from src/evaluation/metrics_runner.py's
# calculate_faithfulness() / calculate_answer_relevancy(), unchanged.
# metrics_runner.py itself is not imported; these are duplicated here so
# this script has no runtime dependency on the buggy run_batch_evaluation
# method or its module-level state.
# ---------------------------------------------------------------------------
def _execute_judge_pass(judge_client, prompt: str) -> Dict[str, Any]:
    """Same pattern as RAGMetricsRunner._execute_judge_pass: force JSON,
    parse, return {"score": 0.0} + judge_error on any failure so a failure
    is distinguishable from a genuinely low score in the raw results."""
    try:
        completion = judge_client.chat.completions.create(
            model=JUDGE_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            response_format={"type": "json_object"},
        )
        data = json.loads(completion.choices[0].message.content)
        return {"score": float(data.get("score", 0.0))}
    except Exception as e:
        return {"score": 0.0, "judge_error": str(e)}


def judge_faithfulness(judge_client, answer: str, contexts: List[str]) -> Dict[str, Any]:
    joined_context = "\n".join(contexts)
    prompt = (
        f"You are an expert AI Auditor. Rate the FAITHFULNESS of the Answer based strictly on the Context.\n"
        f"Check if every claim in the answer is completely supported by the context. Ignore external knowledge.\n\n"
        f"Context:\n{joined_context}\n\n"
        f"Answer:\n{answer}\n\n"
        f"Return JSON format exactly: {{ 'score': float }} where score is between 0.0 (hallucinated) and 1.0 (perfectly grounded)."
    )
    return _execute_judge_pass(judge_client, prompt)


def judge_answer_relevancy(judge_client, query: str, answer: str) -> Dict[str, Any]:
    prompt = (
        f"You are an expert AI Auditor. Rate the ANSWER RELEVANCY of the generated text to the User Query.\n"
        f"Check if the answer is direct, clear, and addresses the prompt without filler.\n\n"
        f"Query:\n{query}\n\n"
        f"Answer:\n{answer}\n\n"
        f"Return JSON format exactly: {{ 'score': float }} where score is between 0.0 (irrelevant) and 1.0 (highly explicit)."
    )
    return _execute_judge_pass(judge_client, prompt)


# ---------------------------------------------------------------------------
# Answer correctness -- NEW judge call (not in metrics_runner.py). Reference
# answer always comes from gold_labels.json's pre-existing reference_answer
# field, sourced from the golden dataset before any generation happens.
# The generated answer is NEVER written back into that field and NEVER used
# as its own reference.
# ---------------------------------------------------------------------------
def judge_answer_correctness(judge_client, generated_answer: str, reference_answer: str) -> Dict[str, Any]:
    prompt = (
        "You are an expert AI Auditor. Compare the Generated Answer to the Reference Answer.\n"
        "Rate ANSWER CORRECTNESS: does the generated answer convey the same factual content as the "
        "reference? Wording may differ; only penalize factual mismatches, omissions of the key fact, "
        "or contradictions.\n\n"
        f"Reference Answer:\n{reference_answer}\n\n"
        f"Generated Answer:\n{generated_answer}\n\n"
        'Return JSON format exactly: { "score": float } where score is between 0.0 (wrong/contradicts) '
        "and 1.0 (fully correct)."
    )
    return _execute_judge_pass(judge_client, prompt)


# ---------------------------------------------------------------------------
# Pipeline wrapper -- calls existing classes exactly as src/main.py does for
# POST /v1/ask, with perf_counter timing added around each stage. No stage's
# internal logic is touched.
# ---------------------------------------------------------------------------
def run_full_pipeline(retriever: HybridRetriever, reranker: DocumentReranker,
                       generator: GroundedGenerator, query: str) -> Dict[str, Any]:
    t0 = time.perf_counter()
    hybrid_candidates = retriever.retrieve(query, top_k=K_RETRIEVAL)
    t1 = time.perf_counter()

    elite_chunks = reranker.rerank(query, hybrid_candidates, top_n=K_FINAL)
    t2 = time.perf_counter()

    llm_output = generator.generate_answer(query, elite_chunks)
    t3 = time.perf_counter()

    verification = CitationVerifier.verify_citations(llm_output.get("answer", ""), elite_chunks)

    return {
        "answer": llm_output.get("answer", ""),
        "is_context_sufficient": llm_output.get("is_context_sufficient"),
        "elite_chunks": elite_chunks,
        "citation_index_validity": verification,  # explicitly NOT called "citation_correctness"
        "retrieval_latency_ms": (t1 - t0) * 1000,
        "rerank_latency_ms": (t2 - t1) * 1000,
        "generation_latency_ms": (t3 - t2) * 1000,
        "end_to_end_latency_ms": (t3 - t0) * 1000,
    }


def load_indices():
    sparse = SparseBM25Index(storage_path=SPARSE_PATH)
    sparse.load_index()
    if not sparse.indexed_chunks:
        print(f"[FATAL] No chunks found at {SPARSE_PATH}. Run eval/bootstrap_corpus.py first.")
        sys.exit(1)

    dense = DenseVectorIndex(collection_name="internal_docs_eval")
    import chromadb
    dense.client = chromadb.PersistentClient(path=CHROMA_DIR)
    dense.collection = dense.client.get_or_create_collection(
        name="internal_docs_eval", embedding_function=dense.embedding_fn,
        metadata={"hnsw:space": "cosine"},
    )
    return sparse, dense


def load_gold_labels():
    if not os.path.exists(GOLD_LABELS_PATH):
        print(f"[FATAL] {GOLD_LABELS_PATH} not found. Run eval/build_gold_labels.py "
              "and complete manual review first.")
        sys.exit(1)
    labels = json.load(open(GOLD_LABELS_PATH))
    # Since eval/gold_labels.json is now regenerated by
    # ensure_gold_labels_current() (see main(), called before this function),
    # every record here is guaranteed mapping_confidence=="verified" -- that
    # step fails closed otherwise. This check is kept anyway as defense in
    # depth (e.g. if someone hand-edits gold_labels.json between the remap
    # step and this read) and now ABORTS rather than warns, since a
    # non-verified record at this point indicates something bypassed the
    # remap step entirely.
    unreviewed = [l for l in labels if l["mapping_confidence"] not in ("verified",)]
    if unreviewed:
        print(f"[FATAL] {len(unreviewed)}/{len(labels)} gold labels are not marked 'verified': "
              f"{[l['question_id'] for l in unreviewed]}. This should be impossible if "
              "eval/validate_and_remap_gold_labels.py ran successfully -- refusing to proceed.")
        sys.exit(1)
    return labels


def verify_gold_ids_against_loaded_index(gold_labels, sparse: SparseBM25Index) -> None:
    """Defense-in-depth check, independent of the remap step's own success
    reporting: confirms every gold_chunk_id referenced in gold_labels.json
    actually exists among the chunks the LOADED sparse index holds in
    memory. This is the exact same class of check that would have caught
    the original 0% Recall@K bug immediately, rather than only after a full
    50-question run. Fails closed with a specific list of offending
    question_ids and chunk_ids if anything is missing."""
    loaded_ids = {c.id for c in sparse.indexed_chunks}
    missing = []
    for item in gold_labels:
        for cid in item["gold_chunk_ids"]:
            if cid not in loaded_ids:
                missing.append((item["question_id"], cid))
    if missing:
        print(f"[FATAL] {len(missing)} gold_chunk_id(s) referenced in {GOLD_LABELS_PATH} do NOT "
              f"exist in the currently loaded evaluation index ({SPARSE_PATH}):")
        for qid, cid in missing:
            print(f"    {qid}: {cid}")
        print("This means gold_labels.json is stale relative to the current index. "
              "Run eval/validate_and_remap_gold_labels.py (or re-run eval/bootstrap_corpus.py "
              "then the remap step) before retrying. Refusing to proceed.")
        sys.exit(1)


def lat_stats(values: List[float]) -> Dict[str, float]:
    if not values:
        return {}
    s = sorted(values)
    n = len(s)
    return {
        "mean": round(statistics.mean(s), 3),
        "median": round(statistics.median(s), 3),
        "p95": round(s[int(0.95 * (n - 1))], 3),
        "min": round(s[0], 3),
        "max": round(s[-1], 3),
    }


def main():
    config.validate_environment()  # raises if GROQ_API_KEY missing -- unmodified check

    # Auto-invoke the fail-closed remap step: regenerates eval/gold_labels.json
    # from the frozen eval/gold_labels_master.json against whatever chunk IDs
    # the CURRENT eval/eval_index/chunk_manifest.json actually has. Aborts
    # (sys.exit(1)) if any of the 50 gold chunk references doesn't resolve to
    # exactly one current chunk -- no partial/stale state is ever used past
    # this point. Running eval/validate_and_remap_gold_labels.py by hand
    # first (per the recommended execution sequence) is still supported and
    # produces identical output; this call just makes it happen automatically
    # too, so a skipped manual step can never silently reproduce the original
    # 0% Recall@K bug.
    if not os.path.exists(DEFAULT_MASTER):
        print(f"[FATAL] {DEFAULT_MASTER} not found. Run eval/build_gold_labels_master.py "
              "once (after manual verification) before running the evaluation.")
        sys.exit(1)
    print("Validating and remapping gold labels against the current evaluation manifest...")
    ensure_gold_labels_current()
    print()

    os.makedirs(RUN_DIR, exist_ok=True)
    write_config_snapshot(
        os.path.join(RUN_DIR, "config.json"),
        judge_model=JUDGE_MODEL,
        generation_model=GENERATION_MODEL,
    )

    sparse, dense = load_indices()
    retriever = HybridRetriever(sparse, dense)
    reranker = DocumentReranker()
    # GroundedGenerator's model_name parameter already exists in src/generation/
    # generator.py for exactly this purpose (default = config.GENERATION_MODEL_NAME).
    # Supplying GENERATION_MODEL here overrides it for this evaluation run without
    # touching src/ or changing the class's behavior/logic.
    generator = GroundedGenerator(model_name=GENERATION_MODEL)
    judge_client = Groq(api_key=config.GROQ_API_KEY)

    gold_labels = load_gold_labels()
    # Defense-in-depth: independently confirm every gold_chunk_id actually
    # exists in the sparse index just loaded into memory, regardless of what
    # ensure_gold_labels_current() already reported. Catches any mismatch a
    # tampered/skipped remap step would otherwise let through silently.
    verify_gold_ids_against_loaded_index(gold_labels, sparse)
    print(f"Verified: all {sum(len(g['gold_chunk_ids']) for g in gold_labels)} gold chunk "
          f"references exist in the loaded evaluation index.\n")
    # Persist the exact gold_labels.json used for this run into the run
    # directory, so a run's results are always traceable to the exact
    # label file that produced them, even if gold_labels.json is edited later.
    with open(os.path.join(RUN_DIR, "gold_labels_used.json"), "w") as f:
        json.dump(gold_labels, f, indent=2)

    raw_results = []
    for i, item in enumerate(gold_labels, start=1):
        query = item["query"]
        print(f"[{i}/{len(gold_labels)}] {query[:70]}")

        out = run_full_pipeline(retriever, reranker, generator, query)
        retrieved_ids_top5 = [c["chunk"].id for c in out["elite_chunks"]]
        # Pre-rerank candidate IDs for the top-10 recall check -- retrieved
        # via a second, explicit call to retriever.retrieve at K_RETRIEVAL,
        # matching what run_full_pipeline already computed internally
        # (kept as a separate call here for clarity/auditability, at the
        # cost of one duplicate retrieval call per question).
        hybrid_candidates_10 = retriever.retrieve(query, top_k=K_RETRIEVAL)
        retrieved_ids_top10 = [c["chunk"].id for c in hybrid_candidates_10]

        gold_ids = set(item["gold_chunk_ids"])
        hit_at_5 = bool(gold_ids & set(retrieved_ids_top5))
        hit_at_10 = bool(gold_ids & set(retrieved_ids_top10))
        precision_at_5 = len(gold_ids & set(retrieved_ids_top5)) / max(len(retrieved_ids_top5), 1)

        contexts = [c["chunk"].page_content for c in out["elite_chunks"]]
        faithfulness = judge_faithfulness(judge_client, out["answer"], contexts)
        relevancy = judge_answer_relevancy(judge_client, query, out["answer"])
        correctness = judge_answer_correctness(judge_client, out["answer"], item["reference_answer"])

        citation_support = evaluate_citation_support(
            judge_client, JUDGE_MODEL, out["answer"], out["elite_chunks"]
        )

        raw_results.append({
            "question_id": item["question_id"],
            "query": query,
            "gold_chunk_ids": item["gold_chunk_ids"],
            "mapping_confidence": item["mapping_confidence"],
            "generated_answer": out["answer"],
            "is_context_sufficient": out["is_context_sufficient"],
            "retrieved_chunk_ids_top5": retrieved_ids_top5,
            "retrieved_chunk_ids_top10": retrieved_ids_top10,
            "hit@5": hit_at_5,
            "hit@10": hit_at_10,
            "precision@5": round(precision_at_5, 4),
            "faithfulness": faithfulness["score"],
            "faithfulness_judge_error": faithfulness.get("judge_error"),
            "answer_relevancy": relevancy["score"],
            "answer_relevancy_judge_error": relevancy.get("judge_error"),
            "answer_correctness": correctness["score"],
            "answer_correctness_judge_error": correctness.get("judge_error"),
            "citation_index_validity": out["citation_index_validity"],
            "citation_support": citation_support,
            "retrieval_latency_ms": round(out["retrieval_latency_ms"], 3),
            "rerank_latency_ms": round(out["rerank_latency_ms"], 3),
            "generation_latency_ms": round(out["generation_latency_ms"], 3),
            "end_to_end_latency_ms": round(out["end_to_end_latency_ms"], 3),
        })
        time.sleep(2)  # Groq free-tier rate-limit cooldown, same value used elsewhere in this repo

    # ---- Aggregate ----
    n = len(raw_results)

    def mean_excluding_errors(rows, score_key, error_key):
        vals = [r[score_key] for r in rows if not r.get(error_key)]
        return {
            "mean": round(sum(vals) / len(vals), 4) if vals else None,
            "n_included": len(vals),
            "n_judge_errors_excluded": n - len(vals),
        }

    total_cited_sentences = sum(r["citation_support"]["n_cited_sentences"] for r in raw_results)
    total_supported_sentences = sum(r["citation_support"]["n_supported_sentences"] for r in raw_results)
    total_citation_judge_errors = sum(r["citation_support"]["n_judge_errors"] for r in raw_results)

    aggregate = {
        "n_questions": n,
        "recall@5": round(sum(1 for r in raw_results if r["hit@5"]) / n, 4),
        "recall@10": round(sum(1 for r in raw_results if r["hit@10"]) / n, 4),
        "mean_precision@5": round(sum(r["precision@5"] for r in raw_results) / n, 4),
        "faithfulness": mean_excluding_errors(raw_results, "faithfulness", "faithfulness_judge_error"),
        "answer_relevancy": mean_excluding_errors(raw_results, "answer_relevancy", "answer_relevancy_judge_error"),
        "answer_correctness": mean_excluding_errors(raw_results, "answer_correctness", "answer_correctness_judge_error"),
        "citation_index_validity_rate": round(
            sum(1 for r in raw_results if r["citation_index_validity"]["is_valid"]) / n, 4
        ),
        "citation_support_rate": (
            round(total_supported_sentences / total_cited_sentences, 4) if total_cited_sentences else None
        ),
        "citation_support_n_cited_sentences": total_cited_sentences,
        "citation_support_n_judge_errors": total_citation_judge_errors,
        "latency_ms": {
            "retrieval": lat_stats([r["retrieval_latency_ms"] for r in raw_results]),
            "rerank": lat_stats([r["rerank_latency_ms"] for r in raw_results]),
            "generation": lat_stats([r["generation_latency_ms"] for r in raw_results]),
            "end_to_end": lat_stats([r["end_to_end_latency_ms"] for r in raw_results]),
        },
    }

    with open(os.path.join(RUN_DIR, "raw_results.json"), "w") as f:
        json.dump(raw_results, f, indent=2)
    with open(os.path.join(RUN_DIR, "aggregate_metrics.json"), "w") as f:
        json.dump(aggregate, f, indent=2)

    write_comparison_table(aggregate, os.path.join(RUN_DIR, "comparison_table.md"))

    print(f"\n================ AGGREGATE METRICS ================")
    print(json.dumps(aggregate, indent=2))
    print(f"\nRun outputs written to {RUN_DIR}/")


def write_comparison_table(aggregate: Dict[str, Any], path: str):
    """Single-system table for this pass (Final pipeline only). Structured
    so a 'Baseline' column can be added later without changing this
    function's shape -- see eval design doc §3 (optional baseline)."""
    lines = [
        "# Evaluation results -- current full pipeline",
        "",
        "System: Hybrid (BM25 + dense) + RRF -> Cross-encoder rerank -> Llama 3.1 8B -> Citation verification",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Recall@5 | {aggregate['recall@5']} |",
        f"| Recall@10 | {aggregate['recall@10']} |",
        f"| Mean Precision@5 | {aggregate['mean_precision@5']} |",
        f"| Faithfulness (mean) | {aggregate['faithfulness']['mean']} (n={aggregate['faithfulness']['n_included']}, "
        f"{aggregate['faithfulness']['n_judge_errors_excluded']} judge errors excluded) |",
        f"| Answer Relevancy (mean) | {aggregate['answer_relevancy']['mean']} (n={aggregate['answer_relevancy']['n_included']}, "
        f"{aggregate['answer_relevancy']['n_judge_errors_excluded']} judge errors excluded) |",
        f"| Answer Correctness (mean) | {aggregate['answer_correctness']['mean']} (n={aggregate['answer_correctness']['n_included']}, "
        f"{aggregate['answer_correctness']['n_judge_errors_excluded']} judge errors excluded) |",
        f"| Citation Index Validity rate | {aggregate['citation_index_validity_rate']} |",
        f"| Citation Support rate | {aggregate['citation_support_rate']} "
        f"(n={aggregate['citation_support_n_cited_sentences']} cited sentences, "
        f"{aggregate['citation_support_n_judge_errors']} judge errors) |",
        f"| Retrieval latency (ms) | mean {aggregate['latency_ms']['retrieval'].get('mean')}, "
        f"median {aggregate['latency_ms']['retrieval'].get('median')}, "
        f"p95 {aggregate['latency_ms']['retrieval'].get('p95')} |",
        f"| Rerank latency (ms) | mean {aggregate['latency_ms']['rerank'].get('mean')}, "
        f"median {aggregate['latency_ms']['rerank'].get('median')}, "
        f"p95 {aggregate['latency_ms']['rerank'].get('p95')} |",
        f"| Generation latency (ms) | mean {aggregate['latency_ms']['generation'].get('mean')}, "
        f"median {aggregate['latency_ms']['generation'].get('median')}, "
        f"p95 {aggregate['latency_ms']['generation'].get('p95')} |",
        f"| End-to-end latency (ms) | mean {aggregate['latency_ms']['end_to_end'].get('mean')}, "
        f"median {aggregate['latency_ms']['end_to_end'].get('median')}, "
        f"p95 {aggregate['latency_ms']['end_to_end'].get('p95')} |",
        "",
        "Note: Citation Index Validity and Citation Support are two separate metrics "
        "(see METHODOLOGY.md) -- Index Validity is not a correctness measure.",
    ]
    with open(path, "w") as f:
        f.write("\n".join(lines))


if __name__ == "__main__":
    main()
