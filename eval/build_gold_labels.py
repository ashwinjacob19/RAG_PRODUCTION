"""
eval/build_gold_labels.py

Step 2 of the approved evaluation design: a MECHANICAL candidate-matching
pass that proposes gold_chunk_ids for each of the 50 existing golden
questions (from src/evaluation/metrics_runner.py). This does NOT produce
final ground truth by itself -- every record is written with
mapping_confidence="proposed" and MUST be manually reviewed (step 3) before
being treated as ground truth for evaluation.

Method (documented, deterministic, no LLM call):
  1. Load eval/eval_index/chunk_manifest.json (produced by bootstrap_corpus.py).
  2. For each question's existing `reference_answer`, compute token-level
     Jaccard overlap against every Policy-Document.md chunk's text.
  3. Record the top-2 candidates and their scores. The top-1 becomes the
     proposed gold_chunk_ids entry; the runner-up is kept for the reviewer
     to see, in case the top-1 is wrong.
  4. Anything scoring below LOW_CONFIDENCE_THRESHOLD is marked
     mapping_confidence="ambiguous" instead of "proposed", to flag it for
     extra scrutiny during manual review rather than silently trusting a
     weak match.

This script does not modify src/. It only reads the manifest produced by
bootstrap_corpus.py and the golden_dataset literal from
src/evaluation/metrics_runner.py (read as text and parsed, not imported --
importing that module's __main__ block is avoided entirely; see run_evaluation.py
docstring for why the module isn't imported for its runner logic).

Output: eval/gold_labels.json (mapping_confidence="proposed"/"ambiguous" until
        you review and re-save as "verified"/"ambiguous"-resolved).

Run:
    python eval/build_gold_labels.py
"""
import os
import re
import json

EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(EVAL_DIR)
MANIFEST_PATH = os.path.join(EVAL_DIR, "eval_index", "chunk_manifest.json")
OUTPUT_PATH = os.path.join(EVAL_DIR, "gold_labels.json")

LOW_CONFIDENCE_THRESHOLD = 0.25


def normalize_tokens(text: str) -> set:
    text = text.lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return set(t for t in text.split() if len(t) > 2)


def jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def load_golden_dataset():
    """Reads the golden_dataset list literal directly out of
    src/evaluation/metrics_runner.py as text and exec()'s just that literal
    in an isolated namespace -- this avoids importing the module (which
    would require its __main__ guard's dependencies) while still reusing
    the exact existing data, verbatim, with zero transcription risk."""
    src_path = os.path.join(PROJECT_ROOT, "src", "evaluation", "metrics_runner.py")
    text = open(src_path).read()
    start = text.index("golden_dataset = [")
    end = text.index("]\n\n    print(f\"Running automated batch")
    literal = text[start:end + 1]
    ns = {}
    exec(literal, ns)
    return ns["golden_dataset"]


def main():
    if not os.path.exists(MANIFEST_PATH):
        print(f"[FATAL] {MANIFEST_PATH} not found. Run eval/bootstrap_corpus.py first.")
        return

    manifest = json.load(open(MANIFEST_PATH))
    policy_chunks = [c for c in manifest if "Policy-Document.md" in c["source_path"]]
    if not policy_chunks:
        print("[FATAL] No Policy-Document.md chunks found in manifest. "
              "Did bootstrap_corpus.py run successfully?")
        return

    for c in policy_chunks:
        c["_tokens"] = normalize_tokens(c["page_content"])

    golden_dataset = load_golden_dataset()
    print(f"Loaded {len(golden_dataset)} existing golden questions.")

    records = []
    for i, item in enumerate(golden_dataset, start=1):
        gt_tokens = normalize_tokens(item["ground_truth"])
        scored = sorted(
            ((jaccard(gt_tokens, c["_tokens"]), c["chunk_id"], c["header"]) for c in policy_chunks),
            reverse=True,
        )
        top_score, top_id, top_header = scored[0]
        runner_up = scored[1] if len(scored) > 1 else None

        confidence = "proposed" if top_score >= LOW_CONFIDENCE_THRESHOLD else "ambiguous"

        records.append({
            "question_id": f"pd-{i:03d}",
            "query": item["query"],
            "reference_answer": item["ground_truth"],
            "gold_chunk_ids": [top_id],
            "question_type": "single_document_factual",  # placeholder; refine during manual review
            "mapping_confidence": confidence,
            "mapping_method": "lexical_overlap_candidate",
            "match_score": round(top_score, 3),
            "runner_up_chunk_id": runner_up[1] if runner_up else None,
            "runner_up_score": round(runner_up[0], 3) if runner_up else None,
            "runner_up_header": runner_up[2] if runner_up else None,
            "gold_chunk_header": top_header,
            "reviewed_by": None,
            "review_notes": "",
        })

    n_ambiguous = sum(1 for r in records if r["mapping_confidence"] == "ambiguous")
    with open(OUTPUT_PATH, "w") as f:
        json.dump(records, f, indent=2)

    print(f"\nWrote {len(records)} proposed mappings to {OUTPUT_PATH}")
    print(f"  {len(records) - n_ambiguous} marked 'proposed' (match_score >= {LOW_CONFIDENCE_THRESHOLD})")
    print(f"  {n_ambiguous} marked 'ambiguous' (below threshold -- review these first)")
    print("\nNEXT STEP (required, manual): review every record's gold_chunk_ids against")
    print("its query + reference_answer, correct any wrong mappings, set")
    print("mapping_confidence to 'verified' (or resolve 'ambiguous' ones), fill in")
    print("question_type, and re-save this file before running the evaluation.")


if __name__ == "__main__":
    main()
