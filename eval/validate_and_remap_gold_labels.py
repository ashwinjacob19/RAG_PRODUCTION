"""
eval/validate_and_remap_gold_labels.py

The recurring, per-bootstrap step: remaps eval/gold_labels_master.json's
content-anchored gold labels onto whatever chunk IDs the CURRENT
eval/eval_index/chunk_manifest.json actually has (fresh UUIDs every time
bootstrap_corpus.py runs), and writes the result to eval/gold_labels.json
-- the runtime file eval/run_evaluation.py reads.

FAILS CLOSED: if any of the 50 gold chunk references does not resolve to
EXACTLY ONE chunk in the current manifest, this script prints full
diagnostics, does NOT write eval/gold_labels.json, and exits with a
non-zero status. There is no partial-success mode.

Matching logic (source basename + header + chunk_index + normalized text,
exact match only) is IMPORTED from eval/remap_gold_labels.py, not
reimplemented -- this is the same deterministic method already proven
against a real bootstrap run.

This script does not touch src/, does not run retrieval/generation, and
does not modify eval/gold_labels_master.json (read-only).

USAGE (standalone, explicit):
    python eval/bootstrap_corpus.py
    python eval/validate_and_remap_gold_labels.py
    python eval/run_evaluation.py

eval/run_evaluation.py also calls this automatically at startup (see its
`ensure_gold_labels_current()` step), so running it standalone first is
optional but recommended if you want to inspect the remap before spending
Groq calls on the full run.
"""
import os
import sys
import json
import argparse
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from remap_gold_labels import normalize_text, basename  # reuse, do not reimplement

EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MASTER = os.path.join(EVAL_DIR, "gold_labels_master.json")
DEFAULT_MANIFEST = os.path.join(EVAL_DIR, "eval_index", "chunk_manifest.json")
DEFAULT_OUTPUT = os.path.join(EVAL_DIR, "gold_labels.json")
DEFAULT_REPORT = os.path.join(EVAL_DIR, "remap_audit_report.json")


def build_current_lookup(manifest):
    """Same keying as remap_gold_labels.py's build_lookup(), applied to the
    current manifest: (basename, header, chunk_index, normalized_text) ->
    list of chunk_ids, so ambiguity (>1 candidate) is detectable rather than
    silently resolved by picking the first match."""
    lookup = {}
    for c in manifest:
        key = (
            basename(c["source_path"]),
            c.get("header"),
            c["chunk_index"],
            normalize_text(c["page_content"]),
        )
        lookup.setdefault(key, []).append(c["chunk_id"])
    return lookup


def validate_and_remap(master_path: str, manifest_path: str):
    """Returns (ok: bool, stats: dict, remapped_records: list or None,
    audit_rows: list). remapped_records is None if ok is False."""
    if not os.path.exists(manifest_path):
        return False, {"error": f"Current manifest not found at {manifest_path}. "
                                 "Run eval/bootstrap_corpus.py first."}, None, []

    master = json.load(open(master_path))
    manifest = json.load(open(manifest_path))
    current_lookup = build_current_lookup(manifest)

    # Master integrity check: refuse to proceed if master itself isn't
    # fully verified -- this script only ever operates on verified labels.
    not_verified = [r["question_id"] for r in master if r["mapping_confidence"] != "verified"]
    if not_verified:
        return False, {
            "error": f"{len(not_verified)} master record(s) are not mapping_confidence=='verified': {not_verified}. "
                     "Master file must be 100% verified before automated remapping runs."
        }, None, []

    audit_rows = []
    all_ok = True
    for item in master:
        row_matches = []
        for orig_id, content_key in zip(item["original_verified_gold_chunk_ids"], item["gold_chunk_content_keys"]):
            key = (
                content_key["source_basename"],
                content_key["header"],
                content_key["chunk_index"],
                content_key["normalized_text"],
            )
            candidates = current_lookup.get(key, [])

            if len(candidates) == 1:
                status = "exact_match"
                current_id = candidates[0]
            elif len(candidates) == 0:
                status = "no_match"
                current_id = None
                all_ok = False
            else:
                status = "ambiguous"
                current_id = None
                all_ok = False

            row_matches.append({
                "original_verified_chunk_id": orig_id,
                "status": status,
                "current_chunk_id": current_id,
                "current_candidates_if_ambiguous": candidates if status == "ambiguous" else None,
                "content_key": content_key,
            })

        audit_rows.append({
            "question_id": item["question_id"],
            "query": item["query"],
            "matches": row_matches,
        })

    n_total = sum(len(r["matches"]) for r in audit_rows)
    n_exact = sum(1 for r in audit_rows for m in r["matches"] if m["status"] == "exact_match")
    n_no_match = sum(1 for r in audit_rows for m in r["matches"] if m["status"] == "no_match")
    n_ambiguous = sum(1 for r in audit_rows for m in r["matches"] if m["status"] == "ambiguous")

    stats = {
        "n_questions": len(audit_rows),
        "n_gold_chunk_references_total": n_total,
        "n_exact_match": n_exact,
        "n_no_match": n_no_match,
        "n_ambiguous": n_ambiguous,
        "all_exact_one_to_one": all_ok,
        "current_manifest_path": manifest_path,
        "validated_at_utc": datetime.now(timezone.utc).isoformat(),
    }

    if not all_ok:
        return False, stats, None, audit_rows

    rows_by_qid = {r["question_id"]: r for r in audit_rows}
    remapped_records = []
    for item in master:
        row = rows_by_qid[item["question_id"]]
        new_ids = [m["current_chunk_id"] for m in row["matches"]]
        remapped_records.append({
            "question_id": item["question_id"],
            "query": item["query"],
            "reference_answer": item["reference_answer"],
            "question_type": item["question_type"],
            "mapping_confidence": item["mapping_confidence"],  # always "verified", carried from master
            "gold_chunk_ids": new_ids,
            "old_gold_chunk_ids_pre_remap": item["original_verified_gold_chunk_ids"],  # always from MASTER, never drifts
            "mapping_method": item.get("mapping_method"),
            "match_score": item.get("match_score"),
            "runner_up_chunk_id": item.get("runner_up_chunk_id"),
            "runner_up_score": item.get("runner_up_score"),
            "runner_up_header": item.get("runner_up_header"),
            "reviewed_by": item.get("reviewed_by"),
            "review_notes": item.get("review_notes"),
            "remapped_from_master_at_utc": stats["validated_at_utc"],
            "remap_source_manifest": manifest_path,
        })

    return True, stats, remapped_records, audit_rows


def ensure_gold_labels_current(master_path: str = DEFAULT_MASTER,
                                manifest_path: str = DEFAULT_MANIFEST,
                                output_path: str = DEFAULT_OUTPUT,
                                report_path: str = DEFAULT_REPORT,
                                quiet: bool = False) -> None:
    """Callable entry point for eval/run_evaluation.py to invoke automatically.
    Raises SystemExit(1) on any failure -- fail closed, no partial writes."""
    ok, stats, remapped_records, audit_rows = validate_and_remap(master_path, manifest_path)

    with open(report_path, "w") as f:
        json.dump({"stats": stats, "rows": audit_rows}, f, indent=2)

    if not quiet:
        print(json.dumps(stats, indent=2))

    if not ok:
        print(f"\n[FAIL CLOSED] Gold label remapping did NOT complete successfully.")
        print(f"Full diagnostics written to {report_path}")
        print("Refusing to write/update eval/gold_labels.json. The evaluation cannot proceed.")
        sys.exit(1)

    with open(output_path, "w") as f:
        json.dump(remapped_records, f, indent=2)

    if not quiet:
        print(f"\nAll {stats['n_gold_chunk_references_total']} gold chunk references matched "
              f"exactly and unambiguously against the current manifest.")
        print(f"Wrote {output_path}")
        print(f"Full audit written to {report_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--master", default=DEFAULT_MASTER)
    parser.add_argument("--manifest", default=DEFAULT_MANIFEST)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--report", default=DEFAULT_REPORT)
    args = parser.parse_args()

    ensure_gold_labels_current(args.master, args.manifest, args.output, args.report)


if __name__ == "__main__":
    main()
