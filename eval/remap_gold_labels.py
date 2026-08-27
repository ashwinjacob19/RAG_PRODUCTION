"""
eval/remap_gold_labels.py

Fixes the gold-label / index mismatch diagnosed against pd-001 (and, by the
same non-deterministic-UUID mechanism, all 50 questions): eval/gold_labels.json's
gold_chunk_ids were generated from an OLD chunk_manifest.json (a prior parse
of Policy-Document.md), and eval/run_evaluation.py retrieves against a
DIFFERENT, CURRENT index -- built by a later, independent run of
eval/bootstrap_corpus.py. Because src/ingestion/schemas.py's Document.id
uses `default_factory=lambda: str(uuid.uuid4())` (a fresh random UUID per
parse, not a content hash), chunk IDs differ across separate parses of the
identical file even though chunk content is byte-identical.

This script does NOT touch src/. It does NOT make production chunk IDs
deterministic. It ONLY maps old gold_chunk_ids to their content-identical
counterpart in the CURRENT evaluation manifest, so the existing 50 manually
verified mappings can be preserved without asking for re-verification --
per your explicit instruction, since the underlying chunk content is
demonstrably identical.

MATCHING METHOD (exact, not fuzzy):
  A chunk in the OLD manifest matches a chunk in the CURRENT manifest iff
  ALL of the following are exactly equal after normalization:
    1. source_path, normalized to just the basename (since absolute paths
       may differ between machines/runs, but the source file is the same)
    2. header (markdown_header custom attribute, verbatim)
    3. chunk_index (position within the document -- an extra structural
       check beyond content, in case two chunks ever had identical text)
    4. page_content, normalized by collapsing all whitespace runs to a
       single space and stripping leading/trailing whitespace (NOT by
       fixing the known sanitize_unicode_string() word-gluing bug -- that
       bug is applied identically and deterministically to both parses of
       the same input file, so it does not need to be corrected for the
       texts to match; only incidental whitespace/newline differences are
       normalized away)

  A mapping is reported "exact_match" only if exactly ONE current chunk
  satisfies all four conditions. If zero or more than one candidate
  matches, it is reported "no_match" or "ambiguous" respectively and is
  NOT auto-remapped -- ambiguous or missing cases are surfaced for manual
  resolution, never guessed.

USAGE:
  python eval/remap_gold_labels.py \
      --old-manifest <path to the manifest gold_labels.json was built from> \
      --current-manifest eval/eval_index/chunk_manifest.json \
      --report-only            # (default) prints the audit report, writes
                                #  eval/remap_audit_report.json, does NOT
                                #  touch gold_labels.json
      --apply                  # after reviewing the report, re-run with
                                #  this flag to write the remapped
                                #  gold_labels.json (only if audit shows
                                #  100% exact_match)
"""
import os
import re
import sys
import json
import argparse

EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
GOLD_LABELS_PATH = os.path.join(EVAL_DIR, "gold_labels.json")
DEFAULT_CURRENT_MANIFEST = os.path.join(EVAL_DIR, "eval_index", "chunk_manifest.json")
AUDIT_REPORT_PATH = os.path.join(EVAL_DIR, "remap_audit_report.json")


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def basename(path: str) -> str:
    return os.path.basename(path)


def build_lookup(manifest):
    """Keyed by (basename, header, chunk_index, normalized_text) -> list of chunk_ids.
    A list (not a single value) so we can detect and report ambiguity if it
    ever occurs, rather than silently picking one."""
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


def audit(old_manifest_path: str, current_manifest_path: str, gold_labels_path: str):
    old_manifest = json.load(open(old_manifest_path))
    current_manifest = json.load(open(current_manifest_path))
    gold_labels = json.load(open(gold_labels_path))

    old_by_id = {c["chunk_id"]: c for c in old_manifest}
    current_lookup = build_lookup(current_manifest)

    audit_rows = []
    for item in gold_labels:
        old_ids = item["gold_chunk_ids"]
        row_matches = []
        for old_id in old_ids:
            old_chunk = old_by_id.get(old_id)
            if old_chunk is None:
                row_matches.append({
                    "old_chunk_id": old_id, "status": "old_chunk_not_found_in_old_manifest",
                    "current_chunk_id": None,
                })
                continue

            key = (
                basename(old_chunk["source_path"]),
                old_chunk.get("header"),
                old_chunk["chunk_index"],
                normalize_text(old_chunk["page_content"]),
            )
            candidates = current_lookup.get(key, [])

            if len(candidates) == 1:
                status = "exact_match"
                current_id = candidates[0]
            elif len(candidates) == 0:
                status = "no_match"
                current_id = None
            else:
                status = "ambiguous"
                current_id = None

            row_matches.append({
                "old_chunk_id": old_id,
                "status": status,
                "current_chunk_id": current_id,
                "current_candidates_if_ambiguous": candidates if status == "ambiguous" else None,
                "source": basename(old_chunk["source_path"]),
                "header": old_chunk.get("header"),
                "chunk_index": old_chunk["chunk_index"],
            })

        audit_rows.append({
            "question_id": item["question_id"],
            "query": item["query"],
            "mapping_confidence": item["mapping_confidence"],
            "matches": row_matches,
        })

    n_total = sum(len(r["matches"]) for r in audit_rows)
    n_exact = sum(1 for r in audit_rows for m in r["matches"] if m["status"] == "exact_match")
    n_no_match = sum(1 for r in audit_rows for m in r["matches"] if m["status"] == "no_match")
    n_ambiguous = sum(1 for r in audit_rows for m in r["matches"] if m["status"] == "ambiguous")
    n_missing_old = sum(1 for r in audit_rows for m in r["matches"] if m["status"] == "old_chunk_not_found_in_old_manifest")

    stats = {
        "n_questions": len(audit_rows),
        "n_gold_chunk_references_total": n_total,
        "n_exact_match": n_exact,
        "n_no_match": n_no_match,
        "n_ambiguous": n_ambiguous,
        "n_old_chunk_not_found": n_missing_old,
        "all_exact_one_to_one": (n_exact == n_total),
    }
    return stats, audit_rows


def apply_remap(gold_labels_path: str, audit_rows, output_path: str):
    gold_labels = json.load(open(gold_labels_path))
    rows_by_qid = {r["question_id"]: r for r in audit_rows}

    for item in gold_labels:
        row = rows_by_qid[item["question_id"]]
        new_ids = [m["current_chunk_id"] for m in row["matches"]]
        assert all(new_ids), f"Refusing to apply: {item['question_id']} has an unresolved match."
        item["old_gold_chunk_ids_pre_remap"] = item["gold_chunk_ids"]
        item["gold_chunk_ids"] = new_ids
        # question_id, query (unchanged elsewhere), reference_answer, question_type,
        # mapping_confidence are all left untouched below -- only gold_chunk_ids changes.

    with open(output_path, "w") as f:
        json.dump(gold_labels, f, indent=2)
    print(f"Wrote remapped gold labels to {output_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--old-manifest", required=True,
                         help="Path to the manifest gold_labels.json's gold_chunk_ids were originally built from.")
    parser.add_argument("--current-manifest", default=DEFAULT_CURRENT_MANIFEST)
    parser.add_argument("--gold-labels", default=GOLD_LABELS_PATH)
    parser.add_argument("--apply", action="store_true",
                         help="Write the remapped gold_labels.json. Refuses unless every mapping is exact_match.")
    args = parser.parse_args()

    stats, audit_rows = audit(args.old_manifest, args.current_manifest, args.gold_labels)

    print(json.dumps(stats, indent=2))
    with open(AUDIT_REPORT_PATH, "w") as f:
        json.dump({"stats": stats, "rows": audit_rows}, f, indent=2)
    print(f"\nFull per-question audit written to {AUDIT_REPORT_PATH}")

    if args.apply:
        if not stats["all_exact_one_to_one"]:
            print("\n[REFUSING TO APPLY] Not all 50 gold references are exact_match. "
                  "Resolve no_match/ambiguous cases first -- see remap_audit_report.json.")
            sys.exit(1)
        apply_remap(args.gold_labels, audit_rows, args.gold_labels)
    else:
        print("\n(report-only run -- gold_labels.json was NOT modified. "
              "Re-run with --apply once you've reviewed the stats above.)")


if __name__ == "__main__":
    main()
