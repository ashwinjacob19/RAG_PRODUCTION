"""
eval/build_gold_labels_master.py

Builds/rebuilds eval/gold_labels_master.json: the FROZEN, human-verified
source of truth for gold retrieval labels. Unlike eval/gold_labels.json
(the runtime file eval/run_evaluation.py reads, which gets regenerated
fresh after every bootstrap_corpus.py run), this master file is never
touched by automation -- it is only written by a human explicitly running
this script after manual verification.

WHY THIS FILE EXISTS: chunk IDs are non-deterministic (src/ingestion/
schemas.py's Document.id uses uuid.uuid4() per parse -- NOT modified by
this framework), so they differ every time bootstrap_corpus.py runs. The
master file stores each gold chunk's CONTENT KEY (source basename, header,
chunk_index, normalized text) instead of relying on any specific old
manifest file surviving -- that makes every future remap fully
self-contained and reproducible from the master file alone.

USAGE
  Run this ONCE now (migrating the current, already-verified
  eval/gold_labels.json + eval/eval_index/chunk_manifest.json into the
  master). Re-run it ONLY if you manually re-verify labels again later
  (e.g. adding new questions, or correcting a mapping) -- never as part of
  the routine bootstrap -> validate -> run_evaluation cycle.

  python eval/build_gold_labels_master.py \
      --gold-labels eval/gold_labels.json \
      --manifest eval/eval_index/chunk_manifest.json \
      --output eval/gold_labels_master.json

Refuses to run unless every input record has mapping_confidence=="verified"
-- this script is only for promoting already-verified labels to master
status, never for creating new unverified ones.
"""
import os
import re
import sys
import json
import argparse

EVAL_DIR = os.path.dirname(os.path.abspath(__file__))


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def basename(path: str) -> str:
    return os.path.basename(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gold-labels", default=os.path.join(EVAL_DIR, "gold_labels.json"))
    parser.add_argument("--manifest", default=os.path.join(EVAL_DIR, "eval_index", "chunk_manifest.json"))
    parser.add_argument("--output", default=os.path.join(EVAL_DIR, "gold_labels_master.json"))
    args = parser.parse_args()

    gold_labels = json.load(open(args.gold_labels))
    manifest = json.load(open(args.manifest))
    manifest_by_id = {c["chunk_id"]: c for c in manifest}

    unverified = [r["question_id"] for r in gold_labels if r["mapping_confidence"] != "verified"]
    if unverified:
        print(f"[REFUSING] {len(unverified)} record(s) are not mapping_confidence=='verified': {unverified}")
        print("This script only promotes already-verified labels to master status. Aborting.")
        sys.exit(1)

    master_records = []
    for item in gold_labels:
        content_keys = []
        for cid in item["gold_chunk_ids"]:
            chunk = manifest_by_id.get(cid)
            if chunk is None:
                print(f"[REFUSING] {item['question_id']}: gold_chunk_id {cid} not found in "
                      f"the provided manifest ({args.manifest}). Cannot build a content key for it. Aborting.")
                sys.exit(1)
            content_keys.append({
                "source_basename": basename(chunk["source_path"]),
                "header": chunk.get("header"),
                "chunk_index": chunk["chunk_index"],
                "normalized_text": normalize_text(chunk["page_content"]),
            })

        master_records.append({
            "question_id": item["question_id"],
            "query": item["query"],
            "reference_answer": item["reference_answer"],
            "question_type": item["question_type"],
            "mapping_confidence": "verified",  # by construction, enforced above
            "original_verified_gold_chunk_ids": item["gold_chunk_ids"],
            "gold_chunk_content_keys": content_keys,
            "mapping_method": item.get("mapping_method"),
            "match_score": item.get("match_score"),
            "runner_up_chunk_id": item.get("runner_up_chunk_id"),
            "runner_up_score": item.get("runner_up_score"),
            "runner_up_header": item.get("runner_up_header"),
            "reviewed_by": item.get("reviewed_by"),
            "review_notes": item.get("review_notes"),
        })

    with open(args.output, "w") as f:
        json.dump(master_records, f, indent=2)

    print(f"Wrote {len(master_records)} master records to {args.output}")
    print("This file is now the frozen source of truth. Do not edit it by hand except "
          "through a deliberate manual re-verification pass followed by re-running this script.")


if __name__ == "__main__":
    main()
