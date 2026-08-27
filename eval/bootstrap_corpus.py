"""
eval/bootstrap_corpus.py

Prepares the evaluation corpus by ingesting sample_data/Policy-Document.md
(and, for the cross-document distractor check, data/uploaded_files/
attention-is-all-you-need.pdf) into a SEPARATE evaluation index — never the
production data/ paths.

This script calls src/ingestion/* and src/indexing/* EXACTLY as
src/main.py's POST /v1/ingest handler does. No parsing, chunking,
deduplication, or indexing logic is written or modified here — this file
only sequences existing, unmodified calls.

Why this step is needed: the pre-built production indexes (data/
sparse_index.pkl, data/chroma_db/) contain only attention-is-all-you-need.pdf.
The 50-question golden dataset is written against Policy-Document.md, which
has never been ingested. Without this step, the golden dataset would not
retrieve anything relevant.

Output: eval/eval_index/sparse_index_eval.pkl
        eval/eval_index/chroma_db_eval/   (Chroma collection: internal_docs_eval)
        eval/eval_index/chunk_manifest.json  (every chunk produced, for audit)

Run:
    cd <project root>
    python eval/bootstrap_corpus.py
"""
import os
import sys
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.ingestion.parsers import DocumentParserRouter
from src.ingestion.chunkers import ChunkingEngine
from src.ingestion.deduplicator import ChunkDeduplicator
from src.indexing.sparse import SparseBM25Index
from src.indexing.dense import DenseVectorIndex
from src.config import config

EVAL_INDEX_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "eval_index")
SPARSE_PATH = os.path.join(EVAL_INDEX_DIR, "sparse_index_eval.pkl")
CHROMA_DIR = os.path.join(EVAL_INDEX_DIR, "chroma_db_eval")
MANIFEST_PATH = os.path.join(EVAL_INDEX_DIR, "chunk_manifest.json")

SOURCE_DOCS = [
    "sample_data/Policy-Document.md",
    "data/uploaded_files/attention-is-all-you-need.pdf",
]


def route_chunker(document):
    """Mirrors the exact routing decision in src/main.py's ingest_document():
    .md files use the structure-aware markdown chunker, everything else uses
    the fixed-size sliding window chunker. Not a new decision — copied from
    production routing so evaluation ingestion matches production ingestion."""
    if document.metadata.file_type == "md":
        return ChunkingEngine.structure_aware_markdown_chunk(document)
    return ChunkingEngine.fixed_size_chunk(
        document, chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP
    )


def main():
    os.makedirs(EVAL_INDEX_DIR, exist_ok=True)

    router = DocumentParserRouter()
    dedup = ChunkDeduplicator()

    sparse = SparseBM25Index(storage_path=SPARSE_PATH)
    # DenseVectorIndex requires network access to Hugging Face Hub on first
    # use (downloads all-MiniLM-L6-v2). If that fails, this script exits
    # with a clear message rather than silently falling back to anything else.
    try:
        dense = DenseVectorIndex(collection_name="internal_docs_eval")
        # Point Chroma's persistent client at the eval-only directory, not
        # data/chroma_db. DenseVectorIndex's __init__ builds its own
        # PersistentClient from config.CHROMA_STORAGE_DIR, so to keep this
        # script from touching production code we re-point storage by
        # constructing the client against CHROMA_DIR explicitly here.
        import chromadb
        dense.client = chromadb.PersistentClient(path=CHROMA_DIR)
        dense.collection = dense.client.get_or_create_collection(
            name="internal_docs_eval",
            embedding_function=dense.embedding_fn,
            metadata={"hnsw:space": "cosine"},
        )
    except Exception as e:
        print(f"[FATAL] Could not initialize DenseVectorIndex: {e}")
        print("This typically means huggingface.co (for all-MiniLM-L6-v2) is unreachable.")
        print("Sparse-only bootstrap is NOT sufficient for the full pipeline evaluation")
        print("(the Final system requires dense retrieval + reranking). Aborting.")
        sys.exit(1)

    def embed_fn(texts):
        return dense.embedding_fn(texts)

    all_chunks = []
    manifest = []

    for path in SOURCE_DOCS:
        if not os.path.exists(path):
            print(f"[WARN] Source document not found, skipping: {path}")
            continue
        document = router.process_file(path)
        chunks = route_chunker(document)
        print(f"Parsed & chunked {path} -> {len(chunks)} chunks")
        all_chunks.extend(chunks)

    print(f"\nTotal raw chunks before dedup: {len(all_chunks)}")
    clean_chunks = dedup.deduplicate(all_chunks, embedding_fn=embed_fn)
    print(f"Total chunks after dedup: {len(clean_chunks)}")

    sparse.index_chunks(clean_chunks)
    dense.index_chunks(clean_chunks)

    for c in clean_chunks:
        manifest.append({
            "chunk_id": c.id,
            "source_path": c.metadata.source_path,
            "chunk_index": c.metadata.chunk_index,
            "header": (c.metadata.custom_attributes or {}).get("markdown_header"),
            "page_content": c.page_content,
        })
    with open(MANIFEST_PATH, "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"\nBootstrap complete.")
    print(f"  Sparse index: {SPARSE_PATH}")
    print(f"  Dense index:  {CHROMA_DIR} (collection: internal_docs_eval)")
    print(f"  Manifest:     {MANIFEST_PATH}")


if __name__ == "__main__":
    main()
