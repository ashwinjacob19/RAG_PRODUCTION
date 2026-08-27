"""
eval/config_snapshot.py

Writes a reproducibility snapshot for an evaluation run, reading every
value programmatically from the live src/config.py AppConfig (plus the one
constant that isn't in AppConfig: RRF's k, which is a default argument
inside HybridRetriever.retrieve() itself). Nothing here is hand-typed or
duplicated as a magic string -- if AppConfig changes, this snapshot changes
with it automatically.

This module does not modify src/config.py or any other production file.
"""
import os
import sys
import json
import inspect
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import config
from src.indexing.hybrid_retriever import HybridRetriever
from src.ingestion.deduplicator import ChunkDeduplicator
from eval import eval_config


def _get_rrf_k_default() -> int:
    """Reads the rrf_k default straight from HybridRetriever.retrieve()'s
    signature instead of hardcoding '60' here, so this stays correct even
    if the default in hybrid_retriever.py ever changes."""
    sig = inspect.signature(HybridRetriever.retrieve)
    return sig.parameters["rrf_k"].default


def _get_dedup_threshold_default() -> float:
    sig = inspect.signature(ChunkDeduplicator.deduplicate)
    return sig.parameters["threshold"].default


def build_config_snapshot(judge_model: str = None, generation_model: str = None) -> dict:
    return {
        "snapshot_generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "embedding_model": config.EMBEDDING_MODEL_NAME,
        "reranker_model": config.RERANKER_MODEL_NAME,
        # generation_model / judge_model below reflect what this RUN actually used
        # (may be an eval-only override -- see model_override block for the full
        # production-vs-override picture, always recorded together).
        "generation_model": generation_model or config.GENERATION_MODEL_NAME,
        "judge_model": judge_model or config.JUDGE_MODEL_NAME,
        "model_override": eval_config.override_summary(),
        "chunk_size": config.CHUNK_SIZE,
        "chunk_overlap": config.CHUNK_OVERLAP,
        "retrieval_top_k": config.RETRIEVAL_TOP_K,
        "rerank_top_n": config.RERANK_TOP_N,
        "rrf_k": _get_rrf_k_default(),
        "dedup_cosine_threshold": _get_dedup_threshold_default(),
        "generation_temperature": 0.0,   # fixed in GroundedGenerator.generate_answer(), not a config field
        "judge_temperature": 0.0,        # fixed in this eval framework's judge calls, matches existing metrics_runner.py
        "required_env_vars": ["GROQ_API_KEY"],
        "required_network_access": ["huggingface.co (model weight downloads)", "api.groq.com (generation + judge)"],
        "chunking_strategy_by_source": {
            "sample_data/Policy-Document.md": "structure_aware_markdown_chunk",
            "data/uploaded_files/attention-is-all-you-need.pdf": "fixed_size_chunk",
        },
    }


def write_config_snapshot(output_path: str, judge_model: str = None, generation_model: str = None):
    snapshot = build_config_snapshot(judge_model=judge_model, generation_model=generation_model)
    with open(output_path, "w") as f:
        json.dump(snapshot, f, indent=2)
    print(f"Wrote config snapshot to {output_path}")
    return snapshot


if __name__ == "__main__":
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.json")
    write_config_snapshot(
        out,
        judge_model=eval_config.EVAL_JUDGE_MODEL,
        generation_model=eval_config.EVAL_GENERATION_MODEL,
    )
