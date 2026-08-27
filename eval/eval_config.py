"""
eval/eval_config.py

Evaluation-only model configuration. This file exists so that eval/ scripts
never hardcode a model string more than once, and so the override reason
and production defaults are recorded in exactly one place for reporting
and reproducibility.

WHY THIS OVERRIDE EXISTS
-------------------------
The production pipeline (src/config.py AppConfig) is configured for:
  GENERATION_MODEL_NAME = "llama-3.1-8b-instant"
  JUDGE_MODEL_NAME       = "llama-3.3-70b-versatile"

The GROQ_API_KEY available for running this evaluation does NOT have access
to those models. Confirmed available models for this key (via
`Groq().models.list()`, run by the user outside this sandbox):
  openai/gpt-oss-20b, openai/gpt-oss-120b, qwen/qwen3.6-27b,
  groq/compound, groq/compound-mini

Per explicit instruction, this evaluation uses `openai/gpt-oss-20b` for
BOTH the generation role and the judge role, unless the smoke test in
eval/smoke_test.py finds a technical reason it can't support the required
JSON output -- in which case this file's EVAL_JUDGE_MODEL should be updated
to the next viable candidate and the reason recorded below.

WHAT THIS DOES NOT DO
-----------------------
- Does not modify src/config.py's AppConfig or its defaults.
- Does not change GroundedGenerator's, CitationVerifier's, or any other
  production class's implementation. GroundedGenerator already accepts a
  `model_name` constructor parameter (src/generation/generator.py:
  `def __init__(self, model_name: str = config.GENERATION_MODEL_NAME)`) --
  eval/run_evaluation.py supplies EVAL_GENERATION_MODEL through that
  existing, already-supported parameter rather than relying on the
  production default.
- Does not change what "the current full pipeline" means architecturally --
  only which LLM identifier is passed to Groq for this particular run,
  because that is the only thing the available API key permits.

IMPORTANT FOR INTERPRETING RESULTS: any evaluation run using this override
measures the pipeline's retrieval/rerank/citation-verification behavior
exactly as production, but its generation-quality numbers (faithfulness,
relevancy, correctness) reflect openai/gpt-oss-20b's output, NOT
llama-3.1-8b-instant's. This is recorded in every run's config.json
(via eval/config_snapshot.py) so results are never mistaken for a true
production-model evaluation.
"""
import os

PRODUCTION_GENERATION_MODEL = "llama-3.1-8b-instant"   # src/config.py AppConfig.GENERATION_MODEL_NAME, unmodified
PRODUCTION_JUDGE_MODEL = "llama-3.3-70b-versatile"      # src/config.py AppConfig.JUDGE_MODEL_NAME, unmodified

# Override models actually used for THIS evaluation run. Overridable via
# env var so a future run with a differently-scoped API key doesn't require
# another code edit.
EVAL_GENERATION_MODEL = os.getenv("EVAL_GENERATION_MODEL", "openai/gpt-oss-20b")
EVAL_JUDGE_MODEL = os.getenv("EVAL_JUDGE_MODEL", "openai/gpt-oss-20b")

MODEL_OVERRIDE_REASON = (
    "The GROQ_API_KEY available for this evaluation run does not have access to the "
    "production-configured models (llama-3.1-8b-instant generation / "
    "llama-3.3-70b-versatile judge, per src/config.py AppConfig). Available models "
    "for this key, confirmed via Groq().models.list(): openai/gpt-oss-20b, "
    "openai/gpt-oss-120b, qwen/qwen3.6-27b, groq/compound, groq/compound-mini. "
    f"Substituted '{EVAL_GENERATION_MODEL}' for generation and '{EVAL_JUDGE_MODEL}' "
    "for judging. This is an evaluation-only substitution made in eval/eval_config.py; "
    "no file under src/ was changed, and no production default was altered."
)


def override_summary() -> dict:
    """Returns the override info in one dict, for config_snapshot.py to embed
    verbatim into every run's config.json."""
    return {
        "model_override_active": True,
        "production_generation_model": PRODUCTION_GENERATION_MODEL,
        "production_judge_model": PRODUCTION_JUDGE_MODEL,
        "eval_generation_model_used": EVAL_GENERATION_MODEL,
        "eval_judge_model_used": EVAL_JUDGE_MODEL,
        "override_reason": MODEL_OVERRIDE_REASON,
    }
