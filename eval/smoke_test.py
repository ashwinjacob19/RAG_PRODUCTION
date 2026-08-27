"""
eval/smoke_test.py

ONE small API smoke test, per instruction, to run BEFORE the full
50-question evaluation. Confirms two things using the override model
(eval/eval_config.py, default openai/gpt-oss-20b):

  1. GENERATION works: GroundedGenerator (unmodified, from src/generation/
     generator.py) can produce a valid JSON answer via Groq using the
     override model, on one trivial query against one synthetic context chunk.

  2. JSON-MODE JUDGING works: a single judge call (same pattern as
     run_evaluation.py's _execute_judge_pass) returns valid, parseable
     JSON with the expected {"score": float} shape using the override model.

This script does not touch src/, does not run retrieval/rerank against the
real corpus, and does not run any part of the 50-question golden set. It
exists purely to fail fast and cheaply if the override model has a technical
issue (e.g. doesn't honor response_format=json_object) before spending
~100+ Groq calls on the full run.

Run:
    export GROQ_API_KEY="gsk_..."
    python eval/smoke_test.py

Output: prints PASS/FAIL for each check and writes
        eval/smoke_test_result.json with the raw responses, for audit.
"""
import os
import sys
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from groq import Groq

from src.config import config
from src.generation.generator import GroundedGenerator
from src.ingestion.schemas import Chunk, ChunkMetadata
from eval import eval_config

RESULT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "smoke_test_result.json")


def check_generation() -> dict:
    """Runs GroundedGenerator, unmodified, against one synthetic context
    chunk with the override generation model. Checks that the response is
    valid JSON with the expected {"answer": str, "is_context_sufficient": bool}
    shape (per src/generation/generator.py's _build_system_prompt contract)."""
    generator = GroundedGenerator(model_name=eval_config.EVAL_GENERATION_MODEL)

    meta = ChunkMetadata(source_path="smoke_test.md", file_type="md", chunk_index=0, parent_document_id="smoke-doc")
    chunk = Chunk(
        id="smoke-chunk-1",
        page_content="The standard working hours for academic sessions require students to be "
                     "present inside classes during designated hours. Academic sessions run from "
                     "9:00 AM to 4:00 PM daily.",
        metadata=meta,
    )
    top_chunks = [{"chunk": chunk}]

    query = "What are the core working hours specified in the campus policy?"
    output = generator.generate_answer(query, top_chunks)

    ok = (
        isinstance(output, dict)
        and isinstance(output.get("answer"), str)
        and len(output.get("answer", "")) > 0
        and "is_context_sufficient" in output
        and not output.get("answer", "").startswith("Error:")
    )
    return {"check": "generation", "model": eval_config.EVAL_GENERATION_MODEL, "passed": ok, "raw_output": output}


def check_judge_json_mode() -> dict:
    """Single judge call, same pattern as run_evaluation.py's
    _execute_judge_pass, checking the override model returns valid,
    parseable JSON with a numeric 'score' field under response_format=
    json_object."""
    client = Groq(api_key=config.GROQ_API_KEY)
    prompt = (
        "You are an expert AI Auditor. Rate the FAITHFULNESS of the Answer based strictly on the Context.\n"
        "Context:\nAcademic sessions run from 9:00 AM to 4:00 PM daily.\n\n"
        "Answer:\nAcademic sessions run from 9:00 AM to 4:00 PM daily.\n\n"
        'Return JSON format exactly using double quotes: {\n  "score": float\n} between 0.0 and 1.0.'
    )
    try:
        completion = client.chat.completions.create(
            model=eval_config.EVAL_JUDGE_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            response_format={"type": "json_object"},
        )
        raw_content = completion.choices[0].message.content
        data = json.loads(raw_content)
        score = data.get("score")
        ok = isinstance(score, (int, float))
        return {
            "check": "judge_json_mode", "model": eval_config.EVAL_JUDGE_MODEL,
            "passed": ok, "raw_response": raw_content, "parsed_score": score,
        }
    except Exception as e:
        return {
            "check": "judge_json_mode", "model": eval_config.EVAL_JUDGE_MODEL,
            "passed": False, "error": str(e),
        }


def check_citation_support_judge_shape() -> dict:
    """Same as check_judge_json_mode but using citation_support.py's exact
    {"supported": bool, "reason": str} schema, since that's a different JSON
    shape than the {"score": float} used elsewhere and needs its own check."""
    client = Groq(api_key=config.GROQ_API_KEY)
    prompt = (
        "You are an expert AI Auditor performing citation support verification.\n"
        "Claim:\nAcademic sessions run from 9:00 AM to 4:00 PM.\n\n"
        "Cited Context:\nAcademic sessions run from 9:00 AM to 4:00 PM daily.\n\n"
        'Return JSON exactly: {"supported": true or false, "reason": "one short sentence explaining why"}'
    )
    try:
        completion = client.chat.completions.create(
            model=eval_config.EVAL_JUDGE_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            response_format={"type": "json_object"},
        )
        raw_content = completion.choices[0].message.content
        data = json.loads(raw_content)
        supported = data.get("supported")
        ok = isinstance(supported, bool)
        return {
            "check": "citation_support_judge_shape", "model": eval_config.EVAL_JUDGE_MODEL,
            "passed": ok, "raw_response": raw_content,
        }
    except Exception as e:
        return {
            "check": "citation_support_judge_shape", "model": eval_config.EVAL_JUDGE_MODEL,
            "passed": False, "error": str(e),
        }


def main():
    config.validate_environment()

    print(f"Smoke test: generation model = {eval_config.EVAL_GENERATION_MODEL}, "
          f"judge model = {eval_config.EVAL_JUDGE_MODEL}\n")

    results = []
    for fn in (check_generation, check_judge_json_mode, check_citation_support_judge_shape):
        print(f"Running: {fn.__name__} ...")
        r = fn()
        results.append(r)
        status = "PASS" if r["passed"] else "FAIL"
        print(f"  [{status}] {r['check']}")
        if not r["passed"]:
            print(f"  details: {json.dumps({k: v for k, v in r.items() if k != 'raw_output'}, indent=2)}")
        print()

    all_passed = all(r["passed"] for r in results)

    with open(RESULT_PATH, "w") as f:
        json.dump({"all_passed": all_passed, "results": results}, f, indent=2)

    print("=" * 60)
    print(f"SMOKE TEST {'PASSED' if all_passed else 'FAILED'}")
    print(f"Result written to {RESULT_PATH}")
    if not all_passed:
        print("\nDo NOT proceed to the full 50-question run until every check passes.")
        sys.exit(1)
    else:
        print("\nAll checks passed. Safe to proceed to eval/run_evaluation.py "
              "(after eval/bootstrap_corpus.py has been run).")


if __name__ == "__main__":
    main()
