"""
eval/citation_support.py

Implements CITATION SUPPORT as approved: an LLM-as-a-judge check at the
claim/sentence level, kept as a metric completely separate from citation
INDEX VALIDITY (which is src/generation/verifier.py's CitationVerifier,
reused unmodified -- see run_evaluation.py).

Definition: for every sentence in a generated answer that carries one or
more [n] citations, does the cited context block actually support that
specific claim? This is judged per-sentence, per-citation, by the same
judge model/settings used elsewhere in this framework:
  model = llama-3.3-70b-versatile (Groq)
  temperature = 0.0
  response_format = {"type": "json_object"}

This module is evaluation-only. It does not touch src/generation/verifier.py
or any other production code -- CitationVerifier's index-validity check is
still the only thing that runs inside the production pipeline.
"""
import re
import json
from typing import List, Dict, Any


def split_into_citation_sentences(answer: str) -> List[Dict[str, Any]]:
    """Splits the answer into sentences and returns only those carrying at
    least one [n] citation, each paired with its cited index/indices."""
    sentences = re.split(r'(?<=[.!?])\s+', answer.strip())
    citation_pattern = re.compile(r'\[(\d+)\]')

    results = []
    for sent in sentences:
        indices = [int(m) for m in citation_pattern.findall(sent)]
        if indices:
            results.append({"sentence": sent.strip(), "cited_indices": sorted(set(indices))})
    return results


def _judge_claim_support(judge_client, judge_model: str, claim: str, cited_context: str) -> Dict[str, Any]:
    """Single LLM-judge call for one claim against one cited context block.
    Returns {"supported": bool, "reason": str} and, on any failure,
    {"supported": None, "reason": "<error>", "judge_error": "<exception text>"}
    -- None is used (not False) so a judge failure is distinguishable from a
    genuine "not supported" verdict in the raw results."""
    prompt = (
        "You are an expert AI Auditor performing citation support verification.\n"
        "You will be given a CLAIM (one sentence from a generated answer, with its "
        "citation marker removed) and the CITED CONTEXT (the exact text the claim "
        "cites as its source).\n\n"
        "Question: does the CITED CONTEXT actually support the CLAIM? The claim "
        "should be verifiable from the cited context alone -- do not use outside "
        "knowledge. Minor paraphrasing is fine; the claim fails support if it "
        "states something the context does not say, contradicts the context, or "
        "requires information the context does not contain.\n\n"
        f"Claim:\n{claim}\n\n"
        f"Cited Context:\n{cited_context}\n\n"
        'Return JSON exactly: {"supported": true or false, "reason": "one short sentence explaining why"}'
    )
    try:
        completion = judge_client.chat.completions.create(
            model=judge_model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            response_format={"type": "json_object"},
        )
        data = json.loads(completion.choices[0].message.content)
        supported = data.get("supported")
        if not isinstance(supported, bool):
            raise ValueError(f"Judge did not return a boolean 'supported' field: {data}")
        return {"supported": supported, "reason": data.get("reason", "")}
    except Exception as e:
        return {"supported": None, "reason": "", "judge_error": str(e)}


def evaluate_citation_support(
    judge_client,
    judge_model: str,
    answer: str,
    elite_chunks: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Evaluates every cited sentence in `answer` against the chunk(s) it
    cites, using elite_chunks (the exact context blocks the system actually
    used -- same 1-based indexing the LLM was instructed to cite with).

    Returns:
      {
        "claim_results": [
          {"sentence": ..., "cited_indices": [n, ...], "per_citation": [
             {"index": n, "chunk_id": ..., "supported": bool|None, "reason": ..., "judge_error": optional},
             ...
          ], "claim_supported": bool|None  # True only if ALL cited indices for this sentence are supported
          },
          ...
        ],
        "n_cited_sentences": int,
        "n_supported_sentences": int,
        "n_judge_errors": int,
      }

    A sentence's overall "claim_supported" is True only if every citation it
    carries is individually supported -- a sentence with two citations where
    only one is grounded is NOT counted as supported, since the other half
    of the claim is still unverified.
    """
    citation_sentences = split_into_citation_sentences(answer)
    claim_results = []
    n_judge_errors = 0

    for item in citation_sentences:
        sentence = item["sentence"]
        # Strip the citation markers themselves before showing the claim to
        # the judge, so the judge evaluates the factual content, not the
        # presence of bracket notation.
        claim_text = re.sub(r'\s*\[\d+\]', '', sentence).strip()

        per_citation = []
        for idx in item["cited_indices"]:
            array_slot = idx - 1
            if array_slot < 0 or array_slot >= len(elite_chunks):
                # Out-of-bounds citation -- index validity already flags this
                # via CitationVerifier; citation support treats it as
                # unsupported by definition (there is no context to check).
                per_citation.append({
                    "index": idx, "chunk_id": None, "supported": False,
                    "reason": "Citation index is out of bounds for the supplied context blocks."
                })
                continue

            chunk = elite_chunks[array_slot]["chunk"]
            result = _judge_claim_support(judge_client, judge_model, claim_text, chunk.page_content)
            result["index"] = idx
            result["chunk_id"] = chunk.id
            per_citation.append(result)
            if "judge_error" in result:
                n_judge_errors += 1

        supported_flags = [c["supported"] for c in per_citation]
        if any(f is None for f in supported_flags):
            claim_supported = None  # unresolved due to judge error(s)
        else:
            claim_supported = all(supported_flags)

        claim_results.append({
            "sentence": sentence,
            "cited_indices": item["cited_indices"],
            "per_citation": per_citation,
            "claim_supported": claim_supported,
        })

    n_cited = len(claim_results)
    n_supported = sum(1 for c in claim_results if c["claim_supported"] is True)

    return {
        "claim_results": claim_results,
        "n_cited_sentences": n_cited,
        "n_supported_sentences": n_supported,
        "n_judge_errors": n_judge_errors,
    }
