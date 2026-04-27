from __future__ import annotations

import re
from typing import Any


SYSTEM_PROMPT = (
    "You are grading a TextVQA answer. "
    "Return a single numeric score between 0 and 1, where 1 means the prediction fully matches the intended answer "
    "and 0 means it is completely incorrect. Consider semantic equivalence and minor formatting differences."
)


def _parse_score(text: str) -> float:
    match = re.search(r"([01](?:\.\d+)?)", text)
    if not match:
        return 0.0
    score = float(match.group(1))
    return max(0.0, min(1.0, score))


def score_with_llm_judge(
    records: list[dict[str, Any]],
    model_name: str,
) -> list[dict[str, Any]]:
    from openai import OpenAI

    client = OpenAI()
    scored_records: list[dict[str, Any]] = []
    for record in records:
        user_prompt = (
            f"Question: {record['question']}\n"
            f"Ground-truth answers: {record['answers']}\n"
            f"Model prediction: {record['prediction']}\n\n"
            "Output only the score."
        )
        response = client.responses.create(
            model=model_name,
            input=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        )
        score_text = getattr(response, "output_text", "")
        enriched = dict(record)
        enriched["llm_judge_score"] = _parse_score(score_text)
        scored_records.append(enriched)
    return scored_records
