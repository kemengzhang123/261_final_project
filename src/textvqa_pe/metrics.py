from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pandas as pd

from textvqa_pe.normalization import best_token_overlap, normalize_many, normalize_text


def ensure_nltk_assets() -> None:
    import nltk

    for package in ("wordnet", "omw-1.4"):
        try:
            nltk.data.find(f"corpora/{package}")
        except LookupError:
            try:
                nltk.download(package, quiet=True)
            except Exception:
                pass


def compute_exact_match(prediction: str, answers: list[str]) -> tuple[float, list[str]]:
    normalized_prediction = normalize_text(prediction)
    normalized_answers = normalize_many(answers)
    return float(normalized_prediction in normalized_answers), normalized_answers


def compute_consensus_score(prediction: str, normalized_answers: list[str]) -> float:
    if not normalized_answers:
        return 0.0
    normalized_prediction = normalize_text(prediction)
    matches = sum(answer == normalized_prediction for answer in normalized_answers)
    return min(matches / 3.0, 1.0)


def compute_text_metrics(prediction: str, answers: list[str]) -> dict[str, float]:
    from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu
    from nltk.translate.meteor_score import meteor_score
    from rouge_score import rouge_scorer

    ensure_nltk_assets()
    references = [normalize_text(answer).split() for answer in answers if normalize_text(answer)]
    prediction_tokens = normalize_text(prediction).split()
    if not references:
        return {"bleu": 0.0, "meteor": 0.0, "rougeL": 0.0}

    smoothing = SmoothingFunction().method1
    bleu = sentence_bleu(
        references,
        prediction_tokens,
        smoothing_function=smoothing,
    )

    try:
        meteor = max(
            meteor_score([reference], prediction_tokens)
            for reference in references
        )
    except LookupError:
        meteor = 0.0

    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    rouge_l = max(
        scorer.score(" ".join(reference), " ".join(prediction_tokens))["rougeL"].fmeasure
        for reference in references
    )
    return {"bleu": bleu, "meteor": meteor, "rougeL": rouge_l}


def classify_error_type(
    prediction: str,
    answers: list[str],
    ocr_tokens: list[str],
    exact_match: float,
    f1: float,
) -> str:
    if exact_match >= 1.0:
        return "correct"
    if not prediction.strip():
        return "empty_prediction"
    if len(prediction.split()) > 6:
        return "verbose_format_error"

    normalized_answers = set(normalize_many(answers))
    normalized_ocr = set(normalize_many(ocr_tokens))
    normalized_prediction = normalize_text(prediction)

    if normalized_prediction in normalized_ocr and normalized_prediction not in normalized_answers:
        return "ocr_confusion"
    if normalized_answers & normalized_ocr:
        return "ocr_miss"
    if f1 >= 0.5:
        return "near_miss"
    return "reasoning_failure"


def score_prediction_record(record: dict[str, Any]) -> dict[str, Any]:
    exact_match, normalized_answers = compute_exact_match(record["prediction"], record["answers"])
    consensus = compute_consensus_score(record["prediction"], normalized_answers)
    precision, recall, f1, best_reference = best_token_overlap(record["prediction"], record["answers"])
    text_metrics = compute_text_metrics(record["prediction"], record["answers"])
    error_type = classify_error_type(
        prediction=record["prediction"],
        answers=record["answers"],
        ocr_tokens=record["ocr_tokens"],
        exact_match=exact_match,
        f1=f1,
    )

    enriched = dict(record)
    enriched.update(
        {
            "normalized_prediction": normalize_text(record["prediction"]),
            "normalized_answers": normalized_answers,
            "exact_match": exact_match,
            "consensus_score": consensus,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "best_reference": best_reference,
            "bleu": text_metrics["bleu"],
            "meteor": text_metrics["meteor"],
            "rougeL": text_metrics["rougeL"],
            "error_type": error_type,
        }
    )
    return enriched


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def compute_run_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        return {
            "num_examples": 0,
            "exact_match_accuracy": 0.0,
            "vqa_consensus_accuracy": 0.0,
            "bleu": 0.0,
            "meteor": 0.0,
            "rougeL": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "per_category": {},
            "error_breakdown": {},
        }

    df = pd.DataFrame(records)
    per_category: dict[str, dict[str, float]] = {}
    for category, category_df in df.groupby("category"):
        per_category[str(category)] = {
            "count": int(len(category_df)),
            "exact_match_accuracy": float(category_df["exact_match"].mean()),
            "f1": float(category_df["f1"].mean()),
        }

    error_counter = Counter(df["error_type"].tolist())
    return {
        "num_examples": int(len(df)),
        "exact_match_accuracy": float(df["exact_match"].mean()),
        "vqa_consensus_accuracy": float(df["consensus_score"].mean()),
        "bleu": float(df["bleu"].mean()),
        "meteor": float(df["meteor"].mean()),
        "rougeL": float(df["rougeL"].mean()),
        "precision": float(df["precision"].mean()),
        "recall": float(df["recall"].mean()),
        "f1": float(df["f1"].mean()),
        "per_category": per_category,
        "error_breakdown": dict(error_counter),
    }


def write_summary(summary: dict[str, Any], path: Path) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)


def build_category_table(run_summaries: dict[str, dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for run_name, summary in run_summaries.items():
        for category, metrics in summary.get("per_category", {}).items():
            rows.append(
                {
                    "run_name": run_name,
                    "category": category,
                    "count": metrics["count"],
                    "exact_match_accuracy": metrics["exact_match_accuracy"],
                    "f1": metrics["f1"],
                }
            )
    return pd.DataFrame(rows)
