from __future__ import annotations

import re
import string
from collections import Counter
from typing import Iterable


ARTICLES = {"a", "an", "the"}
PUNCT_TRANSLATOR = str.maketrans({char: " " for char in string.punctuation})


def normalize_text(text: str | None) -> str:
    if text is None:
        return ""
    text = text.lower().strip()
    text = re.sub(r"\s+", " ", text)
    text = text.translate(PUNCT_TRANSLATOR)
    tokens = [token for token in text.split() if token not in ARTICLES]
    return " ".join(tokens)


def normalize_many(values: Iterable[str]) -> list[str]:
    return [normalize_text(value) for value in values if str(value).strip()]


def best_reference_match(prediction: str, answers: list[str]) -> tuple[str, float]:
    normalized_prediction = normalize_text(prediction)
    best_reference = ""
    best_overlap = -1.0
    for answer in answers:
        precision, recall, f1 = token_precision_recall_f1(normalized_prediction, normalize_text(answer))
        score = (2 * f1) + recall + precision
        if score > best_overlap:
            best_reference = answer
            best_overlap = score
    return best_reference, max(best_overlap, 0.0)


def token_precision_recall_f1(prediction: str, reference: str) -> tuple[float, float, float]:
    pred_tokens = prediction.split()
    ref_tokens = reference.split()
    if not pred_tokens and not ref_tokens:
        return 1.0, 1.0, 1.0
    if not pred_tokens or not ref_tokens:
        return 0.0, 0.0, 0.0

    pred_counts = Counter(pred_tokens)
    ref_counts = Counter(ref_tokens)
    overlap = sum((pred_counts & ref_counts).values())
    if overlap == 0:
        return 0.0, 0.0, 0.0

    precision = overlap / max(len(pred_tokens), 1)
    recall = overlap / max(len(ref_tokens), 1)
    f1 = (2 * precision * recall) / (precision + recall)
    return precision, recall, f1


def best_token_overlap(prediction: str, answers: list[str]) -> tuple[float, float, float, str]:
    normalized_prediction = normalize_text(prediction)
    best = (0.0, 0.0, 0.0, "")
    for answer in answers:
        normalized_answer = normalize_text(answer)
        precision, recall, f1 = token_precision_recall_f1(normalized_prediction, normalized_answer)
        candidate = (precision, recall, f1, answer)
        if candidate[2] > best[2]:
            best = candidate
    return best

