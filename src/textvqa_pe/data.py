from __future__ import annotations

from collections.abc import Iterator
from typing import Any


QUESTION_PATTERNS: dict[str, tuple[str, ...]] = {
    "brand": ("brand", "logo", "company", "maker"),
    "number": ("how many", "what number", "what is the number", "what time", "what year"),
    "color": ("what color", "which color"),
    "location": ("where", "which city", "which state", "which country"),
    "date_time": ("what date", "what day", "what month", "what year", "what time"),
    "price_quantity": ("how much", "price", "cost", "quantity"),
    "person_name": ("who", "what is the name"),
    "yes_no": ("is there", "does this", "do you", "are there"),
}


def load_textvqa_split(dataset_name: str, split: str):
    from datasets import load_dataset

    return load_dataset(dataset_name, split=split)


def infer_question_category(question: str) -> str:
    lowered = question.strip().lower()
    for category, patterns in QUESTION_PATTERNS.items():
        if any(pattern in lowered for pattern in patterns):
            return category
    if "what" in lowered:
        return "what_reading"
    return "other"


def iter_textvqa_samples(dataset, start_index: int = 0, max_samples: int | None = None) -> Iterator[dict[str, Any]]:
    stop = len(dataset) if max_samples is None else min(len(dataset), start_index + max_samples)
    for index in range(start_index, stop):
        sample = dataset[index]
        yield {
            "dataset_index": index,
            "image_id": sample["image_id"],
            "question_id": int(sample["question_id"]),
            "question": sample["question"],
            "answers": sample["answers"],
            "ocr_tokens": sample.get("ocr_tokens", []),
            "image": sample["image"],
            "image_width": sample.get("image_width"),
            "image_height": sample.get("image_height"),
            "category": infer_question_category(sample["question"]),
        }

