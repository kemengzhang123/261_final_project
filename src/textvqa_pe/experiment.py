from __future__ import annotations

import json
import random
from itertools import islice
from pathlib import Path
from typing import Iterable

import numpy as np
from tqdm import tqdm

from textvqa_pe.config import ExperimentConfig, dump_config
from textvqa_pe.data import iter_textvqa_samples, load_textvqa_split
from textvqa_pe.llm_judge import score_with_llm_judge
from textvqa_pe.metrics import compute_run_summary, load_jsonl, score_prediction_record, write_summary
from textvqa_pe.modeling import QwenVLRunner
from textvqa_pe.prompts import build_prompt


def batched(iterable: Iterable[dict], batch_size: int) -> Iterable[list[dict]]:
    iterator = iter(iterable)
    while True:
        chunk = list(islice(iterator, batch_size))
        if not chunk:
            return
        yield chunk


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def load_completed_question_ids(predictions_path: Path) -> set[int]:
    completed = set()
    for row in load_jsonl(predictions_path):
        completed.add(int(row["question_id"]))
    return completed


def append_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _build_run_dir(config: ExperimentConfig) -> Path:
    run_dir = Path(config.output_root) / config.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def run_experiment(
    config: ExperimentConfig,
    model_runner: QwenVLRunner | None = None,
) -> Path:
    set_seed(config.seed)
    run_dir = _build_run_dir(config)
    dump_config(config, run_dir / "config_resolved.yaml")

    predictions_path = run_dir / "predictions.jsonl"
    if predictions_path.exists() and not config.resume:
        predictions_path.unlink()

    dataset = load_textvqa_split(config.dataset_name, config.split)
    estimated_total = len(dataset) - config.start_index
    if config.max_samples is not None:
        estimated_total = min(estimated_total, config.max_samples)

    selected_question_ids = {
        int(dataset[index]["question_id"])
        for index in range(config.start_index, config.start_index + estimated_total)
    }
    completed_question_ids = load_completed_question_ids(predictions_path) if config.resume else set()
    completed_question_ids &= selected_question_ids

    sample_iterator = iter_textvqa_samples(
        dataset,
        start_index=config.start_index,
        max_samples=config.max_samples,
    )

    local_runner = model_runner or QwenVLRunner(config.model_name, device=config.device)
    pending_rows: list[dict] = []

    progress = tqdm(total=estimated_total, desc=config.run_name)
    if completed_question_ids:
        progress.update(len(completed_question_ids))

    for batch in batched(sample_iterator, config.batch_size):
        active_batch = [sample for sample in batch if sample["question_id"] not in completed_question_ids]
        if not active_batch:
            continue

        prompts = [
            build_prompt(
                question=sample["question"],
                ocr_tokens=sample["ocr_tokens"],
                prompt_style=config.prompt_style,
                max_ocr_tokens=config.max_ocr_tokens,
            )
            for sample in active_batch
        ]
        images = [sample["image"] for sample in active_batch]
        predictions = local_runner.generate_batch(images, prompts, config.generation)

        for sample, prompt, prediction in zip(active_batch, prompts, predictions):
            record = {
                "dataset_index": sample["dataset_index"],
                "image_id": sample["image_id"],
                "question_id": sample["question_id"],
                "question": sample["question"],
                "answers": sample["answers"],
                "ocr_tokens": sample["ocr_tokens"],
                "category": sample["category"],
                "prompt_style": config.prompt_style,
                "prompt_text": prompt,
                "prediction": prediction,
            }
            pending_rows.append(score_prediction_record(record))
            completed_question_ids.add(sample["question_id"])
            progress.update(1)

        if len(pending_rows) >= config.save_every:
            append_jsonl(predictions_path, pending_rows)
            pending_rows = []

    if pending_rows:
        append_jsonl(predictions_path, pending_rows)
    progress.close()

    records = load_jsonl(predictions_path)
    if config.llm_judge_model:
        records = score_with_llm_judge(records, config.llm_judge_model)
        with predictions_path.open("w", encoding="utf-8") as handle:
            for row in records:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = compute_run_summary(records)
    write_summary(summary, run_dir / "summary.json")
    return run_dir
