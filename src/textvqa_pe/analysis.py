from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from textvqa_pe.metrics import build_category_table, load_jsonl


def load_summary(run_dir: Path) -> dict:
    with (run_dir / "summary.json").open("r", encoding="utf-8") as handle:
        return json.load(handle)


def build_leaderboard(run_dirs: Iterable[Path]) -> pd.DataFrame:
    rows = []
    for run_dir in run_dirs:
        summary = load_summary(run_dir)
        rows.append(
            {
                "run_name": run_dir.name,
                "num_examples": summary["num_examples"],
                "exact_match_accuracy": summary["exact_match_accuracy"],
                "vqa_consensus_accuracy": summary["vqa_consensus_accuracy"],
                "bleu": summary["bleu"],
                "meteor": summary["meteor"],
                "rougeL": summary["rougeL"],
                "precision": summary["precision"],
                "recall": summary["recall"],
                "f1": summary["f1"],
            }
        )
    return pd.DataFrame(rows).sort_values(by="exact_match_accuracy", ascending=False)


def save_leaderboard_plot(df: pd.DataFrame, output_path: Path) -> None:
    if df.empty:
        return
    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(10, 5))
    plot_df = df.sort_values(by="exact_match_accuracy", ascending=False)
    sns.barplot(data=plot_df, x="run_name", y="exact_match_accuracy", palette="crest")
    plt.xticks(rotation=25, ha="right")
    plt.ylabel("Exact Match Accuracy")
    plt.xlabel("Run")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def save_metric_comparison_plot(df: pd.DataFrame, output_path: Path) -> None:
    if df.empty:
        return
    plot_df = df.melt(
        id_vars=["run_name"],
        value_vars=["exact_match_accuracy", "f1", "rougeL", "meteor"],
        var_name="metric",
        value_name="value",
    )
    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(11, 6))
    sns.barplot(data=plot_df, x="metric", y="value", hue="run_name")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def build_qualitative_examples(run_dirs: list[Path], max_examples: int = 24) -> pd.DataFrame:
    if len(run_dirs) < 2:
        return pd.DataFrame()

    baseline_dir = run_dirs[0]
    candidate_dir = max(run_dirs[1:], key=lambda path: load_summary(path)["exact_match_accuracy"])
    baseline_records = pd.DataFrame(load_jsonl(baseline_dir / "predictions.jsonl"))
    candidate_records = pd.DataFrame(load_jsonl(candidate_dir / "predictions.jsonl"))
    if baseline_records.empty or candidate_records.empty:
        return pd.DataFrame()

    merged = baseline_records.merge(
        candidate_records,
        on="question_id",
        suffixes=("_baseline", "_candidate"),
    )

    improved = merged[
        (merged["exact_match_baseline"] < 1.0) & (merged["exact_match_candidate"] >= 1.0)
    ].copy()
    regressed = merged[
        (merged["exact_match_baseline"] >= 1.0) & (merged["exact_match_candidate"] < 1.0)
    ].copy()
    stubborn = merged[
        (merged["exact_match_baseline"] < 1.0) & (merged["exact_match_candidate"] < 1.0)
    ].copy()

    frames = []
    for label, frame in (
        ("improved", improved.head(max_examples // 3)),
        ("regressed", regressed.head(max_examples // 3)),
        ("still_wrong", stubborn.head(max_examples // 3)),
    ):
        if frame.empty:
            continue
        frame = frame.copy()
        frame["comparison_label"] = label
        frames.append(frame)

    if not frames:
        return pd.DataFrame()

    output = pd.concat(frames, ignore_index=True)
    columns = [
        "comparison_label",
        "question_id",
        "image_id_baseline",
        "question_baseline",
        "answers_baseline",
        "ocr_tokens_baseline",
        "prediction_baseline",
        "prediction_candidate",
        "error_type_baseline",
        "error_type_candidate",
    ]
    return output[columns]


def build_error_breakdown(run_dirs: list[Path]) -> pd.DataFrame:
    rows = []
    for run_dir in run_dirs:
        records = pd.DataFrame(load_jsonl(run_dir / "predictions.jsonl"))
        if records.empty:
            continue
        breakdown = records["error_type"].value_counts().reset_index()
        breakdown.columns = ["error_type", "count"]
        breakdown["run_name"] = run_dir.name
        rows.append(breakdown)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def generate_report_assets(run_dirs: list[Path], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    leaderboard = build_leaderboard(run_dirs)
    leaderboard.to_csv(output_dir / "leaderboard.csv", index=False)
    save_leaderboard_plot(leaderboard, output_dir / "leaderboard.png")
    save_metric_comparison_plot(leaderboard, output_dir / "metric_comparison.png")

    summaries = {run_dir.name: load_summary(run_dir) for run_dir in run_dirs}
    category_table = build_category_table(summaries)
    if not category_table.empty:
        category_table.to_csv(output_dir / "category_breakdown.csv", index=False)

    examples = build_qualitative_examples(run_dirs)
    if not examples.empty:
        examples.to_csv(output_dir / "qualitative_examples.csv", index=False)

    error_breakdown = build_error_breakdown(run_dirs)
    if not error_breakdown.empty:
        error_breakdown.to_csv(output_dir / "error_breakdown.csv", index=False)
