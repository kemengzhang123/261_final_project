"""
generate_figures.py
-------------------
Generates all figures and tables needed for the report.
Run from the project root:
    python generate_figures.py

Output files saved to: outputs/colab_ablation_256/report_assets/
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import seaborn as sns

# ── Paths ────────────────────────────────────────────────────────────────────
ASSETS_DIR = Path("outputs/colab_ablation_256/report_assets")
ASSETS_DIR.mkdir(parents=True, exist_ok=True)

# ── Nice display names for prompt variants ───────────────────────────────────
DISPLAY_NAMES = {
    "qwen25vl_baseline":     "Baseline",
    "qwen25vl_ocr":          "OCR",
    "qwen25vl_ocr_reasoning":"OCR+Reasoning",
    "qwen25vl_evidence":     "Evidence",
}

COLORS = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]

sns.set_theme(style="whitegrid", font_scale=1.1)


# ── 1. Main Results Table (printed + saved as CSV) ───────────────────────────
def make_results_table() -> pd.DataFrame:
    df = pd.read_csv(ASSETS_DIR / "leaderboard.csv")
    df["run_name"] = df["run_name"].map(DISPLAY_NAMES)
    cols = ["run_name", "exact_match_accuracy", "vqa_consensus_accuracy",
            "f1", "bleu", "meteor", "rougeL"]
    df = df[cols].copy()
    df.columns = ["Variant", "Exact Match", "VQA Consensus", "F1",
                  "BLEU", "METEOR", "ROUGE-L"]
    for col in df.columns[1:]:
        df[col] = df[col].map(lambda x: f"{x:.4f}")
    df.to_csv(ASSETS_DIR / "results_table_formatted.csv", index=False)
    print("Saved: results_table_formatted.csv")
    print(df.to_string(index=False))
    return df


# ── 2. Exact Match Bar Chart (prettier version) ──────────────────────────────
def plot_exact_match_bar():
    df = pd.read_csv(ASSETS_DIR / "leaderboard.csv")
    df["display"] = df["run_name"].map(DISPLAY_NAMES)
    df = df.sort_values("exact_match_accuracy", ascending=False)

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(df["display"], df["exact_match_accuracy"],
                  color=COLORS[:len(df)], edgecolor="white", linewidth=1.2, width=0.55)

    # Value labels on bars
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.003,
                f"{h:.1%}", ha="center", va="bottom", fontsize=11, fontweight="bold")

    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Exact Match Accuracy", fontsize=12)
    ax.set_xlabel("Prompt Variant", fontsize=12)
    ax.set_title("Zero-shot Exact Match Accuracy by Prompt Variant\n(256-sample validation subset)",
                 fontsize=13, fontweight="bold")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
    plt.tight_layout()
    plt.savefig(ASSETS_DIR / "exact_match_bar.png", dpi=200, bbox_inches="tight")
    plt.close()
    print("Saved: exact_match_bar.png")


# ── 3. Multi-Metric Grouped Bar Chart ────────────────────────────────────────
def plot_multi_metric():
    df = pd.read_csv(ASSETS_DIR / "leaderboard.csv")
    df["display"] = df["run_name"].map(DISPLAY_NAMES)

    metrics = ["exact_match_accuracy", "f1", "rougeL", "meteor"]
    metric_labels = ["Exact Match", "F1", "ROUGE-L", "METEOR"]

    x = np.arange(len(metrics))
    width = 0.18
    fig, ax = plt.subplots(figsize=(10, 6))

    for i, (_, row) in enumerate(df.iterrows()):
        vals = [row[m] for m in metrics]
        offset = (i - len(df) / 2 + 0.5) * width
        bars = ax.bar(x + offset, vals, width, label=row["display"],
                      color=COLORS[i % len(COLORS)], edgecolor="white", linewidth=0.8)

    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, fontsize=12)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_ylim(0, 1.05)
    ax.set_title("Multi-Metric Comparison Across Prompt Variants\n(256-sample validation subset)",
                 fontsize=13, fontweight="bold")
    ax.legend(title="Variant", fontsize=10, title_fontsize=10)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
    plt.tight_layout()
    plt.savefig(ASSETS_DIR / "multi_metric_comparison.png", dpi=200, bbox_inches="tight")
    plt.close()
    print("Saved: multi_metric_comparison.png")


# ── 4. Category Breakdown Heatmap ────────────────────────────────────────────
def plot_category_heatmap():
    df = pd.read_csv(ASSETS_DIR / "category_breakdown.csv")
    df["run_name"] = df["run_name"].map(DISPLAY_NAMES)

    # Pivot to matrix: rows=category, cols=variant
    pivot = df.pivot(index="category", columns="run_name", values="exact_match_accuracy")
    # Reorder columns
    col_order = [DISPLAY_NAMES[k] for k in DISPLAY_NAMES if DISPLAY_NAMES[k] in pivot.columns]
    pivot = pivot[col_order]

    # Rename categories nicely
    pivot.index = pivot.index.str.replace("_", " ").str.title()

    fig, ax = plt.subplots(figsize=(9, 6))
    sns.heatmap(
        pivot, annot=True, fmt=".2f", cmap="YlGn",
        vmin=0.0, vmax=1.0, linewidths=0.5,
        annot_kws={"size": 11}, ax=ax,
        cbar_kws={"label": "Exact Match Accuracy"},
    )
    ax.set_title("Per-Category Exact Match Accuracy by Prompt Variant",
                 fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Prompt Variant", fontsize=11)
    ax.set_ylabel("Question Category", fontsize=11)
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(ASSETS_DIR / "category_heatmap.png", dpi=200, bbox_inches="tight")
    plt.close()
    print("Saved: category_heatmap.png")


# ── 5. Error Breakdown Stacked Bar Chart ─────────────────────────────────────
def plot_error_breakdown():
    df = pd.read_csv(ASSETS_DIR / "error_breakdown.csv")
    df["run_name"] = df["run_name"].map(DISPLAY_NAMES)

    # Pivot: rows=variant, cols=error_type
    pivot = df.pivot_table(index="run_name", columns="error_type",
                           values="count", aggfunc="sum", fill_value=0)

    # Order: correct first, then errors
    error_order = ["correct", "ocr_miss", "ocr_confusion",
                   "near_miss", "reasoning_failure", "verbose_format_error"]
    error_order = [e for e in error_order if e in pivot.columns]
    pivot = pivot[error_order]

    # Order rows by exact match (best first)
    leaderboard = pd.read_csv(ASSETS_DIR / "leaderboard.csv")
    leaderboard["display"] = leaderboard["run_name"].map(DISPLAY_NAMES)
    row_order = leaderboard.sort_values("exact_match_accuracy", ascending=False)["display"].tolist()
    pivot = pivot.reindex([r for r in row_order if r in pivot.index])

    # Nice colors for error types
    error_colors = {
        "correct":              "#55A868",
        "ocr_miss":             "#4C72B0",
        "ocr_confusion":        "#8172B2",
        "near_miss":            "#CCB974",
        "reasoning_failure":    "#C44E52",
        "verbose_format_error": "#DD8452",
    }
    colors = [error_colors.get(e, "#999999") for e in error_order]

    ax = pivot.plot(kind="bar", stacked=True, color=colors,
                    figsize=(10, 6), edgecolor="white", linewidth=0.5)
    ax.set_title("Error Type Distribution by Prompt Variant",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Prompt Variant", fontsize=12)
    ax.set_ylabel("Number of Examples", fontsize=12)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=15, ha="right")

    # Clean legend labels
    handles, labels = ax.get_legend_handles_labels()
    labels = [l.replace("_", " ").title() for l in labels]
    ax.legend(handles, labels, title="Error Type", bbox_to_anchor=(1.02, 1),
              loc="upper left", fontsize=10)
    plt.tight_layout()
    plt.savefig(ASSETS_DIR / "error_breakdown_stacked.png", dpi=200, bbox_inches="tight")
    plt.close()
    print("Saved: error_breakdown_stacked.png")


# ── 6. Qualitative Examples Table ────────────────────────────────────────────
def make_qualitative_table():
    df = pd.read_csv(ASSETS_DIR / "qualitative_examples.csv")

    # Pick 1 from each label
    rows = []
    for label in ["improved", "regressed", "still_wrong"]:
        subset = df[df["comparison_label"] == label]
        if not subset.empty:
            rows.append(subset.iloc[0])

    if not rows:
        print("No qualitative examples found.")
        return

    out = pd.DataFrame(rows)[[
        "comparison_label", "question_baseline",
        "answers_baseline", "prediction_baseline", "prediction_candidate"
    ]]
    out.columns = ["Label", "Question", "Ground Truth", "Baseline Pred", "OCR+Reasoning Pred"]
    out.to_csv(ASSETS_DIR / "qualitative_table.csv", index=False)
    print("Saved: qualitative_table.csv")
    print(out.to_string(index=False))


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Generating all report figures...\n")
    make_results_table()
    print()
    plot_exact_match_bar()
    plot_multi_metric()
    plot_category_heatmap()
    plot_error_breakdown()
    make_qualitative_table()
    print(f"\nAll figures saved to: {ASSETS_DIR.resolve()}")
