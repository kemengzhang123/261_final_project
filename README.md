# TextVQA Prompt Engineering Final Project

This repository is a reproducible project scaffold for the `prompt engineering` option in the final project described in [Final Project.pdf](./Final%20Project.pdf).

It is built around:

- Dataset: `lmms-lab/textvqa`
- Model: `Qwen/Qwen2.5-VL-3B-Instruct`
- Task: zero-shot evaluation plus prompt-engineering ablations
- Outputs: metrics, plots, qualitative examples, error analysis, and report-ready tables

## What This Covers

The codebase maps directly to the assignment requirements:

- Data loading and preprocessing pipeline
- Model initialization and configuration
- Zero-shot baseline
- Prompt engineering experiments
- Inference and evaluation
- Result visualization and analysis

## Experiment Design

The default ablation suite includes four prompt styles:

1. `vanilla_short`
2. `ocr_constrained`
3. `ocr_reasoned_short`
4. `evidence_selection`

Recommended workflow:

1. Run a smoke test on `50-100` validation samples
2. Compare prompt variants on `300-500` validation samples
3. Run the strongest prompts on full validation
4. Generate tables, plots, and qualitative examples

## Quick Start

Install dependencies:

```bash
pip install -r requirements.txt
pip install -e .
```

Run a smoke test:

```bash
python scripts/run_experiment.py --config configs/qwen25_vl_baseline.yaml --max-samples 64
```

Run the ablation suite:

```bash
python scripts/run_ablation.py --config configs/qwen25_vl_ablation.yaml --max-samples 256
```

Generate report assets from existing runs:

```bash
python scripts/generate_report_assets.py \
  --run-dirs outputs/qwen25vl_baseline \
             outputs/qwen25vl_ocr \
             outputs/qwen25vl_ocr_reasoning \
             outputs/qwen25vl_evidence \
  --output-dir outputs/report_assets
```

## Output Structure

Each run writes to `outputs/<run_name>/`:

- `predictions.jsonl`: one row per evaluated sample
- `summary.json`: aggregate metrics
- `config_resolved.yaml`: resolved configuration for reproducibility

The report asset script writes:

- `leaderboard.csv`
- `leaderboard.png`
- `category_breakdown.csv`
- `qualitative_examples.csv`
- `error_breakdown.csv`

## Colab

Use [colab/TextVQA_Prompt_Engineering.ipynb](./colab/TextVQA_Prompt_Engineering.ipynb) for a Colab-friendly workflow with:

- dependency install
- Drive mount
- ablation run
- plot generation
- zip export

## Notes

- Public `test` split answers are blank in the Hugging Face dataset mirror, so local metric reporting should focus on `validation`.
- `LLM-as-a-Judge` is supported as an optional step if you set `OPENAI_API_KEY` and pass `--llm-judge-model`.
- The code defaults to resumable runs: if `predictions.jsonl` already exists, the runner skips completed `question_id`s.

