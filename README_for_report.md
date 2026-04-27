# Report Handoff Notes

This note is for whoever is writing the final report from the current codebase and outputs.

## What We Built

This project implements the `prompt engineering` track of the final project on `TextVQA`.

The system does the following:

- Loads the `lmms-lab/textvqa` dataset from Hugging Face
- Runs a vision-language model on image + question inputs
- Compares several prompt styles without changing model parameters
- Computes evaluation metrics and exports report-ready artifacts

The main model used here is:

- `Qwen/Qwen2.5-VL-3B-Instruct`

The prompt variants that were tested are:

- `qwen25vl_baseline`
- `qwen25vl_ocr`
- `qwen25vl_ocr_reasoning`
- `qwen25vl_evidence`

## What Has Already Been Run

The current saved experimental results are from a `256-example validation subset` and are stored in:

- `outputs/colab_ablation_256/`

This is the main result folder to use for the current report draft.

There is also a local one-example smoke test in:

- `outputs/local_smoke_test/`

That folder is only for debugging and should not be used as the main report result.

## Main Finding So Far

From the current `256-example` ablation:

- Best prompt: `qwen25vl_ocr_reasoning`
- Exact match accuracy: `0.84375`
- Baseline exact match accuracy: `0.82421875`

Interpretation:

- Adding OCR tokens alone did not help consistently
- The strongest result came from combining OCR tokens with a stronger reasoning-oriented instruction
- This supports the core prompt-engineering claim of the project

## Where the Important Files Are

### Per-run outputs

Each run folder contains:

- `config_resolved.yaml`: exact config used for that run
- `predictions.jsonl`: one prediction record per example
- `summary.json`: aggregate metrics for that run

Relevant run folders:

- `outputs/colab_ablation_256/qwen25vl_baseline/`
- `outputs/colab_ablation_256/qwen25vl_ocr/`
- `outputs/colab_ablation_256/qwen25vl_ocr_reasoning/`
- `outputs/colab_ablation_256/qwen25vl_evidence/`

### Report-ready assets

These files are already prepared for the report:

- `outputs/colab_ablation_256/report_assets/leaderboard.csv`
- `outputs/colab_ablation_256/report_assets/leaderboard.png`
- `outputs/colab_ablation_256/report_assets/metric_comparison.png`
- `outputs/colab_ablation_256/report_assets/category_breakdown.csv`
- `outputs/colab_ablation_256/report_assets/error_breakdown.csv`
- `outputs/colab_ablation_256/report_assets/qualitative_examples.csv`

## How To Use The Outputs In The Report

### 1. Overall results table

Use:

- `report_assets/leaderboard.csv`

This is the main comparison table for:

- baseline vs prompt-engineered variants
- exact match accuracy
- consensus accuracy
- BLEU, METEOR, ROUGE-L
- precision, recall, F1

### 2. Main figure

Use:

- `report_assets/leaderboard.png`
- `report_assets/metric_comparison.png`

These are suitable for the Results section.

### 3. Category-level analysis

Use:

- `report_assets/category_breakdown.csv`

This supports statements like:

- which question types improved the most
- whether OCR-aware prompting helped more on brand, name, or reading-heavy questions

### 4. Error analysis

Use:

- `report_assets/error_breakdown.csv`

This supports the failure analysis section.

The current error labels include:

- `correct`
- `reasoning_failure`
- `ocr_miss`
- `ocr_confusion`
- `near_miss`
- `verbose_format_error`

### 5. Qualitative examples

Use:

- `report_assets/qualitative_examples.csv`

This file is for case studies:

- examples where the improved prompt fixed a baseline error
- examples where both prompts still failed
- examples where output formatting or OCR confusion caused mistakes

## What To Say About The Current Results

A safe summary for the current draft is:

> We evaluated a zero-shot baseline and several prompt-engineered variants on a 256-example subset of the TextVQA validation split using Qwen2.5-VL-3B-Instruct. The best-performing prompt was the OCR-reasoning variant, which improved exact-match accuracy from 82.42% to 84.38% over the baseline. This suggests that prompt engineering can improve TextVQA performance, but the gains depend on how OCR evidence is incorporated rather than simply adding OCR tokens to the prompt.

Important:

- The current ablation result is based on `256 validation examples`
- Do not describe this as the full validation-set result

## If More Experiments Are Needed

If the report needs a stronger final result, the next recommended runs are:

1. Full validation for `qwen25vl_baseline`
2. Full validation for `qwen25vl_ocr_reasoning`

There is no strong reason to fully scale `qwen25vl_ocr` or `qwen25vl_evidence` based on the current 256-example comparison.

## Commands For Additional Runs

Run a single experiment:

```bash
python scripts/run_experiment.py --config configs/qwen25_vl_baseline.yaml
```

Run the current ablation suite:

```bash
python scripts/run_ablation.py --config configs/qwen25_vl_ablation.yaml --max-samples 256
```

To scale to full validation, remove `--max-samples 256`.

## Suggested Report Structure

The current outputs are enough to draft:

- Task overview and motivation
- Model and prompt design
- Experimental setup
- Ablation results
- Error analysis
- Preliminary conclusion

If a stronger final experimental section is needed, add the full-validation comparison for:

- `baseline`
- `ocr_reasoning`

