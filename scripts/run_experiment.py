from __future__ import annotations

import argparse
from pathlib import Path

from textvqa_pe.config import load_experiment_config
from textvqa_pe.experiment import run_experiment


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a single TextVQA experiment.")
    parser.add_argument("--config", required=True, help="Path to an experiment YAML config.")
    parser.add_argument("--max-samples", type=int, default=None, help="Override config max_samples.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override config batch_size.")
    parser.add_argument("--output-root", default=None, help="Override output root directory.")
    parser.add_argument("--llm-judge-model", default=None, help="Optional OpenAI model name.")
    parser.add_argument("--no-resume", action="store_true", help="Disable resume behavior.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_experiment_config(Path(args.config))
    if args.max_samples is not None:
        config.max_samples = args.max_samples
    if args.batch_size is not None:
        config.batch_size = args.batch_size
    if args.output_root is not None:
        config.output_root = args.output_root
    if args.llm_judge_model is not None:
        config.llm_judge_model = args.llm_judge_model
    if args.no_resume:
        config.resume = False

    run_dir = run_experiment(config)
    print(run_dir)


if __name__ == "__main__":
    main()

