from __future__ import annotations

import argparse
from pathlib import Path

from textvqa_pe.analysis import generate_report_assets
from textvqa_pe.config import load_ablation_configs
from textvqa_pe.experiment import run_experiment
from textvqa_pe.modeling import QwenVLRunner


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the TextVQA prompt-ablation suite.")
    parser.add_argument("--config", required=True, help="Path to ablation YAML config.")
    parser.add_argument("--max-samples", type=int, default=None, help="Override config max_samples.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override config batch_size.")
    parser.add_argument("--output-root", default=None, help="Override output root directory.")
    parser.add_argument("--llm-judge-model", default=None, help="Optional OpenAI model name.")
    parser.add_argument("--skip-analysis", action="store_true", help="Skip report asset generation.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configs = load_ablation_configs(Path(args.config))
    for config in configs:
        if args.max_samples is not None:
            config.max_samples = args.max_samples
        if args.batch_size is not None:
            config.batch_size = args.batch_size
        if args.output_root is not None:
            config.output_root = args.output_root
        if args.llm_judge_model is not None:
            config.llm_judge_model = args.llm_judge_model

    shared_runner = QwenVLRunner(
        model_name=configs[0].model_name,
        device=configs[0].device,
    )
    run_dirs = []
    for config in configs:
        run_dir = run_experiment(config, model_runner=shared_runner)
        run_dirs.append(run_dir)

    if not args.skip_analysis:
        output_dir = Path(configs[0].output_root) / "report_assets"
        generate_report_assets(run_dirs, output_dir)
        print(output_dir)


if __name__ == "__main__":
    main()

