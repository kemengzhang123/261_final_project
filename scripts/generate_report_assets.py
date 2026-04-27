from __future__ import annotations

import argparse
from pathlib import Path

from textvqa_pe.analysis import generate_report_assets


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate report assets from completed runs.")
    parser.add_argument(
        "--run-dirs",
        nargs="+",
        required=True,
        help="One or more run directories containing predictions.jsonl and summary.json.",
    )
    parser.add_argument("--output-dir", required=True, help="Directory for plots and CSV exports.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_dirs = [Path(path) for path in args.run_dirs]
    output_dir = Path(args.output_dir)
    generate_report_assets(run_dirs, output_dir)
    print(output_dir)


if __name__ == "__main__":
    main()

