from __future__ import annotations

import argparse
import sys

from football_referee.threshold_reporting import run_threshold_study


def _reject_test_arguments(parser: argparse.ArgumentParser, argv: list[str]) -> None:
    if any(argument == "--test" or argument == "--evaluate-test" or argument.startswith("--test-") for argument in argv):
        parser.error("Operating-threshold study is validation-only; test arguments are refused")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the fully pre-registered six-checkpoint validation-only operating-threshold study")
    parser.add_argument("--config", default="configs/experiments/boundaryvar-operating-thresholds.yaml")
    parser.add_argument("--output-root", help="Optional root below the repository's ignored artifacts directory")
    argv = sys.argv[1:]
    _reject_test_arguments(parser, argv)
    args = parser.parse_args(argv)
    paths = run_threshold_study(args.config, args.output_root)
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()
