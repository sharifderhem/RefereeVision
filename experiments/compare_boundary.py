from __future__ import annotations

import argparse
import sys

from football_referee.boundary_reporting import (
    DEFAULT_BOOTSTRAP_RESAMPLES,
    DEFAULT_BOOTSTRAP_SEED,
    write_boundary_comparison,
)


def _reject_test_arguments(parser: argparse.ArgumentParser, argv: list[str]) -> None:
    if any(argument == "--test" or argument == "--evaluate-test" or argument.startswith("--test-") for argument in argv):
        parser.error("BoundaryVAR comparison is validation-only; test arguments are refused")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare explicit BoundaryVAR best-checkpoint validation runs")
    parser.add_argument(
        "--run",
        action="append",
        required=True,
        help="Explicit run directory containing run.json and predictions.csv; repeat for every run",
    )
    parser.add_argument("--output", required=True, help="Output prefix for CSV, JSON, and Markdown reports")
    parser.add_argument("--resamples", type=int, default=DEFAULT_BOOTSTRAP_RESAMPLES)
    parser.add_argument("--bootstrap-seed", type=int, default=DEFAULT_BOOTSTRAP_SEED)
    argv = sys.argv[1:]
    _reject_test_arguments(parser, argv)
    args = parser.parse_args(argv)
    if args.resamples < 1:
        parser.error("--resamples must be positive")

    paths = write_boundary_comparison(
        args.run,
        args.output,
        resamples=args.resamples,
        bootstrap_seed=args.bootstrap_seed,
    )
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()
