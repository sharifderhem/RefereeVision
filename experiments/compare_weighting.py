from __future__ import annotations

import argparse
import sys

from football_referee.weighting_reporting import (
    DEFAULT_BOOTSTRAP_RESAMPLES,
    DEFAULT_BOOTSTRAP_SEED,
    write_weighting_comparison,
)


def _reject_test_arguments(parser: argparse.ArgumentParser, argv: list[str]) -> None:
    if any(argument == "--test" or argument == "--evaluate-test" or argument.startswith("--test-") for argument in argv):
        parser.error("Class-weighting comparison is validation-only; test arguments are refused")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare explicit paired validation-only class-weighting studies")
    parser.add_argument("--unweighted-study", required=True, help="Explicit unweighted study_manifest.json path")
    parser.add_argument("--weighted-study", required=True, help="Explicit class-weighted study_manifest.json path")
    parser.add_argument(
        "--weighting-mode",
        choices=("binary_offence", "binary_offence_component"),
        default="binary_offence",
        help="Whole-joint weighting or binary-component-only weighting",
    )
    parser.add_argument("--output", required=True, help="Output prefix for JSON, Markdown, paired CSV, and bootstrap CSV")
    parser.add_argument("--resamples", type=int, default=DEFAULT_BOOTSTRAP_RESAMPLES)
    parser.add_argument("--bootstrap-seed", type=int, default=DEFAULT_BOOTSTRAP_SEED)
    argv = sys.argv[1:]
    _reject_test_arguments(parser, argv)
    args = parser.parse_args(argv)
    if args.resamples < 1:
        parser.error("--resamples must be positive")

    paths = write_weighting_comparison(
        args.unweighted_study,
        args.weighted_study,
        args.output,
        resamples=args.resamples,
        bootstrap_seed=args.bootstrap_seed,
        weighted_mode=args.weighting_mode,
    )
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()
