from __future__ import annotations

import argparse
import sys

from football_referee.pooling_reporting import write_pooling_comparison


def _reject_test_arguments(parser: argparse.ArgumentParser, argv: list[str]) -> None:
    if any(argument == "--test" or argument == "--evaluate-test" or argument.startswith("--test-") for argument in argv):
        parser.error("Pooling comparison is validation-only; test arguments are refused")


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit and compare the pre-registered BoundaryVAR pooling study")
    parser.add_argument("--study", required=True, help="Explicit completed pooling study_manifest.json path")
    parser.add_argument("--config", default="configs/experiments/boundaryvar-pooling.yaml")
    parser.add_argument("--output", help="Output directory; defaults to the frozen reporting.output_prefix")
    parser.add_argument("--smoke", action="store_true", help="Label the complete report as non-scientific pipeline validation")
    parser.add_argument("--resamples", type=int, help="Non-scientific smoke bootstrap override; refused without --smoke")
    argv = sys.argv[1:]
    _reject_test_arguments(parser, argv)
    args = parser.parse_args(argv)
    if args.resamples is not None and not args.smoke:
        parser.error("--resamples requires --smoke; the scientific resample count is frozen at 10000")
    if args.resamples is not None and args.resamples < 1:
        parser.error("--resamples must be positive")
    paths = write_pooling_comparison(
        args.study,
        args.config,
        args.output,
        smoke=args.smoke,
        resamples=args.resamples,
    )
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()
