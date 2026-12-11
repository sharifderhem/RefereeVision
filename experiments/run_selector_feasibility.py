from __future__ import annotations

import argparse
import sys

from football_referee.selector_feasibility import run_selector_feasibility


def _reject_test_arguments(parser: argparse.ArgumentParser, argv: list[str]) -> None:
    if any(argument == "--test" or argument == "--evaluate-test" or argument.startswith("--test-") for argument in argv):
        parser.error("Selector feasibility is validation-history-only; test arguments are refused")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Replay the frozen no-retraining candidate/max selector-feasibility screen"
    )
    parser.add_argument(
        "--config",
        default="configs/experiments/boundaryvar-selector-feasibility.yaml",
        help="Frozen protocol path; any content change is refused by its canonical hash",
    )
    argv = sys.argv[1:]
    _reject_test_arguments(parser, argv)
    args = parser.parse_args(argv)
    for path in run_selector_feasibility(args.config):
        print(path)


if __name__ == "__main__":
    main()
