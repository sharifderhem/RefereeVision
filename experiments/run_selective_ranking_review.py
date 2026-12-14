from __future__ import annotations

import argparse
import json
import sys

from football_referee.selective_ranking_review import (
    ReviewError,
    audit_selective_ranking_review,
    load_selective_ranking_review_config,
    run_selective_ranking_review,
)


DEFAULT_CONFIG = "configs/experiments/boundaryvar-selective-ranking-review.yaml"


def _reject_test_arguments(parser: argparse.ArgumentParser, argv: list[str]) -> None:
    for argument in argv:
        normalized = argument.lstrip("-")
        if normalized in {"test", "evaluate-test"} or normalized.startswith("test-"):
            parser.error("BoundaryVAR selective-ranking review is validation-only; test arguments are refused")


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit or run the frozen validation-only BoundaryVAR selective-ranking review")
    subparsers = parser.add_subparsers(dest="command", required=True)
    commands = {}
    for name, help_text in (
        ("validate-config", "Validate the immutable protocol without reading scientific inputs"),
        ("audit", "Audit saved inputs and legacy scalar checks without computing ensemble outcomes"),
        ("run", "Run only with an explicit passed audit and independent approval"),
    ):
        command = subparsers.add_parser(name, help=help_text)
        command.add_argument("--config", default=DEFAULT_CONFIG, help="Frozen selective-ranking-review YAML")
        commands[name] = command
    commands["run"].add_argument("--audit", required=True, help="Explicit passed audit directory")
    commands["run"].add_argument("--approval", required=True, help="Separate independent approval JSON")
    argv = sys.argv[1:]
    _reject_test_arguments(parser, argv)
    args = parser.parse_args(argv)
    try:
        if args.command == "validate-config":
            config = load_selective_ranking_review_config(args.config)
            print(json.dumps({
                "status": "valid",
                "config_path": config["config_path"],
                "config_file_sha256": config["config_file_sha256"],
                "canonical_config_sha256": config["canonical_config_sha256"],
            }, indent=2))
        elif args.command == "audit":
            output_dir, passed = audit_selective_ranking_review(args.config)
            print(output_dir)
            if not passed:
                raise SystemExit(1)
        else:
            for path in run_selective_ranking_review(args.config, args.audit, args.approval):
                print(path)
    except ReviewError as error:
        parser.exit(1, f"error: {error}\n")


if __name__ == "__main__":
    main()
