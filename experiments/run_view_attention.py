from __future__ import annotations

import argparse
import json
import sys

from football_referee.direct_joint import DirectJointError
from football_referee.view_attention import (
    _implementation_source,
    audit_view_attention,
    load_view_attention_config,
    report_view_attention,
    run_view_attention,
    smoke_view_attention,
)


DEFAULT_CONFIG = "configs/experiments/boundaryvar-view-attention.yaml"


def _reject_test_arguments(parser: argparse.ArgumentParser, argv: list[str]) -> None:
    for argument in argv:
        normalized = argument.lstrip("-")
        if normalized in {"test", "evaluate-test"} or normalized.startswith("test-"):
            parser.error("BoundaryVAR view-attention is validation-only; test arguments are refused")


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit, smoke, run, or report the frozen scalar-content view-attention study")
    subparsers = parser.add_subparsers(dest="command", required=True)
    commands = {}
    for name, help_text in (
        ("validate-config", "Validate the immutable protocol without reading scientific inputs"),
        ("audit", "Audit caches and create all initialization packages without training"),
        ("smoke", "Run synthetic pipeline-only attention and export checks"),
        ("run", "Train all six models only with independent approval"),
        ("report", "Report only an explicitly completed and audited six-run study"),
    ):
        command = subparsers.add_parser(name, help=help_text)
        command.add_argument("--config", default=DEFAULT_CONFIG, help="Frozen view-attention YAML")
        commands[name] = command
    commands["smoke"].add_argument("--audit", required=True)
    commands["run"].add_argument("--audit", required=True)
    commands["run"].add_argument("--smoke", required=True)
    commands["run"].add_argument("--approval", required=True)
    commands["report"].add_argument("--study", required=True)
    commands["report"].add_argument("--output")
    commands["report"].add_argument("--repeat-of")
    argv = sys.argv[1:]
    _reject_test_arguments(parser, argv)
    args = parser.parse_args(argv)
    try:
        if args.command == "validate-config":
            config = load_view_attention_config(args.config)
            print(json.dumps({
                "status": "valid",
                "config_path": config["config_path"],
                "config_file_sha256": config["config_file_sha256"],
                "canonical_config_sha256": config["canonical_config_sha256"],
                "implementation_source_sha256": _implementation_source(config)["source_sha256"],
                "outcomes_computed": False,
            }, indent=2))
        elif args.command == "audit":
            output, passed = audit_view_attention(args.config)
            print(output)
            if not passed:
                raise SystemExit(1)
        elif args.command == "smoke":
            output, passed = smoke_view_attention(args.config, args.audit)
            print(output)
            if not passed:
                raise SystemExit(1)
        elif args.command == "run":
            print(run_view_attention(args.config, args.audit, args.smoke, args.approval))
        else:
            print(report_view_attention(args.config, args.study, args.output, args.repeat_of))
    except DirectJointError as error:
        parser.exit(1, f"error: {error}\n")


if __name__ == "__main__":
    main()
