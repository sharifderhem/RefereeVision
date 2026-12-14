from __future__ import annotations

import argparse
import json
import sys

from football_referee.direct_joint import (
    DirectJointError,
    _implementation_source,
    audit_direct_joint,
    load_direct_joint_config,
    report_direct_joint,
    run_direct_joint,
    smoke_direct_joint,
)


DEFAULT_CONFIG = "configs/experiments/boundaryvar-direct-joint.yaml"


def _reject_test_arguments(parser: argparse.ArgumentParser, argv: list[str]) -> None:
    for argument in argv:
        normalized = argument.lstrip("-")
        if normalized in {"test", "evaluate-test"} or normalized.startswith("test-"):
            parser.error("BoundaryVAR direct-joint is validation-only; test arguments are refused")


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit, smoke, run, or report the frozen BoundaryVAR direct-joint study")
    subparsers = parser.add_subparsers(dest="command", required=True)
    commands = {}
    for name, help_text in (
        ("validate-config", "Validate the immutable protocol without reading scientific inputs"),
        ("audit", "Audit caches and create all approved initialization packages without training"),
        ("smoke", "Run synthetic pipeline-only save/reload/mask/fingerprint/export checks"),
        ("run", "Train all six fresh models only with independent approval"),
        ("report", "Report only an explicitly completed and audited six-run study"),
    ):
        command = subparsers.add_parser(name, help=help_text)
        command.add_argument("--config", default=DEFAULT_CONFIG, help="Frozen direct-joint YAML")
        commands[name] = command
    commands["smoke"].add_argument("--audit", required=True, help="Explicit passed pre-outcome audit directory")
    commands["run"].add_argument("--audit", required=True, help="Explicit passed pre-outcome audit directory")
    commands["run"].add_argument("--smoke", required=True, help="Explicit passed pipeline-only smoke directory")
    commands["run"].add_argument("--approval", required=True, help="Separate independent approval JSON")
    commands["report"].add_argument("--study", required=True, help="Explicit completed six-run study directory")
    commands["report"].add_argument("--output", help="New report directory; default is a unique frozen output-root child")
    commands["report"].add_argument("--repeat-of", help="Explicit prior report for deterministic-repeat verification")
    argv = sys.argv[1:]
    _reject_test_arguments(parser, argv)
    args = parser.parse_args(argv)
    try:
        if args.command == "validate-config":
            config = load_direct_joint_config(args.config)
            print(json.dumps({
                "status": "valid",
                "config_path": config["config_path"],
                "config_file_sha256": config["config_file_sha256"],
                "canonical_config_sha256": config["canonical_config_sha256"],
                "implementation_source_sha256": _implementation_source(config)["source_sha256"],
                "outcomes_computed": False,
            }, indent=2))
        elif args.command == "audit":
            output, passed = audit_direct_joint(args.config)
            print(output)
            if not passed:
                raise SystemExit(1)
        elif args.command == "smoke":
            output, passed = smoke_direct_joint(args.config, args.audit)
            print(output)
            if not passed:
                raise SystemExit(1)
        elif args.command == "run":
            print(run_direct_joint(args.config, args.audit, args.smoke, args.approval))
        else:
            print(report_direct_joint(args.config, args.study, args.output, args.repeat_of))
    except DirectJointError as error:
        parser.exit(1, f"error: {error}\n")


if __name__ == "__main__":
    main()
