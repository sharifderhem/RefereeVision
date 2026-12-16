from __future__ import annotations

import argparse
import json
import sys

from football_referee.direct_joint import DirectJointError
from football_referee.locked_test_evaluation import (
    _implementation_source,
    audit_locked_test,
    evaluate_locked_test,
    load_locked_test_config,
    smoke_locked_test,
    verify_locked_test,
)


DEFAULT_CONFIG = "configs/experiments/boundaryvar-locked-test.yaml"


def _reject_forbidden_arguments(parser: argparse.ArgumentParser, argv: list[str]) -> None:
    forbidden = {"train", "retrain", "calibrate", "calibration", "select", "selection", "resume", "limit", "device", "checkpoint", "checkpoint-dir", "epochs"}
    for argument in argv:
        normalized = argument.lstrip("-")
        if normalized in forbidden or normalized.startswith("test-") or normalized in {"test", "evaluate-test"}:
            parser.error("Locked-test evaluation refuses training, calibration, selection, checkpoint, limit, resume, device, and test override arguments")


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit, smoke, evaluate once, or hash-verify the frozen locked-test protocol")
    subparsers = parser.add_subparsers(dest="command", required=True)
    commands = {}
    for name, help_text in (
        ("validate-config", "Validate the immutable pre-test protocol without scientific inputs"),
        ("audit", "Audit metadata/raw hashes and validation replay without test computation"),
        ("smoke", "Run the full non-test synthetic one-shot pipeline"),
        ("evaluate", "Run the single approved sealed evaluation into a new output"),
        ("verify", "Hash-verify a sealed evaluation without cache/model/metric/bootstrap rerun"),
    ):
        command = subparsers.add_parser(name, help=help_text)
        command.add_argument("--config", default=DEFAULT_CONFIG, help="Frozen locked-test YAML")
        commands[name] = command
    commands["smoke"].add_argument("--audit", required=True)
    commands["evaluate"].add_argument("--audit", required=True)
    commands["evaluate"].add_argument("--smoke", required=True)
    commands["evaluate"].add_argument("--approval", required=True)
    commands["evaluate"].add_argument("--output", required=True, help="Explicit new evaluation output directory")
    commands["verify"].add_argument("--output", required=True, help="Sealed evaluation output directory")
    argv = sys.argv[1:]
    _reject_forbidden_arguments(parser, argv)
    args = parser.parse_args(argv)
    try:
        if args.command == "validate-config":
            config = load_locked_test_config(args.config)
            print(json.dumps({
                "status": "valid",
                "config_path": config["config_path"],
                "config_file_sha256": config["config_file_sha256"],
                "canonical_config_sha256": config["canonical_config_sha256"],
                "implementation_source_sha256": _implementation_source(config)["source_sha256"],
                "test_outcomes_computed": False,
            }, indent=2))
        elif args.command == "audit":
            output, passed = audit_locked_test(args.config)
            print(output)
            if not passed:
                raise SystemExit(1)
        elif args.command == "smoke":
            output, passed = smoke_locked_test(args.config, args.audit)
            print(output)
            if not passed:
                raise SystemExit(1)
        elif args.command == "evaluate":
            print(evaluate_locked_test(args.config, args.audit, args.smoke, args.approval, args.output))
        else:
            print(json.dumps(verify_locked_test(args.config, args.output), indent=2))
    except DirectJointError as error:
        parser.exit(1, f"error: {error}\n")


if __name__ == "__main__":
    main()
