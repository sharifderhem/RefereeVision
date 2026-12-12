from __future__ import annotations

import argparse
import json
import sys

from football_referee.adaptation_config import (
    frozen_config_record,
    load_adaptation_config,
    refuse_test_arguments,
    source_record,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the immutable BoundaryVAR-Adapt compute smoke or approved six-run validation study"
    )
    parser.add_argument("--config", default="configs/experiments/boundaryvar-adapt.yaml")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("validate-config", help="Validate and hash the complete immutable protocol")
    commands.add_parser("smoke", help="Run the full-cohort one-epoch T4 compute smoke")
    run = commands.add_parser("run", help="Run all six fresh scientific runs using a smoke approval")
    run.add_argument("--compute-approval", required=True)
    run.add_argument("--resume-study", help="Explicit interrupted study directory to resume")
    return parser


def main() -> None:
    parser = build_parser()
    argv = sys.argv[1:]
    refuse_test_arguments(parser, argv)
    args = parser.parse_args(argv)
    config = load_adaptation_config(args.config)
    if args.command == "validate-config":
        frozen = frozen_config_record(config)
        print(
            json.dumps(
                {
                    "status": "valid",
                    "source_config_sha256": frozen["source_config_sha256"],
                    "canonical_config_sha256": frozen["canonical_config_sha256"],
                    "source_fingerprint_sha256": source_record(config)["source_fingerprint_sha256"],
                    "test_policy": config["experiment"]["test_policy"],
                },
                indent=2,
            )
        )
        return
    if args.command == "smoke":
        from football_referee.adaptation_compute import run_compute_smoke

        _, summary = run_compute_smoke(config)
    else:
        from football_referee.adaptation_study import run_adaptation_study

        _, summary = run_adaptation_study(
            config,
            compute_approval_path=args.compute_approval,
            resume_study=args.resume_study,
        )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
