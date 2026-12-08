from __future__ import annotations

import argparse
import json

from football_referee.config import load_config
from football_referee.manifests import build_manifests


def main() -> None:
    parser = argparse.ArgumentParser(description="Build auditable BoundaryVAR action manifests")
    parser.add_argument("--config", default="configs/experiments/baseline.yaml")
    parser.add_argument("--output-dir", default="artifacts/manifests")
    parser.add_argument(
        "--split",
        action="append",
        help="Configured split to build; repeat to select more than one (default: all)",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    summary = build_manifests(
        config,
        output_dir=args.output_dir,
        splits=args.split,
        source_config=args.config,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    print(f"Artifacts: {args.output_dir}")


if __name__ == "__main__":
    main()
