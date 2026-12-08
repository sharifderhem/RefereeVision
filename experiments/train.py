from __future__ import annotations

import argparse
import json

from football_referee.config import load_config
from football_referee.training import run_training


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a configured football-referee experiment")
    parser.add_argument("--config", default="configs/experiments/baseline.yaml")
    parser.add_argument("--init-checkpoint")
    parser.add_argument("--resume-from-checkpoint")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--output-dir")
    args = parser.parse_args()

    config = load_config(args.config)
    run_dir, metrics = run_training(
        config,
        init_checkpoint=args.init_checkpoint,
        resume_from_checkpoint=args.resume_from_checkpoint,
        limit=args.limit,
        max_steps=args.max_steps,
        output_dir=args.output_dir,
    )
    print(json.dumps(metrics, indent=2))
    print(f"Artifacts: {run_dir}")


if __name__ == "__main__":
    main()
