from __future__ import annotations

import argparse
import json

from football_referee.config import load_config
from football_referee.evaluation import run_evaluation


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a configured football-referee experiment")
    parser.add_argument("--config", default="configs/experiments/baseline.yaml")
    parser.add_argument("--checkpoint")
    parser.add_argument("--split")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--output-dir")
    args = parser.parse_args()

    config = load_config(args.config)
    run_dir, metrics = run_evaluation(
        config,
        checkpoint=args.checkpoint,
        split=args.split,
        limit=args.limit,
        batch_size=args.batch_size,
        output_dir=args.output_dir,
    )
    print(json.dumps(metrics, indent=2))
    print(f"Artifacts: {run_dir}")


if __name__ == "__main__":
    main()
