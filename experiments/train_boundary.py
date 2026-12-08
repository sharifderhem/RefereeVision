from __future__ import annotations

import argparse
import json

from football_referee.boundary_training import METHODS, load_boundary_config, run_boundary_training


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a BoundaryVAR head on frozen per-view embeddings")
    parser.add_argument("--config", default="configs/experiments/boundaryvar.yaml")
    parser.add_argument("--method", required=True, choices=METHODS)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--train-cache")
    parser.add_argument("--validation-cache")
    parser.add_argument("--output-dir")
    parser.add_argument("--epochs", type=int, help="Smoke-run override; marks the run as pipeline validation")
    parser.add_argument("--batch-size", type=int, help="Smoke-run override; marks the run as pipeline validation")
    parser.add_argument("--learning-rate", type=float, help="Smoke-run override; marks the run as pipeline validation")
    parser.add_argument("--limit", type=int, help="Smoke-run action limit; marks the run as pipeline validation")
    args = parser.parse_args()

    config = load_boundary_config(args.config)
    run_dir, metrics = run_boundary_training(
        config,
        method=args.method,
        seed=args.seed,
        train_cache=args.train_cache,
        validation_cache=args.validation_cache,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        limit=args.limit,
    )
    print(json.dumps(metrics, indent=2))
    print(f"Artifacts: {run_dir}")


if __name__ == "__main__":
    main()
