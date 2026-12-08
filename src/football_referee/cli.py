from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import __version__
from .config import load_config
from .runtime import write_json


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="football-referee")
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument("--config", default="configs/default.yaml")
    commands = parser.add_subparsers(dest="command", required=True)

    audit = commands.add_parser("audit-data", help="Summarize labels, clips, and skipped annotations")
    audit.add_argument("--output")

    train = commands.add_parser("train", help="Fine-tune the multi-view VideoMAE classifier")
    train.add_argument("--init-checkpoint")
    train.add_argument("--resume-from-checkpoint")
    train.add_argument("--limit", type=int)
    train.add_argument("--max-steps", type=int)
    train.add_argument("--output-dir")

    evaluate = commands.add_parser("evaluate", help="Evaluate a checkpoint and export research artifacts")
    evaluate.add_argument("--checkpoint")
    evaluate.add_argument("--split")
    evaluate.add_argument("--limit", type=int)
    evaluate.add_argument("--batch-size", type=int)
    evaluate.add_argument("--output-dir")

    download = commands.add_parser("download-data", help="Download and extract SoccerNet MVFouls")
    download.add_argument("--password")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = load_config(args.config)

    if args.command == "audit-data":
        from .dataset import load_split_samples

        report = {}
        for name, split in config["data"]["splits"].items():
            samples, stats = load_split_samples(config["data"]["root"], split)
            report[name] = {"split_directory": split, "selected_actions": len(samples), **stats}
        print(json.dumps(report, indent=2))
        if args.output:
            write_json(Path(args.output), report)
        return

    if args.command == "download-data":
        from .download import download_dataset

        download_dataset(config, args.password)
        return

    if args.command == "evaluate":
        from .evaluation import run_evaluation

        run_dir, metrics = run_evaluation(
            config,
            checkpoint=args.checkpoint,
            split=args.split,
            limit=args.limit,
            batch_size=args.batch_size,
            output_dir=args.output_dir,
        )
    else:
        from .training import run_training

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
