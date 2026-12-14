from __future__ import annotations

import argparse
import json

from football_referee.eventminer import DEFAULT_CONFIG, run_eventminer, run_eventminer_inventory


def main() -> None:
    parser = argparse.ArgumentParser(description="Mine audited StatsBomb observed-referee-decision metadata")
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", default=None, help="New output directory (default: export.output_dir from YAML)")
    parser.add_argument("--offline", action="store_true", help="Use only hash-validated cached inputs; never retrieve missing files")
    parser.add_argument(
        "--inventory-only",
        action="store_true",
        help="Discover coverage and exact event-byte estimates from metadata; never download event JSON",
    )
    args = parser.parse_args()
    try:
        runner = run_eventminer_inventory if args.inventory_only else run_eventminer
        result = runner(args.config, output_dir=args.output_dir, offline=True if args.offline else None)
    except (RuntimeError, ValueError, OSError) as error:
        parser.exit(1, f"EventMiner failed: {error}\n")
    print(json.dumps(result["summary"], indent=2, sort_keys=True))
    print(f"Artifacts: {next(iter(result['paths'].values())).parent}")


if __name__ == "__main__":
    main()
