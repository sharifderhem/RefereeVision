from __future__ import annotations

import argparse
import json

from football_referee.eventminer import DEFAULT_CONFIG, run_eventminer


def main() -> None:
    parser = argparse.ArgumentParser(description="Mine audited StatsBomb observed-referee-decision metadata")
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", default=None, help="New output directory (default: export.output_dir from YAML)")
    parser.add_argument("--offline", action="store_true", help="Use only hash-validated cached inputs; never retrieve missing files")
    args = parser.parse_args()
    try:
        result = run_eventminer(args.config, output_dir=args.output_dir, offline=True if args.offline else None)
    except (RuntimeError, ValueError, OSError) as error:
        parser.exit(1, f"EventMiner failed: {error}\n")
    print(json.dumps(result["summary"], indent=2, sort_keys=True))
    print(f"Artifacts: {result['paths']['incidents.jsonl'].parent}")


if __name__ == "__main__":
    main()
