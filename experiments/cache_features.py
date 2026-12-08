from __future__ import annotations

import argparse
import json

from football_referee.config import load_config
from football_referee.features import cache_features


def main() -> None:
    parser = argparse.ArgumentParser(description="Cache frozen per-view VideoMAE embeddings from a manifest")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--device")
    args = parser.parse_args()

    config = load_config(args.config)
    caches = cache_features(
        config=config,
        manifest_path=args.manifest,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        limit=args.limit,
        device=args.device,
    )
    print(json.dumps({split: str(path) for split, path in caches.items()}, indent=2))


if __name__ == "__main__":
    main()
