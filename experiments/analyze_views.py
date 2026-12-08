from __future__ import annotations

import argparse
import json

from football_referee.view_analysis import analyze_boundary_views


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze every BoundaryVAR validation view subset")
    parser.add_argument("--run", required=True, help="Completed BoundaryVAR training run directory")
    parser.add_argument("--validation-cache", required=True, help="Validation feature cache (.npz)")
    parser.add_argument("--output-dir", required=True, help="New or empty analysis artifact directory")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--allow-smoke",
        action="store_true",
        help="Permit partial/smoke inputs; label all outputs as pipeline validation only",
    )
    args = parser.parse_args()

    metrics = analyze_boundary_views(
        run_dir=args.run,
        validation_cache=args.validation_cache,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        allow_smoke=args.allow_smoke,
    )
    print(
        json.dumps(
            {
                "mode": metrics["mode"],
                "actions": metrics["subset_evaluation"]["actions"],
                "prediction_rows": metrics["subset_evaluation"]["prediction_rows"],
                "output_dir": args.output_dir,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
