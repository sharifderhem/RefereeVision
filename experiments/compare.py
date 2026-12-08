from __future__ import annotations

import argparse

from football_referee.reporting import write_comparison


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare explicitly selected experiment runs")
    parser.add_argument(
        "--run",
        action="append",
        required=True,
        help="Run directory containing run.json or metrics.json; repeat for each run",
    )
    parser.add_argument("--output", required=True, help="Output prefix for .csv, .json, and .md tables")
    args = parser.parse_args()

    paths = write_comparison(args.run, args.output)
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()
