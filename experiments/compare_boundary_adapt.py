from __future__ import annotations

import argparse
import sys

from football_referee.adaptation_config import refuse_test_arguments
from football_referee.adaptation_reporting import write_adaptation_comparison


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit and compare the six fresh pre-registered BoundaryVAR-Adapt runs")
    parser.add_argument("--study", required=True, help="Explicit completed adaptation study_manifest.json path")
    parser.add_argument("--config", default="configs/experiments/boundaryvar-adapt.yaml")
    parser.add_argument("--output", help="Output directory; defaults to the frozen reporting.output_prefix")
    argv = sys.argv[1:]
    refuse_test_arguments(parser, argv)
    args = parser.parse_args(argv)
    paths = write_adaptation_comparison(args.study, args.config, args.output)
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()
