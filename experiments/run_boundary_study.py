from __future__ import annotations

import argparse
import hashlib
import json
import sys
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

from football_referee.boundary_training import METHODS, load_boundary_config, run_boundary_training
from football_referee.runtime import new_run_id, source_provenance, write_json


DEFAULT_SEEDS = [42, 43, 44]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _file_provenance(path_value: str | Path) -> dict:
    path = Path(path_value).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Required study input does not exist: {path}")
    result = {"path": str(path), "sha256": _sha256(path)}
    sidecar = path.with_suffix(".provenance.json")
    if sidecar.is_file():
        result["sidecar"] = {"path": str(sidecar), "sha256": _sha256(sidecar)}
    return result


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def _reject_test_arguments(parser: argparse.ArgumentParser, argv: list[str]) -> None:
    if any(argument == "--test" or argument == "--evaluate-test" or argument.startswith("--test-") for argument in argv):
        parser.error("BoundaryVAR study orchestration is validation-only; test arguments are refused")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run an explicit sequential BoundaryVAR validation study")
    parser.add_argument("--config", default="configs/experiments/boundaryvar.yaml")
    parser.add_argument("--methods", nargs="+", choices=METHODS)
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--train-cache")
    parser.add_argument("--validation-cache")
    parser.add_argument("--output-dir", help="Study root; a unique explicit study directory is created below it")
    parser.add_argument("--epochs", type=int, help="Smoke-run override; marks every run as pipeline validation")
    parser.add_argument("--batch-size", type=int, help="Smoke-run override; marks every run as pipeline validation")
    parser.add_argument("--learning-rate", type=float, help="Smoke-run override; marks every run as pipeline validation")
    parser.add_argument("--limit", type=int, help="Smoke-run action limit; marks every run as pipeline validation")
    parser.add_argument("--smoke", action="store_true", help="Label every run as pipeline validation only")
    argv = sys.argv[1:]
    _reject_test_arguments(parser, argv)
    args = parser.parse_args(argv)
    config = load_boundary_config(args.config)
    study_config = config.get("study", {})
    methods = args.methods if args.methods is not None else list(study_config.get("methods", METHODS))
    seeds = args.seeds if args.seeds is not None else list(study_config.get("seeds", DEFAULT_SEEDS))
    poolings = list(study_config.get("poolings", [config["model"]["pooling"]]))
    if not poolings or len(set(poolings)) != len(poolings) or any(pooling not in {"max", "mean"} for pooling in poolings):
        parser.error("study.poolings must contain unique max/mean values")
    if len(set(methods)) != len(methods):
        parser.error("--methods must not contain duplicates")
    if len(set(seeds)) != len(seeds):
        parser.error("--seeds must not contain duplicates")

    train_cache = args.train_cache or config["data"]["train_cache"]
    validation_cache = args.validation_cache or config["data"]["validation_cache"]
    output_root = Path(args.output_dir or config["training"]["output_dir"]).expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    study_dir = output_root / f"boundaryvar-study-{new_run_id()}"
    study_dir.mkdir(parents=False, exist_ok=False)
    manifest_path = study_dir / "study_manifest.json"
    smoke_requested = bool(
        args.smoke
        or args.limit is not None
        or args.epochs is not None
        or args.batch_size is not None
        or args.learning_rate is not None
    )
    source = source_provenance(config)
    source["orchestrator"] = {
        "path": str(Path(__file__).resolve()),
        "sha256": _sha256(Path(__file__).resolve()),
    }
    manifest = {
        "format_version": 1,
        "study_id": study_dir.name,
        "study_dir": str(study_dir),
        "status": "running",
        "started_at": _timestamp(),
        "completed_at": None,
        "experiment": config.get("experiment", {}),
        "poolings": poolings,
        "methods": methods,
        "seeds": seeds,
        "execution": "sequential; each training invocation calls run_boundary_training",
        "test_evaluated": False,
        "smoke": smoke_requested,
        "pipeline_validation_only": smoke_requested,
        "source": source,
        "config": _file_provenance(config["config_path"]),
        "caches": {
            "train": _file_provenance(train_cache),
            "validation": _file_provenance(validation_cache),
        },
        "runs": [
            {
                "pooling": pooling,
                "method": method,
                "seed": seed,
                "status": "pending",
                "run_dir": None,
                "smoke": smoke_requested,
                "pipeline_validation_only": smoke_requested,
                "smoke_flags": {
                    "explicit_smoke": args.smoke,
                    "limit": args.limit,
                    "epochs_override": args.epochs,
                    "batch_size_override": args.batch_size,
                    "learning_rate_override": args.learning_rate,
                },
                "train_cache": str(Path(train_cache).expanduser().resolve()),
                "validation_cache": str(Path(validation_cache).expanduser().resolve()),
                "error": None,
            }
            for pooling in poolings
            for method in methods
            for seed in seeds
        ],
    }
    write_json(manifest_path, manifest)
    print(f"Study manifest: {manifest_path}")

    for entry in manifest["runs"]:
        pooling = entry["pooling"]
        method = entry["method"]
        seed = entry["seed"]
        run_config = deepcopy(config)
        run_config["model"]["pooling"] = pooling
        entry["status"] = "running"
        entry["started_at"] = _timestamp()
        write_json(manifest_path, manifest)
        try:
            run_dir, _ = run_boundary_training(
                run_config,
                method=method,
                seed=seed,
                train_cache=train_cache,
                validation_cache=validation_cache,
                output_dir=study_dir,
                epochs=args.epochs,
                batch_size=args.batch_size,
                learning_rate=args.learning_rate,
                limit=args.limit,
                smoke=args.smoke,
            )
            entry["run_dir"] = str(run_dir.resolve())
            with (run_dir / "run.json").open(encoding="utf-8") as handle:
                run_record = json.load(handle)
            entry["status"] = "completed"
            entry["completed_at"] = _timestamp()
            entry["smoke"] = bool(run_record.get("smoke"))
            entry["pipeline_validation_only"] = bool(run_record.get("pipeline_validation_only"))
            entry["run_id"] = run_record.get("run_id")
            entry["best_epoch"] = run_record.get("best_epoch")
            entry["training_provenance"] = run_record.get("training_provenance")
            entry["resolved_config"] = str((run_dir / "resolved_config.yaml").resolve())
            entry["source_record"] = str((run_dir / "source.json").resolve())
            entry["cache_provenance"] = run_record.get("caches")
        except Exception as error:
            entry["status"] = "failed"
            entry["completed_at"] = _timestamp()
            entry["error"] = {"type": type(error).__name__, "message": str(error)}
            manifest["status"] = "failed"
            manifest["completed_at"] = _timestamp()
            manifest["pipeline_validation_only"] = True
            write_json(manifest_path, manifest)
            print(
                f"BoundaryVAR study failed for pooling={pooling} method={method} seed={seed}: "
                f"{type(error).__name__}: {error}. Stopping; later runs remain pending. "
                f"Manifest: {manifest_path}",
                file=sys.stderr,
            )
            raise SystemExit(1) from error
        print(f"Completed pooling={pooling} method={method} seed={seed}: {run_dir}")
        write_json(manifest_path, manifest)

    manifest["status"] = "completed"
    manifest["completed_at"] = _timestamp()
    manifest["pipeline_validation_only"] = bool(
        smoke_requested or any(entry["pipeline_validation_only"] for entry in manifest["runs"])
    )
    manifest["smoke"] = manifest["pipeline_validation_only"]
    write_json(manifest_path, manifest)
    print(f"Study completed: {manifest_path}")


if __name__ == "__main__":
    main()
