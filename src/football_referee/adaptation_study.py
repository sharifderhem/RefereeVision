from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import torch

from .adaptation_compute import validate_compute_approval
from .adaptation_config import (
    ARMS,
    SEEDS,
    environment_signature,
    frozen_config_record,
    sha256_file,
    source_record,
    write_json_atomic,
)
from .adaptation_model import build_head, save_shared_head
from .adaptation_training import ComputeCapExceeded, run_adaptation_training
from .runtime import new_run_id, set_reproducibility


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def _elapsed_scientific_hours(manifest: dict) -> float:
    started = datetime.fromisoformat(manifest["started_at"])
    elapsed = (datetime.now(timezone.utc) - started).total_seconds() / 3600
    return float(manifest["compute_approval"]["smoke_hours"]) + max(elapsed, 0.0)


def _pair_audit(manifest: dict, seed: int) -> dict:
    entries = {
        entry["arm"]: entry
        for entry in manifest["runs"]
        if entry["seed"] == seed and entry["status"] == "completed"
    }
    if set(entries) != set(ARMS):
        return {"seed": seed, "status": "incomplete", "matched": False}
    frozen = entries["frozen"]["training_provenance"]
    adapted = entries["adapted"]["training_provenance"]
    comparisons = {
        "initial_head_parameter_sha256": frozen["initial_head_parameter_sha256"]
        == adapted["initial_head_parameter_sha256"],
        "initial_backbone_parameter_sha256": frozen["initial_backbone_parameter_sha256"]
        == adapted["initial_backbone_parameter_sha256"],
        "action_order_fingerprint": frozen["action_order_fingerprint"] == adapted["action_order_fingerprint"],
        "accumulation_boundary_fingerprint": frozen["accumulation_boundary_fingerprint"]
        == adapted["accumulation_boundary_fingerprint"],
        "head_dropout_fingerprint": frozen["head_dropout_fingerprint"] == adapted["head_dropout_fingerprint"],
        "optimizer_steps": frozen["optimizer_steps"] == adapted["optimizer_steps"] == 1144,
        "skipped_optimizer_steps": frozen["skipped_optimizer_steps"] == adapted["skipped_optimizer_steps"] == 0,
    }
    return {"seed": seed, "status": "passed" if all(comparisons.values()) else "failed", "checks": comparisons, "matched": all(comparisons.values())}


def _rebind_reporting_manifest(reporting_artifacts: list[str], study_manifest: Path) -> None:
    matches = [Path(path) for path in reporting_artifacts if Path(path).name == "artifact_manifest.json"]
    if len(matches) != 1:
        raise RuntimeError("Automatic reporting must return exactly one artifact_manifest.json")
    path = matches[0]
    with path.open(encoding="utf-8") as handle:
        artifact_manifest = json.load(handle)
    artifact_manifest.setdefault("inputs", {})["study_manifest"] = {
        "path": str(study_manifest.resolve()),
        "sha256": sha256_file(study_manifest),
    }
    write_json_atomic(path, artifact_manifest)


def run_adaptation_study(
    config: dict,
    *,
    compute_approval_path: str | Path,
    resume_study: str | Path | None = None,
) -> tuple[Path, dict]:
    approval = validate_compute_approval(config, compute_approval_path)
    source = source_record(config)
    frozen = frozen_config_record(config)
    if resume_study is None:
        output_root = Path(config["training"]["output_dir"]).expanduser().resolve()
        study_dir = output_root / f"boundaryvar-adapt-study-{new_run_id()}"
        study_dir.mkdir(parents=True, exist_ok=False)
        study_started_at = _utcnow()
        shared_heads = {}
        for seed in SEEDS:
            set_reproducibility(seed, True)
            head_path = study_dir / "shared" / f"seed-{seed}" / "initial_head.safetensors"
            parameter_hash = save_shared_head(build_head(config), head_path)
            shared_heads[seed] = {
                "path": str(head_path),
                "file_sha256": sha256_file(head_path),
                "parameter_sha256": parameter_hash,
            }
        manifest = {
            "format_version": 1,
            "study_id": study_dir.name,
            "status": "running",
            "started_at": study_started_at,
            "completed_at": None,
            "experiment": "boundaryvar-adapt",
            "execution": "six fresh sequential runs; no early outcome stopping; no historical substitution",
            "test_evaluated": False,
            "pipeline_validation_only": False,
            "frozen_config": {key: value for key, value in frozen.items() if key != "config"},
            "source": source,
            "environment_signature": environment_signature(),
            "compute_approval": {
                "path": str(Path(compute_approval_path).expanduser().resolve()),
                "file_sha256": sha256_file(compute_approval_path),
                "approval_sha256": approval["approval_sha256"],
                "smoke_hours": approval["smoke_hours"],
                "projected_total_t4_hours": approval["projected_total_t4_hours"],
            },
            "hard_total_t4_hours": 48.0,
            "shared_heads": {str(seed): value for seed, value in shared_heads.items()},
            "runs": [
                {
                    "arm": arm,
                    "seed": seed,
                    "status": "pending",
                    "run_dir": str(study_dir / "runs" / f"seed-{seed}" / arm),
                    "initial_head_parameter_sha256": shared_heads[seed]["parameter_sha256"],
                    "started_at": None,
                    "completed_at": None,
                    "error": None,
                }
                for seed in SEEDS
                for arm in ARMS
            ],
            "pair_audits": [],
        }
    else:
        study_dir = Path(resume_study).expanduser().resolve()
        manifest_path = study_dir / "study_manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError("Explicit interrupted study manifest does not exist")
        with manifest_path.open(encoding="utf-8") as handle:
            manifest = json.load(handle)
        if manifest.get("status") != "interrupted":
            raise ValueError("Resume is permitted only for an explicit interrupted study")
        if manifest.get("source") != source or manifest.get("frozen_config") != {
            key: value for key, value in frozen.items() if key != "config"
        }:
            raise ValueError("Interrupted study source/config hashes are incompatible")
        if manifest.get("environment_signature") != environment_signature():
            raise ValueError("Interrupted study environment is incompatible")
        if manifest.get("compute_approval", {}).get("approval_sha256") != approval["approval_sha256"]:
            raise ValueError("Interrupted study requires the same compute approval")
        if len(manifest.get("runs", [])) != 6:
            raise ValueError("Interrupted study must contain all six manifest entries")
        expected_entries = [(seed, arm) for seed in SEEDS for arm in ARMS]
        actual_entries = [(int(entry["seed"]), entry["arm"]) for entry in manifest["runs"]]
        if actual_entries != expected_entries:
            raise ValueError("Interrupted study arm/seed entries do not match the frozen protocol")
        for seed in SEEDS:
            head = manifest["shared_heads"][str(seed)]
            if sha256_file(head["path"]) != head["file_sha256"]:
                raise ValueError("Interrupted study shared-head file hash mismatch")
        for entry in manifest["runs"]:
            if entry["status"] not in {"completed", "pending", "interrupted"}:
                raise ValueError("Only completed, pending, and interrupted entries are resumable")
            if entry["status"] == "completed":
                if sha256_file(Path(entry["run_dir"]) / "run.json") != entry["run_sha256"]:
                    raise ValueError("Completed run hash mismatch in interrupted study")
        manifest["status"] = "running"
        manifest["resumed_at"] = _utcnow()
    manifest_path = study_dir / "study_manifest.json"
    write_json_atomic(manifest_path, manifest)

    def deadline_check() -> None:
        if _elapsed_scientific_hours(manifest) >= 48.0:
            raise ComputeCapExceeded("The cumulative 48-T4-hour scientific hard cap was reached")

    terminal_cap = False
    interrupted = False
    try:
        for entry in manifest["runs"]:
            if entry["status"] == "completed":
                continue
            try:
                deadline_check()
            except ComputeCapExceeded:
                terminal_cap = True
                break
            arm = entry["arm"]
            seed = int(entry["seed"])
            head = manifest["shared_heads"][str(seed)]
            run_dir = Path(entry["run_dir"])
            resume = entry["status"] == "interrupted"
            entry["status"] = "running"
            entry["started_at"] = entry["started_at"] or _utcnow()
            entry["error"] = None
            write_json_atomic(manifest_path, manifest)
            try:
                _, record = run_adaptation_training(
                    config,
                    arm=arm,
                    seed=seed,
                    run_dir=run_dir,
                    initial_head_path=head["path"],
                    initial_head_sha256=head["parameter_sha256"],
                    mode="science",
                    resume=resume,
                    deadline_check=deadline_check,
                    perform_parity=arm == "adapted",
                )
            except ComputeCapExceeded as error:
                entry["status"] = "INCONCLUSIVE_COMPUTE"
                entry["error"] = {"type": type(error).__name__, "message": str(error)}
                entry["completed_at"] = _utcnow()
                terminal_cap = True
                write_json_atomic(manifest_path, manifest)
                break
            except KeyboardInterrupt:
                entry["status"] = "interrupted"
                entry["error"] = {"type": "KeyboardInterrupt", "message": "Explicit study interruption"}
                interrupted = True
                write_json_atomic(manifest_path, manifest)
                break
            except torch.cuda.OutOfMemoryError as error:
                entry["status"] = "INCONCLUSIVE_COMPUTE"
                entry["error"] = {"type": type(error).__name__, "message": str(error)}
                entry["completed_at"] = _utcnow()
                terminal_cap = True
                write_json_atomic(manifest_path, manifest)
                break
            except Exception as error:
                entry["status"] = "failed"
                entry["error"] = {"type": type(error).__name__, "message": str(error)}
                entry["completed_at"] = _utcnow()
                write_json_atomic(manifest_path, manifest)
                continue
            entry["status"] = "completed"
            entry["completed_at"] = _utcnow()
            entry["run_sha256"] = sha256_file(run_dir / "run.json")
            entry["training_provenance"] = record["training_provenance"]
            entry["peak_cuda_memory_bytes"] = record["peak_cuda_memory_bytes"]
            write_json_atomic(manifest_path, manifest)
            if arm == "adapted":
                audits = [audit for audit in manifest["pair_audits"] if audit["seed"] != seed]
                audits.append(_pair_audit(manifest, seed))
                manifest["pair_audits"] = sorted(audits, key=lambda audit: audit["seed"])
                write_json_atomic(manifest_path, manifest)
    except KeyboardInterrupt:
        interrupted = True
        for entry in manifest["runs"]:
            if entry["status"] == "running":
                entry["status"] = "interrupted"
    manifest["completed_at"] = _utcnow()
    manifest["actual_total_t4_hours"] = _elapsed_scientific_hours(manifest)
    if manifest["actual_total_t4_hours"] > float(manifest["hard_total_t4_hours"]):
        terminal_cap = True
    if terminal_cap:
        manifest["status"] = "INCONCLUSIVE_COMPUTE"
        manifest["performance_claims_permitted"] = False
        for entry in manifest["runs"]:
            if entry["status"] in {"pending", "running"}:
                entry["status"] = "not_run_compute_cap"
    elif interrupted:
        manifest["status"] = "interrupted"
        manifest["performance_claims_permitted"] = False
    elif all(entry["status"] == "completed" for entry in manifest["runs"]):
        manifest["pair_audits"] = [_pair_audit(manifest, seed) for seed in SEEDS]
        if all(audit["matched"] for audit in manifest["pair_audits"]):
            manifest["status"] = "completed"
        else:
            manifest["status"] = "inconclusive_audit_failure"
            manifest["performance_claims_permitted"] = False
    else:
        manifest["status"] = "inconclusive"
        manifest["performance_claims_permitted"] = False
    write_json_atomic(manifest_path, manifest)
    reporting_artifacts = []
    if manifest["status"] != "interrupted":
        from .adaptation_reporting import write_adaptation_comparison

        status_before_reporting = manifest["status"]
        reporting_artifacts = [
            str(path)
            for path in write_adaptation_comparison(manifest_path, config["config_path"])
        ]
        manifest["completed_at"] = _utcnow()
        manifest["actual_total_t4_hours"] = _elapsed_scientific_hours(manifest)
        if manifest["actual_total_t4_hours"] > float(manifest["hard_total_t4_hours"]):
            manifest["status"] = "INCONCLUSIVE_COMPUTE"
            manifest["performance_claims_permitted"] = False
            for entry in manifest["runs"]:
                if entry["status"] in {"pending", "running"}:
                    entry["status"] = "not_run_compute_cap"
        write_json_atomic(manifest_path, manifest)
        if status_before_reporting == "completed" and manifest["status"] == "INCONCLUSIVE_COMPUTE":
            reporting_artifacts = [
                str(path)
                for path in write_adaptation_comparison(manifest_path, config["config_path"])
            ]
            manifest["completed_at"] = _utcnow()
            manifest["actual_total_t4_hours"] = _elapsed_scientific_hours(manifest)
            write_json_atomic(manifest_path, manifest)
        _rebind_reporting_manifest(reporting_artifacts, manifest_path)
    console = {
        "study_id": manifest["study_id"],
        "status": manifest["status"],
        "actual_total_t4_hours": manifest["actual_total_t4_hours"],
        "runs": [{"arm": entry["arm"], "seed": entry["seed"], "status": entry["status"]} for entry in manifest["runs"]],
        "pair_audits": manifest["pair_audits"],
        "reporting_artifacts": reporting_artifacts,
        "study_manifest": str(manifest_path),
    }
    return study_dir, console
