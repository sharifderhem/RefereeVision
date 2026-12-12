from __future__ import annotations

import json
import math
import time
from pathlib import Path

import torch

from .adaptation_config import (
    canonical_sha256,
    environment_signature,
    frozen_config_record,
    sha256_file,
    source_record,
    write_json_atomic,
)
from .adaptation_model import build_head, save_shared_head
from .adaptation_training import ComputeCapExceeded, run_adaptation_training
from .runtime import new_run_id, set_reproducibility


APPROVAL_FORMAT_VERSION = 1


def _signed_payload(payload: dict) -> dict:
    return {
        **payload,
        "signature_algorithm": "SHA256 over canonical JSON payload excluding signature fields",
        "approval_sha256": canonical_sha256(payload),
    }


def _projection(config: dict, adapted: dict, frozen: dict, smoke_hours: float) -> dict:
    fit_actions = int(config["data"]["expected_counts"]["fit"]["actions"])
    fit_views = int(config["data"]["expected_counts"]["fit"]["valid_views"])
    validation_actions = int(config["data"]["expected_counts"]["validation"]["all"]["actions"])
    validation_views = int(config["data"]["expected_counts"]["validation"]["all"]["valid_views"])
    adapted_timing = adapted["timings"]
    frozen_timing = frozen["timings"]
    adapted_measured_seconds = float(adapted_timing["total_execution_seconds"])
    frozen_measured_seconds = float(frozen_timing["total_execution_seconds"])
    adapted_epoch_seconds = float(adapted_timing["first_epoch_seconds"])
    frozen_epoch_seconds = float(frozen_timing["first_epoch_seconds"])
    if not all(
        math.isfinite(value) and value > 0.0
        for value in (
            adapted_measured_seconds,
            frozen_measured_seconds,
            adapted_epoch_seconds,
            frozen_epoch_seconds,
            smoke_hours,
        )
    ):
        raise ValueError("Compute projection requires positive finite measured full-cohort durations")
    adapted_run_seconds = adapted_measured_seconds + 7 * adapted_epoch_seconds
    frozen_run_seconds = frozen_measured_seconds + 7 * frozen_epoch_seconds
    science_seconds = 3 * adapted_run_seconds + 3 * frozen_run_seconds
    subtotal_seconds = smoke_hours * 3600 + science_seconds
    return {
        "method": (
            "Measured full-cohort one-epoch end-to-end durations plus seven measured complete epochs; "
            "startup, parity, validation, checkpoint/resume writes, final export and reload included; 15% contingency"
        ),
        "fit_actions": fit_actions,
        "fit_views": fit_views,
        "validation_actions": validation_actions,
        "validation_views": validation_views,
        "measured_smoke_durations_seconds": {
            "adapted_end_to_end": adapted_measured_seconds,
            "adapted_complete_epoch": adapted_epoch_seconds,
            "frozen_end_to_end": frozen_measured_seconds,
            "frozen_complete_epoch": frozen_epoch_seconds,
        },
        "smoke_hours": smoke_hours,
        "projected_adapted_hours_per_run": adapted_run_seconds / 3600,
        "projected_frozen_hours_per_run": frozen_run_seconds / 3600,
        "projected_six_run_hours": science_seconds / 3600,
        "subtotal_hours": subtotal_seconds / 3600,
        "contingency_fraction": 0.15,
        "projected_total_t4_hours": subtotal_seconds * 1.15 / 3600,
    }


def run_compute_smoke(config: dict) -> tuple[Path, dict]:
    started = time.perf_counter()
    repository = Path(config["config_path"]).resolve().parents[2]
    smoke_dir = repository / "artifacts" / "smoke" / f"boundaryvar-adapt-{new_run_id()}"
    smoke_dir.mkdir(parents=True, exist_ok=False)
    source = source_record(config)
    frozen_config = frozen_config_record(config)
    write_json_atomic(smoke_dir / "frozen_config.json", frozen_config)
    maximum_smoke_seconds = float(config["compute"]["smoke"]["maximum_t4_hours"]) * 3600

    def deadline_check() -> None:
        if time.perf_counter() - started > maximum_smoke_seconds:
            raise ComputeCapExceeded("The two-hour BoundaryVAR-Adapt smoke cap was reached")

    approval_path = smoke_dir / "compute_approval.json"
    record_path = smoke_dir / "compute_record.json"
    try:
        if not torch.cuda.is_available() or "t4" not in torch.cuda.get_device_name(0).lower():
            raise RuntimeError("Compute smoke requires one allocated NVIDIA T4")
        shared_head = smoke_dir / "shared_initial_head.safetensors"
        set_reproducibility(42, True)
        head_hash = save_shared_head(build_head(config), shared_head)
        adapted_dir, adapted = run_adaptation_training(
            config,
            arm="adapted",
            seed=42,
            run_dir=smoke_dir / "adapted",
            initial_head_path=shared_head,
            initial_head_sha256=head_hash,
            mode="smoke",
            deadline_check=deadline_check,
            perform_parity=True,
        )
        deadline_check()
        frozen_dir, frozen = run_adaptation_training(
            config,
            arm="frozen",
            seed=42,
            run_dir=smoke_dir / "frozen",
            initial_head_path=shared_head,
            initial_head_sha256=head_hash,
            mode="smoke",
            deadline_check=deadline_check,
            perform_parity=False,
        )
        deadline_check()
        smoke_hours = (time.perf_counter() - started) / 3600
        if smoke_hours > float(config["compute"]["smoke"]["maximum_t4_hours"]):
            raise ComputeCapExceeded("Measured smoke hours exceeded the two-hour cap")
        checks = {
            "measured_smoke_within_two_hours": smoke_hours <= float(config["compute"]["smoke"]["maximum_t4_hours"]),
            "one_complete_adapted_fit_epoch": adapted["training_provenance"]["optimizer_steps"] == 143,
            "full_fp32_adapted_validation": adapted["final_epoch"] == 1,
            "full_frozen_fit_epoch_and_timing": frozen["training_provenance"]["optimizer_steps"] == 143,
            "checkpoint_export_reload": bool(
                adapted["training_provenance"]["checkpoint_reload_reproduced"]
                and frozen["training_provenance"]["checkpoint_reload_reproduced"]
            ),
            "all_accumulation_boundaries": bool(
                adapted["training_provenance"]["accumulation_boundaries"] == 143
                and frozen["training_provenance"]["accumulation_boundaries"] == 143
            ),
            "backbone_gradient_and_change_audit": bool(
                adapted["training_provenance"]["backbone_gradient_observed"]
                and adapted["training_provenance"]["backbone_changed"]
            ),
            "mask_audits": bool(
                adapted["training_provenance"]["maximum_view_observed"]
                and (adapted_dir / "mask_audit.json").is_file()
                and (frozen_dir / "mask_audit.json").is_file()
            ),
            "raw_cache_parity": bool((adapted_dir / "raw_cache_parity.json").is_file()),
            "no_skipped_steps": bool(
                adapted["training_provenance"]["skipped_optimizer_steps"] == 0
                and frozen["training_provenance"]["skipped_optimizer_steps"] == 0
            ),
            "maximum_view_memory_observed": bool(
                adapted["training_provenance"]["maximum_view_observed"]
                and adapted["peak_cuda_memory_bytes"] > 0
            ),
            "frozen_backbone_unchanged": bool(
                frozen["training_provenance"]["backbone_changed"] is False
                and frozen["training_provenance"].get("frozen_backbone_actual_hash_audited_each_epoch") is True
                and frozen["training_provenance"].get("cache_hashes_unchanged") is True
            ),
            "paired_initial_backbone_hash": adapted["training_provenance"]["initial_backbone_parameter_sha256"]
            == frozen["training_provenance"]["initial_backbone_parameter_sha256"],
            "paired_initial_head_hash": adapted["training_provenance"]["initial_head_parameter_sha256"]
            == frozen["training_provenance"]["initial_head_parameter_sha256"],
            "paired_action_order_digest": adapted["training_provenance"]["action_order_fingerprint"]
            == frozen["training_provenance"]["action_order_fingerprint"],
            "paired_accumulation_digest": adapted["training_provenance"]["accumulation_boundary_fingerprint"]
            == frozen["training_provenance"]["accumulation_boundary_fingerprint"],
            "paired_head_dropout_digest": adapted["training_provenance"]["head_dropout_fingerprint"]
            == frozen["training_provenance"]["head_dropout_fingerprint"],
        }
        projection = _projection(config, adapted, frozen, smoke_hours)
        if not all(checks.values()):
            status = "compute-infeasible"
        elif projection["projected_total_t4_hours"] > float(
            config["compute"]["launch_gate"]["maximum_projected_total_t4_hours"]
        ):
            status = "compute-infeasible"
        else:
            status = "approved"
        record = {
            "format_version": 1,
            "kind": "boundaryvar_adapt_compute_smoke",
            "status": status,
            "label": "pipeline_validation_only",
            "pipeline_validation_only": True,
            "scientific_reuse_forbidden": True,
            "performance_outcomes": "sealed in ignored per-arm smoke records; absent from this compute record",
            "started_smoke_id": smoke_dir.name,
            "source": source,
            "frozen_config": {key: value for key, value in frozen_config.items() if key != "config"},
            "environment_signature": environment_signature(),
            "compute_device": torch.cuda.get_device_name(0),
            "checks": checks,
            "smoke_hours": smoke_hours,
            "peak_cuda_memory_bytes": {
                "adapted": adapted["peak_cuda_memory_bytes"],
                "frozen": frozen["peak_cuda_memory_bytes"],
            },
            "projection": projection,
            "run_artifacts": {
                "adapted": {"path": str(adapted_dir), "run_sha256": sha256_file(adapted_dir / "run.json")},
                "frozen": {"path": str(frozen_dir), "run_sha256": sha256_file(frozen_dir / "run.json")},
            },
            "test_evaluated": False,
        }
        write_json_atomic(record_path, record)
        if status == "approved":
            deadline_check()
            if (time.perf_counter() - started) / 3600 > float(config["compute"]["smoke"]["maximum_t4_hours"]):
                raise ComputeCapExceeded("Smoke export/approval tail exceeded the two-hour cap")
            approval = _signed_payload(
                {
                    "format_version": APPROVAL_FORMAT_VERSION,
                    "kind": "boundaryvar_adapt_compute_approval",
                    "status": "approved",
                    "smoke_id": smoke_dir.name,
                    "smoke_record": str(record_path),
                    "smoke_record_sha256": sha256_file(record_path),
                    "source_config_sha256": frozen_config["source_config_sha256"],
                    "canonical_config_sha256": frozen_config["canonical_config_sha256"],
                    "source_fingerprint_sha256": source["source_fingerprint_sha256"],
                    "environment_signature": environment_signature(),
                    "compute_device": torch.cuda.get_device_name(0),
                    "checks": checks,
                    "projected_total_t4_hours": projection["projected_total_t4_hours"],
                    "maximum_projected_total_t4_hours": 48.0,
                    "smoke_hours": smoke_hours,
                    "pipeline_validation_only": True,
                    "scientific_smoke_reuse_forbidden": True,
                }
            )
            write_json_atomic(approval_path, approval)
            try:
                deadline_check()
                if (time.perf_counter() - started) / 3600 > float(
                    config["compute"]["smoke"]["maximum_t4_hours"]
                ):
                    raise ComputeCapExceeded("Smoke approval-persistence tail exceeded the two-hour cap")
            except ComputeCapExceeded:
                approval_path.unlink(missing_ok=True)
                raise
        console = {
            "status": status,
            "smoke_hours": smoke_hours,
            "peak_cuda_memory_bytes": record["peak_cuda_memory_bytes"],
            "projected_total_t4_hours": projection["projected_total_t4_hours"],
            "checks": checks,
            "compute_record": str(record_path),
            "compute_approval": str(approval_path) if status == "approved" else None,
        }
        return smoke_dir, console
    except ComputeCapExceeded as error:
        record = {
            "format_version": 1,
            "kind": "boundaryvar_adapt_compute_smoke",
            "status": "INCONCLUSIVE_COMPUTE",
            "label": "pipeline_validation_only",
            "pipeline_validation_only": True,
            "scientific_reuse_forbidden": True,
            "smoke_hours": (time.perf_counter() - started) / 3600,
            "error": str(error),
            "approval_issued": False,
        }
        write_json_atomic(record_path, record)
        return smoke_dir, {"status": record["status"], "smoke_hours": record["smoke_hours"], "compute_record": str(record_path)}
    except Exception as error:
        record = {
            "format_version": 1,
            "kind": "boundaryvar_adapt_compute_smoke",
            "status": "compute-infeasible",
            "label": "pipeline_validation_only",
            "pipeline_validation_only": True,
            "scientific_reuse_forbidden": True,
            "smoke_hours": (time.perf_counter() - started) / 3600,
            "error": {"type": type(error).__name__, "message": str(error)},
            "approval_issued": False,
        }
        write_json_atomic(record_path, record)
        return smoke_dir, {
            "status": record["status"],
            "smoke_hours": record["smoke_hours"],
            "error": record["error"],
            "compute_record": str(record_path),
        }


def validate_compute_approval(config: dict, path: str | Path) -> dict:
    approval_path = Path(path).expanduser().resolve()
    with approval_path.open(encoding="utf-8") as handle:
        approval = json.load(handle)
    if not isinstance(approval, dict):
        raise ValueError("Compute approval must be a JSON object")
    signature = approval.get("approval_sha256")
    payload = {
        key: value
        for key, value in approval.items()
        if key not in {"approval_sha256", "signature_algorithm"}
    }
    if approval.get("signature_algorithm") != "SHA256 over canonical JSON payload excluding signature fields":
        raise ValueError("Unexpected compute-approval signature algorithm")
    if signature != canonical_sha256(payload):
        raise ValueError("Compute-approval hash signature is invalid")
    frozen = frozen_config_record(config)
    source = source_record(config)
    expected = {
        "format_version": APPROVAL_FORMAT_VERSION,
        "kind": "boundaryvar_adapt_compute_approval",
        "status": "approved",
        "source_config_sha256": frozen["source_config_sha256"],
        "canonical_config_sha256": frozen["canonical_config_sha256"],
        "source_fingerprint_sha256": source["source_fingerprint_sha256"],
        "environment_signature": environment_signature(),
        "compute_device": environment_signature()["gpu_name"],
        "pipeline_validation_only": True,
        "scientific_smoke_reuse_forbidden": True,
        "maximum_projected_total_t4_hours": 48.0,
    }
    for key, value in expected.items():
        if approval.get(key) != value:
            raise ValueError(f"Compute approval is not valid for the current {key}")
    if not torch.cuda.is_available() or "t4" not in torch.cuda.get_device_name(0).lower():
        raise ValueError("Scientific execution requires the same allocated NVIDIA T4")
    if not approval.get("checks") or not all(value is True for value in approval["checks"].values()):
        raise ValueError("Compute approval has incomplete checks")
    projected = float(approval["projected_total_t4_hours"])
    if not 0.0 < projected <= 48.0:
        raise ValueError("Compute approval projection exceeds 48 T4 hours")
    smoke_hours = float(approval["smoke_hours"])
    if not 0.0 < smoke_hours <= float(config["compute"]["smoke"]["maximum_t4_hours"]):
        raise ValueError("Compute approval exceeds the measured two-hour smoke cap")
    smoke_record_path = Path(approval["smoke_record"]).resolve()
    if sha256_file(smoke_record_path) != approval["smoke_record_sha256"]:
        raise ValueError("Compute smoke record hash does not match the approval")
    with smoke_record_path.open(encoding="utf-8") as handle:
        smoke_record = json.load(handle)
    if smoke_record.get("status") != "approved" or not smoke_record.get("scientific_reuse_forbidden"):
        raise ValueError("Approval was not produced by an approved pipeline-validation-only smoke")
    if smoke_record.get("projection", {}).get("projected_total_t4_hours") != projected:
        raise ValueError("Smoke projection differs from the approval")
    if smoke_record.get("source", {}).get("source_fingerprint_sha256") != source["source_fingerprint_sha256"]:
        raise ValueError("Smoke source differs from the scientific source")
    return approval
