from __future__ import annotations

import hashlib
import json
import math
import tempfile
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .boundary_training import (
    BoundaryCache,
    _cache_provenance,
    _cohort_mask,
    _initial_parameter_sha256,
    _update_batch_order_digest,
    boundary_metrics,
)
from .direct_joint import (
    DirectFourWayModel,
    DirectJointError,
    _audit_caches,
    _canonical_hash,
    _check,
    _clean_probability_quality,
    _compare_records,
    _confusion_rows,
    _environment_record,
    _flatten_metrics,
    _head_hash,
    _is_sha256,
    _load_model_state,
    _load_rng,
    _masked_direct_loss,
    _nested,
    _nested_manifest_regression,
    _normalized_report_for_repeat,
    _package_file_hashes,
    _prediction_roundtrip_regression,
    _read_json,
    _read_saved_predictions,
    _read_yaml,
    _rng_bytes,
    _save_model,
    _sha256,
    _subset_hash,
    _update_dropout_digest,
    _verify_artifact_manifest,
    _write_artifact_manifest,
    _write_csv,
    _write_json,
    _write_predictions,
    _write_yaml,
    predict_direct_cache,
)
from .objectives import JOINT_LABELS
from .runtime import new_run_id, set_reproducibility, source_provenance


PROTOCOL_CANONICAL_SHA256 = "c48680edd9c8329477a08e2f7d27b7382aa193769a5c9b930352e3f82cbc57d2"
SEEDS = (42, 43, 44)
ARMS = ("control", "weighted")
INPUT_NAMES = ("train_manifest", "validation_manifest", "train_cache", "validation_cache", "train_provenance", "validation_provenance")
EXPECTED_COUNTS = np.asarray([258, 1359, 581, 16], dtype=np.int64)
EXPECTED_WEIGHTS = np.asarray([369.0 / 172.0, 123.0 / 302.0, 1107.0 / 1162.0, 34.59375], dtype=np.float64)
DirectJointWeightingError = DirectJointError


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def _implementation_source(config: dict[str, Any]) -> dict[str, Any]:
    source = source_provenance(config)
    package = Path(__file__).resolve().parent
    paths = [
        Path(__file__).resolve(),
        package / "direct_joint.py",
        package / "boundary_training.py",
        package / "boundary_model.py",
        package / "objectives.py",
        package / "runtime.py",
        package.parents[1] / "experiments" / "run_direct_joint_weighting.py",
    ]
    source["source_files_sha256"] = {str(path): _sha256(path) for path in paths if path.is_file()}
    source["source_sha256"] = _canonical_hash(source["source_files_sha256"])
    return source


def load_direct_joint_weighting_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path).expanduser().resolve()
    config = deepcopy(_read_yaml(config_path))
    canonical = _canonical_hash(config)
    _check(canonical == PROTOCOL_CANONICAL_SHA256, "The immutable direct-joint-weighting protocol differs from the pre-registered configuration")
    _check(config["experiment"]["id"] == "boundaryvar-direct-joint-weights" and config["experiment"]["status"] == "pre_registered", "Unexpected experiment or status")
    _check(config["study"]["arms"] == list(ARMS) and config["study"]["seeds"] == list(SEEDS) and config["study"]["expected_new_runs"] == 6, "Study arms or seeds changed")
    _check(config["class_weights"]["counts"] == EXPECTED_COUNTS.tolist() and config["class_weights"]["N"] == 2214 and config["class_weights"]["K"] == 4, "Class counts or N/K changed")
    _check(config["class_weights"]["cap"] == "none" and config["class_weights"]["sweep"] == "none" and float(config["class_weights"]["strength"]) == 1.0, "Weight cap/strength/sweep changed")
    _check(float(config["model"]["prediction_row_sum_tolerance"]) == 1e-6 and float(config["model"]["dropout"]) == 0.1, "Prediction/dropout settings changed")
    training = config["training"]
    _check(training["device"] == "cpu" and training["deterministic"] is True and training["epochs"] == 30 and training["batch_size"] == 64, "Training budget changed")
    _check(training["batches_per_epoch"] == 36 and training["planned_updates"] == 1080 and training["fit_actions"] == 2288, "Update schedule changed")
    _check(float(training["learning_rate"]) == 0.001 and float(training["weight_decay"]) == 0.0001, "Optimizer settings changed")
    _check(set(config["data"]["sha256"]) == set(INPUT_NAMES) and all(_is_sha256(value) for value in config["data"]["sha256"].values()), "Input hashes are incomplete")
    bootstrap = config["primary"]["bootstrap"]
    _check(bootstrap["seed"] == 20261219 and bootstrap["replicates"] == 10000 and bootstrap["draws_per_replicate"] == 35, "Primary bootstrap changed")
    _check(bootstrap["quantiles"] == [0.025, 0.975] and bootstrap["quantile_method"] == "linear", "Primary interval changed")
    _check(config["decision"]["automatic_test_unlock"] is False and config["decision"]["automatic_promotion"] is False, "Decision locks changed")
    config["config_path"] = str(config_path)
    config["config_file_sha256"] = _sha256(config_path)
    config["canonical_config_sha256"] = canonical
    for name in ("train_manifest", "validation_manifest", "train_cache", "validation_cache"):
        config["data"][name] = str((config_path.parent / config["data"][name]).resolve())
    config["data"]["train_provenance"] = str(Path(config["data"]["train_cache"]).with_suffix(".provenance.json"))
    config["data"]["validation_provenance"] = str(Path(config["data"]["validation_cache"]).with_suffix(".provenance.json"))
    for section, key in (("training", "output_root"), ("reporting", "output_root"), ("audit", "output_root"), ("smoke", "output_root")):
        config[section][key] = str((config_path.parent / config[section][key]).resolve())
    return config


def _preflight_inputs(config: dict[str, Any]) -> dict[str, Any]:
    registry = {}
    for name in INPUT_NAMES:
        path = Path(config["data"][name])
        _check(path.is_file(), f"Required input is missing: {name}")
        observed = _sha256(path)
        _check(observed == config["data"]["sha256"][name], f"SHA256 mismatch for {name}")
        registry[name] = {"path": str(path), "sha256": observed}
    return registry


def _weighted_supervised_mean(losses: torch.Tensor, weights: torch.Tensor, supervised: torch.Tensor) -> torch.Tensor:
    _check(losses.shape == weights.shape == supervised.shape and losses.ndim == 1, "Weighted loss inputs must be matching vectors")
    if not supervised.any():
        return losses[supervised].sum()
    selected_weights = weights[supervised].to(dtype=losses.dtype)
    _check(torch.isfinite(selected_weights).all() and (selected_weights > 0).all(), "Supervised weights must be finite and positive")
    denominator = selected_weights.sum()
    _check(torch.isfinite(denominator) and denominator > 0, "Batch weight sum must be finite and positive")
    return (selected_weights * losses[supervised]).sum() / denominator


def _weighted_direct_loss(logits: torch.Tensor, labels: torch.Tensor, supervised: torch.Tensor, action_weights: torch.Tensor) -> torch.Tensor:
    losses = F.cross_entropy(logits, labels.clamp(min=0, max=3), reduction="none")
    return _weighted_supervised_mean(losses, action_weights, supervised)


def _compute_class_weights(config: dict[str, Any], cache_audit: dict[str, Any], registry: dict[str, Any], output_path: Path) -> dict[str, Any]:
    targets = cache_audit["targets"]
    rows = cache_audit["fit"] & targets.supervision_mask
    labels = targets.hard_labels[rows]
    _check(np.all((labels >= 0) & (labels < 4)) and len(labels) == 2214, "Fit-only hard-label support differs")
    counts = np.bincount(labels, minlength=4).astype(np.int64)
    _check(np.array_equal(counts, EXPECTED_COUNTS), f"Fit-only class counts differ: {counts.tolist()}")
    weights = 2214.0 / (4.0 * counts.astype(np.float64))
    _check(np.array_equal(weights, EXPECTED_WEIGHTS), f"Class weights differ: {weights.tolist()}")
    _check(np.isfinite(weights).all() and (weights > 0).all(), "Class weights must be finite and positive")
    _check(np.array_equal(weights * counts, np.full(4, 553.5, dtype=np.float64)), "Each class contribution must equal 553.5")
    _check(float(np.sum(weights * counts, dtype=np.float64)) == 2214.0 and float(weights[labels].mean(dtype=np.float64)) == 1.0, "Weight normalization differs")
    record = {
        "format_version": 1,
        "fitting_scope": config["class_weights"]["fitting_scope"],
        "counts": counts.tolist(),
        "N": 2214,
        "K": 4,
        "formula": "w_c=N/(K*n_c) in float64; per-action weight is w_{hard_label}",
        "weights": weights.tolist(),
        "exact_weight_formulas": {
            "0": "369/172",
            "1": "123/302",
            "2": "1107/1162",
            "3": "34.59375",
        },
        "hard_label_mapping": config["data"]["hard_label_mapping"],
        "joint_classes": JOINT_LABELS,
        "each_class_weighted_contribution": 553.5,
        "total_action_weight": 2214.0,
        "mean_supervised_action_weight": 1.0,
        "fit_match_fingerprint": config["data"]["fit_match_fingerprint"],
        "input_hashes": registry,
        "cap": None,
        "strength": 1.0,
        "sweep": None,
        "between_calibration_validation_weight_fitting": False,
    }
    _write_json(output_path, record)
    record["class_weights_sha256"] = _sha256(output_path)
    return record


def _construct_initialization(config: dict[str, Any], seed: int, package_dir: Path) -> dict[str, Any]:
    package_dir.mkdir(parents=True, exist_ok=False)
    set_reproducibility(seed, True)
    model = DirectFourWayModel().cpu()
    rng_state = torch.get_rng_state().clone()
    _save_model(model, package_dir / "direct.safetensors")
    (package_dir / "rng_state.bin").write_bytes(_rng_bytes(rng_state))
    record = {
        "format_version": 1,
        "seed": seed,
        "initial_parameter_sha256": _initial_parameter_sha256(model),
        "projection_sha256": _subset_hash(model, ("projection.",)),
        "joint_head_sha256": _head_hash(model.joint_head),
        "global_torch_rng_sha256": hashlib.sha256(_rng_bytes(rng_state)).hexdigest(),
        "architecture": "DirectFourWayModel",
        "both_arms_share_entire_initial_state": True,
    }
    record["payload_files_sha256"] = {name: _sha256(package_dir / name) for name in ("direct.safetensors", "rng_state.bin")}
    _write_json(package_dir / "initialization.json", record)
    record["files_sha256"] = _package_file_hashes(package_dir)
    record["initialization_package_sha256"] = _canonical_hash(record["files_sha256"])
    return record


def _load_approved_initialization(config: dict[str, Any], package_dir: Path) -> tuple[DirectFourWayModel, dict[str, Any], torch.Tensor]:
    record = _read_json(package_dir / "initialization.json")
    seed = int(record["seed"])
    _check(seed in SEEDS, "Initialization seed is invalid")
    _check(set(_package_file_hashes(package_dir)) == {"direct.safetensors", "rng_state.bin", "initialization.json"}, f"seed={seed}: package files differ")
    for name, expected in record["payload_files_sha256"].items():
        _check(_sha256(package_dir / name) == expected, f"seed={seed}: package payload changed: {name}")
    model = DirectFourWayModel().cpu()
    _load_model_state(model, package_dir / "direct.safetensors")
    _check(_initial_parameter_sha256(model) == record["initial_parameter_sha256"], f"seed={seed}: full initial hash differs")
    _check(_subset_hash(model, ("projection.",)) == record["projection_sha256"] and _head_hash(model.joint_head) == record["joint_head_sha256"], f"seed={seed}: projection/head hash differs")
    record["files_sha256"] = _package_file_hashes(package_dir)
    record["initialization_package_sha256"] = _canonical_hash(record["files_sha256"])
    rng_state = _load_rng(package_dir / "rng_state.bin")
    _check(hashlib.sha256(_rng_bytes(rng_state)).hexdigest() == record["global_torch_rng_sha256"], f"seed={seed}: RNG differs")
    torch.set_rng_state(rng_state)
    return model, record, rng_state


def _run_synthetic_fixtures(config: dict[str, Any], validation: BoundaryCache, cache_audit: dict[str, Any], weight_record: dict[str, Any], package_dir: Path) -> dict[str, Any]:
    nested = _nested_manifest_regression()
    prediction = _prediction_roundtrip_regression(validation)
    safety = _safety_schema_regression(validation)
    losses = torch.tensor([1.0, 3.0])
    weights = torch.tensor([2.0, 1.0])
    supervised = torch.tensor([True, True])
    manual = _weighted_supervised_mean(losses, weights, supervised)
    _check(torch.allclose(manual, torch.tensor(5.0 / 3.0)), "Manual weighted example differs from 5/3")
    scaled = _weighted_supervised_mean(losses, weights * 7.0, supervised)
    _check(torch.allclose(manual, scaled), "Weighted mean is not scale invariant")
    before = torch.get_rng_state()
    with tempfile.TemporaryDirectory(prefix=".direct-joint-weights-", dir=Path("artifacts").resolve()) as temporary:
        computed = _compute_class_weights(config, cache_audit, _preflight_inputs(config), Path(temporary) / "class_weights.json")
    _check(torch.equal(before, torch.get_rng_state()), "Class weight computation consumed RNG")
    _check(computed["weights"] == weight_record["weights"], "Class weight recomputation differs")
    model = DirectFourWayModel(input_dim=4, hidden_dim=4)
    with torch.no_grad():
        model.projection[0].weight.copy_(torch.eye(4))
        model.projection[0].bias.zero_()
    embeddings = torch.tensor([[[1.0, 2.0, 3.0, 4.0], [2.0, 4.0, 1.0, 0.0], [8.0, 8.0, 8.0, 8.0]]], dtype=torch.float32)
    mask = torch.tensor([[True, True, False]])
    model.eval()
    with torch.inference_mode():
        baseline = model(embeddings, mask).joint_logits
        changed = embeddings.clone()
        changed[0, 2] = float("nan")
        nan_output = model(changed, mask).joint_logits
        changed[0, 2] = float("inf")
        pos_output = model(changed, mask).joint_logits
        changed[0, 2] = -float("inf")
        neg_output = model(changed, mask).joint_logits
    for output in (nan_output, pos_output, neg_output):
        _check(torch.equal(output, baseline), "Absent nonfinite embeddings leaked through masked max")
    between_model = DirectFourWayModel(input_dim=4, hidden_dim=4)
    between_model.zero_grad(set_to_none=True)
    logits = between_model(embeddings, mask).joint_logits
    between_loss = _weighted_direct_loss(logits, torch.tensor([-1]), torch.tensor([False]), torch.tensor([2.0]))
    between_loss.backward()
    _check(all(parameter.grad is not None and torch.count_nonzero(parameter.grad) == 0 for parameter in between_model.parameters()), "Between-only weighted loss produced gradients")
    red_model = DirectFourWayModel(input_dim=4, hidden_dim=4)
    red_model.zero_grad(set_to_none=True)
    red_loss = _weighted_direct_loss(red_model(embeddings, mask).joint_logits, torch.tensor([3]), torch.tensor([True]), torch.tensor([34.59375]))
    red_loss.backward()
    _check(torch.isfinite(red_loss) and all(parameter.grad is not None and torch.isfinite(parameter.grad).all() for parameter in red_model.parameters()), "Red backward produced non-finite values")
    control, initial, _ = _load_approved_initialization(config, package_dir)
    weighted, weighted_initial, _ = _load_approved_initialization(config, package_dir)
    _check(_initial_parameter_sha256(control) == _initial_parameter_sha256(weighted) and initial["initial_parameter_sha256"] == weighted_initial["initial_parameter_sha256"], "Approved arms do not share entire initial state")
    approved_embeddings = torch.from_numpy(np.random.default_rng(191).normal(size=(1, 3, 768)).astype(np.float32))
    control.eval()
    weighted.eval()
    with torch.inference_mode():
        control_output = control(approved_embeddings, mask).joint_logits
        weighted_output = weighted(approved_embeddings, mask).joint_logits
    _check(torch.equal(control_output, weighted_output), "Initial arm outputs differ")
    control.train()
    weighted.train()
    state = torch.get_rng_state()
    torch.set_rng_state(state)
    control(approved_embeddings, mask)
    control_state = torch.get_rng_state()
    torch.set_rng_state(state)
    weighted(approved_embeddings, mask)
    weighted_state = torch.get_rng_state()
    _check(torch.equal(control._dropout_module().last_mask, weighted._dropout_module().last_mask) and torch.equal(control_state, weighted_state), "Weights changed dropout or consumed RNG")
    left = hashlib.sha256()
    right = hashlib.sha256()
    _update_batch_order_digest(left, 1, 0, np.asarray(["synthetic-0"]))
    _update_batch_order_digest(right, 1, 0, np.asarray(["synthetic-0"]))
    _check(left.hexdigest() == right.hexdigest(), "Batch fingerprints differ")
    weighted.eval()
    eval_state = torch.get_rng_state()
    with torch.inference_mode():
        weighted(approved_embeddings, mask)
    _check(torch.equal(eval_state, torch.get_rng_state()), "Evaluation consumed RNG")
    return {
        "status": "passed",
        "nested_manifest": nested,
        "prediction_roundtrip": prediction,
        "safety_schema": safety,
        "manual_weighted_example_and_scale_invariance": True,
        "class_mapping_counts_weights_and_no_weight_rng": True,
        "between_zero_gradient_finite_red_backward": True,
        "absent_nonfinite_masked_max": True,
        "exact_initial_output_batch_dropout": True,
        "no_weight_or_eval_rng": True,
        "save_reload": True,
        "scientific_prediction_outcomes_used": False,
    }


def _new_audit_dir(config: dict[str, Any]) -> Path:
    root = Path(config["audit"]["output_root"])
    root.mkdir(parents=True, exist_ok=True)
    output = root / f"boundaryvar-direct-joint-weights-audit-{new_run_id()}"
    output.mkdir(parents=False, exist_ok=False)
    return output


def audit_direct_joint_weighting(config_path: str | Path) -> tuple[Path, bool]:
    config = load_direct_joint_weighting_config(config_path)
    output = _new_audit_dir(config)
    source = _implementation_source(config)
    environment = _environment_record()
    audit: dict[str, Any] = {
        "format_version": 1,
        "experiment_id": config["experiment"]["id"],
        "status": "INVALID",
        "created_at": _timestamp(),
        "completed_at": None,
        "output_dir": str(output),
        "config_path": config["config_path"],
        "config_file_sha256": config["config_file_sha256"],
        "canonical_config_sha256": config["canonical_config_sha256"],
        "implementation_source_sha256": source["source_sha256"],
        "environment_sha256": environment["environment_sha256"],
        "input_hashes": {},
        "input_hashes_sha256": None,
        "class_weights": None,
        "class_weights_sha256": None,
        "initialization_packages": {},
        "initialization_hashes_sha256": None,
        "outcomes_computed": False,
        "training_performed": False,
        "validation_selection_performed": False,
        "contrasts_computed": False,
        "bootstrap_performed": False,
        "test_evaluated": False,
        "failures": [],
    }
    audit_source: dict[str, Any] = {"format_version": 1, "status": "INVALID", "implementation": source, "split": None, "synthetic_fixtures": None, "outcomes_computed": False}
    try:
        registry = _preflight_inputs(config)
        audit["input_hashes"] = registry
        audit["input_hashes_sha256"] = _canonical_hash(registry)
        _, validation, cache_audit = _audit_caches(config)
        audit_source["split"] = cache_audit["split"]
        weight_record = _compute_class_weights(config, cache_audit, registry, output / "class_weights.json")
        audit["class_weights"] = weight_record
        audit["class_weights_sha256"] = weight_record["class_weights_sha256"]
        packages = {}
        first_package = None
        for seed in SEEDS:
            package_dir = output / "initialization" / f"seed-{seed}"
            record = _construct_initialization(config, seed, package_dir)
            if first_package is None:
                first_package = package_dir
            packages[str(seed)] = {
                "path": str(package_dir),
                "initialization_package_sha256": record["initialization_package_sha256"],
                "files_sha256": record["files_sha256"],
                "initial_parameter_sha256": record["initial_parameter_sha256"],
                "projection_sha256": record["projection_sha256"],
                "joint_head_sha256": record["joint_head_sha256"],
                "global_torch_rng_sha256": record["global_torch_rng_sha256"],
            }
        audit["initialization_packages"] = packages
        audit["initialization_hashes_sha256"] = _canonical_hash(packages)
        audit_source["synthetic_fixtures"] = _run_synthetic_fixtures(config, validation, cache_audit, weight_record, first_package)
        for name, record in registry.items():
            _check(_sha256(record["path"]) == record["sha256"], f"Input changed during audit: {name}")
        audit.update({"status": "passed", "checks": {"input_cache_manifest_support_split_schedule": True, "exact_fit_only_counts_and_weights": True, "synthetic_weighting_fixtures": True, "three_shared_initialization_packages": True, "test_evaluated": False}})
        audit_source["status"] = "passed"
    except Exception as error:
        audit["failures"] = [f"{type(error).__name__}: {error}"]
        audit_source["status"] = "INVALID"
        audit_source["failure"] = audit["failures"][0]
    audit["completed_at"] = _timestamp()
    _write_json(output / "audit_source.json", audit_source)
    _write_json(output / "environment.json", environment)
    _write_json(output / "audit.json", audit)
    _write_artifact_manifest(output)
    return output, audit["status"] == "passed"


def _verify_audit(config: dict[str, Any], audit_dir: str | Path) -> tuple[Path, dict[str, Any], dict[str, str]]:
    path = Path(audit_dir).expanduser().resolve()
    _check(path.is_dir(), f"Audit directory does not exist: {path}")
    audit = _read_json(path / "audit.json")
    _verify_artifact_manifest(path)
    _check(audit.get("status") == "passed" and audit.get("outcomes_computed") is False, "A passed pre-outcome audit is required")
    _check(audit.get("training_performed") is False and audit.get("validation_selection_performed") is False and audit.get("test_evaluated") is False, "Audit scope lock failed")
    for key in ("config_file_sha256", "canonical_config_sha256"):
        _check(audit.get(key) == config[key], f"Audit {key} differs")
    source = _implementation_source(config)
    _check(audit.get("implementation_source_sha256") == source["source_sha256"], "Implementation changed after audit")
    environment = _environment_record()
    _check(audit.get("environment_sha256") == environment["environment_sha256"], "Environment differs from audit")
    registry = _preflight_inputs(config)
    _check(audit.get("input_hashes") == registry and audit.get("input_hashes_sha256") == _canonical_hash(registry), "Inputs differ from audit")
    _check(_sha256(path / "class_weights.json") == audit.get("class_weights_sha256"), "Class weight artifact changed")
    packages = audit.get("initialization_packages")
    _check(isinstance(packages, dict) and set(packages) == {str(seed) for seed in SEEDS}, "Initialization packages are incomplete")
    for seed in SEEDS:
        package = packages[str(seed)]
        package_dir = Path(package["path"])
        _check(package_dir.parent.parent == path and package_dir.name == f"seed-{seed}", f"seed={seed}: package is outside audit")
        files = _package_file_hashes(package_dir)
        _check(files == package["files_sha256"] and _canonical_hash(files) == package["initialization_package_sha256"], f"seed={seed}: initialization package changed")
    _check(audit.get("initialization_hashes_sha256") == _canonical_hash(packages), "Combined initialization hash differs")
    bindings = {
        "config_file_sha256": config["config_file_sha256"],
        "canonical_config_sha256": config["canonical_config_sha256"],
        "implementation_source_sha256": source["source_sha256"],
        "input_hashes_sha256": audit["input_hashes_sha256"],
        "environment_sha256": audit["environment_sha256"],
        "class_weights_sha256": audit["class_weights_sha256"],
        "initialization_hashes_sha256": audit["initialization_hashes_sha256"],
        "audit_json_sha256": _sha256(path / "audit.json"),
        "audit_artifact_manifest_sha256": _sha256(path / "artifact_manifest.json"),
    }
    return path, audit, bindings


def smoke_direct_joint_weighting(config_path: str | Path, audit_dir: str | Path) -> tuple[Path, bool]:
    config = load_direct_joint_weighting_config(config_path)
    audit_path, audit, bindings = _verify_audit(config, audit_dir)
    root = Path(config["smoke"]["output_root"])
    root.mkdir(parents=True, exist_ok=True)
    output = root / f"boundaryvar-direct-joint-weights-smoke-{new_run_id()}"
    output.mkdir(parents=False, exist_ok=False)
    smoke: dict[str, Any] = {
        "format_version": 1,
        "experiment_id": config["experiment"]["id"],
        "status": "INVALID",
        "created_at": _timestamp(),
        "completed_at": None,
        "output_dir": str(output),
        "pipeline_validation_only": True,
        "smoke": True,
        "test_evaluated": False,
        "outcomes_computed": False,
        "scientific_outputs_written": False,
        "contrasts_computed": False,
        "bootstrap_performed": False,
        "audit_dir": str(audit_path),
        **bindings,
        "fixtures": None,
        "pairs": [],
        "failures": [],
    }
    try:
        _, validation, cache_audit = _audit_caches(config)
        first_package = Path(audit["initialization_packages"]["42"]["path"])
        smoke["fixtures"] = _run_synthetic_fixtures(config, validation, cache_audit, audit["class_weights"], first_package)
        generator = np.random.default_rng(777)
        embeddings = torch.from_numpy(generator.normal(size=(2, 3, 768)).astype(np.float32))
        mask = torch.tensor([[True, True, False], [True, True, True]])
        prediction_rows = []
        for seed in SEEDS:
            package_dir = Path(audit["initialization_packages"][str(seed)]["path"])
            pair = {"seed": seed, "arms": {}, "batch_order_match": False, "dropout_fingerprint_match": False}
            batch_digests = []
            dropout_digests = []
            for arm in ARMS:
                model, initial, _ = _load_approved_initialization(config, package_dir)
                model.eval()
                with torch.inference_mode():
                    before = torch.softmax(model(embeddings, mask).joint_logits, dim=-1).numpy().astype(np.float64)
                roundtrip = output / "roundtrip" / f"seed-{seed}" / f"{arm}.safetensors"
                roundtrip.parent.mkdir(parents=True, exist_ok=True)
                _save_model(model, roundtrip)
                reloaded = DirectFourWayModel().cpu()
                _load_model_state(reloaded, roundtrip)
                reloaded.eval()
                with torch.inference_mode():
                    after = torch.softmax(reloaded(embeddings, mask).joint_logits, dim=-1).numpy().astype(np.float64)
                error = float(np.max(np.abs(before - after)))
                _check(error == 0.0 and np.isfinite(after).all(), f"seed={seed} {arm}: save/reload failed")
                _check(_initial_parameter_sha256(reloaded) == initial["initial_parameter_sha256"], f"seed={seed} {arm}: initial hash differs")
                for action in range(2):
                    prediction_rows.append({"pipeline_validation_only": True, "scientific_action": False, "seed": seed, "arm": arm, "synthetic_action_id": f"smoke-{action}", **{f"p{index}": float(after[action, index]) for index in range(4)}})
                set_reproducibility(seed, True)
                model, _, _ = _load_approved_initialization(config, package_dir)
                model.train()
                model(embeddings, mask)
                dropout = model._dropout_module().last_mask
                _check(dropout is not None and model._dropout_module().training_mask_count == 1, "Smoke dropout mask is missing")
                digest = hashlib.sha256()
                _update_dropout_digest(digest, 1, 0, dropout)
                dropout_digests.append(digest.hexdigest())
                batch_digest = hashlib.sha256()
                _update_batch_order_digest(batch_digest, 1, 0, np.asarray(["smoke-0", "smoke-1"]))
                batch_digests.append(batch_digest.hexdigest())
                pair["arms"][arm] = {"roundtrip_probability_max_absolute_error": error, "roundtrip_file_sha256": _sha256(roundtrip)}
            pair["batch_order_match"] = batch_digests[0] == batch_digests[1]
            pair["dropout_fingerprint_match"] = dropout_digests[0] == dropout_digests[1]
            _check(pair["batch_order_match"] and pair["dropout_fingerprint_match"], f"seed={seed}: smoke pairing failed")
            smoke["pairs"].append(pair)
        _write_csv(output / "smoke_predictions.csv", list(prediction_rows[0]), prediction_rows)
        smoke["status"] = "passed"
    except Exception as error:
        smoke["failures"] = [f"{type(error).__name__}: {error}"]
    smoke["completed_at"] = _timestamp()
    _write_json(output / "smoke_source.json", {"implementation": _implementation_source(config), "pipeline_validation_only": True, "outcomes_computed": False})
    _write_json(output / "environment.json", _environment_record())
    _write_json(output / "smoke.json", smoke)
    _write_artifact_manifest(output)
    return output, smoke["status"] == "passed"


def _verify_smoke(config: dict[str, Any], audit_path: Path, audit_bindings: dict[str, str], smoke_dir: str | Path) -> tuple[Path, dict[str, Any], dict[str, str]]:
    path = Path(smoke_dir).expanduser().resolve()
    _check(path.is_dir() and path != audit_path and path not in audit_path.parents, "Smoke must be separate from audit")
    smoke = _read_json(path / "smoke.json")
    _verify_artifact_manifest(path)
    _check(smoke.get("status") == "passed" and smoke.get("pipeline_validation_only") is True and smoke.get("smoke") is True, "A passed pipeline-only smoke is required")
    _check(smoke.get("outcomes_computed") is False and smoke.get("scientific_outputs_written") is False and smoke.get("contrasts_computed") is False and smoke.get("test_evaluated") is False, "Smoke scope lock failed")
    for key, expected in audit_bindings.items():
        _check(smoke.get(key) == expected, f"Smoke binding differs: {key}")
    _check(len(smoke.get("pairs", [])) == 3 and all(pair.get("batch_order_match") and pair.get("dropout_fingerprint_match") for pair in smoke["pairs"]), "Smoke pairing is incomplete")
    return path, smoke, {"smoke_json_sha256": _sha256(path / "smoke.json"), "smoke_artifact_manifest_sha256": _sha256(path / "artifact_manifest.json")}


def _verify_approval(config: dict[str, Any], audit_dir: str | Path, smoke_dir: str | Path, approval_path: str | Path) -> dict[str, Any]:
    audit_path, audit, bindings = _verify_audit(config, audit_dir)
    smoke_path, smoke, smoke_bindings = _verify_smoke(config, audit_path, bindings, smoke_dir)
    bindings.update(smoke_bindings)
    approval_file = Path(approval_path).expanduser().resolve()
    _check(approval_file.is_file(), "Independent approval JSON is required")
    _check(approval_file.parent not in {audit_path, smoke_path} and audit_path not in approval_file.parents and smoke_path not in approval_file.parents, "Approval must be outside audit and smoke directories")
    approval = _read_json(approval_file)
    _check({"status", "reviewer", *bindings} <= set(approval), "Approval lacks required bindings")
    _check(approval["status"] == "approved" and isinstance(approval["reviewer"], str) and bool(approval["reviewer"].strip()), "Approval status/reviewer is invalid")
    for key, expected in bindings.items():
        _check(approval[key] == expected, f"Approval binding mismatch: {key}")
    return {"audit_path": audit_path, "audit": audit, "smoke_path": smoke_path, "smoke": smoke, "approval_path": approval_file, "approval": approval, "approval_sha256": _sha256(approval_file), "bindings": bindings}


def _train_arm(
    config: dict[str, Any],
    train: BoundaryCache,
    validation: BoundaryCache,
    cache_audit: dict[str, Any],
    package_dir: Path,
    arm: str,
    seed: int,
    run_dir: Path,
    approval: dict[str, Any],
) -> dict[str, Any]:
    _check(arm in ARMS and seed in SEEDS, "Invalid arm or seed")
    run_dir.mkdir(parents=True, exist_ok=False)
    set_reproducibility(seed, True)
    model, initial, _ = _load_approved_initialization(config, package_dir)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001, betas=(0.9, 0.999), eps=1e-8)
    targets = cache_audit["targets"]
    fit_indices = np.flatnonzero(cache_audit["fit"])
    class_weights = np.asarray(approval["audit"]["class_weights"]["weights"], dtype=np.float64)
    action_weights = class_weights[targets.hard_labels.clip(min=0)]
    generator = torch.Generator().manual_seed(seed)
    best_nll = float("inf")
    best_epoch = None
    final_metrics = None
    final_probabilities = None
    history = []
    batch_digest = hashlib.sha256()
    dropout_digest = hashlib.sha256()
    updates = 0
    for epoch in range(1, 31):
        model.train()
        permutation = torch.randperm(len(fit_indices), generator=generator).numpy()
        epoch_updates = 0
        loss_total = 0.0
        denominator_total = 0.0
        for start in range(0, len(fit_indices), 64):
            batch = start // 64
            indices = fit_indices[permutation[start : start + 64]]
            _update_batch_order_digest(batch_digest, epoch, batch, train["action_ids"][indices])
            supervised_np = targets.supervision_mask[indices]
            _check(supervised_np.any(), f"seed={seed} {arm}: batch has no supervised action")
            embeddings = torch.from_numpy(train["embeddings"][indices]).float()
            mask = torch.from_numpy(train["view_mask"][indices])
            labels = torch.from_numpy(targets.hard_labels[indices])
            supervised = torch.from_numpy(supervised_np)
            weights = torch.from_numpy(action_weights[indices]).float()
            optimizer.zero_grad(set_to_none=True)
            output = model(embeddings, mask)
            dropout = model._dropout_module().last_mask
            _check(dropout is not None, "Training forward lacks dropout mask")
            _update_dropout_digest(dropout_digest, epoch, batch, dropout)
            loss = _masked_direct_loss(output.joint_logits, labels, supervised) if arm == "control" else _weighted_direct_loss(output.joint_logits, labels, supervised, weights)
            _check(torch.isfinite(loss), "Non-finite training loss")
            loss.backward()
            for parameter in model.parameters():
                _check(parameter.grad is not None and torch.isfinite(parameter.grad).all(), "Missing/non-finite gradient")
            optimizer.step()
            for parameter in model.parameters():
                _check(torch.isfinite(parameter).all(), "Non-finite parameter")
            updates += 1
            epoch_updates += 1
            denominator = float(weights[supervised].sum()) if arm == "weighted" else float(supervised.sum())
            _check(math.isfinite(denominator) and denominator > 0, "Batch denominator is invalid")
            denominator_total += denominator
            loss_total += float(loss.detach()) * denominator
        _check(epoch_updates == 36, "Epoch updates differ from 36")
        probabilities = predict_direct_cache(model, validation, 64)
        metrics = boundary_metrics(validation, probabilities)
        selection_nll = metrics["validation_severity_2_joint_candidate_nll"]
        _check(selection_nll is not None and math.isfinite(selection_nll), "Selection NLL is invalid")
        history.append({"epoch": epoch, "train_loss": loss_total / denominator_total, "train_denominator": denominator_total, "train_updates": epoch_updates, "validation": metrics})
        _write_json(run_dir / "history.json", {"arm": arm, "seed": seed, "epochs": history})
        if selection_nll < best_nll:
            best_nll = selection_nll
            best_epoch = epoch
            _save_model(model, run_dir / "best.safetensors")
        final_metrics = metrics
        final_probabilities = probabilities
    _check(updates == 1080 and model._dropout_module().training_mask_count == 1080, "Observed updates/dropout masks differ from 1080")
    _check(best_epoch is not None and final_metrics is not None and final_probabilities is not None, "Training did not complete")
    _save_model(model, run_dir / "final.safetensors")
    _write_json(run_dir / "final_metrics.json", final_metrics)
    _write_predictions(run_dir / "final_predictions.csv", validation, final_probabilities)
    _load_model_state(model, run_dir / "best.safetensors")
    best_probabilities = predict_direct_cache(model, validation, 64)
    best_metrics = boundary_metrics(validation, best_probabilities)
    _check(abs(best_metrics["validation_severity_2_joint_candidate_nll"] - best_nll) <= 1e-12, "Best checkpoint reload did not reproduce selection NLL")
    _write_json(run_dir / "best_metrics.json", best_metrics)
    _write_predictions(run_dir / "predictions.csv", validation, best_probabilities)
    provenance = {
        "initial_parameter_sha256": initial["initial_parameter_sha256"],
        "projection_sha256": initial["projection_sha256"],
        "joint_head_sha256": initial["joint_head_sha256"],
        "global_torch_rng_sha256": initial["global_torch_rng_sha256"],
        "initialization_package_sha256": initial["initialization_package_sha256"],
        "class_weights_sha256": approval["audit"]["class_weights_sha256"],
        "batch_order_fingerprint": batch_digest.hexdigest(),
        "dropout_mask_fingerprint": dropout_digest.hexdigest(),
        "batch_order_epochs": 30,
        "batch_size": 64,
        "fit_action_count": 2288,
        "fit_supervised_actions_per_epoch": 2214,
        "planned_updates": 1080,
        "observed_updates": updates,
        "observed_training_dropout_masks": model._dropout_module().training_mask_count,
        "additional_rng_consumption": False,
        "eval_rng_consumption": False,
        "validation_weighting": False,
    }
    metadata = {"format_version": 1, "checkpoint": "best.safetensors", "checkpoint_format": "safetensors", "arm": arm, "selection": "strict minimum raw unweighted validation severity-2 candidate NLL; earliest ties", **model.portable_metadata()}
    source = _implementation_source(config)
    source.update({"train_cache": _cache_provenance(train), "validation_cache": _cache_provenance(validation), "initialization_package": str(package_dir), "class_weights_sha256": approval["audit"]["class_weights_sha256"]})
    _write_yaml(run_dir / "resolved_config.yaml", config)
    _write_json(run_dir / "environment.json", _environment_record())
    _write_json(run_dir / "split_summary.json", cache_audit["split"])
    _write_json(run_dir / "source.json", source)
    _write_json(run_dir / "model_metadata.json", metadata)
    _write_json(run_dir / "training_provenance.json", provenance)
    record = {
        "format_version": 1,
        "run_id": f"{run_dir.parent.parent.name}-seed-{seed}-{arm}",
        "experiment": config["experiment"]["id"],
        "arm": arm,
        "seed": seed,
        "split_seed": int(config["data"]["split_seed"]),
        "status": "completed",
        "smoke": False,
        "pipeline_validation_only": False,
        "test_evaluated": False,
        "best_epoch": best_epoch,
        "best_checkpoint": "best.safetensors",
        "best_checkpoint_restored": True,
        "final_epoch": 30,
        "final_checkpoint": "final.safetensors",
        "selection_nll_at_selection": best_nll,
        "training_provenance": provenance,
        "source": source_provenance(config),
        "caches": {"train": _cache_provenance(train), "validation": _cache_provenance(validation)},
        "split_summary": cache_audit["split"],
        "metrics": {"best": best_metrics, "final": final_metrics},
        "initialization": initial,
        "class_weights": approval["audit"]["class_weights"],
        "approval": {"path": str(approval["approval_path"]), "sha256": approval["approval_sha256"], "bindings": approval["bindings"]},
        "cross_arm_contrasts_computed": False,
        "bootstrap_performed": False,
    }
    _write_json(run_dir / "run.json", record)
    _write_artifact_manifest(run_dir)
    return record


def run_direct_joint_weighting(config_path: str | Path, audit_dir: str | Path, smoke_dir: str | Path, approval_path: str | Path) -> Path:
    config = load_direct_joint_weighting_config(config_path)
    approval = _verify_approval(config, audit_dir, smoke_dir, approval_path)
    train, validation, cache_audit = _audit_caches(config)
    root = Path(config["training"]["output_root"])
    root.mkdir(parents=True, exist_ok=True)
    study = root / f"boundaryvar-direct-joint-weights-study-{new_run_id()}"
    study.mkdir(parents=False, exist_ok=False)
    _write_yaml(study / "resolved_config.yaml", config)
    _write_json(study / "environment.json", _environment_record())
    _write_json(study / "source.json", _implementation_source(config))
    _write_json(study / "class_weights.json", approval["audit"]["class_weights"])
    _write_json(study / "approval.json", {"path": str(approval["approval_path"]), "sha256": approval["approval_sha256"], "record": approval["approval"]})
    manifest: dict[str, Any] = {
        "format_version": 1,
        "study_id": study.name,
        "study_dir": str(study),
        "status": "running",
        "started_at": _timestamp(),
        "completed_at": None,
        "experiment": config["experiment"],
        "arms": list(ARMS),
        "seeds": list(SEEDS),
        "execution": "unweighted control then weighted for seeds 42, 43, 44",
        "test_evaluated": False,
        "smoke": False,
        "pipeline_validation_only": False,
        "training_complete": False,
        "pairing_complete": False,
        "cross_arm_outcomes_computed": False,
        "bootstrap_performed": False,
        "config": {"path": config["config_path"], "file_sha256": config["config_file_sha256"], "canonical_sha256": config["canonical_config_sha256"]},
        "input_hashes": approval["audit"]["input_hashes"],
        "class_weights_sha256": approval["audit"]["class_weights_sha256"],
        "approval": {"path": str(approval["approval_path"]), "sha256": approval["approval_sha256"], "bindings": approval["bindings"]},
        "audit_dir": str(approval["audit_path"]),
        "smoke_dir": str(approval["smoke_path"]),
        "runs": [{"seed": seed, "arm": arm, "status": "pending", "run_dir": None, "error": None} for seed in SEEDS for arm in ARMS],
    }
    _write_json(study / "study_manifest.json", manifest)
    try:
        for seed in SEEDS:
            pair = {}
            for arm in ARMS:
                entry = next(item for item in manifest["runs"] if item["seed"] == seed and item["arm"] == arm)
                entry["status"] = "running"
                _write_json(study / "study_manifest.json", manifest)
                run_dir = study / f"seed-{seed}" / arm
                record = _train_arm(config, train, validation, cache_audit, Path(approval["audit"]["initialization_packages"][str(seed)]["path"]), arm, seed, run_dir, approval)
                pair[arm] = record
                entry.update({"status": "completed", "run_dir": str(run_dir), "run_id": record["run_id"], "best_epoch": record["best_epoch"]})
                _write_json(study / "study_manifest.json", manifest)
            control = pair["control"]["training_provenance"]
            weighted = pair["weighted"]["training_provenance"]
            for key in ("initial_parameter_sha256", "projection_sha256", "joint_head_sha256", "global_torch_rng_sha256", "batch_order_fingerprint", "dropout_mask_fingerprint", "planned_updates", "observed_updates"):
                _check(control[key] == weighted[key], f"seed={seed}: within-pair {key} differs")
        manifest["status"] = "completed"
        manifest["training_complete"] = True
        manifest["pairing_complete"] = True
        manifest["completed_at"] = _timestamp()
        _write_json(study / "study_manifest.json", manifest)
        _write_artifact_manifest(study)
    except Exception as error:
        manifest["status"] = "INVALID"
        manifest["completed_at"] = _timestamp()
        manifest["error"] = f"{type(error).__name__}: {error}"
        _write_json(study / "study_manifest.json", manifest)
        raise
    return study


def _load_complete_run(config: dict[str, Any], study: Path, entry: dict[str, Any], validation: BoundaryCache, approval: dict[str, Any]) -> dict[str, Any]:
    arm, seed = entry.get("arm"), entry.get("seed")
    _check(arm in ARMS and seed in SEEDS and entry.get("status") == "completed", "Study contains an incomplete run")
    run_dir = Path(entry.get("run_dir", ""))
    _check(run_dir == study / f"seed-{seed}" / arm and run_dir.is_dir(), f"seed={seed} {arm}: run path differs")
    manifest = _verify_artifact_manifest(run_dir)
    required = {"best.safetensors", "final.safetensors", "predictions.csv", "final_predictions.csv", "best_metrics.json", "final_metrics.json", "history.json", "run.json", "resolved_config.yaml", "source.json", "environment.json", "split_summary.json", "model_metadata.json", "training_provenance.json"}
    _check(required <= set(manifest["files"]), f"seed={seed} {arm}: required artifacts are missing")
    record = _read_json(run_dir / "run.json")
    _check(record.get("status") == "completed" and record.get("arm") == arm and record.get("seed") == seed, f"seed={seed} {arm}: identity/status differs")
    _check(record.get("smoke") is False and record.get("pipeline_validation_only") is False and record.get("test_evaluated") is False, f"seed={seed} {arm}: scope lock failed")
    _check(record.get("best_checkpoint_restored") is True and record.get("cross_arm_contrasts_computed") is False and record.get("bootstrap_performed") is False, f"seed={seed} {arm}: checkpoint/contrast lock failed")
    _check(record.get("source") == {"source_config": config["config_path"], "config_sha256": config["config_file_sha256"], "code_revision": _implementation_source(config)["code_revision"]}, f"seed={seed} {arm}: source differs")
    _check(record.get("approval", {}).get("sha256") == approval["approval_sha256"], f"seed={seed} {arm}: approval differs")
    provenance = _read_json(run_dir / "training_provenance.json")
    _check(record.get("training_provenance") == provenance and provenance.get("planned_updates") == provenance.get("observed_updates") == 1080 and provenance.get("observed_training_dropout_masks") == 1080, f"seed={seed} {arm}: training provenance/updates differ")
    _check(provenance.get("class_weights_sha256") == approval["audit"]["class_weights_sha256"] and _nested(record, "class_weights", "class_weights_sha256") == approval["audit"]["class_weights_sha256"], f"seed={seed} {arm}: class weight provenance differs")
    initial = record.get("initialization")
    approved = approval["audit"]["initialization_packages"][str(seed)]
    for key in ("initialization_package_sha256", "initial_parameter_sha256", "projection_sha256", "joint_head_sha256", "global_torch_rng_sha256"):
        _check(initial.get(key) == approved[key], f"seed={seed} {arm}: initialization {key} differs")
    saved = _read_saved_predictions(run_dir / "predictions.csv", validation)
    metrics = boundary_metrics(validation, saved)
    _compare_records(_read_json(run_dir / "best_metrics.json"), metrics)
    _compare_records(_nested(record, "metrics", "best"), metrics)
    model = DirectFourWayModel().cpu()
    _load_model_state(model, run_dir / "best.safetensors")
    replay = predict_direct_cache(model, validation, 64)
    replay_error = float(np.max(np.abs(replay - saved)))
    _check(replay_error <= 1e-12 and np.array_equal(replay.argmax(axis=1), saved.argmax(axis=1)), f"seed={seed} {arm}: selected replay differs")
    final_saved = _read_saved_predictions(run_dir / "final_predictions.csv", validation)
    _compare_records(_read_json(run_dir / "final_metrics.json"), boundary_metrics(validation, final_saved))
    return {
        "arm": arm,
        "seed": seed,
        "run_dir": run_dir,
        "record": record,
        "provenance": provenance,
        "probabilities": saved,
        "metrics": metrics,
        "probability_quality": _clean_probability_quality(validation, saved),
        "final_metrics": boundary_metrics(validation, final_saved),
        "selected_replay_max_absolute_error": replay_error,
        "predictions_sha256": _sha256(run_dir / "predictions.csv"),
        "final_predictions_sha256": _sha256(run_dir / "final_predictions.csv"),
    }


def _primary_bootstrap(runs: dict[tuple[str, int], dict[str, Any]], validation: BoundaryCache) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    severity_2 = _cohort_mask(validation, "severity_2") & validation["supervision_mask"]
    _check(int(severity_2.sum()) == 62, "Primary support differs from 62")
    match_ids = validation["match_ids"][severity_2].astype(str)
    matches = np.asarray(sorted(set(match_ids.tolist())), dtype=str)
    _check(len(matches) == 35, "Primary match support differs from 35")
    candidates = validation["joint_candidate_mask"][severity_2]
    match_rows = {match: np.flatnonzero(match_ids == match) for match in matches.tolist()}
    counts = np.asarray([len(match_rows[match]) for match in matches], dtype=np.int64)
    per_seed = []
    sums = {}
    for seed in SEEDS:
        seed_result = {}
        for arm in ARMS:
            probabilities = runs[(arm, seed)]["probabilities"][severity_2]
            mass = np.clip(np.sum(probabilities * candidates, axis=1, dtype=np.float64), 1e-12, 1.0)
            nll = -np.log(mass)
            sums[(arm, seed)] = np.asarray([float(nll[match_rows[match]].sum(dtype=np.float64)) for match in matches], dtype=np.float64)
            seed_result[arm] = float(nll.mean(dtype=np.float64))
        seed_result["delta"] = seed_result["weighted"] - seed_result["control"]
        per_seed.append({"seed": seed, **seed_result})
    rng = np.random.default_rng(20261219)
    draws = rng.integers(0, 35, size=(10000, 35))
    deltas = np.empty(10000, dtype=np.float64)
    replicate_rows = []
    for replicate, draw in enumerate(draws):
        multiplicity = np.bincount(draw, minlength=35).astype(np.float64)
        support = float(multiplicity @ counts)
        row: dict[str, Any] = {"replicate": replicate, "sampled_match_ids": json.dumps(matches[draw].tolist(), ensure_ascii=False, separators=(",", ":"))}
        seed_deltas = []
        for seed in SEEDS:
            weighted = float(multiplicity @ sums[("weighted", seed)]) / support
            control = float(multiplicity @ sums[("control", seed)]) / support
            delta = weighted - control
            row[f"seed_{seed}_weighted_nll"] = weighted
            row[f"seed_{seed}_control_nll"] = control
            row[f"seed_{seed}_delta"] = delta
            seed_deltas.append(delta)
        row["mean_delta"] = float(np.mean(seed_deltas, dtype=np.float64))
        deltas[replicate] = row["mean_delta"]
        replicate_rows.append(row)
    _check(np.isfinite(deltas).all(), "Primary bootstrap contains non-finite values")
    lower, upper = np.quantile(deltas, [0.025, 0.975], method="linear")
    summary = {
        "status": "computed",
        "support": 62,
        "matches": 35,
        "ordered_matches": matches.tolist(),
        "seed": 20261219,
        "replicates": 10000,
        "valid_replicates": 10000,
        "draws_per_replicate": 35,
        "quantile_method": "linear",
        "quantiles": [0.025, 0.975],
        "per_seed": per_seed,
        "mean_delta": float(np.mean([row["delta"] for row in per_seed], dtype=np.float64)),
        "lower_95": float(lower),
        "upper_95": float(upper),
    }
    return summary, replicate_rows


def _safety_and_decision(runs: dict[tuple[str, int], dict[str, Any]], primary: dict[str, Any]) -> dict[str, Any]:
    gates = []
    recall_paths = (
        ("clean_binary_no_offence_recall", ("clean", "binary_offence", "per_class_recall", "No Offence")),
        ("clean_joint_no_offence_recall", ("clean", "joint", "per_class_recall", "No Offence")),
        ("clean_joint_red_recall", ("clean", "joint", "per_class_recall", "Offence - Red")),
    )
    for seed in SEEDS:
        weighted = runs[("weighted", seed)]["metrics"]
        control = runs[("control", seed)]["metrics"]
        for name, path in recall_paths:
            weighted_value = _nested(weighted, *path)
            control_value = _nested(control, *path)
            _check(weighted_value is not None and control_value is not None, f"Undefined safety metric: {name}")
            gates.append({"gate": name, "scope": f"seed_{seed}", "weighted": weighted_value, "control": control_value, "delta": weighted_value - control_value, "required": ">=0", "passed": weighted_value - control_value >= 0.0})
        weighted_out = _nested(weighted, "primary_severity_2", "out_of_set_error")
        control_out = _nested(control, "primary_severity_2", "out_of_set_error")
        gates.append({"gate": "severity_2_out_of_set_error", "scope": f"seed_{seed}", "weighted": weighted_out, "control": control_out, "delta": weighted_out - control_out, "required": "<=0", "passed": weighted_out - control_out <= 0.0})
    for name, path in (
        ("clean_binary_balanced_accuracy", ("clean", "binary_offence", "balanced_accuracy")),
        ("clean_binary_offence_recall", ("clean", "binary_offence", "per_class_recall", "Offence")),
        ("clean_joint_balanced_accuracy", ("clean", "joint", "balanced_accuracy")),
        ("clean_joint_macro_f1", ("clean", "joint", "macro_f1")),
    ):
        weighted_mean = float(np.mean([_nested(runs[("weighted", seed)]["metrics"], *path) for seed in SEEDS], dtype=np.float64))
        control_mean = float(np.mean([_nested(runs[("control", seed)]["metrics"], *path) for seed in SEEDS], dtype=np.float64))
        gates.append({"gate": name, "scope": "three_seed_mean", "weighted": weighted_mean, "control": control_mean, "delta": weighted_mean - control_mean, "required": ">=0", "passed": weighted_mean - control_mean >= 0.0})
    for gate in gates:
        for field in ("weighted", "control", "delta"):
            _check(isinstance(gate[field], (int, float)) and not isinstance(gate[field], bool) and math.isfinite(float(gate[field])), f"Safety gate {field} is not scalar finite")
        _check(type(gate["passed"]) is bool, "Safety gate pass field is not bool")
    passed = all(gate["passed"] for gate in gates)
    if not passed:
        decision = "REJECT"
    elif primary["mean_delta"] < 0.0 and primary["upper_95"] < 0.0:
        decision = "ACCEPT"
    elif primary["mean_delta"] > 0.0 and primary["lower_95"] > 0.0:
        decision = "REJECT"
    else:
        decision = "INCONCLUSIVE"
    zero_alerts = []
    for seed in SEEDS:
        metrics = runs[("weighted", seed)]["metrics"]
        for label, path in (
            ("binary_NoOffence", ("clean", "binary_offence", "per_class_recall", "No Offence")),
            ("joint_NoOffence", ("clean", "joint", "per_class_recall", "No Offence")),
            ("joint_Red", ("clean", "joint", "per_class_recall", "Offence - Red")),
        ):
            if _nested(metrics, *path) == 0.0:
                zero_alerts.append({"seed": seed, "metric": label, "weighted_recall": 0.0, "headline": "Absolute inadequacy even if nonregression passes"})
    return {"gates": gates, "all_passed": passed, "decision": decision, "absolute_zero_headlines": zero_alerts, "secondary_override": False, "automatic_test_unlock": False, "automatic_promotion": False, "deployment_claim": False}


def _safety_schema_regression(validation: BoundaryCache) -> dict[str, Any]:
    runs = {}
    for seed in SEEDS:
        for arm_index, arm in enumerate(ARMS):
            base = np.asarray([0.2 + 0.01 * arm_index, 0.3, 0.3 - 0.01 * arm_index, 0.2], dtype=np.float64)
            probabilities = np.repeat(base[None, :], len(validation), axis=0)
            runs[(arm, seed)] = {"metrics": boundary_metrics(validation, probabilities)}
    safety = _safety_and_decision(runs, {"mean_delta": -1.0, "lower_95": -1.5, "upper_95": -0.5})
    _check(len(safety["gates"]) == 16, "Safety gate count differs from 16")
    for gate in safety["gates"]:
        for field in ("weighted", "control", "delta"):
            _check(isinstance(gate[field], (int, float)) and not isinstance(gate[field], bool) and math.isfinite(float(gate[field])), f"Safety {field} is not scalar finite")
        _check(type(gate["passed"]) is bool, "Safety pass field is not bool")
    return {"all_16_safety_gates_scalar_finite_and_bool": True, "scientific_prediction_outcomes_used": False}


def report_direct_joint_weighting(config_path: str | Path, study_dir: str | Path, output_dir: str | Path | None = None, repeat_of: str | Path | None = None) -> Path:
    config = load_direct_joint_weighting_config(config_path)
    study = Path(study_dir).expanduser().resolve()
    _verify_artifact_manifest(study)
    manifest = _read_json(study / "study_manifest.json")
    _check(manifest.get("status") == "completed" and manifest.get("training_complete") is True and manifest.get("pairing_complete") is True, "Report requires six complete paired runs")
    _check(manifest.get("test_evaluated") is False and manifest.get("smoke") is False and manifest.get("pipeline_validation_only") is False, "Study scope lock failed")
    _check(manifest.get("cross_arm_outcomes_computed") is False and manifest.get("bootstrap_performed") is False, "Study has prior outcomes")
    _check(_nested(manifest, "config", "file_sha256") == config["config_file_sha256"] and _nested(manifest, "config", "canonical_sha256") == config["canonical_config_sha256"], "Study config differs")
    approval_record = manifest.get("approval", {})
    approval = _verify_approval(config, manifest["audit_dir"], manifest["smoke_dir"], approval_record["path"])
    _check(approval["approval_sha256"] == approval_record["sha256"], "Study approval differs")
    _check(manifest.get("class_weights_sha256") == approval["audit"]["class_weights_sha256"], "Study class weight artifact differs")
    _, validation, _ = _audit_caches(config)
    entries = manifest.get("runs")
    _check(isinstance(entries, list) and len(entries) == 6 and {(entry.get("arm"), entry.get("seed")) for entry in entries} == {(arm, seed) for seed in SEEDS for arm in ARMS}, "Study run registry is incomplete")
    loaded = [_load_complete_run(config, study, entry, validation, approval) for entry in entries]
    runs = {(run["arm"], run["seed"]): run for run in loaded}
    for seed in SEEDS:
        control = runs[("control", seed)]["provenance"]
        weighted = runs[("weighted", seed)]["provenance"]
        for key in ("initial_parameter_sha256", "projection_sha256", "joint_head_sha256", "global_torch_rng_sha256", "batch_order_fingerprint", "dropout_mask_fingerprint", "planned_updates", "observed_updates"):
            _check(control[key] == weighted[key], f"seed={seed}: pairing {key} differs")
    primary, bootstrap_rows = _primary_bootstrap(runs, validation)
    safety = _safety_and_decision(runs, primary)
    output = Path(config["reporting"]["output_root"]) / f"boundaryvar-direct-joint-weights-report-{new_run_id()}" if output_dir is None else Path(output_dir).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=False, exist_ok=False)
    public_runs = []
    metric_rows = []
    confusion_rows = []
    calibration_rows = []
    final_rows = []
    for seed in SEEDS:
        for arm in ARMS:
            run = runs[(arm, seed)]
            public_runs.append({
                "arm": arm,
                "seed": seed,
                "run_id": run["record"]["run_id"],
                "run_dir": str(run["run_dir"]),
                "best_epoch": run["record"]["best_epoch"],
                "metrics": run["metrics"],
                "clean_probability_quality": run["probability_quality"],
                "selected_replay_max_absolute_error": run["selected_replay_max_absolute_error"],
                "predictions_sha256": run["predictions_sha256"],
                "final_predictions_sha256": run["final_predictions_sha256"],
                "training_provenance": run["provenance"],
            })
            flattened = []
            _flatten_metrics("", run["metrics"], flattened)
            _flatten_metrics("clean_probability_quality", run["probability_quality"], flattened)
            metric_rows.extend({"arm": arm, "seed": seed, "checkpoint": "selected", **row} for row in flattened)
            confusion_rows.extend(_confusion_rows(run))
            calibration_rows.extend({"arm": arm, "seed": seed, **row} for row in run["probability_quality"]["bins"])
            final_metrics = run["final_metrics"]
            final_rows.append({"arm": arm, "seed": seed, "epoch": 30, "severity_2_candidate_nll": _nested(final_metrics, "primary_severity_2", "joint_candidate_nll"), "severity_2_out_of_set_error": _nested(final_metrics, "primary_severity_2", "out_of_set_error"), "clean_joint_balanced_accuracy": _nested(final_metrics, "clean", "joint", "balanced_accuracy"), "clean_binary_balanced_accuracy": _nested(final_metrics, "clean", "binary_offence", "balanced_accuracy")})
    for seed in SEEDS:
        weighted = next(row for row in final_rows if row["seed"] == seed and row["arm"] == "weighted")
        control = next(row for row in final_rows if row["seed"] == seed and row["arm"] == "control")
        for row in (weighted, control):
            row["weighted_minus_control_severity_2_nll"] = weighted["severity_2_candidate_nll"] - control["severity_2_candidate_nll"]
    report = {
        "format_version": 1,
        "experiment": config["experiment"],
        "status": "completed",
        "created_at": _timestamp(),
        "completed_at": None,
        "output_dir": str(output),
        "repeat_of": str(Path(repeat_of).expanduser().resolve()) if repeat_of is not None else None,
        "outcomes_computed": True,
        "scope": {"validation_only": True, "cpu_only": True, "test_evaluated": False, "calibration_used": False, "thresholds_fitted": False},
        "provenance": {
            "study_dir": str(study),
            "study_manifest_sha256": _sha256(study / "study_manifest.json"),
            "study_artifact_manifest_sha256": _sha256(study / "artifact_manifest.json"),
            "config_file_sha256": config["config_file_sha256"],
            "canonical_config_sha256": config["canonical_config_sha256"],
            "implementation_source_sha256": _implementation_source(config)["source_sha256"],
            "input_hashes_sha256": approval["audit"]["input_hashes_sha256"],
            "class_weights_sha256": approval["audit"]["class_weights_sha256"],
            "class_weights": approval["audit"]["class_weights"],
            "initialization_hashes_sha256": approval["audit"]["initialization_hashes_sha256"],
            "approval": {"path": str(approval["approval_path"]), "sha256": approval["approval_sha256"], "bindings": approval["bindings"]},
            "scientific_probability_source": "Hash-pinned saved float64 selected predictions; checkpoint replay used only for reproduction audit",
        },
        "runs": public_runs,
        "primary": primary,
        "safety": safety,
        "decision": safety["decision"],
        "final_epoch_sensitivity": {"rows": final_rows, "role": "sensitivity and provenance only; no decision effect"},
        "claim_limits": config["reporting"]["claim_limits"],
        "deterministic_repeat": config["reporting"]["deterministic_repeat"],
    }
    report["completed_at"] = _timestamp()
    _write_csv(output / "metrics.csv", ["arm", "seed", "checkpoint", "metric", "value"], metric_rows)
    _write_csv(output / "confusion_matrices.csv", ["arm", "seed", "kind", "actual", "predicted", "count"], confusion_rows)
    _write_csv(output / "calibration_bins.csv", ["arm", "seed", "bin", "lower", "upper", "support", "mean_confidence", "accuracy", "absolute_gap"], calibration_rows)
    _write_csv(output / "primary_bootstrap.csv", list(bootstrap_rows[0]), bootstrap_rows)
    _write_csv(output / "final_epoch_sensitivity.csv", list(final_rows[0]), final_rows)
    paired_rows = [{"seed": row["seed"], "control_severity_2_nll": row["control"], "weighted_severity_2_nll": row["weighted"], "weighted_minus_control": row["delta"]} for row in primary["per_seed"]]
    _write_csv(output / "paired.csv", list(paired_rows[0]), paired_rows)
    _write_json(output / "class_weights.json", approval["audit"]["class_weights"])
    with (output / "report.md").open("w", encoding="utf-8") as handle:
        handle.write("# BoundaryVAR direct-joint fit-only weighting review\n\n")
        handle.write("Validation-only evidence for normalized inverse-frequency action weights. Selection, metrics, and bootstrap remain unweighted.\n\n")
        handle.write("## Absolute recall headlines\n\n")
        if safety["absolute_zero_headlines"]:
            for alert in safety["absolute_zero_headlines"]:
                handle.write(f"- **Zero weighted {alert['metric']} recall at seed {alert['seed']}**: absolute inadequacy even if nonregression passes.\n")
        else:
            handle.write("No zero weighted NoOffence or Red recall was observed.\n")
        handle.write("\n## Primary severity-2 candidate NLL\n\n")
        handle.write("| seed | control | weighted | weighted-control |\n| --- | --- | --- | --- |\n")
        for row in paired_rows:
            handle.write(f"| {row['seed']} | {row['control_severity_2_nll']!r} | {row['weighted_severity_2_nll']!r} | {row['weighted_minus_control']!r} |\n")
        handle.write(f"\nMean delta: `{primary['mean_delta']!r}`; paired match-cluster 95% interval: `[{primary['lower_95']!r}, {primary['upper_95']!r}]` from 10,000 finite replicates.\n\n")
        handle.write(f"Decision: **{safety['decision']}**. ACCEPT permits final-protocol review only.\n")
    _write_json(output / "replay_source.json", _implementation_source(config))
    _write_json(output / "environment.json", _environment_record())
    _write_json(output / "direct_joint_weighting_report.json", report)
    if repeat_of is not None:
        previous = Path(repeat_of).expanduser().resolve()
        _verify_artifact_manifest(previous)
        for name in ("metrics.csv", "confusion_matrices.csv", "calibration_bins.csv", "primary_bootstrap.csv", "final_epoch_sensitivity.csv", "paired.csv", "class_weights.json", "report.md"):
            _check((output / name).read_bytes() == (previous / name).read_bytes(), f"Deterministic report repeat differs: {name}")
        _check(_normalized_report_for_repeat(report) == _normalized_report_for_repeat(_read_json(previous / "direct_joint_weighting_report.json")), "Deterministic report JSON repeat differs")
    _write_artifact_manifest(output)
    return output
