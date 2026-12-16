from __future__ import annotations

import hashlib
import json
import math
import tempfile
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch import nn

from .boundary_training import (
    BoundaryCache,
    _cache_provenance,
    _cohort_mask,
    _initial_parameter_sha256,
    _update_batch_order_digest,
    boundary_metrics,
    load_boundary_cache,
)
from .direct_joint import (
    DirectJointError,
    DirectModelOutput,
    ExplicitInvertedDropout,
    TwoHeadHardControl,
    _DirectJointBase,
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
)
from .objectives import JOINT_LABELS, candidate_set_nll, joint_probabilities
from .runtime import environment_info, new_run_id, set_reproducibility, source_provenance


PROTOCOL_CANONICAL_SHA256 = "305b30510bf0ad481d7c4f4341152a85c6896188ebcea172b9ac266eb264af03"
SEEDS = (42, 43, 44)
ARMS = ("max", "attention")
INPUT_NAMES = ("train_manifest", "validation_manifest", "train_cache", "validation_cache", "train_provenance", "validation_provenance")
ViewAttentionError = DirectJointError


@dataclass
class AttentionModelOutput:
    pooled_embeddings: torch.Tensor
    offence_logits: torch.Tensor
    sanction_logits: torch.Tensor
    scores: torch.Tensor
    attention_weights: torch.Tensor


class ScalarContentAttentionModel(TwoHeadHardControl):
    def __init__(
        self,
        input_dim: int = 768,
        hidden_dim: int = 128,
        dropout: float = 0.1,
        *,
        projection: nn.Sequential | None = None,
        offence_head: nn.Linear | None = None,
        sanction_head: nn.Linear | None = None,
        scorer: nn.Parameter | None = None,
    ) -> None:
        supplied = (projection, offence_head, sanction_head)
        _check(all(value is None for value in supplied) or all(value is not None for value in supplied), "Attention assembly requires projection and both heads")
        if projection is None:
            super().__init__(input_dim, hidden_dim, dropout)
        else:
            _DirectJointBase.__init__(self, input_dim, hidden_dim, dropout)
            self.projection = projection
            self.offence_head = offence_head
            self.sanction_head = sanction_head
        self.scorer = scorer if scorer is not None else nn.Parameter(torch.zeros(hidden_dim, dtype=torch.float32))

    def forward(self, embeddings: torch.Tensor, view_mask: torch.Tensor) -> AttentionModelOutput:
        _check(embeddings.ndim == 3 and embeddings.shape[-1] == self.input_dim and embeddings.dtype == torch.float32, "Attention embeddings must be float32 [N,V,D]")
        _check(view_mask.shape == embeddings.shape[:-1], "Attention view mask shape differs")
        view_mask = view_mask.to(device=embeddings.device, dtype=torch.bool)
        _check(view_mask.any(dim=1).all(), "Every action requires at least one valid view")
        _check(torch.isfinite(embeddings[view_mask]).all(), "Valid attention embeddings must be finite")
        sanitized = torch.where(view_mask.unsqueeze(-1), embeddings, torch.zeros_like(embeddings))
        projected = self.projection(sanitized)
        scores = (projected * self.scorer).sum(dim=-1)
        scores = scores.masked_fill(~view_mask, -torch.inf)
        weights = torch.softmax(scores, dim=1)
        pooled = (weights.unsqueeze(-1) * projected).sum(dim=1)
        return AttentionModelOutput(pooled, self.offence_head(pooled), self.sanction_head(pooled), scores, weights)

    def portable_metadata(self) -> dict[str, Any]:
        return {
            "architecture": "ScalarContentAttentionModel",
            "input_dim": self.input_dim,
            "hidden_dim": self.hidden_dim,
            "dropout": self.dropout,
            "pooling": "scalar_content_attention",
            "joint_classes": JOINT_LABELS,
            "joint_probability_rule": "softmax offence and conditional sanction",
            "attention_scorer": "single zero-initialized trainable R128 vector",
            "interpretation": "descriptive routing weights; no causal importance",
        }


def _new_model(config: dict[str, Any], arm: str) -> TwoHeadHardControl:
    model = config["model"]
    cls = TwoHeadHardControl if arm == "max" else ScalarContentAttentionModel
    return cls(int(model["input_dim"]), int(model["hidden_dim"]), float(model["dropout"])).cpu()


def _joint_from_output(output: DirectModelOutput | AttentionModelOutput) -> torch.Tensor:
    return joint_probabilities(output.offence_logits, output.sanction_logits)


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
        package.parents[1] / "experiments" / "run_view_attention.py",
    ]
    source["source_files_sha256"] = {str(path): _sha256(path) for path in paths if path.is_file()}
    source["source_sha256"] = _canonical_hash(source["source_files_sha256"])
    return source


def load_view_attention_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path).expanduser().resolve()
    config = deepcopy(_read_yaml(config_path))
    canonical = _canonical_hash(config)
    _check(canonical == PROTOCOL_CANONICAL_SHA256, "The immutable view-attention protocol differs from the pre-registered configuration")
    _check(config["experiment"]["id"] == "boundaryvar-view-attention" and config["experiment"]["status"] == "pre_registered", "Unexpected experiment or status")
    _check(config["study"]["arms"] == list(ARMS) and config["study"]["seeds"] == list(SEEDS) and config["study"]["expected_new_runs"] == 6, "Study arms or seeds changed")
    _check(config["model"]["shared"]["base_parameter_count"] == 99077 and config["model"]["attention"]["parameter_count"] == 99205, "Parameter counts changed")
    _check(config["model"]["attention"]["added_parameters"] == 128 and config["model"]["attention"]["rng_consumption"] == "none", "Attention scorer/RNG changed")
    _check(float(config["model"]["dropout"]) == 0.1 and float(config["model"]["prediction_row_sum_tolerance"]) == 1e-6, "Dropout or prediction tolerance changed")
    training = config["training"]
    _check(training["device"] == "cpu" and training["deterministic"] is True and training["epochs"] == 30 and training["batch_size"] == 64, "Training budget changed")
    _check(training["batches_per_epoch"] == 36 and training["planned_updates"] == 1080 and training["fit_actions"] == 2288, "Update schedule changed")
    _check(float(training["learning_rate"]) == 0.001 and float(training["weight_decay"]) == 0.0001, "Optimizer settings changed")
    _check(set(config["data"]["sha256"]) == set(INPUT_NAMES) and all(_is_sha256(value) for value in config["data"]["sha256"].values()), "Input hashes are incomplete")
    bootstrap = config["primary"]["bootstrap"]
    _check(bootstrap["seed"] == 20261218 and bootstrap["replicates"] == 10000 and bootstrap["draws_per_replicate"] == 35, "Primary bootstrap changed")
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


def _scorer_hash(model: ScalarContentAttentionModel) -> str:
    value = model.scorer.detach().cpu().contiguous().numpy().tobytes(order="C")
    return hashlib.sha256(value).hexdigest()


def _construct_initialization(config: dict[str, Any], seed: int, package_dir: Path) -> dict[str, Any]:
    package_dir.mkdir(parents=True, exist_ok=False)
    set_reproducibility(seed, True)
    maximum = TwoHeadHardControl().cpu()
    _check(sum(parameter.numel() for parameter in maximum.parameters()) == 99077, "Shared base parameter count differs")
    rng_state = torch.get_rng_state().clone()
    projection = deepcopy(maximum.projection)
    offence_head = deepcopy(maximum.offence_head)
    sanction_head = deepcopy(maximum.sanction_head)
    scorer = nn.Parameter(torch.zeros(128, dtype=torch.float32))
    torch.set_rng_state(rng_state)
    attention = ScalarContentAttentionModel(projection=projection, offence_head=offence_head, sanction_head=sanction_head, scorer=scorer).cpu()
    _check(sum(parameter.numel() for parameter in attention.parameters()) == 99205, "Attention parameter count differs")
    _save_model(maximum, package_dir / "max.safetensors")
    _save_model(attention, package_dir / "attention.safetensors")
    (package_dir / "rng_state.bin").write_bytes(_rng_bytes(rng_state))
    record = {
        "format_version": 1,
        "seed": seed,
        "max_initial_parameter_sha256": _initial_parameter_sha256(maximum),
        "attention_initial_parameter_sha256": _initial_parameter_sha256(attention),
        "shared_projection_sha256": _subset_hash(maximum, ("projection.",)),
        "shared_offence_head_sha256": _head_hash(maximum.offence_head),
        "shared_sanction_head_sha256": _head_hash(maximum.sanction_head),
        "zero_scorer_sha256": _scorer_hash(attention),
        "global_torch_rng_sha256": hashlib.sha256(_rng_bytes(rng_state)).hexdigest(),
        "base_parameter_count": 99077,
        "attention_parameter_count": 99205,
        "zero_scorer_values": "all 128 float32 values exactly zero",
    }
    _check(_subset_hash(attention, ("projection.",)) == record["shared_projection_sha256"], f"seed={seed}: projection differs")
    _check(_head_hash(attention.offence_head) == record["shared_offence_head_sha256"] and _head_hash(attention.sanction_head) == record["shared_sanction_head_sha256"], f"seed={seed}: shared heads differ")
    _check(torch.count_nonzero(attention.scorer) == 0, f"seed={seed}: scorer is not zero")
    record["payload_files_sha256"] = {name: _sha256(package_dir / name) for name in ("max.safetensors", "attention.safetensors", "rng_state.bin")}
    _write_json(package_dir / "initialization.json", record)
    record["files_sha256"] = _package_file_hashes(package_dir)
    record["initialization_package_sha256"] = _canonical_hash(record["files_sha256"])
    return record


def _load_approved_initialization(config: dict[str, Any], package_dir: Path, arm: str) -> tuple[TwoHeadHardControl, dict[str, Any], torch.Tensor]:
    record = _read_json(package_dir / "initialization.json")
    seed = int(record["seed"])
    _check(seed in SEEDS, "Initialization seed is invalid")
    _check(set(_package_file_hashes(package_dir)) == {"max.safetensors", "attention.safetensors", "rng_state.bin", "initialization.json"}, f"seed={seed}: package files differ")
    for name, expected in record["payload_files_sha256"].items():
        _check(_sha256(package_dir / name) == expected, f"seed={seed}: package payload changed: {name}")
    model = _new_model(config, arm)
    _load_model_state(model, package_dir / f"{arm}.safetensors")
    _check(_initial_parameter_sha256(model) == record[f"{arm}_initial_parameter_sha256"], f"seed={seed}: full initial hash differs")
    _check(_subset_hash(model, ("projection.",)) == record["shared_projection_sha256"], f"seed={seed}: projection differs")
    _check(_head_hash(model.offence_head) == record["shared_offence_head_sha256"] and _head_hash(model.sanction_head) == record["shared_sanction_head_sha256"], f"seed={seed}: shared heads differ")
    if arm == "attention":
        _check(_scorer_hash(model) == record["zero_scorer_sha256"] and torch.count_nonzero(model.scorer) == 0, f"seed={seed}: scorer is not approved zero initialization")
    record["files_sha256"] = _package_file_hashes(package_dir)
    record["initialization_package_sha256"] = _canonical_hash(record["files_sha256"])
    rng_state = _load_rng(package_dir / "rng_state.bin")
    _check(hashlib.sha256(_rng_bytes(rng_state)).hexdigest() == record["global_torch_rng_sha256"], f"seed={seed}: RNG differs")
    torch.set_rng_state(rng_state)
    return model, record, rng_state


def _attention_action_statistics(weights: np.ndarray, mask: np.ndarray) -> dict[str, Any]:
    valid = np.asarray(mask, dtype=np.bool_)
    count = int(valid.sum())
    _check(count >= 1, "Attention statistics require a valid view")
    values = weights[valid].astype(np.float64)
    entropy = float(-np.sum(values * np.log(np.clip(values, 1e-15, 1.0)), dtype=np.float64))
    uniform = 1.0 / count
    return {
        "view_count": count,
        "max_attention_weight": float(values.max()),
        "tied_maximizer_count": int(np.sum(values == values.max())),
        "attention_entropy": entropy,
        "normalized_attention_entropy": float(entropy / math.log(count)) if count > 1 else None,
        "effective_view_count": float(math.exp(entropy)),
        "max_absolute_deviation_from_uniform": float(np.max(np.abs(values - uniform))),
    }


def _write_attention_tables(path_weights: Path, path_summary: Path, cache: BoundaryCache, weights: np.ndarray, scores: np.ndarray) -> None:
    _check(weights.shape == scores.shape == (len(cache), 4), "Attention export shape differs")
    names = [str(value) for value in cache["cohort_names"]]
    rows = []
    summary = []
    for index in range(len(cache)):
        mask = cache["view_mask"][index]
        valid_count = int(mask.sum())
        _check(np.isfinite(weights[index, mask]).all() and (weights[index, mask] >= 0).all(), "Invalid attention weight")
        _check(np.isfinite(scores[index, mask]).all(), "Invalid attention score")
        _check((weights[index, ~mask] == 0).all() and np.isnan(scores[index, ~mask]).all(), "Absent attention export is not blank/zero")
        _check(abs(float(weights[index, mask].sum(dtype=np.float64)) - 1.0) <= 1e-6, "Valid attention weights do not sum to one")
        for slot in range(4):
            rows.append({
                "action_id": str(cache["action_ids"][index]),
                "match_id": str(cache["match_ids"][index]),
                "cohort": names[int(cache["cohort_codes"][index])],
                "view_id": str(cache["view_ids"][index, slot]),
                "view_index": slot,
                "view_mask": bool(mask[slot]),
                "view_count": valid_count,
                "score": float(scores[index, slot]) if mask[slot] else None,
                "attention_weight": float(weights[index, slot]),
            })
        statistics = _attention_action_statistics(weights[index], mask)
        summary.append({
            "action_id": str(cache["action_ids"][index]),
            "match_id": str(cache["match_ids"][index]),
            "cohort": names[int(cache["cohort_codes"][index])],
            **statistics,
            "valid_attention_weight_sum": float(weights[index, mask].sum(dtype=np.float64)),
        })
    _write_csv(path_weights, list(rows[0]), rows)
    _write_csv(path_summary, list(summary[0]), summary)


def _read_attention_weights(path: Path, cache: BoundaryCache) -> tuple[np.ndarray, np.ndarray]:
    with path.open(newline="", encoding="utf-8") as handle:
        import csv
        reader = csv.DictReader(handle)
        required = {"action_id", "match_id", "cohort", "view_id", "view_index", "view_mask", "view_count", "score", "attention_weight"}
        _check(reader.fieldnames is not None and not (required - set(reader.fieldnames)), "Attention CSV lacks required columns")
        rows = list(reader)
    _check(len(rows) == len(cache) * 4, "Attention CSV does not contain every action/view slot")
    weights = np.zeros((len(cache), 4), dtype=np.float64)
    scores = np.full((len(cache), 4), np.nan, dtype=np.float64)
    names = [str(value) for value in cache["cohort_names"]]
    for index in range(len(cache)):
        action_rows = rows[index * 4 : (index + 1) * 4]
        mask = cache["view_mask"][index]
        for slot, raw in enumerate(action_rows):
            expected = (str(cache["action_ids"][index]), str(cache["match_ids"][index]), names[int(cache["cohort_codes"][index])], str(cache["view_ids"][index, slot]), str(slot), str(bool(mask[slot])), str(int(mask.sum())))
            observed = (raw["action_id"], raw["match_id"], raw["cohort"], raw["view_id"], raw["view_index"], raw["view_mask"], raw["view_count"])
            _check(observed == expected, f"Attention CSV metadata differs at action {index} slot {slot}")
            try:
                weight = float(raw["attention_weight"])
                score = float(raw["score"]) if raw["score"] else None
            except ValueError as error:
                raise ViewAttentionError("Attention CSV contains nonnumeric values") from error
            _check(math.isfinite(weight), "Attention weight is nonfinite")
            if mask[slot]:
                _check(score is not None and math.isfinite(score) and weight >= 0.0, "Valid attention score/weight is invalid")
                scores[index, slot] = score
            else:
                _check(raw["score"] == "" and weight == 0.0, "Absent attention score/weight is not blank/zero")
            weights[index, slot] = weight
        _check(np.isfinite(weights[index, mask]).all() and (weights[index, mask] >= 0).all(), "Valid weights are invalid")
        _check(abs(float(weights[index, mask].sum(dtype=np.float64)) - 1.0) <= 1e-6, "Valid attention sum differs from one")
    return weights, scores


def predict_view_attention(model: TwoHeadHardControl, cache: BoundaryCache, batch_size: int = 64) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    model.eval()
    before = torch.get_rng_state()
    probabilities = []
    weights = np.full((len(cache), 4), np.nan, dtype=np.float64) if isinstance(model, ScalarContentAttentionModel) else None
    scores = np.full((len(cache), 4), np.nan, dtype=np.float64) if weights is not None else None
    with torch.inference_mode():
        for start in range(0, len(cache), batch_size):
            embeddings = torch.from_numpy(cache["embeddings"][start : start + batch_size]).float()
            mask = torch.from_numpy(cache["view_mask"][start : start + batch_size])
            output = model(embeddings, mask)
            values = _joint_from_output(output)
            _check(torch.isfinite(values).all(), "Non-finite probabilities")
            probabilities.append(values.numpy().astype(np.float64))
            if weights is not None and scores is not None:
                weights[start : start + len(embeddings)] = output.attention_weights.numpy().astype(np.float64)
                scores[start : start + len(embeddings)] = output.scores.numpy().astype(np.float64)
    _check(torch.equal(before, torch.get_rng_state()), "Evaluation consumed RNG")
    result = np.concatenate(probabilities).astype(np.float64, copy=False)
    _check(np.isfinite(result).all() and ((result >= 0) & (result <= 1)).all(), "Invalid probabilities")
    _check(np.all(np.abs(result.sum(axis=1, dtype=np.float64) - 1.0) <= 1e-6), "Probability rows do not sum to one")
    if weights is not None and scores is not None:
        valid = cache["view_mask"]
        _check(np.isfinite(weights[valid]).all() and (weights[valid] >= 0).all() and np.isfinite(scores[valid]).all(), "Invalid attention outputs")
        _check((weights[~valid] == 0).all(), "Absent weights are not zero")
        weights[~valid] = 0.0
        scores[~valid] = np.nan
        _check(np.all(np.abs(weights.sum(axis=1, dtype=np.float64) - 1.0) <= 1e-6), "Attention rows do not sum to one")
    return result, weights, scores


def _attention_csv_roundtrip(validation: BoundaryCache) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix=".view-attention-csv-", dir=Path("artifacts").resolve()) as temporary:
        root = Path(temporary)
        model = ScalarContentAttentionModel().eval()
        _, weights, scores = predict_view_attention(model, validation)
        _check(np.isnan(scores[~validation["view_mask"]]).all() and (weights[~validation["view_mask"]] == 0).all(), "Inference/export absent score/weight contract failed")
        _write_attention_tables(root / "weights.csv", root / "summary.csv", validation, weights, scores)
        loaded_weights, loaded_scores = _read_attention_weights(root / "weights.csv", validation)
        _check(np.array_equal(loaded_weights, weights) and np.array_equal(loaded_scores, scores, equal_nan=True), "Attention CSV round-trip changed values")
    _check(not root.exists(), "Temporary attention CSV fixture was not removed")
    return {"attention_csv_roundtrip": True, "absent_score_blank_weight_zero": True, "temporary_files_removed": True}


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
        for field in ("attention", "max", "delta"):
            _check(isinstance(gate[field], (int, float)) and not isinstance(gate[field], bool) and math.isfinite(float(gate[field])), f"Safety {field} is not scalar finite")
        _check(type(gate["passed"]) is bool, "Safety pass field is not bool")
    return {"all_16_safety_gates_scalar_finite_and_bool": True, "scientific_prediction_outcomes_used": False}


def _run_synthetic_fixtures(validation: BoundaryCache) -> dict[str, Any]:
    nested = _nested_manifest_regression()
    prediction = _prediction_roundtrip_regression(validation)
    safety = _safety_schema_regression(validation)
    model = ScalarContentAttentionModel(input_dim=4, hidden_dim=4).eval()
    with torch.no_grad():
        model.projection[0].weight.copy_(torch.eye(4))
        model.projection[0].bias.zero_()
    embeddings = torch.tensor([[[1.0, 2.0, 3.0, 4.0], [2.0, 4.0, 1.0, 0.0], [8.0, 8.0, 8.0, 8.0]]], dtype=torch.float32)
    mask = torch.tensor([[True, True, False]])
    with torch.inference_mode():
        output = model(embeddings, mask)
        projected = model.projection(embeddings)
        expected_mean = projected[:, :2].mean(dim=1)
    _check(torch.equal(output.pooled_embeddings, expected_mean), "Zero-scorer attention does not exactly equal valid-view mean")
    _check(torch.equal(output.attention_weights[0, :2], torch.tensor([0.5, 0.5])) and output.attention_weights[0, 2] == 0, "Uniform start or absent weight differs")
    with torch.inference_mode():
        changed = embeddings.clone()
        changed[0, 2] = float("nan")
        changed_nan = model(changed, mask)
        changed[0, 2] = float("inf")
        changed_pos = model(changed, mask)
        changed[0, 2] = -float("inf")
        changed_neg = model(changed, mask)
    for changed_output in (changed_nan, changed_pos, changed_neg):
        _check(torch.equal(changed_output.pooled_embeddings, output.pooled_embeddings) and changed_output.attention_weights[0, 2] == 0, "Absent nonfinite embeddings leaked")
    _check(torch.isfinite(output.attention_weights[mask]).all() and (output.attention_weights[mask] >= 0).all() and abs(float(output.attention_weights.sum()) - 1.0) <= 1e-6, "Valid weights are invalid")
    singleton = model(embeddings[:, :1], mask[:, :1])
    _check(singleton.attention_weights[0, 0] == 1.0, "Singleton weight differs from one")
    try:
        model(embeddings, torch.zeros_like(mask))
        raise ViewAttentionError("All-invalid action was accepted")
    except DirectJointError as error:
        _check("valid view" in str(error), "Unexpected all-invalid failure")
    permutation = torch.tensor([1, 0, 2])
    permuted = model(embeddings[:, permutation], mask[:, permutation])
    _check(torch.allclose(permuted.pooled_embeddings, output.pooled_embeddings) and torch.allclose(permuted.attention_weights[:, :2], output.attention_weights[:, [1, 0]]), "View permutation changed attention pooling")
    gradient_model = ScalarContentAttentionModel(input_dim=4, hidden_dim=4).eval()
    with torch.no_grad():
        gradient_model.projection[0].weight.copy_(torch.eye(4))
        gradient_model.projection[0].bias.zero_()
    gradient_embeddings = embeddings.clone().requires_grad_(True)
    pooled = gradient_model(gradient_embeddings, mask).pooled_embeddings
    loss = (pooled * torch.tensor([1.0, 2.0, 3.0, 4.0])).sum()
    loss.backward()
    _check(torch.isfinite(gradient_model.scorer.grad).all() and torch.count_nonzero(gradient_model.scorer.grad) > 0, "Scorer gradient is zero/nonfinite on nonidentical views")
    _check(torch.count_nonzero(gradient_embeddings.grad[0, 2]) == 0, "Absent feature received gradient")
    between_model = ScalarContentAttentionModel(input_dim=4, hidden_dim=4)
    between_model.zero_grad(set_to_none=True)
    between_output = between_model(embeddings, mask)
    candidates = torch.tensor([[False, True, True, False]])
    between_loss = candidate_set_nll(between_output.offence_logits, between_output.sanction_logits, candidates, torch.tensor([False]))
    between_loss.backward()
    _check(all(parameter.grad is not None and torch.count_nonzero(parameter.grad) == 0 for parameter in between_model.parameters()), "Between-only forward produced gradients")
    for candidate_mask, label in (
        (torch.tensor([[True, False, False, False]]), 0),
        (torch.tensor([[False, True, True, False]]), 1),
        (torch.tensor([[False, False, True, True]]), 2),
    ):
        output = model(embeddings, mask)
        nll = candidate_set_nll(output.offence_logits, output.sanction_logits, candidate_mask, torch.tensor([True]))
        log_probs = torch.log(_joint_from_output(output))[0]
        expected = -torch.logsumexp(log_probs.masked_fill(~candidate_mask[0], -torch.inf), dim=-1)
        _check(torch.allclose(nll, expected, atol=1e-6, rtol=1e-6), f"Candidate NLL differs for class {label}")
    set_reproducibility(271828, True)
    maximum = TwoHeadHardControl(input_dim=4, hidden_dim=4).train()
    attention = ScalarContentAttentionModel(input_dim=4, hidden_dim=4, projection=deepcopy(maximum.projection), offence_head=deepcopy(maximum.offence_head), sanction_head=deepcopy(maximum.sanction_head)).train()
    state = torch.get_rng_state()
    torch.set_rng_state(state)
    maximum(embeddings, mask)
    max_state = torch.get_rng_state()
    torch.set_rng_state(state)
    attention(embeddings, mask)
    attention_state = torch.get_rng_state()
    _check(torch.equal(maximum._dropout_module().last_mask, attention._dropout_module().last_mask) and torch.equal(max_state, attention_state), "Attention consumed extra RNG or changed dropout")
    eval_state = torch.get_rng_state()
    with torch.inference_mode():
        model(embeddings, mask)
    _check(torch.equal(eval_state, torch.get_rng_state()), "Evaluation consumed RNG")
    return {
        "status": "passed",
        "nested_manifest": nested,
        "prediction_roundtrip": prediction,
        "safety_schema": safety,
        "attention_csv_roundtrip": _attention_csv_roundtrip(validation),
        "uniform_start_exact_mean": True,
        "absent_nonfinite_invariance_zero_weight": True,
        "valid_sum_nonnegative_singleton_all_invalid_permutation": True,
        "nonzero_scorer_gradient_zero_absent_gradient": True,
        "between_only_zero_all_gradients": True,
        "dropout_attention_rng_eval_rng": True,
        "candidate_nll_logsumexp_clean_severity_2_severity_4": True,
        "scientific_prediction_outcomes_used": False,
    }


def _new_audit_dir(config: dict[str, Any]) -> Path:
    root = Path(config["audit"]["output_root"])
    root.mkdir(parents=True, exist_ok=True)
    output = root / f"boundaryvar-view-attention-audit-{new_run_id()}"
    output.mkdir(parents=False, exist_ok=False)
    return output


def audit_view_attention(config_path: str | Path) -> tuple[Path, bool]:
    config = load_view_attention_config(config_path)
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
        audit_source["synthetic_fixtures"] = _run_synthetic_fixtures(validation)
        packages = {}
        for seed in SEEDS:
            package_dir = output / "initialization" / f"seed-{seed}"
            record = _construct_initialization(config, seed, package_dir)
            packages[str(seed)] = {
                "path": str(package_dir),
                "initialization_package_sha256": record["initialization_package_sha256"],
                "files_sha256": record["files_sha256"],
                "max_initial_parameter_sha256": record["max_initial_parameter_sha256"],
                "attention_initial_parameter_sha256": record["attention_initial_parameter_sha256"],
                "shared_projection_sha256": record["shared_projection_sha256"],
                "shared_offence_head_sha256": record["shared_offence_head_sha256"],
                "shared_sanction_head_sha256": record["shared_sanction_head_sha256"],
                "zero_scorer_sha256": record["zero_scorer_sha256"],
                "global_torch_rng_sha256": record["global_torch_rng_sha256"],
            }
        audit["initialization_packages"] = packages
        audit["initialization_hashes_sha256"] = _canonical_hash(packages)
        for name, record in registry.items():
            _check(_sha256(record["path"]) == record["sha256"], f"Input changed during audit: {name}")
        audit.update({"status": "passed", "checks": {"input_cache_manifest_support_split_schedule": True, "candidate_masks_and_between_mask": True, "synthetic_attention_and_loss_fixtures": True, "three_initialization_packages": True, "test_evaluated": False}})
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
        "initialization_hashes_sha256": audit["initialization_hashes_sha256"],
        "audit_json_sha256": _sha256(path / "audit.json"),
        "audit_artifact_manifest_sha256": _sha256(path / "artifact_manifest.json"),
    }
    return path, audit, bindings


def smoke_view_attention(config_path: str | Path, audit_dir: str | Path) -> tuple[Path, bool]:
    config = load_view_attention_config(config_path)
    audit_path, audit, bindings = _verify_audit(config, audit_dir)
    root = Path(config["smoke"]["output_root"])
    root.mkdir(parents=True, exist_ok=True)
    output = root / f"boundaryvar-view-attention-smoke-{new_run_id()}"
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
        _, validation, _ = _audit_caches(config)
        smoke["fixtures"] = _run_synthetic_fixtures(validation)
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
                model, initial, _ = _load_approved_initialization(config, package_dir, arm)
                model.eval()
                with torch.inference_mode():
                    before = _joint_from_output(model(embeddings, mask)).numpy().astype(np.float64)
                roundtrip = output / "roundtrip" / f"seed-{seed}" / f"{arm}.safetensors"
                roundtrip.parent.mkdir(parents=True, exist_ok=True)
                _save_model(model, roundtrip)
                reloaded = _new_model(config, arm)
                _load_model_state(reloaded, roundtrip)
                reloaded.eval()
                with torch.inference_mode():
                    after = _joint_from_output(reloaded(embeddings, mask)).numpy().astype(np.float64)
                error = float(np.max(np.abs(before - after)))
                _check(error == 0.0 and np.isfinite(after).all(), f"seed={seed} {arm}: save/reload failed")
                _check(_initial_parameter_sha256(reloaded) == initial[f"{arm}_initial_parameter_sha256"], f"seed={seed} {arm}: initial hash differs after reload")
                for action in range(2):
                    row = {"pipeline_validation_only": True, "scientific_action": False, "seed": seed, "arm": arm, "synthetic_action_id": f"smoke-{action}"}
                    row.update({f"p{index}": float(after[action, index]) for index in range(4)})
                    if arm == "attention":
                        attention_output = reloaded(embeddings, mask)
                        row["attention_weight_view_0"] = float(attention_output.attention_weights[action, 0].detach())
                    prediction_rows.append(row)
                set_reproducibility(seed, True)
                model, _, _ = _load_approved_initialization(config, package_dir, arm)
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
    model, initial, _ = _load_approved_initialization(config, package_dir, arm)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001, betas=(0.9, 0.999), eps=1e-8)
    targets = cache_audit["targets"]
    fit_indices = np.flatnonzero(cache_audit["fit"])
    generator = torch.Generator().manual_seed(seed)
    best_nll = float("inf")
    best_epoch = None
    final_metrics = None
    final_probabilities = None
    history = []
    batch_digest = hashlib.sha256()
    dropout_digest = hashlib.sha256()
    updates = 0
    scorer_changed_first_update = None
    for epoch in range(1, 31):
        model.train()
        permutation = torch.randperm(len(fit_indices), generator=generator).numpy()
        epoch_updates = 0
        loss_total = 0.0
        supervised_total = 0
        for start in range(0, len(fit_indices), 64):
            batch = start // 64
            indices = fit_indices[permutation[start : start + 64]]
            _update_batch_order_digest(batch_digest, epoch, batch, train["action_ids"][indices])
            supervised_np = targets.supervision_mask[indices]
            _check(supervised_np.any(), f"seed={seed} {arm}: batch has no supervised action")
            embeddings = torch.from_numpy(train["embeddings"][indices]).float()
            mask = torch.from_numpy(train["view_mask"][indices])
            candidates = torch.from_numpy(targets.candidate_mask[indices])
            supervised = torch.from_numpy(supervised_np)
            optimizer.zero_grad(set_to_none=True)
            output = model(embeddings, mask)
            dropout = model._dropout_module().last_mask
            _check(dropout is not None, "Training forward lacks dropout mask")
            _update_dropout_digest(dropout_digest, epoch, batch, dropout)
            loss = candidate_set_nll(output.offence_logits, output.sanction_logits, candidates, supervised)
            _check(torch.isfinite(loss), "Non-finite training loss")
            loss.backward()
            for parameter in model.parameters():
                _check(parameter.grad is not None and torch.isfinite(parameter.grad).all(), "Missing/non-finite gradient")
            optimizer.step()
            for parameter in model.parameters():
                _check(torch.isfinite(parameter).all(), "Non-finite parameter")
            updates += 1
            epoch_updates += 1
            count = int(supervised.sum())
            supervised_total += count
            loss_total += float(loss.detach()) * count
            if updates == 1 and arm == "attention":
                scorer_changed_first_update = bool(torch.count_nonzero(model.scorer.detach()) > 0)
                _check(scorer_changed_first_update, "Attention scorer did not train from the first update")
        _check(epoch_updates == 36, "Epoch updates differ from 36")
        probabilities, _, _ = predict_view_attention(model, validation, 64)
        metrics = boundary_metrics(validation, probabilities)
        selection_nll = metrics["validation_severity_2_joint_candidate_nll"]
        _check(selection_nll is not None and math.isfinite(selection_nll), "Selection NLL is invalid")
        history.append({"epoch": epoch, "train_loss": loss_total / supervised_total, "train_supervised_actions": supervised_total, "train_updates": epoch_updates, "validation": metrics})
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
    best_probabilities, weights, scores = predict_view_attention(model, validation, 64)
    best_metrics = boundary_metrics(validation, best_probabilities)
    _check(abs(best_metrics["validation_severity_2_joint_candidate_nll"] - best_nll) <= 1e-12, "Best checkpoint reload did not reproduce selection NLL")
    _write_json(run_dir / "best_metrics.json", best_metrics)
    _write_predictions(run_dir / "predictions.csv", validation, best_probabilities)
    if arm == "attention":
        _write_attention_tables(run_dir / "attention_weights.csv", run_dir / "attention_summary.csv", validation, weights, scores)
    provenance = {
        "initial_parameter_sha256": initial[f"{arm}_initial_parameter_sha256"],
        "shared_projection_sha256": initial["shared_projection_sha256"],
        "shared_offence_head_sha256": initial["shared_offence_head_sha256"],
        "shared_sanction_head_sha256": initial["shared_sanction_head_sha256"],
        "global_torch_rng_sha256": initial["global_torch_rng_sha256"],
        "initialization_package_sha256": initial["initialization_package_sha256"],
        "zero_scorer_sha256": initial["zero_scorer_sha256"] if arm == "attention" else None,
        "scorer_changed_after_first_update": scorer_changed_first_update,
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
    }
    metadata = {"format_version": 1, "checkpoint": "best.safetensors", "checkpoint_format": "safetensors", "arm": arm, "selection": "strict minimum raw validation severity-2 candidate NLL; earliest ties", **model.portable_metadata()}
    source = _implementation_source(config)
    source.update({"train_cache": _cache_provenance(train), "validation_cache": _cache_provenance(validation), "initialization_package": str(package_dir)})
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
        "approval": {"path": str(approval["approval_path"]), "sha256": approval["approval_sha256"], "bindings": approval["bindings"]},
        "cross_arm_contrasts_computed": False,
        "bootstrap_performed": False,
    }
    _write_json(run_dir / "run.json", record)
    _write_artifact_manifest(run_dir)
    return record


def run_view_attention(config_path: str | Path, audit_dir: str | Path, smoke_dir: str | Path, approval_path: str | Path) -> Path:
    config = load_view_attention_config(config_path)
    approval = _verify_approval(config, audit_dir, smoke_dir, approval_path)
    train, validation, cache_audit = _audit_caches(config)
    root = Path(config["training"]["output_root"])
    root.mkdir(parents=True, exist_ok=True)
    study = root / f"boundaryvar-view-attention-study-{new_run_id()}"
    study.mkdir(parents=False, exist_ok=False)
    _write_yaml(study / "resolved_config.yaml", config)
    _write_json(study / "environment.json", _environment_record())
    _write_json(study / "source.json", _implementation_source(config))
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
        "execution": "max then attention for seeds 42, 43, 44",
        "test_evaluated": False,
        "smoke": False,
        "pipeline_validation_only": False,
        "training_complete": False,
        "pairing_complete": False,
        "cross_arm_outcomes_computed": False,
        "bootstrap_performed": False,
        "config": {"path": config["config_path"], "file_sha256": config["config_file_sha256"], "canonical_sha256": config["canonical_config_sha256"]},
        "input_hashes": approval["audit"]["input_hashes"],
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
            maximum = pair["max"]["training_provenance"]
            attention = pair["attention"]["training_provenance"]
            for key in ("shared_projection_sha256", "shared_offence_head_sha256", "shared_sanction_head_sha256", "global_torch_rng_sha256", "batch_order_fingerprint", "dropout_mask_fingerprint", "planned_updates", "observed_updates"):
                _check(maximum[key] == attention[key], f"seed={seed}: within-pair {key} differs")
            _check(attention["scorer_changed_after_first_update"] is True, f"seed={seed}: scorer was not trainable from first update")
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
    if arm == "attention":
        required.update({"attention_weights.csv", "attention_summary.csv"})
    _check(required <= set(manifest["files"]), f"seed={seed} {arm}: required artifacts are missing")
    record = _read_json(run_dir / "run.json")
    _check(record.get("status") == "completed" and record.get("arm") == arm and record.get("seed") == seed, f"seed={seed} {arm}: run identity/status differs")
    _check(record.get("smoke") is False and record.get("pipeline_validation_only") is False and record.get("test_evaluated") is False, f"seed={seed} {arm}: scope lock failed")
    _check(record.get("best_checkpoint_restored") is True and record.get("cross_arm_contrasts_computed") is False and record.get("bootstrap_performed") is False, f"seed={seed} {arm}: checkpoint/contrast lock failed")
    _check(record.get("source") == {"source_config": config["config_path"], "config_sha256": config["config_file_sha256"], "code_revision": _implementation_source(config)["code_revision"]}, f"seed={seed} {arm}: source differs")
    _check(record.get("approval", {}).get("sha256") == approval["approval_sha256"], f"seed={seed} {arm}: approval differs")
    provenance = _read_json(run_dir / "training_provenance.json")
    _check(record.get("training_provenance") == provenance and provenance.get("planned_updates") == provenance.get("observed_updates") == 1080 and provenance.get("observed_training_dropout_masks") == 1080, f"seed={seed} {arm}: training provenance/updates differ")
    initial = record.get("initialization")
    approved = approval["audit"]["initialization_packages"][str(seed)]
    for key in ("initialization_package_sha256", "shared_projection_sha256", "shared_offence_head_sha256", "shared_sanction_head_sha256", "global_torch_rng_sha256", f"{arm}_initial_parameter_sha256"):
        _check(initial.get(key) == approved[key], f"seed={seed} {arm}: initialization {key} differs")
    if arm == "attention":
        _check(initial.get("zero_scorer_sha256") == approved["zero_scorer_sha256"] and provenance.get("scorer_changed_after_first_update") is True, f"seed={seed}: scorer provenance differs")
    saved = _read_saved_predictions(run_dir / "predictions.csv", validation)
    metrics = boundary_metrics(validation, saved)
    _compare_records(_read_json(run_dir / "best_metrics.json"), metrics)
    _compare_records(_nested(record, "metrics", "best"), metrics)
    model = _new_model(config, arm)
    _load_model_state(model, run_dir / "best.safetensors")
    replay, weights, scores = predict_view_attention(model, validation, 64)
    replay_error = float(np.max(np.abs(replay - saved)))
    _check(replay_error <= 1e-12 and np.array_equal(replay.argmax(axis=1), saved.argmax(axis=1)), f"seed={seed} {arm}: selected replay differs")
    saved_weights = saved_scores = None
    weight_replay_error = score_replay_error = None
    if arm == "attention":
        saved_weights, saved_scores = _read_attention_weights(run_dir / "attention_weights.csv", validation)
        valid = validation["view_mask"]
        weight_replay_error = float(np.max(np.abs(weights[valid] - saved_weights[valid])))
        score_replay_error = float(np.max(np.abs(scores[valid] - saved_scores[valid])))
        _check(weight_replay_error <= 1e-12 and score_replay_error <= 1e-12, f"seed={seed}: attention replay differs")
        _check((weights[~valid] == 0).all() and np.isnan(scores[~valid]).all(), f"seed={seed}: absent replay exports differ")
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
        "weights": saved_weights,
        "scores": saved_scores,
        "selected_replay_max_absolute_error": replay_error,
        "weight_replay_max_absolute_error": weight_replay_error,
        "score_replay_max_absolute_error": score_replay_error,
        "predictions_sha256": _sha256(run_dir / "predictions.csv"),
        "final_predictions_sha256": _sha256(run_dir / "final_predictions.csv"),
        "attention_weights_sha256": _sha256(run_dir / "attention_weights.csv") if arm == "attention" else None,
        "attention_summary_sha256": _sha256(run_dir / "attention_summary.csv") if arm == "attention" else None,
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
        seed_result["delta"] = seed_result["attention"] - seed_result["max"]
        per_seed.append({"seed": seed, **seed_result})
    rng = np.random.default_rng(20261218)
    draws = rng.integers(0, 35, size=(10000, 35))
    deltas = np.empty(10000, dtype=np.float64)
    replicate_rows = []
    for replicate, draw in enumerate(draws):
        multiplicity = np.bincount(draw, minlength=35).astype(np.float64)
        support = float(multiplicity @ counts)
        row: dict[str, Any] = {"replicate": replicate, "sampled_match_ids": json.dumps(matches[draw].tolist(), ensure_ascii=False, separators=(",", ":"))}
        seed_deltas = []
        for seed in SEEDS:
            attention = float(multiplicity @ sums[("attention", seed)]) / support
            maximum = float(multiplicity @ sums[("max", seed)]) / support
            delta = attention - maximum
            row[f"seed_{seed}_attention_nll"] = attention
            row[f"seed_{seed}_max_nll"] = maximum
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
        "seed": 20261218,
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
        attention = runs[("attention", seed)]["metrics"]
        maximum = runs[("max", seed)]["metrics"]
        for name, path in recall_paths:
            attention_value = _nested(attention, *path)
            max_value = _nested(maximum, *path)
            _check(attention_value is not None and max_value is not None, f"Undefined safety metric: {name}")
            gates.append({"gate": name, "scope": f"seed_{seed}", "attention": attention_value, "max": max_value, "delta": attention_value - max_value, "required": ">=0", "passed": attention_value - max_value >= 0.0})
        attention_out = _nested(attention, "primary_severity_2", "out_of_set_error")
        max_out = _nested(maximum, "primary_severity_2", "out_of_set_error")
        gates.append({"gate": "severity_2_out_of_set_error", "scope": f"seed_{seed}", "attention": attention_out, "max": max_out, "delta": attention_out - max_out, "required": "<=0", "passed": attention_out - max_out <= 0.0})
    for name, path in (
        ("clean_binary_balanced_accuracy", ("clean", "binary_offence", "balanced_accuracy")),
        ("clean_binary_offence_recall", ("clean", "binary_offence", "per_class_recall", "Offence")),
        ("clean_joint_balanced_accuracy", ("clean", "joint", "balanced_accuracy")),
        ("clean_joint_macro_f1", ("clean", "joint", "macro_f1")),
    ):
        attention_mean = float(np.mean([_nested(runs[("attention", seed)]["metrics"], *path) for seed in SEEDS], dtype=np.float64))
        max_mean = float(np.mean([_nested(runs[("max", seed)]["metrics"], *path) for seed in SEEDS], dtype=np.float64))
        gates.append({"gate": name, "scope": "three_seed_mean", "attention": attention_mean, "max": max_mean, "delta": attention_mean - max_mean, "required": ">=0", "passed": attention_mean - max_mean >= 0.0})
    for gate in gates:
        for field in ("attention", "max", "delta"):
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
        metrics = runs[("attention", seed)]["metrics"]
        for label, path in (
            ("binary_NoOffence", ("clean", "binary_offence", "per_class_recall", "No Offence")),
            ("joint_NoOffence", ("clean", "joint", "per_class_recall", "No Offence")),
            ("joint_Red", ("clean", "joint", "per_class_recall", "Offence - Red")),
        ):
            if _nested(metrics, *path) == 0.0:
                zero_alerts.append({"seed": seed, "metric": label, "attention_recall": 0.0, "headline": "Absolute inadequacy even if nonregression passes"})
    return {"gates": gates, "all_passed": passed, "decision": decision, "absolute_zero_headlines": zero_alerts, "secondary_override": False, "automatic_test_unlock": False, "automatic_promotion": False, "deployment_claim": False}


def _attention_descriptives(run: dict[str, Any], validation: BoundaryCache) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    action_rows = []
    grouped_rows = []
    for index in range(len(validation)):
        action_rows.append({"seed": run["seed"], "action_id": str(validation["action_ids"][index]), "match_id": str(validation["match_ids"][index]), "cohort": str(validation["cohort_names"][int(validation["cohort_codes"][index])]), **_attention_action_statistics(run["weights"][index], validation["view_mask"][index])})
    for view_count in (1, 2, 3, 4):
        rows = validation["view_mask"].sum(axis=1) == view_count
        support = int(rows.sum())
        eligible = rows & (validation["cohort_codes"] != list(validation["cohort_names"]).index("between")) & validation["supervision_mask"] & validation["joint_candidate_mask"].any(axis=1)
        record: dict[str, Any] = {"seed": run["seed"], "view_count": view_count, "support": support, "matches": len(set(validation["match_ids"][rows].tolist())), "candidate_support": int(eligible.sum())}
        for metric in ("candidate_nll", "out_of_set_error", "out_of_set_probability_mass"):
            record[metric] = None
        for metric in ("max_attention_weight", "attention_entropy", "normalized_attention_entropy", "effective_view_count", "max_absolute_deviation_from_uniform"):
            record[f"mean_{metric}"] = None
        if eligible.any():
            probabilities = run["probabilities"][eligible]
            candidates = validation["joint_candidate_mask"][eligible]
            mass = np.clip(np.sum(probabilities * candidates, axis=1, dtype=np.float64), 1e-12, 1.0)
            predictions = probabilities.argmax(axis=1)
            record["candidate_nll"] = float(np.mean(-np.log(mass), dtype=np.float64))
            record["out_of_set_error"] = float(np.mean(~candidates[np.arange(len(predictions)), predictions], dtype=np.float64))
            record["out_of_set_probability_mass"] = float(np.mean(1.0 - mass, dtype=np.float64))
        if support:
            statistics = [_attention_action_statistics(run["weights"][index], validation["view_mask"][index]) for index in np.flatnonzero(rows)]
            for metric in ("max_attention_weight", "attention_entropy", "normalized_attention_entropy", "effective_view_count", "max_absolute_deviation_from_uniform"):
                values = [row[metric] for row in statistics if row[metric] is not None]
                record[f"mean_{metric}"] = float(np.mean(values, dtype=np.float64)) if values else None
        grouped_rows.append(record)
    return action_rows, grouped_rows


def report_view_attention(config_path: str | Path, study_dir: str | Path, output_dir: str | Path | None = None, repeat_of: str | Path | None = None) -> Path:
    config = load_view_attention_config(config_path)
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
    _, validation, _ = _audit_caches(config)
    entries = manifest.get("runs")
    _check(isinstance(entries, list) and len(entries) == 6 and {(entry.get("arm"), entry.get("seed")) for entry in entries} == {(arm, seed) for seed in SEEDS for arm in ARMS}, "Study run registry is incomplete")
    loaded = [_load_complete_run(config, study, entry, validation, approval) for entry in entries]
    runs = {(run["arm"], run["seed"]): run for run in loaded}
    for seed in SEEDS:
        maximum = runs[("max", seed)]["provenance"]
        attention = runs[("attention", seed)]["provenance"]
        for key in ("shared_projection_sha256", "shared_offence_head_sha256", "shared_sanction_head_sha256", "global_torch_rng_sha256", "batch_order_fingerprint", "dropout_mask_fingerprint", "planned_updates", "observed_updates"):
            _check(maximum[key] == attention[key], f"seed={seed}: pairing {key} differs")
    primary, bootstrap_rows = _primary_bootstrap(runs, validation)
    safety = _safety_and_decision(runs, primary)
    output = Path(config["reporting"]["output_root"]) / f"boundaryvar-view-attention-report-{new_run_id()}" if output_dir is None else Path(output_dir).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=False, exist_ok=False)
    public_runs = []
    metric_rows = []
    confusion_rows = []
    calibration_rows = []
    final_rows = []
    attention_actions = []
    attention_groups = []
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
                "weight_replay_max_absolute_error": run["weight_replay_max_absolute_error"],
                "score_replay_max_absolute_error": run["score_replay_max_absolute_error"],
                "predictions_sha256": run["predictions_sha256"],
                "final_predictions_sha256": run["final_predictions_sha256"],
                "attention_weights_sha256": run["attention_weights_sha256"],
                "attention_summary_sha256": run["attention_summary_sha256"],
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
            if arm == "attention":
                actions, groups = _attention_descriptives(run, validation)
                attention_actions.extend(actions)
                attention_groups.extend(groups)
    for seed in SEEDS:
        attention = next(row for row in final_rows if row["seed"] == seed and row["arm"] == "attention")
        maximum = next(row for row in final_rows if row["seed"] == seed and row["arm"] == "max")
        for row in (attention, maximum):
            row["attention_minus_max_severity_2_nll"] = attention["severity_2_candidate_nll"] - maximum["severity_2_candidate_nll"]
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
            "initialization_hashes_sha256": approval["audit"]["initialization_hashes_sha256"],
            "approval": {"path": str(approval["approval_path"]), "sha256": approval["approval_sha256"], "bindings": approval["bindings"]},
            "scientific_probability_source": "Hash-pinned saved float64 selected predictions and attention CSV; replay used only for reproduction audit",
        },
        "runs": public_runs,
        "primary": primary,
        "safety": safety,
        "decision": safety["decision"],
        "attention_view_count_descriptives": attention_groups,
        "attention_interpretation": config["attention_export"]["interpretation"],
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
    paired_rows = [{"seed": row["seed"], "max_severity_2_nll": row["max"], "attention_severity_2_nll": row["attention"], "attention_minus_max": row["delta"]} for row in primary["per_seed"]]
    _write_csv(output / "paired.csv", list(paired_rows[0]), paired_rows)
    _write_csv(output / "attention_summary.csv", list(attention_actions[0]), attention_actions)
    _write_csv(output / "attention_view_count.csv", list(attention_groups[0]), attention_groups)
    with (output / "report.md").open("w", encoding="utf-8") as handle:
        handle.write("# BoundaryVAR scalar-content view-attention review\n\n")
        handle.write("Validation-only evidence for minimal scalar content attention. Weights are descriptive routing values, not causal importance or camera recommendations.\n\n")
        handle.write("## Absolute recall headlines\n\n")
        if safety["absolute_zero_headlines"]:
            for alert in safety["absolute_zero_headlines"]:
                handle.write(f"- **Zero attention {alert['metric']} recall at seed {alert['seed']}**: absolute inadequacy even if nonregression passes.\n")
        else:
            handle.write("No zero attention NoOffence or Red recall was observed.\n")
        handle.write("\n## Primary severity-2 candidate NLL\n\n")
        handle.write("| seed | max | attention | attention-max |\n| --- | --- | --- | --- |\n")
        for row in paired_rows:
            handle.write(f"| {row['seed']} | {row['max_severity_2_nll']!r} | {row['attention_severity_2_nll']!r} | {row['attention_minus_max']!r} |\n")
        handle.write(f"\nMean delta: `{primary['mean_delta']!r}`; paired match-cluster 95% interval: `[{primary['lower_95']!r}, {primary['upper_95']!r}]` from 10,000 finite replicates.\n\n")
        handle.write(f"Decision: **{safety['decision']}**. ACCEPT permits final-protocol review only.\n")
    _write_json(output / "replay_source.json", _implementation_source(config))
    _write_json(output / "environment.json", _environment_record())
    _write_json(output / "view_attention_report.json", report)
    if repeat_of is not None:
        previous = Path(repeat_of).expanduser().resolve()
        _verify_artifact_manifest(previous)
        for name in ("metrics.csv", "confusion_matrices.csv", "calibration_bins.csv", "primary_bootstrap.csv", "final_epoch_sensitivity.csv", "paired.csv", "attention_summary.csv", "attention_view_count.csv", "report.md"):
            _check((output / name).read_bytes() == (previous / name).read_bytes(), f"Deterministic report repeat differs: {name}")
        _check(_normalized_report_for_repeat(report) == _normalized_report_for_repeat(_read_json(previous / "view_attention_report.json")), "Deterministic report JSON repeat differs")
    _write_artifact_manifest(output)
    return output
