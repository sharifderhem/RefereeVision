from __future__ import annotations

import csv
import gzip
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import torch
import yaml

from .boundary_training import BoundaryCache, load_boundary_cache, load_boundary_run
from .objectives import JOINT_LABELS, joint_probabilities_numpy
from .runtime import environment_info, write_json


PROBABILITY_FIELDS = (
    "p_no_offence",
    "p_offence_no_card",
    "p_offence_yellow",
    "p_offence_red",
)
SCORED_COHORTS = ("clean", "severity_2", "severity_4")


@dataclass
class _ActionViews:
    index: int
    masks: np.ndarray
    probabilities: np.ndarray
    predictions: np.ndarray
    candidate_nll: np.ndarray
    out_of_set_error: np.ndarray
    full_index: int


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def _strings(values: np.ndarray) -> list[str]:
    return [str(value) for value in values.tolist()]


def _cohort(cache: BoundaryCache, index: int) -> str:
    return str(cache["cohort_names"][int(cache["cohort_codes"][index])])


def _mean(values: list[float | None]) -> float | None:
    defined = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    return float(np.mean(defined)) if defined else None


def normalized_generalized_js(per_view_probabilities: np.ndarray) -> float | None:
    """Equal-weight, log(V)-normalized generalized JS for one action's valid views."""
    probabilities = np.asarray(per_view_probabilities, dtype=np.float64)
    if probabilities.ndim != 2 or probabilities.shape[1] < 2:
        raise ValueError("per_view_probabilities must have shape [V, C], with C >= 2")
    if probabilities.shape[0] < 1:
        raise ValueError("at least one per-view distribution is required")
    if not np.isfinite(probabilities).all() or (probabilities < 0).any():
        raise ValueError("per-view probabilities must be finite and non-negative")
    if not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-8, rtol=1e-8):
        raise ValueError("each per-view distribution must sum to one")
    if probabilities.shape[0] < 2:
        return None
    mixture = probabilities.mean(axis=0)
    mixture_entropy = -np.sum(mixture * np.log(np.clip(mixture, 1e-15, 1.0)))
    entropies = -np.sum(probabilities * np.log(np.clip(probabilities, 1e-15, 1.0)), axis=1)
    divergence = (mixture_entropy - entropies.mean()) / math.log(probabilities.shape[0])
    return float(np.clip(divergence, 0.0, 1.0))


def risk_coverage_curve(
    risks: np.ndarray,
    uncertainties: np.ndarray,
    action_ids: np.ndarray | None = None,
) -> dict:
    """Select low-uncertainty actions first; AURC is the mean prefix risk."""
    risks = np.asarray(risks, dtype=np.float64)
    uncertainties = np.asarray(uncertainties, dtype=np.float64)
    if risks.shape != uncertainties.shape or risks.ndim != 1:
        raise ValueError("risks and uncertainties must be matching one-dimensional arrays")
    if action_ids is None:
        action_ids = np.arange(len(risks)).astype(str)
    else:
        action_ids = np.asarray(action_ids, dtype=np.str_)
    if action_ids.shape != risks.shape:
        raise ValueError("action_ids must match risks")
    valid = np.isfinite(risks) & np.isfinite(uncertainties)
    risks = risks[valid]
    uncertainties = uncertainties[valid]
    action_ids = action_ids[valid]
    if not len(risks):
        return {"support": 0, "aurc": None, "points": []}
    order = np.lexsort((action_ids, uncertainties))
    selected_risks = risks[order]
    points = [
        {
            "coverage": float(index / len(risks)),
            "support": index,
            "risk": float(selected_risks[:index].mean()),
        }
        for index in range(1, len(risks) + 1)
    ]
    return {
        "support": int(len(risks)),
        "aurc": float(np.mean([point["risk"] for point in points])),
        "points": points,
    }


def _load_completed_run(run_dir: str | Path, allow_smoke: bool):
    run_path = Path(run_dir).expanduser().resolve()
    model, metadata = load_boundary_run(run_path)
    run_record = _read_json(run_path / "run.json")
    if run_record.get("best_checkpoint_restored") is not True or run_record.get("best_epoch") is None:
        raise ValueError(f"Run is not a completed selected-checkpoint training run: {run_path}")
    run_id = str(run_record.get("run_id", ""))
    if not run_id:
        raise ValueError(f"Run record has no seed-independent run_id: {run_path}")
    if not allow_smoke and (run_record.get("smoke") or run_record.get("pipeline_validation_only")):
        raise ValueError("Smoke training runs require --allow-smoke and are pipeline checks only")
    return run_path, model, metadata, run_record


def _load_validation(
    cache_path: str | Path,
    run_record: dict,
    allow_smoke: bool,
) -> tuple[BoundaryCache, Path, dict | None]:
    cache = load_boundary_cache(cache_path)
    provenance_path = cache.path.with_suffix(".provenance.json")
    provenance = _read_json(provenance_path) if provenance_path.is_file() else None
    if not allow_smoke and provenance is None:
        raise ValueError("Scientific mode requires the validation cache provenance sidecar")
    if provenance is not None:
        identity = provenance.get("cache_identity", {})
        split = provenance.get("split", identity.get("split") if isinstance(identity, dict) else None)
        if split != "validation":
            raise ValueError(f"View analysis accepts validation caches only; provenance split is {split!r}")
        partial = bool(
            provenance.get("partial")
            or provenance.get("smoke_cache")
            or provenance.get("smoke")
            or provenance.get("pipeline_validation_only")
            or (isinstance(identity, dict) and identity.get("limit") is not None)
        )
        if partial and not allow_smoke:
            raise ValueError("Partial/smoke caches require --allow-smoke and are pipeline checks only")
    expected_hash = run_record.get("caches", {}).get("validation", {}).get("sha256")
    if expected_hash is not None and str(expected_hash) != cache.sha256:
        raise ValueError("Validation cache SHA256 differs from the cache recorded by the training run")
    return cache, provenance_path, provenance


def _exhaustive_subset_probabilities(
    model,
    cache: BoundaryCache,
    batch_size: int,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    n_actions, max_views, _ = cache["embeddings"].shape
    masks_by_action = []
    probabilities_by_action = []
    valid_positions = []
    for index in range(n_actions):
        valid = np.flatnonzero(cache["view_mask"][index])
        valid_positions.append(valid)
        view_count = len(valid)
        local_codes = np.arange(1, 1 << view_count, dtype=np.int64)
        local_masks = ((local_codes[:, None] >> np.arange(view_count)) & 1).astype(bool)
        global_masks = np.zeros((len(local_codes), max_views), dtype=bool)
        global_masks[:, valid] = local_masks
        masks_by_action.append(global_masks)
        probabilities_by_action.append(
            np.full((len(local_codes), len(JOINT_LABELS)), np.nan, dtype=np.float64)
        )

    model.eval()
    with torch.inference_mode():
        for global_code in range(1, 1 << max_views):
            positions = np.flatnonzero([(global_code >> slot) & 1 for slot in range(max_views)])
            eligible = cache["view_mask"][:, positions].all(axis=1)
            rows = np.flatnonzero(eligible)
            for start in range(0, len(rows), batch_size):
                batch_rows = rows[start : start + batch_size]
                selected = cache["embeddings"][batch_rows][:, positions, :]
                embeddings = torch.from_numpy(selected).float()
                view_mask = torch.ones(embeddings.shape[:2], dtype=torch.bool)
                output = model(embeddings, view_mask)
                probabilities = joint_probabilities_numpy(
                    output.offence_logits.numpy(),
                    output.sanction_logits.numpy(),
                )
                for row, row_probabilities in zip(batch_rows, probabilities, strict=True):
                    valid = valid_positions[row]
                    local_code = 0
                    for position in positions:
                        local_position = int(np.searchsorted(valid, position))
                        local_code |= 1 << local_position
                    probabilities_by_action[row][local_code - 1] = row_probabilities

    for probabilities in probabilities_by_action:
        if not np.isfinite(probabilities).all():
            raise RuntimeError("Exhaustive subset inference produced missing or non-finite probabilities")
        if not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-8, rtol=1e-8):
            raise RuntimeError("Subset joint probabilities do not sum to one")
    return masks_by_action, probabilities_by_action


def _candidate_errors(probabilities: np.ndarray, candidates: np.ndarray, scored: bool) -> tuple[np.ndarray, np.ndarray]:
    nll = np.full(len(probabilities), np.nan, dtype=np.float64)
    errors = np.full(len(probabilities), np.nan, dtype=np.float64)
    if not scored:
        return nll, errors
    mass = np.clip(np.sum(probabilities * candidates[None, :], axis=1), 1e-12, 1.0)
    nll[:] = -np.log(mass)
    predictions = probabilities.argmax(axis=1)
    errors[:] = (~candidates[predictions]).astype(np.float64)
    return nll, errors


def _build_action_views(
    cache: BoundaryCache,
    masks_by_action: list[np.ndarray],
    probabilities_by_action: list[np.ndarray],
) -> list[_ActionViews]:
    result = []
    for index, (masks, probabilities) in enumerate(zip(masks_by_action, probabilities_by_action, strict=True)):
        scored = _cohort(cache, index) != "between" and bool(cache["joint_candidate_mask"][index].any())
        nll, errors = _candidate_errors(probabilities, cache["joint_candidate_mask"][index], scored)
        result.append(
            _ActionViews(
                index=index,
                masks=masks,
                probabilities=probabilities,
                predictions=probabilities.argmax(axis=1),
                candidate_nll=nll,
                out_of_set_error=errors,
                full_index=len(probabilities) - 1,
            )
        )
    return result


def _mask_text(mask: np.ndarray) -> str:
    return "".join("1" if value else "0" for value in mask)


def _subset_view_ids(cache: BoundaryCache, action_index: int, mask: np.ndarray) -> list[str]:
    return _strings(cache["view_ids"][action_index][mask])


def _optional_float(value: float) -> float | None:
    return float(value) if math.isfinite(float(value)) else None


def _action_summary(cache: BoundaryCache, action: _ActionViews, run_record: dict) -> dict:
    index = action.index
    full = action.full_index
    full_probabilities = action.probabilities[full]
    full_prediction = int(action.predictions[full])
    view_count = int(cache["view_mask"][index].sum())
    single_indices = np.asarray([(1 << position) - 1 for position in range(view_count)], dtype=np.int64)
    leave_one_out_indices = np.asarray(
        [((full + 1) ^ (1 << position)) - 1 for position in range(view_count)], dtype=np.int64
    ) if view_count >= 2 else np.asarray([], dtype=np.int64)
    non_full = np.arange(len(action.probabilities)) != full

    def mean_nll(indices: np.ndarray) -> float | None:
        if not len(indices) or not math.isfinite(float(action.candidate_nll[full])):
            return None
        return _optional_float(np.mean(action.candidate_nll[indices]))

    def flip_rate(indices: np.ndarray) -> float | None:
        if not len(indices):
            return None
        return float(np.mean(action.predictions[indices] != full_prediction))

    full_nll = _optional_float(action.candidate_nll[full])
    mean_loo = mean_nll(leave_one_out_indices)
    mean_single = mean_nll(single_indices)
    per_view_probabilities = action.probabilities[single_indices]
    per_view_offence = per_view_probabilities[:, 1:].sum(axis=1)
    offence_distributions = np.column_stack([per_view_probabilities[:, 0], per_view_offence])
    per_view_confidence = per_view_probabilities.max(axis=1)
    full_offence_prediction = bool(full_probabilities[1:].sum() >= 0.5)
    per_view_offence_predictions = per_view_offence >= 0.5
    subset_instability = (
        float(np.mean(1.0 - action.probabilities[non_full, full_prediction])) if non_full.any() else None
    )

    best_index = worst_index = None
    if full_nll is not None:
        best_index = int(np.nanargmin(action.candidate_nll))
        worst_index = int(np.nanargmax(action.candidate_nll))
    summary = {
        "run_id": str(run_record["run_id"]),
        "training_seed": run_record.get("seed"),
        "action_id": str(cache["action_ids"][index]),
        "match_id": str(cache["match_ids"][index]),
        "cohort": _cohort(cache, index),
        "view_count": view_count,
        "available_view_ids": json.dumps(_subset_view_ids(cache, index, cache["view_mask"][index])),
        "subset_count": len(action.probabilities),
        "full_joint_prediction_index": full_prediction,
        "full_joint_prediction": JOINT_LABELS[full_prediction],
        **{
            f"full_{name}": float(full_probabilities[probability_index])
            for probability_index, name in enumerate(PROBABILITY_FIELDS)
        },
        "full_confidence_raw_max_joint": float(full_probabilities.max()),
        "full_candidate_nll": full_nll,
        "full_out_of_set_decision_error": _optional_float(action.out_of_set_error[full]),
        "all_subset_prediction_flip_rate_excluding_full": flip_rate(np.flatnonzero(non_full)),
        "leave_one_out_prediction_flip_rate": flip_rate(leave_one_out_indices),
        "single_view_prediction_flip_rate": flip_rate(single_indices),
        "mean_leave_one_out_candidate_nll": mean_loo,
        "full_minus_mean_leave_one_out_candidate_nll": (
            full_nll - mean_loo if full_nll is not None and mean_loo is not None else None
        ),
        "mean_single_view_candidate_nll": mean_single,
        "full_minus_mean_single_view_candidate_nll": (
            full_nll - mean_single if full_nll is not None and mean_single is not None else None
        ),
        "oracle_best_subset_candidate_nll": full_nll if best_index is None else float(action.candidate_nll[best_index]),
        "oracle_best_subset_mask": None if best_index is None else _mask_text(action.masks[best_index]),
        "oracle_best_subset_view_ids": (
            None if best_index is None else json.dumps(_subset_view_ids(cache, index, action.masks[best_index]))
        ),
        "oracle_worst_subset_candidate_nll": full_nll if worst_index is None else float(action.candidate_nll[worst_index]),
        "oracle_worst_subset_mask": None if worst_index is None else _mask_text(action.masks[worst_index]),
        "oracle_worst_subset_view_ids": (
            None if worst_index is None else json.dumps(_subset_view_ids(cache, index, action.masks[worst_index]))
        ),
        "full_offence_probability": float(full_probabilities[1:].sum()),
        "full_offence_prediction": full_offence_prediction,
        "per_view_offence_probability_min": float(per_view_offence.min()),
        "per_view_offence_probability_max": float(per_view_offence.max()),
        "per_view_offence_probability_range": float(per_view_offence.max() - per_view_offence.min()),
        "per_view_offence_flip_rate_vs_full": float(np.mean(per_view_offence_predictions != full_offence_prediction)),
        "per_view_offence_decision_disagreement": bool(
            np.any(per_view_offence_predictions != per_view_offence_predictions[0])
        ),
        "per_view_joint_confidence_mean": float(per_view_confidence.mean()),
        "per_view_joint_confidence_min": float(per_view_confidence.min()),
        "per_view_joint_confidence_max": float(per_view_confidence.max()),
        "normalized_generalized_js": normalized_generalized_js(offence_distributions),
        "subset_instability": subset_instability,
    }
    return summary


def _iter_long_rows(
    cache: BoundaryCache,
    actions: list[_ActionViews],
    run_record: dict,
) -> Iterator[dict]:
    for action in actions:
        index = action.index
        for subset_index, probabilities in enumerate(action.probabilities):
            prediction = int(action.predictions[subset_index])
            yield {
                "run_id": str(run_record["run_id"]),
                "training_seed": run_record.get("seed"),
                "action_id": str(cache["action_ids"][index]),
                "match_id": str(cache["match_ids"][index]),
                "cohort": _cohort(cache, index),
                "view_count": int(cache["view_mask"][index].sum()),
                "subset_mask": _mask_text(action.masks[subset_index]),
                "subset_view_ids": json.dumps(_subset_view_ids(cache, index, action.masks[subset_index])),
                "subset_size": int(action.masks[subset_index].sum()),
                "is_primary_all_available_views": subset_index == action.full_index,
                "joint_prediction_index": prediction,
                "joint_prediction": JOINT_LABELS[prediction],
                **{
                    name: float(probabilities[probability_index])
                    for probability_index, name in enumerate(PROBABILITY_FIELDS)
                },
                "candidate_nll": _optional_float(action.candidate_nll[subset_index]),
                "out_of_set_decision_error": _optional_float(action.out_of_set_error[subset_index]),
                "confidence": float(probabilities.max()),
                "confidence_kind": "raw_max_joint_uncalibrated",
            }


def _paired_contrast(summaries: list[dict], mean_key: str, eligibility) -> dict:
    selected = [
        row for row in summaries
        if row["full_candidate_nll"] is not None and row[mean_key] is not None and eligibility(row)
    ]
    full = _mean([row["full_candidate_nll"] for row in selected])
    comparison = _mean([row[mean_key] for row in selected])
    return {
        "support": len(selected),
        "matches": len({row["match_id"] for row in selected}),
        "full_view_nll": full,
        "per_action_mean_comparison_nll": comparison,
        "full_minus_comparison_nll": full - comparison if full is not None and comparison is not None else None,
    }


def _scored_group(summaries: list[dict], cohort: str, view_count: int | None = None) -> dict:
    scored = [row for row in summaries if row["cohort"] in SCORED_COHORTS and row["full_candidate_nll"] is not None]
    group = [
        row for row in scored
        if (cohort == "all_scored" or row["cohort"] == cohort)
        and (view_count is None or row["view_count"] == view_count)
    ]
    non_full = [row for row in group if row["all_subset_prediction_flip_rate_excluding_full"] is not None]
    loo = [row for row in group if row["leave_one_out_prediction_flip_rate"] is not None]
    return {
        "cohort": cohort,
        "view_count": view_count,
        "support": len(group),
        "matches": len({row["match_id"] for row in group}),
        "subset_rows": int(sum(row["subset_count"] for row in group)),
        "full_view_candidate_nll": _mean([row["full_candidate_nll"] for row in group]),
        "full_out_of_set_decision_error": _mean([row["full_out_of_set_decision_error"] for row in group]),
        "full_confidence_raw_max_joint": _mean([row["full_confidence_raw_max_joint"] for row in group]),
        "full_vs_mean_leave_one_out": _paired_contrast(
            group, "mean_leave_one_out_candidate_nll", lambda row: row["view_count"] >= 2
        ),
        "full_vs_mean_single_view": _paired_contrast(group, "mean_single_view_candidate_nll", lambda row: True),
        "prediction_flip_rates_action_equal": {
            "all_non_full_subsets": {
                "support": len(non_full),
                "rate": _mean([row["all_subset_prediction_flip_rate_excluding_full"] for row in non_full]),
            },
            "leave_one_out": {
                "support": len(loo),
                "rate": _mean([row["leave_one_out_prediction_flip_rate"] for row in loo]),
            },
            "single_view": {
                "support": len(group),
                "rate": _mean([row["single_view_prediction_flip_rate"] for row in group]),
            },
        },
        "oracle_subset_nll_diagnostics_not_for_selection": {
            "support": len(group),
            "mean_best_subset_nll": _mean([row["oracle_best_subset_candidate_nll"] for row in group]),
            "mean_worst_subset_nll": _mean([row["oracle_worst_subset_candidate_nll"] for row in group]),
            "label": "oracle diagnostics using candidate annotations; not deployable view selection",
        },
    }


def _between_group(summaries: list[dict], view_count: int | None = None) -> dict:
    group = [
        row for row in summaries
        if row["cohort"] == "between" and (view_count is None or row["view_count"] == view_count)
    ]
    js_rows = [row for row in group if row["normalized_generalized_js"] is not None]
    return {
        "view_count": view_count,
        "support": len(group),
        "matches": len({row["match_id"] for row in group}),
        "mean_full_offence_probability": _mean([row["full_offence_probability"] for row in group]),
        "mean_per_view_offence_probability_range": _mean(
            [row["per_view_offence_probability_range"] for row in group]
        ),
        "mean_per_view_offence_flip_rate_vs_full": _mean(
            [row["per_view_offence_flip_rate_vs_full"] for row in group]
        ),
        "per_view_offence_decision_disagreement_rate": _mean(
            [float(row["per_view_offence_decision_disagreement"]) for row in group]
        ),
        "mean_full_confidence_raw_max_joint": _mean([row["full_confidence_raw_max_joint"] for row in group]),
        "mean_per_view_joint_confidence": _mean([row["per_view_joint_confidence_mean"] for row in group]),
        "normalized_generalized_js": {
            "support": len(js_rows),
            "mean": _mean([row["normalized_generalized_js"] for row in js_rows]),
            "unavailable_singleton_actions": len(group) - len(js_rows),
        },
        "correctness_metrics": "not defined; Between is descriptive only",
    }


def _nll_summaries(summaries: list[dict]) -> dict:
    view_counts = sorted({row["view_count"] for row in summaries if row["cohort"] in SCORED_COHORTS})
    by_cohort = [_scored_group(summaries, cohort) for cohort in SCORED_COHORTS]
    by_view_count = [_scored_group(summaries, "all_scored", count) for count in view_counts]
    by_cohort_and_view_count = [
        _scored_group([row for row in summaries if row["cohort"] == cohort], cohort, count)
        for cohort in SCORED_COHORTS
        for count in sorted({row["view_count"] for row in summaries if row["cohort"] == cohort})
    ]
    severity_2 = [row for row in summaries if row["cohort"] == "severity_2" and row["view_count"] >= 2]
    return {
        "weighting": "action-equal; correlated subset rows are never counted as independent actions",
        "by_cohort": by_cohort,
        "by_view_count": by_view_count,
        "by_cohort_and_view_count": by_cohort_and_view_count,
        "predeclared_severity_2_leave_one_out": _paired_contrast(
            severity_2, "mean_leave_one_out_candidate_nll", lambda row: True
        ),
    }


def _selective_prediction(summaries: list[dict]) -> dict:
    result = {
        "risk": "full-view out-of-set decision error; Between excluded",
        "ranking": "ascending uncertainty, action_id tie-break; no threshold fitting",
        "aurc": "mean risk over prefixes at coverage k/N, k=1..N",
        "scores": {
            "raw_max_joint_confidence": {
                "uncertainty": "1 - max uncalibrated full-view joint probability",
                "calibrated": False,
            },
            "normalized_generalized_js": {
                "uncertainty": "valid per-view offence JS/log(V); singleton actions excluded"
            },
            "subset_instability": {
                "uncertainty": "mean over non-full subsets of 1 - p(subset full-view predicted class); singleton actions excluded"
            },
        },
        "cohorts": {},
    }
    for cohort in SCORED_COHORTS:
        group = [row for row in summaries if row["cohort"] == cohort and row["full_out_of_set_decision_error"] is not None]
        risks = np.asarray([row["full_out_of_set_decision_error"] for row in group], dtype=np.float64)
        action_ids = np.asarray([row["action_id"] for row in group], dtype=np.str_)
        scores = {
            "raw_max_joint_confidence": np.asarray(
                [1.0 - row["full_confidence_raw_max_joint"] for row in group], dtype=np.float64
            ),
            "normalized_generalized_js": np.asarray(
                [np.nan if row["normalized_generalized_js"] is None else row["normalized_generalized_js"] for row in group],
                dtype=np.float64,
            ),
            "subset_instability": np.asarray(
                [np.nan if row["subset_instability"] is None else row["subset_instability"] for row in group],
                dtype=np.float64,
            ),
        }
        result["cohorts"][cohort] = {
            "support": len(group),
            "matches": len({row["match_id"] for row in group}),
            "rankings": {
                name: risk_coverage_curve(risks, values, action_ids) for name, values in scores.items()
            },
        }
    return result


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError("Cannot export an empty CSV")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _write_long_csv(path: Path, rows: Iterator[dict]) -> int:
    count = 0
    with gzip.open(path, "wt", newline="", encoding="utf-8") as handle:
        writer = None
        for row in rows:
            if writer is None:
                writer = csv.DictWriter(handle, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            count += 1
    if writer is None:
        raise ValueError("Cannot export an empty predictions-long CSV")
    return count


def _prepare_output_dir(path: Path) -> None:
    if path.exists():
        if not path.is_dir() or any(path.iterdir()):
            raise FileExistsError(f"Output directory must be new or empty: {path}")
    else:
        path.mkdir(parents=True, exist_ok=False)


def analyze_boundary_views(
    run_dir: str | Path,
    validation_cache: str | Path,
    output_dir: str | Path,
    batch_size: int = 32,
    allow_smoke: bool = False,
) -> dict:
    """Run exhaustive validation-only BoundaryVAR subset analysis and export its artifacts."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    output_path = Path(output_dir).expanduser().resolve()
    run_path, model, metadata, run_record = _load_completed_run(run_dir, allow_smoke)
    cache, cache_provenance_path, cache_provenance = _load_validation(validation_cache, run_record, allow_smoke)
    if cache["embeddings"].shape[-1] != int(metadata["input_dim"]):
        raise ValueError("Validation embedding dimension does not match model input_dim")
    _prepare_output_dir(output_path)

    masks, probabilities = _exhaustive_subset_probabilities(model, cache, batch_size)
    actions = _build_action_views(cache, masks, probabilities)
    summaries = [_action_summary(cache, action, run_record) for action in actions]
    expected_rows = sum((1 << int(mask.sum())) - 1 for mask in cache["view_mask"])
    actual_rows = sum(len(action.probabilities) for action in actions)
    if actual_rows != expected_rows:
        raise RuntimeError(f"Subset count mismatch: expected {expected_rows}, got {actual_rows}")

    predictions_path = output_path / "predictions_long.csv.gz"
    summary_path = output_path / "per_action_summary.csv"
    written_rows = _write_long_csv(predictions_path, _iter_long_rows(cache, actions, run_record))
    if written_rows != expected_rows:
        raise RuntimeError("Predictions-long export did not contain every subset")
    _write_csv(summary_path, summaries)

    mode = "pipeline_validation_only" if allow_smoke else "scientific_validation_analysis"
    metrics = {
        "schema_version": 1,
        "mode": mode,
        "pipeline_validation_only": bool(allow_smoke),
        "split": "validation",
        "test_evaluated": False,
        "run_id": str(run_record["run_id"]),
        "cache_id": str(cache["cache_id"].reshape(-1)[0]),
        "primary_prediction": "all available views",
        "probability_calibration": "raw uncalibrated joint probabilities",
        "subset_evaluation": {
            "actions": len(cache),
            "matches": len(set(_strings(cache["match_ids"]))),
            "prediction_rows": actual_rows,
            "expected_rows": expected_rows,
            "rule": "every non-empty subset of each action's valid views; absent views never passed to the model",
            "observations": "subsets are correlated within actions; summaries weight actions equally",
        },
        "nll_and_flip_summaries": _nll_summaries(summaries),
        "between_descriptive": {
            "overall": _between_group(summaries),
            "by_view_count": [
                _between_group(summaries, count)
                for count in sorted({row["view_count"] for row in summaries if row["cohort"] == "between"})
            ],
        },
        "selective_prediction": _selective_prediction(summaries),
        "interpretation": {
            "oracle_extrema": "candidate-annotation diagnostics only; not a view-selection rule",
            "view_effects": "observational only; no causal camera claims or best-view deployment recommendation",
            "thresholds": "none fitted or tuned",
        },
    }
    write_json(output_path / "metrics.json", metrics)

    resolved = {
        "analysis": "BoundaryVAR exhaustive validation view-subset and uncertainty analysis",
        "run_dir": str(run_path),
        "validation_cache": str(cache.path),
        "output_dir": str(output_path),
        "batch_size": int(batch_size),
        "allow_smoke": bool(allow_smoke),
        "mode": mode,
        "split": "validation",
        "primary_prediction": "all_available_views",
        "candidate_nll_clip_mass": 1e-12,
        "confidence": "raw_max_joint_uncalibrated",
        "js": "equal-weight generalized Jensen-Shannon among valid per-view [No Offence, Offence] distributions / log(V); null for V < 2",
        "subset_instability": "mean over non-full subsets of 1 - probability assigned to the full-view argmax joint class; null for singleton actions",
        "risk_coverage": "ascending uncertainty with action_id tie-break; AURC is mean prefix out-of-set risk at k/N for k=1..N",
        "between": "descriptive offence/confidence/JS only; excluded from candidate NLL and set-risk",
    }
    with (output_path / "resolved_analysis_config.yaml").open("w", encoding="utf-8") as handle:
        yaml.safe_dump(resolved, handle, sort_keys=False)

    checkpoint_path = run_path / str(metadata["checkpoint"])
    provenance = {
        "run": {
            "path": str(run_path),
            "run_id": str(run_record["run_id"]),
            "run_json_sha256": _sha256(run_path / "run.json"),
            "model_metadata_sha256": _sha256(run_path / "model_metadata.json"),
            "checkpoint": str(checkpoint_path),
            "checkpoint_sha256": _sha256(checkpoint_path),
            "source": run_record.get("source"),
        },
        "validation_cache": {
            "path": str(cache.path),
            "sha256": cache.sha256,
            "cache_id": str(cache["cache_id"].reshape(-1)[0]),
            "provenance_path": str(cache_provenance_path),
            "provenance_sha256": _sha256(cache_provenance_path) if cache_provenance_path.is_file() else None,
            "provenance": cache_provenance,
        },
        "analysis_source_sha256": {
            str(path): _sha256(path)
            for path in (
                Path(__file__).resolve(),
                Path(__file__).resolve().parents[2] / "experiments" / "analyze_views.py",
            )
            if path.is_file()
        },
        "environment": environment_info(),
        "artifacts": {
            "predictions_long": predictions_path.name,
            "per_action_summary": summary_path.name,
            "metrics": "metrics.json",
            "resolved_analysis_config": "resolved_analysis_config.yaml",
        },
    }
    write_json(output_path / "provenance.json", provenance)
    return metrics
