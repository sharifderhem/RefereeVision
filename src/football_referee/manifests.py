from __future__ import annotations

import hashlib
import json
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any


JOINT_LABELS = [
    "No Offence",
    "Offence - No Card",
    "Offence - Yellow",
    "Offence - Red",
]
SEVERITY_JOINT_CANDIDATE_SETS = {
    1: [1],
    2: [1, 2],
    3: [2],
    4: [2, 3],
    5: [3],
}
EXPECTED_CLEAN_ACTION_COUNTS = {"train": 2340, "validation": 325, "test": 248}
COHORTS = ("clean", "severity_2", "severity_4", "between")
EXCLUSION_REASONS = (
    "missing_url_local",
    "unlabelled_actions",
    "unsupported_offence",
    "missing_severity",
    "unsupported_severity",
    "missing_action_folders",
    "actions_without_clips",
    "actions_without_clip_annotations",
)
VIEW_EXCLUSION_REASONS = (
    "missing_local_files",
    "unannotated_local_files",
    "invalid_clip_annotations",
    "duplicate_annotated_view_ids",
)


def _natural_key(value: str) -> tuple[tuple[int, int | str], ...]:
    return tuple(
        (0, int(part)) if part.isdigit() else (1, part)
        for part in re.split(r"(\d+)", value)
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _portable_path(path: str | Path, relative_to: str | Path | None = None) -> str:
    path = Path(path)
    if not path.is_absolute():
        return path.as_posix()
    base = Path(relative_to) if relative_to is not None else Path.cwd()
    try:
        return Path(os.path.relpath(path, base)).as_posix()
    except ValueError:
        return path.name


def normalize_match_id(url_local: Any) -> str | None:
    normalized = str(url_local or "").strip().replace("\\", "/").strip("/")
    if not normalized:
        return None
    parts = [part for part in normalized.split("/") if part not in ("", ".")]
    if not parts or any(part == ".." for part in parts):
        return None
    return "/".join(parts)


def _numeric_severity(value: Any) -> int | None:
    if value in (None, ""):
        return None
    try:
        severity = float(value)
    except (TypeError, ValueError):
        return None
    if not severity.is_integer() or int(severity) not in SEVERITY_JOINT_CANDIDATE_SETS:
        return None
    return int(severity)


def _label_fields(action: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
    offence_value = str(action.get("Offence") or "").strip().lower()
    if not offence_value:
        return None, "unlabelled_actions"

    severity = _numeric_severity(action.get("Severity"))
    if offence_value == "between":
        return {
            "offence": "Between",
            "severity": severity,
            "cohort": "between",
            "offence_candidate_set": [0, 1],
            "joint_candidate_set": None,
            "joint_label": None,
            "supervision_mask": False,
            "historical_label": None,
        }, None

    if offence_value == "no offence":
        return {
            "offence": "No Offence",
            "severity": severity,
            "cohort": "clean",
            "offence_candidate_set": [0],
            "joint_candidate_set": [0],
            "joint_label": 0,
            "supervision_mask": True,
            "historical_label": 0,
        }, None

    if offence_value != "offence":
        return None, "unsupported_offence"
    if severity is None:
        reason = "missing_severity" if action.get("Severity") in (None, "") else "unsupported_severity"
        return None, reason
    if severity not in SEVERITY_JOINT_CANDIDATE_SETS:
        return None, "unsupported_severity"

    cohort = {2: "severity_2", 4: "severity_4"}.get(severity, "clean")
    joint_candidate_set = list(SEVERITY_JOINT_CANDIDATE_SETS[severity])
    joint_label = joint_candidate_set[0] if len(joint_candidate_set) == 1 else None
    historical_label = 1 if severity == 1 else 2 if severity in (3, 5) else None
    return {
        "offence": "Offence",
        "severity": severity,
        "cohort": cohort,
        "offence_candidate_set": [1],
        "joint_candidate_set": joint_candidate_set,
        "joint_label": joint_label,
        "supervision_mask": True,
        "historical_label": historical_label,
    }, None


def _annotated_views(
    action: dict[str, Any], view_exclusions: Counter[str]
) -> dict[str, dict[str, Any]]:
    annotated = {}
    clips = action.get("Clips") or []
    if not isinstance(clips, list):
        view_exclusions["invalid_clip_annotations"] += 1
        return annotated
    for clip in clips:
        if not isinstance(clip, dict) or not clip.get("Url"):
            view_exclusions["invalid_clip_annotations"] += 1
            continue
        view_id = str(clip["Url"]).replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]
        if view_id.endswith(".mp4"):
            view_id = view_id[:-4]
        if not view_id:
            view_exclusions["invalid_clip_annotations"] += 1
            continue
        if view_id in annotated:
            view_exclusions["duplicate_annotated_view_ids"] += 1
            continue
        annotated[view_id] = clip
    return annotated


def build_split_manifest(
    data_root: str | Path,
    split: str,
    source_split: str | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    data_root = Path(data_root).expanduser().resolve()
    source_split = source_split or split
    split_dir = data_root / source_split
    annotation_path = split_dir / "annotations.json"
    if not annotation_path.is_file():
        raise FileNotFoundError(f"Missing annotations: {annotation_path}")

    with annotation_path.open(encoding="utf-8") as handle:
        annotations = json.load(handle)
    actions = annotations.get("Actions", {})
    if not isinstance(actions, dict):
        raise ValueError(f"Actions must be a mapping: {annotation_path}")

    exclusions = Counter({reason: 0 for reason in EXCLUSION_REASONS})
    view_exclusions = Counter({reason: 0 for reason in VIEW_EXCLUSION_REASONS})
    expected = Counter()
    cohort_actions = Counter({cohort: 0 for cohort in COHORTS})
    cohort_views = Counter({cohort: 0 for cohort in COHORTS})
    cohort_matches = {cohort: set() for cohort in COHORTS}
    all_matches = set()
    historical_labels = Counter()
    records = []

    for action_id, action in sorted(actions.items(), key=lambda item: _natural_key(str(item[0]))):
        if not isinstance(action, dict):
            exclusions["unsupported_offence"] += 1
            continue
        match_id = normalize_match_id(action.get("UrlLocal"))
        if match_id is None:
            exclusions["missing_url_local"] += 1
            continue
        label_fields, exclusion = _label_fields(action)
        if exclusion:
            exclusions[exclusion] += 1
            continue
        assert label_fields is not None
        cohort = label_fields["cohort"]
        expected["combined_actions"] += 1
        if cohort == "clean":
            expected["clean_actions"] += 1

        action_dir = split_dir / f"action_{action_id}"
        if not action_dir.is_dir():
            exclusions["missing_action_folders"] += 1
            continue
        local_files = {path.stem: path for path in action_dir.glob("*.mp4")}
        if not local_files:
            exclusions["actions_without_clips"] += 1
            continue

        annotated = _annotated_views(action, view_exclusions)
        view_exclusions["missing_local_files"] += len(annotated.keys() - local_files.keys())
        view_exclusions["unannotated_local_files"] += len(local_files.keys() - annotated.keys())
        available_view_ids = sorted(annotated.keys() & local_files.keys(), key=_natural_key)
        if not available_view_ids:
            exclusions["actions_without_clip_annotations"] += 1
            continue

        views = []
        for view_id in available_view_ids:
            clip = annotated[view_id]
            views.append(
                {
                    "view_id": view_id,
                    "path": local_files[view_id].relative_to(data_root).as_posix(),
                    "camera_type": clip.get("Camera type"),
                    "replay_speed": clip.get("Replay speed"),
                    "timestamp": clip.get("Timestamp"),
                }
            )

        record = {
            "action_id": str(action_id),
            "split": split,
            "match_id": match_id,
            **label_fields,
            "views": views,
            "view_count": len(views),
        }
        records.append(record)
        cohort_actions[cohort] += 1
        cohort_views[cohort] += len(views)
        cohort_matches[cohort].add(match_id)
        all_matches.add(match_id)
        if label_fields["historical_label"] is not None:
            historical_labels[label_fields["historical_label"]] += 1

    cohort_stats = {
        cohort: {
            "actions": cohort_actions[cohort],
            "matches": len(cohort_matches[cohort]),
            "views": cohort_views[cohort],
        }
        for cohort in COHORTS
    }
    stats = {
        "source_split": source_split,
        "annotation_path": annotation_path.relative_to(data_root).as_posix(),
        "annotation_sha256": _sha256(annotation_path),
        "actions_total": len(actions),
        "combined": {
            "actions": len(records),
            "matches": len(all_matches),
            "views": sum(cohort_views.values()),
        },
        "cohorts": cohort_stats,
        "expected": {
            "clean_actions": expected["clean_actions"],
            "combined_actions": expected["combined_actions"],
        },
        "expected_clean_action_count": EXPECTED_CLEAN_ACTION_COUNTS.get(split),
        "clean_count_matches_protocol": (
            cohort_actions["clean"] == EXPECTED_CLEAN_ACTION_COUNTS[split]
            if split in EXPECTED_CLEAN_ACTION_COUNTS
            else None
        ),
        "historical_label_counts": {
            str(label): historical_labels[label] for label in range(3)
        },
        "exclusions": dict(sorted(exclusions.items())),
        "excluded_actions": sum(exclusions.values()),
        "view_exclusions": dict(sorted(view_exclusions.items())),
    }
    return records, stats


def _empty_cohort_counts() -> dict[str, dict[str, int]]:
    return {cohort: {"actions": 0, "matches": 0, "views": 0} for cohort in COHORTS}


def build_manifests(
    config: dict[str, Any],
    output_dir: str | Path,
    splits: list[str] | tuple[str, ...] | None = None,
    source_config: str | Path | None = None,
) -> dict[str, Any]:
    data_root = Path(config["data"]["root"]).expanduser().resolve()
    configured_splits = config["data"]["splits"]
    selected_splits = list(dict.fromkeys(splits or configured_splits.keys()))
    if not selected_splits:
        raise ValueError("At least one split must be selected")
    unknown_splits = set(selected_splits) - configured_splits.keys()
    if unknown_splits:
        raise ValueError(f"Unknown configured splits: {', '.join(sorted(unknown_splits))}")

    output_dir = Path(output_dir).expanduser().resolve()
    if output_dir == data_root or data_root in output_dir.parents:
        raise ValueError("Manifest output cannot be written inside the dataset root")

    built = {}
    for split in selected_splits:
        records, stats = build_split_manifest(data_root, split, configured_splits[split])
        built[split] = (records, stats)

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_files = {}
    for split, (records, _) in built.items():
        manifest_path = output_dir / f"{split}.jsonl"
        with manifest_path.open("w", encoding="utf-8", newline="\n") as handle:
            for record in records:
                handle.write(json.dumps(record, sort_keys=True, ensure_ascii=False, separators=(",", ":")))
                handle.write("\n")
        manifest_files[split] = {"path": manifest_path.name, "sha256": _sha256(manifest_path)}

    totals = _empty_cohort_counts()
    total_matches = {cohort: set() for cohort in COHORTS}
    combined_matches = set()
    for split, (_, stats) in built.items():
        for cohort in COHORTS:
            for measure in ("actions", "views"):
                totals[cohort][measure] += stats["cohorts"][cohort][measure]
        for record in built[split][0]:
            total_matches[record["cohort"]].add((split, record["match_id"]))
            combined_matches.add((split, record["match_id"]))
    for cohort in COHORTS:
        totals[cohort]["matches"] = len(total_matches[cohort])

    config_path_value = config.get("config_path")
    config_path = Path(config_path_value).resolve() if config_path_value else None
    provenance = {
        "source_config": (
            _portable_path(source_config) if source_config is not None
            else _portable_path(config_path) if config_path is not None
            else None
        ),
        "source_config_sha256": _sha256(config_path) if config_path and config_path.is_file() else None,
        "data_root": (
            _portable_path(data_root, config_path.parent)
            if config_path is not None
            else _portable_path(data_root)
        ),
        "code_revision": None,
    }
    combined_totals = {
        "actions": sum(totals[cohort]["actions"] for cohort in COHORTS),
        "matches": len(combined_matches),
        "views": sum(totals[cohort]["views"] for cohort in COHORTS),
    }
    summary = {
        "schema_version": 1,
        "joint_labels": JOINT_LABELS,
        "severity_joint_candidate_sets": {
            str(severity): candidates
            for severity, candidates in sorted(SEVERITY_JOINT_CANDIDATE_SETS.items())
        },
        "historical_labels": {
            "0": "No Offence",
            "1": "Offence - No Card",
            "2": "Offence - Card",
        },
        "between_policy": {
            "offence_candidate_set": [0, 1],
            "joint_candidate_set": None,
            "supervision_mask": False,
        },
        "provenance": provenance,
        "manifests": manifest_files,
        "splits": {split: stats for split, (_, stats) in built.items()},
        "totals": {"combined": combined_totals, "cohorts": totals},
        "expected_clean_action_counts": {
            split: EXPECTED_CLEAN_ACTION_COUNTS.get(split) for split in selected_splits
        },
    }
    summary_path = output_dir / "summary.json"
    with summary_path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True, ensure_ascii=False)
        handle.write("\n")
    return summary
