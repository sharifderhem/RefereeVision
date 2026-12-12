from __future__ import annotations

import json
import math
import os
import random
import tempfile
import time
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from .adaptation_config import (
    canonical_sha256,
    environment_signature,
    frozen_config_record,
    save_frozen_config,
    sha256_file,
    source_record,
    write_json_atomic,
)
from .adaptation_data import AdaptationData, load_adaptation_data, load_raw_action, make_transform
from .adaptation_model import (
    BoundaryAdaptationModel,
    IndependentHeadDropout,
    assert_finite_parameters,
    audit_head_masking,
    build_head,
    enable_adaptation,
    load_full_checkpoint,
    load_pinned_backbone,
    load_shared_head,
    parameter_sha256,
    save_full_checkpoint,
)
from .boundary_training import (
    _cache_provenance,
    _write_predictions,
    boundary_metrics,
)
from .objectives import candidate_set_nll, joint_probabilities
from .runtime import environment_info, new_run_id, set_reproducibility


class ComputeCapExceeded(RuntimeError):
    pass


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def _prepare_run_directory(run_path: Path, requested_resume: bool) -> tuple[bool, dict]:
    restart = {
        "restarted_without_resume_checkpoint": False,
        "partial_artifacts_quarantined": None,
    }
    if requested_resume and run_path.is_dir() and (run_path / "resume.pt").is_file():
        return True, restart
    if requested_resume:
        restart["restarted_without_resume_checkpoint"] = True
        if run_path.exists():
            if not run_path.is_dir():
                raise ValueError(f"Interrupted run path is not a directory: {run_path}")
            quarantine = run_path.with_name(f"{run_path.name}-partial-{new_run_id()}")
            run_path.rename(quarantine)
            restart["partial_artifacts_quarantined"] = str(quarantine)
        run_path.mkdir(parents=True, exist_ok=False)
        return False, restart
    run_path.mkdir(parents=True, exist_ok=False)
    return False, restart


def _assert_cache_hashes_unchanged(config: dict, data: AdaptationData) -> dict:
    hashes = {}
    for name, split in (("train", data.train), ("validation", data.validation)):
        actual = sha256_file(split.cache.path)
        expected = config["data"]["sha256"][f"{name}_cache"]
        if actual != expected or actual != split.cache.sha256:
            raise RuntimeError(f"{name} cache hash changed during BoundaryVAR-Adapt execution")
        hashes[name] = actual
    return hashes


def _checkpoint_progress(checkpoint: dict) -> dict:
    progress = {
        "start_epoch": int(checkpoint["next_epoch"]),
        "global_step": int(checkpoint["global_step"]),
        "final_metrics": checkpoint["final_metrics"],
        "final_probabilities": checkpoint["final_probabilities"],
    }
    if progress["start_epoch"] < 1:
        raise ValueError("Resume checkpoint has an invalid next epoch")
    if progress["start_epoch"] > 1 and progress["final_metrics"] is None:
        raise ValueError("Resume checkpoint is missing its latest validation state")
    if progress["final_probabilities"] is not None:
        progress["final_probabilities"] = np.asarray(progress["final_probabilities"], dtype=np.float64)
    return progress


def _atomic_torch_save(path: Path, value: dict) -> None:
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            torch.save(value, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_numpy_save(path: Path, value: np.ndarray) -> None:
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            np.save(handle, value, allow_pickle=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _rng_state() -> dict:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def _restore_rng_state(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state_all(state["cuda"])


def _validate_extractor_identity(config: dict, data: AdaptationData) -> None:
    backbone = config["model"]["backbone"]
    video = config["model"]["video"]
    package = Path(__file__).resolve().parent
    current_code = {
        name: sha256_file(package / name) for name in ("features.py", "transforms.py", "video.py")
    }
    for split in (data.train, data.validation):
        compatibility = split.cache.extraction_compatibility
        identity = compatibility["backbone"]
        if identity.get("name") != backbone["name"]:
            raise ValueError("Cache extractor backbone name differs from the pinned backbone")
        if identity.get("requested_revision") != backbone["revision"]:
            raise ValueError("Cache extractor backbone revision differs from the pinned revision")
        resolved = compatibility.get("resolved_backbone")
        if isinstance(resolved, dict):
            resolved_value = resolved.get("resolved_revision") or resolved.get("revision")
        else:
            resolved_value = resolved
        if resolved_value is not None and resolved_value != backbone["revision"]:
            raise ValueError("Cache extractor resolved backbone differs from the pinned revision")
        transform = compatibility["transform"]
        for key, expected in (
            ("class", "VideoTransform"),
            ("is_train", False),
            ("num_frames", video["num_frames"]),
            ("frame_size", video["frame_size"]),
        ):
            if transform.get(key) != expected:
                raise ValueError(f"Cache extractor transform mismatch: {key}")
        recorded_code = compatibility["extraction_code_hashes"]
        recorded_code = recorded_code.get("source_sha256", recorded_code)
        if current_code != recorded_code:
            raise ValueError("Current decode/transform/extraction source differs from cache extraction source")


def raw_cache_parity(
    config: dict,
    data: AdaptationData,
    model: BoundaryAdaptationModel,
    device: torch.device,
    deadline_check=None,
) -> dict:
    if model.backbone is None:
        raise ValueError("Raw/cache parity requires the pinned backbone")
    model.eval()
    transform = make_transform(config)
    dropout = IndependentHeadDropout(0, model.head.dropout)
    maximum_embedding_error = 0.0
    maximum_probability_error = 0.0
    maximum_singleton_embedding_error = 0.0
    maximum_singleton_probability_error = 0.0
    views_checked = 0
    started = time.perf_counter()
    with torch.inference_mode():
        for index, record in enumerate(data.validation.records):
            if deadline_check is not None:
                deadline_check()
            raw = load_raw_action(
                record,
                data.root,
                config,
                transform,
                max_views=data.validation.cache["view_mask"].shape[1],
            )
            raw_forward = model.forward_raw(raw.pixel_values, raw.view_mask, dropout)
            cached_embeddings = torch.from_numpy(data.validation.cache["embeddings"][index : index + 1]).to(
                device=device, dtype=torch.float32
            )
            cached_mask = torch.from_numpy(data.validation.cache["view_mask"][index : index + 1]).to(device)
            cached_forward = model.forward_cached(cached_embeddings, cached_mask, dropout)
            valid_count = int(raw.view_mask.sum())
            raw_views = torch.cat(raw_forward.view_embeddings, dim=0).cpu().numpy()
            cached_views = cached_embeddings[0, :valid_count].cpu().numpy()
            if raw_views.shape != cached_views.shape:
                raise RuntimeError("Raw/cache parity view identity mismatch")
            maximum_embedding_error = max(
                maximum_embedding_error, float(np.max(np.abs(raw_views - cached_views)))
            )
            raw_probabilities = joint_probabilities(
                raw_forward.output.offence_logits, raw_forward.output.sanction_logits
            ).cpu().numpy()
            cached_probabilities = joint_probabilities(
                cached_forward.output.offence_logits, cached_forward.output.sanction_logits
            ).cpu().numpy()
            maximum_probability_error = max(
                maximum_probability_error, float(np.max(np.abs(raw_probabilities - cached_probabilities)))
            )
            for view_index in range(valid_count):
                raw_singleton = model.forward_raw(
                    raw.pixel_values[view_index : view_index + 1],
                    torch.ones(1, dtype=torch.bool),
                    dropout,
                )
                cached_singleton = model.forward_cached(
                    cached_embeddings[:, view_index : view_index + 1],
                    torch.ones((1, 1), dtype=torch.bool, device=device),
                    dropout,
                )
                singleton_error = float(
                    (
                        raw_singleton.embeddings - cached_singleton.embeddings
                    ).abs().max().cpu()
                )
                raw_singleton_probabilities = joint_probabilities(
                    raw_singleton.output.offence_logits, raw_singleton.output.sanction_logits
                )
                cached_singleton_probabilities = joint_probabilities(
                    cached_singleton.output.offence_logits, cached_singleton.output.sanction_logits
                )
                singleton_probability_error = float(
                    (raw_singleton_probabilities - cached_singleton_probabilities).abs().max().cpu()
                )
                maximum_singleton_embedding_error = max(
                    maximum_singleton_embedding_error, singleton_error
                )
                maximum_singleton_probability_error = max(
                    maximum_singleton_probability_error, singleton_probability_error
                )
                views_checked += 1
    tolerance = 1e-5
    passed = (
        views_checked == int(data.validation.cache["view_mask"].sum())
        and maximum_embedding_error <= tolerance
        and maximum_probability_error <= tolerance
        and maximum_singleton_embedding_error <= tolerance
        and maximum_singleton_probability_error <= tolerance
    )
    return {
        "kind": "implementation_parity_audit_not_performance",
        "passed": passed,
        "tolerance": tolerance,
        "precision": "FP32 backbone, embeddings, BoundaryVAR heads, and joint probabilities",
        "validation_actions": len(data.validation.records),
        "validation_views": views_checked,
        "maximum_absolute_embedding_error": maximum_embedding_error,
        "maximum_absolute_joint_probability_error": maximum_probability_error,
        "maximum_absolute_singleton_embedding_error": maximum_singleton_embedding_error,
        "maximum_absolute_singleton_joint_probability_error": maximum_singleton_probability_error,
        "seconds": time.perf_counter() - started,
    }


def predict_validation(
    config: dict,
    data: AdaptationData,
    model: BoundaryAdaptationModel,
    device: torch.device,
    deadline_check=None,
) -> np.ndarray:
    model.eval()
    dropout = IndependentHeadDropout(0, model.head.dropout)
    outputs = []
    transform = make_transform(config)
    with torch.inference_mode():
        for index, record in enumerate(data.validation.records):
            if deadline_check is not None:
                deadline_check()
            if model.adapted:
                raw = load_raw_action(
                    record,
                    data.root,
                    config,
                    transform,
                    max_views=data.validation.cache["view_mask"].shape[1],
                )
                result = model.forward_raw(raw.pixel_values, raw.view_mask, dropout).output
                outputs.append(
                    joint_probabilities(result.offence_logits, result.sanction_logits).cpu().numpy()
                )
            else:
                embeddings = torch.from_numpy(data.validation.cache["embeddings"][index : index + 1]).to(
                    device=device, dtype=torch.float32
                )
                mask = torch.from_numpy(data.validation.cache["view_mask"][index : index + 1]).to(device)
                result = model.forward_cached(embeddings, mask, dropout).output
                outputs.append(
                    joint_probabilities(result.offence_logits, result.sanction_logits).cpu().numpy()
                )
    return np.concatenate(outputs).astype(np.float64, copy=False)


def _optimizer(model: BoundaryAdaptationModel, config: dict) -> torch.optim.AdamW:
    training = config["training"]
    groups = [
        {
            "params": list(model.head.parameters()),
            "lr": float(training["head"]["learning_rate"]),
            "weight_decay": float(training["head"]["weight_decay"]),
            "group_name": "head",
        }
    ]
    if model.adapted:
        if model.backbone is None:
            raise ValueError("Adapted optimizer requires backbone parameters")
        groups.append(
            {
                "params": list(model.backbone.parameters()),
                "lr": float(training["adapted_backbone"]["learning_rate"]),
                "weight_decay": float(training["adapted_backbone"]["weight_decay"]),
                "group_name": "adapted_backbone",
            }
        )
    return torch.optim.AdamW(
        groups,
        betas=tuple(float(value) for value in training["betas"]),
        eps=float(training["epsilon"]),
    )


def _make_scaler(enabled: bool):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)


def _assert_finite_gradients(model: BoundaryAdaptationModel) -> None:
    for name, parameter in model.named_parameters():
        if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
            raise FloatingPointError(f"Non-finite gradient after unscale: {name}")


def _optimizer_step(
    model: BoundaryAdaptationModel,
    optimizer: torch.optim.AdamW,
    scaler,
) -> dict:
    if model.adapted:
        previous_scale = float(scaler.get_scale())
        scaler.unscale_(optimizer)
        _assert_finite_gradients(model)
        scaler.step(optimizer)
        scaler.update()
        if float(scaler.get_scale()) < previous_scale:
            raise FloatingPointError("Gradient scaler reduced its scale; a skipped optimizer step is forbidden")
        return {"previous_scale": previous_scale, "new_scale": float(scaler.get_scale())}
    _assert_finite_gradients(model)
    optimizer.step()
    return {"previous_scale": None, "new_scale": None}


def run_adaptation_training(
    config: dict,
    *,
    arm: str,
    seed: int,
    run_dir: str | Path,
    initial_head_path: str | Path,
    initial_head_sha256: str,
    mode: str,
    resume: bool = False,
    deadline_check=None,
    perform_parity: bool = True,
) -> tuple[Path, dict]:
    process_started = time.perf_counter()
    if arm not in {"frozen", "adapted"}:
        raise ValueError("arm must be frozen or adapted")
    if mode not in {"science", "smoke"}:
        raise ValueError("mode must be science or smoke")
    if not torch.cuda.is_available():
        raise RuntimeError("BoundaryVAR-Adapt execution requires the allocated T4 CUDA device")
    device = torch.device("cuda", 0)
    if "t4" not in torch.cuda.get_device_name(device).lower():
        raise RuntimeError("BoundaryVAR-Adapt execution requires one NVIDIA T4")
    epochs = 1 if mode == "smoke" else int(config["training"]["epochs"])
    expected_total_steps = int(config["training"]["expected_optimizer_steps_per_epoch"]) * epochs
    run_path = Path(run_dir).expanduser().resolve()
    resume, restart = _prepare_run_directory(run_path, resume)
    set_reproducibility(seed, bool(config["training"]["deterministic"]))
    torch.use_deterministic_algorithms(bool(config["training"]["deterministic"]))
    data = load_adaptation_data(config)
    _validate_extractor_identity(config, data)
    initial_cache_hashes = _assert_cache_hashes_unchanged(config, data)
    source = source_record(config)
    frozen = save_frozen_config(config, run_path / "frozen_config.json") if not resume else None
    if frozen is None:
        frozen = frozen_config_record(config)
    else:
        write_json_atomic(run_path / "environment.json", environment_info())
        write_json_atomic(run_path / "data_audit.json", data.audit)
        write_json_atomic(run_path / "source.json", source)

    backbone = load_pinned_backbone(config)
    initial_backbone_sha256 = parameter_sha256(backbone)
    head = build_head(config)
    load_shared_head(head, initial_head_path, initial_head_sha256)
    adapted = arm == "adapted"
    if adapted:
        enable_adaptation(backbone)
    else:
        backbone.requires_grad_(False)
        backbone.eval()
    model = BoundaryAdaptationModel(head, backbone, adapted).to(device)
    model.float()
    assert parameter_sha256(model.head) == initial_head_sha256
    mask_audit = audit_head_masking(model.head)
    write_json_atomic(run_path / "mask_audit.json", mask_audit)
    parity = None
    if perform_parity and not resume:
        parity = raw_cache_parity(config, data, model, device, deadline_check)
        write_json_atomic(run_path / "raw_cache_parity.json", parity)
        if not parity["passed"]:
            raise RuntimeError(f"Raw/cache FP32 parity failed: {parity}")
    elif (run_path / "raw_cache_parity.json").is_file():
        with (run_path / "raw_cache_parity.json").open(encoding="utf-8") as handle:
            parity = json.load(handle)
        if not parity.get("passed"):
            raise ValueError("Saved raw/cache parity audit did not pass")
    if not adapted:
        model.detach_frozen_backbone()
        backbone.cpu()
        backbone.eval()
    model.to(device)
    frozen_backbone = None if adapted else backbone

    optimizer = _optimizer(model, config)
    scaler = _make_scaler(adapted)
    order_generator = torch.Generator().manual_seed(seed)
    dropout_stream = IndependentHeadDropout(seed ^ 0x424F554E44415259, model.head.dropout)
    fit_indices = data.fit_indices
    history = []
    order_records = []
    accumulation_records = []
    best_nll = float("inf")
    best_epoch = None
    start_epoch = 1
    global_step = 0
    backbone_gradient_observed = False
    backbone_changed = False
    valid_view_gradient_actions = 0
    valid_view_gradient_views = 0
    valid_view_zero_gradient_views = 0
    maximum_view_observed = False
    maximum_view_count = int(data.train.cache["view_mask"].shape[1])
    maximum_view_action_ids = []
    epoch_timings = []
    prior_peak_cuda_memory_bytes = 0
    final_metrics = None
    final_probabilities = None
    resume_path = run_path / "resume.pt"
    if resume:
        checkpoint = torch.load(resume_path, map_location="cpu", weights_only=False)
        compatibility = checkpoint["compatibility"]
        expected_compatibility = {
            "arm": arm,
            "seed": seed,
            "mode": mode,
            "canonical_config_sha256": frozen["canonical_config_sha256"],
            "source_fingerprint_sha256": source["source_fingerprint_sha256"],
            "initial_head_sha256": initial_head_sha256,
            "train_static_identity_fingerprint": data.audit["train"]["static_identity_fingerprint"],
            "validation_static_identity_fingerprint": data.audit["validation"]["static_identity_fingerprint"],
        }
        if compatibility != expected_compatibility:
            raise ValueError("Resume checkpoint is incompatible with this explicit interrupted run")
        model.load_state_dict(checkpoint["model"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer"])
        if adapted:
            scaler.load_state_dict(checkpoint["scaler"])
        order_generator.set_state(checkpoint["order_generator"])
        dropout_stream.load_state_dict(checkpoint["dropout_stream"])
        _restore_rng_state(checkpoint["rng"])
        history = checkpoint["history"]
        order_records = checkpoint["order_records"]
        accumulation_records = checkpoint["accumulation_records"]
        best_nll = float(checkpoint["best_nll"])
        best_epoch = checkpoint["best_epoch"]
        progress = _checkpoint_progress(checkpoint)
        start_epoch = progress["start_epoch"]
        global_step = progress["global_step"]
        final_metrics = progress["final_metrics"]
        final_probabilities = progress["final_probabilities"]
        if start_epoch > epochs + 1:
            raise ValueError("Resume checkpoint is beyond the frozen epoch budget")
        if start_epoch == epochs + 1 and (
            final_metrics is None or final_probabilities is None or best_epoch is None
        ):
            raise ValueError("Finalization-only resume requires complete final and selected validation state")
        initial_backbone_sha256 = checkpoint["initial_backbone_sha256"]
        backbone_gradient_observed = checkpoint["backbone_gradient_observed"]
        backbone_changed = checkpoint["backbone_changed"]
        valid_view_gradient_actions = int(checkpoint["valid_view_gradient_actions"])
        valid_view_gradient_views = int(checkpoint["valid_view_gradient_views"])
        valid_view_zero_gradient_views = int(checkpoint["valid_view_zero_gradient_views"])
        maximum_view_observed = checkpoint["maximum_view_observed"]
        maximum_view_action_ids = checkpoint["maximum_view_action_ids"]
        epoch_timings = checkpoint["epoch_timings"]
        prior_peak_cuda_memory_bytes = int(checkpoint.get("peak_cuda_memory_bytes", 0))
    if frozen_backbone is not None and parameter_sha256(frozen_backbone) != initial_backbone_sha256:
        raise RuntimeError("Retained frozen backbone differs from its initial pinned state")
    compatibility = {
        "arm": arm,
        "seed": seed,
        "mode": mode,
        "canonical_config_sha256": frozen["canonical_config_sha256"],
        "source_fingerprint_sha256": source["source_fingerprint_sha256"],
        "initial_head_sha256": initial_head_sha256,
        "train_static_identity_fingerprint": data.audit["train"]["static_identity_fingerprint"],
        "validation_static_identity_fingerprint": data.audit["validation"]["static_identity_fingerprint"],
    }
    torch.cuda.reset_peak_memory_stats(device)
    run_started = time.perf_counter()
    train_transform = make_transform(config)
    for epoch in range(start_epoch, epochs + 1):
        epoch_started = time.perf_counter()
        model.train()
        permutation = torch.randperm(len(fit_indices), generator=order_generator).numpy()
        epoch_loss_sum = 0.0
        epoch_supervised = 0
        epoch_steps = 0
        for batch_number, start in enumerate(range(0, len(fit_indices), 16)):
            if deadline_check is not None:
                deadline_check()
            batch_indices = fit_indices[permutation[start : start + 16]]
            supervised_count = int(data.targets.supervision_mask[batch_indices].sum())
            batch_action_ids = [str(value) for value in data.train.cache["action_ids"][batch_indices]]
            order_records.append(
                {"epoch": epoch, "batch": batch_number, "action_ids": batch_action_ids}
            )
            optimizer.zero_grad(set_to_none=True)
            batch_loss_sum = 0.0
            for microbatch, action_index in enumerate(batch_indices):
                record = data.train.records[int(action_index)]
                action_id = str(record["action_id"])
                is_supervised = bool(data.targets.supervision_mask[action_index])
                if adapted:
                    if deadline_check is not None:
                        deadline_check()
                    raw = load_raw_action(
                        record,
                        data.root,
                        config,
                        train_transform,
                        max_views=data.train.cache["view_mask"].shape[1],
                    )
                    forward = model.forward_raw(raw.pixel_values, raw.view_mask, dropout_stream)
                    candidates = torch.from_numpy(
                        data.targets.candidate_mask[action_index : action_index + 1]
                    ).to(device)
                    supervision = torch.tensor([is_supervised], dtype=torch.bool, device=device)
                else:
                    embeddings = torch.from_numpy(
                        data.train.cache["embeddings"][action_index : action_index + 1]
                    ).to(device=device, dtype=torch.float32)
                    view_mask = torch.from_numpy(data.train.cache["view_mask"][action_index : action_index + 1]).to(device)
                    forward = model.forward_cached(embeddings, view_mask, dropout_stream)
                    candidates = torch.from_numpy(
                        data.targets.candidate_mask[action_index : action_index + 1]
                    ).to(device)
                    supervision = torch.tensor([is_supervised], dtype=torch.bool, device=device)
                dropout_stream.record_context(
                    forward.dropout_record,
                    epoch=epoch,
                    batch=batch_number,
                    microbatch=microbatch,
                    action_id=action_id,
                )
                loss = candidate_set_nll(
                    forward.output.offence_logits,
                    forward.output.sanction_logits,
                    candidates,
                    supervision,
                )
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite loss for action {action_id}")
                if not is_supervised and float(loss.detach()) != 0.0:
                    raise RuntimeError("Between/calibration-policy actions must have exactly zero loss")
                scaled_loss = loss / max(supervised_count, 1)
                if adapted:
                    scaler.scale(scaled_loss).backward()
                    if not forward.view_embeddings:
                        raise RuntimeError("Adapted action has no valid-view gradient paths")
                    for view_embedding in forward.view_embeddings:
                        if view_embedding.grad is None or not torch.isfinite(view_embedding.grad).all():
                            raise FloatingPointError(f"Valid-view gradient missing/non-finite for {action_id}")
                        valid_view_gradient_views += 1
                        if torch.count_nonzero(view_embedding.grad).item() == 0:
                            valid_view_zero_gradient_views += 1
                    valid_view_gradient_actions += 1
                else:
                    scaled_loss.backward()
                if is_supervised:
                    batch_loss_sum += float(loss.detach())
                if len(record["views"]) == maximum_view_count:
                    maximum_view_observed = True
                    if action_id not in maximum_view_action_ids:
                        maximum_view_action_ids.append(action_id)
            step_record = _optimizer_step(model, optimizer, scaler)
            global_step += 1
            epoch_steps += 1
            if adapted and model.backbone is not None:
                for parameter in model.backbone.parameters():
                    if parameter.grad is not None and torch.count_nonzero(parameter.grad).item() > 0:
                        backbone_gradient_observed = True
                        break
            accumulation_records.append(
                {
                    "epoch": epoch,
                    "batch": batch_number,
                    "global_step": global_step,
                    "action_ids": batch_action_ids,
                    "actions": len(batch_indices),
                    "supervised_actions": supervised_count,
                    "microbatch_loss_sum": batch_loss_sum,
                    **step_record,
                }
            )
            epoch_loss_sum += batch_loss_sum
            epoch_supervised += supervised_count
        if epoch_steps != int(config["training"]["expected_optimizer_steps_per_epoch"]):
            raise RuntimeError(f"Epoch {epoch} completed {epoch_steps} optimizer steps instead of 143")
        if epoch_supervised != int(config["training"]["supervised_fit_actions"]):
            raise RuntimeError("The epoch did not supervise exactly the declared 2214 fit actions")
        if len(fit_indices) % 16 != 0 and len(fit_indices[permutation[-(len(fit_indices) % 16) :]]) != 16:
            raise RuntimeError("Unexpected final effective batch size")
        assert_finite_parameters(model)
        if adapted and model.backbone is not None:
            current_backbone_hash = parameter_sha256(model.backbone)
            if current_backbone_hash != initial_backbone_sha256:
                backbone_changed = True
            if not backbone_gradient_observed or not backbone_changed:
                raise RuntimeError("Adapted backbone did not receive nonzero gradients and change parameters")
        else:
            if frozen_backbone is None:
                raise RuntimeError("Frozen backbone was not retained for its epoch hash audit")
            current_backbone_hash = parameter_sha256(frozen_backbone)
            assert_finite_parameters(frozen_backbone)
            if current_backbone_hash != initial_backbone_sha256:
                raise RuntimeError("Frozen backbone hash changed")
        epoch_cache_hashes = _assert_cache_hashes_unchanged(config, data)
        if epoch_cache_hashes != initial_cache_hashes:
            raise RuntimeError("Manifest-bound cache hashes changed during training")
        validation_started = time.perf_counter()
        epoch_probabilities = predict_validation(config, data, model, device, deadline_check)
        epoch_metrics = boundary_metrics(data.validation.cache, epoch_probabilities)
        selection_nll = epoch_metrics["validation_severity_2_joint_candidate_nll"]
        if selection_nll is None or not math.isfinite(selection_nll):
            raise RuntimeError("Validation severity-2 selection NLL is undefined or non-finite")
        validation_seconds = time.perf_counter() - validation_started
        epoch_record = {
            "epoch": epoch,
            "train_candidate_nll": epoch_loss_sum / epoch_supervised if epoch_supervised else None,
            "train_supervised_actions": epoch_supervised,
            "optimizer_steps": epoch_steps,
            "global_optimizer_steps": global_step,
            "backbone_parameter_sha256": current_backbone_hash,
            "backbone_changed_from_initial": backbone_changed,
            "cache_sha256": epoch_cache_hashes,
            "validation": epoch_metrics,
            "seconds": time.perf_counter() - epoch_started,
            "validation_seconds": validation_seconds,
        }
        history.append(epoch_record)
        epoch_timings.append(
            {
                "epoch": epoch,
                "seconds": epoch_record["seconds"],
                "validation_seconds": validation_seconds,
                "training_seconds": epoch_record["seconds"] - validation_seconds,
            }
        )
        write_json_atomic(run_path / "history.json", {"arm": arm, "seed": seed, "epochs": history})
        if best_epoch is None or selection_nll < best_nll:
            best_nll = selection_nll
            best_epoch = epoch
            selected_dir = run_path / "selected_epochs"
            selected_dir.mkdir(exist_ok=True)
            save_full_checkpoint(model, selected_dir / f"epoch-{epoch}.safetensors")
            _atomic_numpy_save(selected_dir / f"epoch-{epoch}.probabilities.npy", epoch_probabilities)
            write_json_atomic(selected_dir / f"epoch-{epoch}.metrics.json", epoch_metrics)
            write_json_atomic(
                run_path / "selection_state.json",
                {"best_epoch": best_epoch, "best_nll": best_nll, "tie_rule": "earliest_strict_improvement"},
            )
        final_metrics = epoch_metrics
        final_probabilities = epoch_probabilities
        _atomic_torch_save(
            resume_path,
            {
                "format_version": 1,
                "compatibility": compatibility,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict() if adapted else None,
                "rng": _rng_state(),
                "order_generator": order_generator.get_state(),
                "dropout_stream": dropout_stream.state_dict(),
                "history": history,
                "order_records": order_records,
                "accumulation_records": accumulation_records,
                "best_nll": best_nll,
                "best_epoch": best_epoch,
                "final_metrics": final_metrics,
                "final_probabilities": final_probabilities,
                "next_epoch": epoch + 1,
                "global_step": global_step,
                "initial_backbone_sha256": initial_backbone_sha256,
                "backbone_gradient_observed": backbone_gradient_observed,
                "backbone_changed": backbone_changed,
                "valid_view_gradient_actions": valid_view_gradient_actions,
                "valid_view_gradient_views": valid_view_gradient_views,
                "valid_view_zero_gradient_views": valid_view_zero_gradient_views,
                "maximum_view_observed": maximum_view_observed,
                "maximum_view_action_ids": maximum_view_action_ids,
                "epoch_timings": epoch_timings,
                "peak_cuda_memory_bytes": max(
                    prior_peak_cuda_memory_bytes, int(torch.cuda.max_memory_allocated(device))
                ),
            },
        )
        complete_epoch_seconds = time.perf_counter() - epoch_started
        epoch_record["seconds"] = complete_epoch_seconds
        epoch_timings[-1]["seconds"] = complete_epoch_seconds
        epoch_timings[-1]["training_seconds"] = complete_epoch_seconds - validation_seconds
        write_json_atomic(run_path / "history.json", {"arm": arm, "seed": seed, "epochs": history})
        if deadline_check is not None:
            deadline_check()

    if global_step != expected_total_steps:
        raise RuntimeError(f"Completed {global_step} optimizer steps instead of {expected_total_steps}")
    if len(accumulation_records) != expected_total_steps:
        raise RuntimeError("Missing accumulation-boundary records")
    if any(record["actions"] != 16 for record in accumulation_records):
        raise RuntimeError("Every effective batch must contain exactly 16 actions")
    if not maximum_view_observed:
        raise RuntimeError("The maximum-view training action was not observed")
    if adapted:
        expected_gradient_actions = len(fit_indices) * epochs
        expected_gradient_views = int(data.train.cache["view_mask"][fit_indices].sum()) * epochs
        if valid_view_gradient_actions != expected_gradient_actions:
            raise RuntimeError("Not every adapted fit action received a valid-view gradient audit")
        if valid_view_gradient_views != expected_gradient_views:
            raise RuntimeError("Not every valid adapted view received a gradient audit")
    if final_metrics is None or final_probabilities is None or best_epoch is None:
        raise RuntimeError("Training finished without complete validation/final state")
    final_cache_hashes = _assert_cache_hashes_unchanged(config, data)
    if final_cache_hashes != initial_cache_hashes:
        raise RuntimeError("Cache hashes changed before checkpoint finalization")
    if frozen_backbone is not None and parameter_sha256(frozen_backbone) != initial_backbone_sha256:
        raise RuntimeError("Frozen backbone changed before checkpoint finalization")
    save_full_checkpoint(model, run_path / "final.safetensors")
    write_json_atomic(run_path / "final_metrics.json", final_metrics)
    _write_predictions(run_path / "final_predictions.csv", data.validation.cache, final_probabilities)
    if deadline_check is not None:
        deadline_check()
    reload_started = time.perf_counter()
    selected_epoch_path = run_path / "selected_epochs" / f"epoch-{best_epoch}.safetensors"
    selected_probability_path = run_path / "selected_epochs" / f"epoch-{best_epoch}.probabilities.npy"
    load_full_checkpoint(model, selected_epoch_path)
    save_full_checkpoint(model, run_path / "best.safetensors")
    best_probabilities = predict_validation(config, data, model, device, deadline_check)
    saved_best_probabilities = np.load(selected_probability_path, allow_pickle=False)
    probability_reload_error = float(np.max(np.abs(best_probabilities - saved_best_probabilities)))
    if probability_reload_error > 1e-12:
        raise RuntimeError("Best checkpoint reload did not reproduce saved validation probabilities")
    best_metrics = boundary_metrics(data.validation.cache, best_probabilities)
    reload_seconds = time.perf_counter() - reload_started
    if not math.isclose(
        best_metrics["validation_severity_2_joint_candidate_nll"], best_nll, abs_tol=1e-9, rel_tol=0.0
    ):
        raise RuntimeError("Best checkpoint reload did not reproduce selection NLL")
    write_json_atomic(run_path / "best_metrics.json", best_metrics)
    _write_predictions(run_path / "predictions.csv", data.validation.cache, best_probabilities)
    if deadline_check is not None:
        deadline_check()
    training_provenance = {
        "initial_head_parameter_sha256": initial_head_sha256,
        "initial_backbone_parameter_sha256": initial_backbone_sha256,
        "frozen_backbone_actual_hash_audited_each_epoch": not adapted,
        "cache_sha256": final_cache_hashes,
        "cache_hashes_unchanged": True,
        "restart": restart,
        "head_dropout_fingerprint": dropout_stream.fingerprint,
        "head_dropout_events": len(dropout_stream.records),
        "head_dropout_generator": "Dedicated CPU torch.Generator; one explicit FP32 keep mask per action",
        "action_order_fingerprint": canonical_sha256(order_records),
        "accumulation_boundary_fingerprint": canonical_sha256(
            [
                {
                    key: value
                    for key, value in record.items()
                    if key not in {"microbatch_loss_sum", "previous_scale", "new_scale"}
                }
                for record in accumulation_records
            ]
        ),
        "action_order_records": len(order_records),
        "accumulation_boundaries": len(accumulation_records),
        "optimizer_steps": global_step,
        "skipped_optimizer_steps": 0,
        "microbatch_size": 1,
        "gradient_accumulation_steps": 16,
        "loss_reduction": "sum supervised action NLL / effective-batch supervised count",
        "scheduler": "constant",
        "gradient_clipping": "none",
        "between_fit_actions_with_zero_loss": int(data.audit["between_fit_actions"]),
        "calibration_actions_used": 0,
        "maximum_view_observed": maximum_view_observed,
        "maximum_view_count": maximum_view_count,
        "maximum_view_action_ids": maximum_view_action_ids,
        "backbone_gradient_observed": backbone_gradient_observed,
        "backbone_changed": backbone_changed,
        "valid_view_gradient_actions": valid_view_gradient_actions,
        "valid_view_gradient_views": valid_view_gradient_views,
        "valid_view_zero_gradient_views_from_max_pooling": valid_view_zero_gradient_views,
        "checkpoint_reload_reproduced": True,
        "checkpoint_reload_maximum_probability_error": probability_reload_error,
    }
    write_json_atomic(run_path / "training_provenance.json", training_provenance)
    write_json_atomic(run_path / "accumulation_boundaries.json", accumulation_records)
    write_json_atomic(run_path / "dropout_events.json", dropout_stream.records)
    write_json_atomic(run_path / "action_order.json", order_records)
    checkpoint_provenance = {
        "selected": {
            "epoch": best_epoch,
            "path": "best.safetensors",
            "sha256": sha256_file(run_path / "best.safetensors"),
            "selection_nll": best_nll,
            "contains": "full FP32 adapted backbone and head" if adapted else "FP32 head plus validated cache/backbone identity",
        },
        "final": {
            "epoch": epochs,
            "path": "final.safetensors",
            "sha256": sha256_file(run_path / "final.safetensors"),
            "role": "sensitivity_only",
            "contains": "full FP32 adapted backbone and head" if adapted else "FP32 head plus validated cache/backbone identity",
        },
        "backbone": deepcopy(config["model"]["backbone"]),
        "cache_identity": data.audit["validation"]["cache"],
        "resume": "resume.pt contains model/optimizer/scaler/RNG/order/dropout state at epoch boundaries",
    }
    write_json_atomic(run_path / "checkpoint_provenance.json", checkpoint_provenance)
    run_record = {
        "format_version": 1,
        "arm": arm,
        "seed": seed,
        "mode": mode,
        "status": "completed",
        "pipeline_validation_only": mode == "smoke",
        "scientific_reuse_forbidden": mode == "smoke",
        "test_evaluated": False,
        "best_epoch": best_epoch,
        "final_epoch": epochs,
        "best_checkpoint_restored": True,
        "source": source,
        "frozen_config": {key: value for key, value in frozen.items() if key != "config"},
        "environment_signature": environment_signature(),
        "initial_head": {
            "path": str(Path(initial_head_path).resolve()),
            "sha256": sha256_file(initial_head_path),
            "parameter_sha256": initial_head_sha256,
        },
        "caches": {
            "train": _cache_provenance(data.train.cache),
            "validation": _cache_provenance(data.validation.cache),
        },
        "metrics": {"selected": best_metrics, "final": final_metrics},
        "training_provenance": training_provenance,
        "restart": restart,
        "timings": {
            "total_execution_seconds": time.perf_counter() - process_started,
            "run_seconds_including_reload": time.perf_counter() - run_started,
            "epochs": epoch_timings,
            "parity_seconds": parity["seconds"] if parity else None,
            "checkpoint_reload_seconds": reload_seconds,
            "first_epoch_seconds": epoch_timings[0]["seconds"],
            "first_epoch_training_seconds": epoch_timings[0]["training_seconds"],
            "first_epoch_validation_seconds": epoch_timings[0]["validation_seconds"],
        },
        "peak_cuda_memory_bytes": max(
            prior_peak_cuda_memory_bytes, int(torch.cuda.max_memory_allocated(device))
        ),
        "compute_device": torch.cuda.get_device_name(device),
        "completed_at": _utcnow(),
    }
    write_json_atomic(run_path / "run.json", run_record)
    if deadline_check is not None:
        deadline_check()
    return run_path, run_record
