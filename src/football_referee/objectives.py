from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch


JOINT_LABELS = ["No Offence", "Offence - No Card", "Offence - Yellow", "Offence - Red"]


def _validate_logits(offence_logits: torch.Tensor, sanction_logits: torch.Tensor) -> None:
    if not isinstance(offence_logits, torch.Tensor) or not isinstance(sanction_logits, torch.Tensor):
        raise TypeError("offence_logits and sanction_logits must be torch tensors")
    if offence_logits.ndim == 0 or offence_logits.shape[-1] != 2:
        raise ValueError("offence_logits must have shape [..., 2]")
    if sanction_logits.ndim == 0 or sanction_logits.shape[-1] != 3:
        raise ValueError("sanction_logits must have shape [..., 3]")
    if offence_logits.shape[:-1] != sanction_logits.shape[:-1]:
        raise ValueError("offence and sanction logits must have matching leading dimensions")
    if offence_logits.device != sanction_logits.device:
        raise ValueError("offence and sanction logits must be on the same device")
    if offence_logits.dtype != sanction_logits.dtype:
        raise ValueError("offence and sanction logits must have the same dtype")
    if not offence_logits.dtype.is_floating_point:
        raise TypeError("offence and sanction logits must have a floating-point dtype")


def _joint_log_probabilities(
    offence_logits: torch.Tensor,
    sanction_logits: torch.Tensor,
) -> torch.Tensor:
    _validate_logits(offence_logits, sanction_logits)
    offence = torch.log_softmax(offence_logits, dim=-1)
    sanction = torch.log_softmax(sanction_logits, dim=-1)
    return torch.cat(
        [offence[..., 0:1], offence[..., 1:2] + sanction],
        dim=-1,
    )


def joint_probabilities(
    offence_logits: torch.Tensor,
    sanction_logits: torch.Tensor,
) -> torch.Tensor:
    _validate_logits(offence_logits, sanction_logits)
    offence = torch.softmax(offence_logits, dim=-1)
    sanction = torch.softmax(sanction_logits, dim=-1)
    return torch.cat([offence[..., 0:1], offence[..., 1:2] * sanction], dim=-1)


def joint_probabilities_numpy(
    offence_logits: np.ndarray,
    sanction_logits: np.ndarray,
) -> np.ndarray:
    offence = np.asarray(offence_logits, dtype=np.float64)
    sanction = np.asarray(sanction_logits, dtype=np.float64)
    if offence.ndim == 0 or offence.shape[-1] != 2:
        raise ValueError("offence_logits must have shape [..., 2]")
    if sanction.ndim == 0 or sanction.shape[-1] != 3:
        raise ValueError("sanction_logits must have shape [..., 3]")
    if offence.shape[:-1] != sanction.shape[:-1]:
        raise ValueError("offence and sanction logits must have matching leading dimensions")

    offence = np.exp(offence - offence.max(axis=-1, keepdims=True))
    offence /= offence.sum(axis=-1, keepdims=True)
    sanction = np.exp(sanction - sanction.max(axis=-1, keepdims=True))
    sanction /= sanction.sum(axis=-1, keepdims=True)
    return np.concatenate([offence[..., 0:1], offence[..., 1:2] * sanction], axis=-1)


def _supervision_mask(
    supervision_mask,
    batch_shape: torch.Size,
    device: torch.device,
) -> torch.Tensor:
    if supervision_mask is None:
        return torch.ones(batch_shape, dtype=torch.bool, device=device)
    mask = torch.as_tensor(supervision_mask, device=device)
    if mask.shape != batch_shape:
        raise ValueError(f"supervision_mask must have shape {tuple(batch_shape)}")
    return mask.to(dtype=torch.bool)


def _sample_weights(sample_weights, losses: torch.Tensor) -> torch.Tensor | None:
    if sample_weights is None:
        return None
    weights = torch.as_tensor(sample_weights, dtype=losses.dtype, device=losses.device)
    if weights.shape != losses.shape:
        raise ValueError(f"sample_weights must have shape {tuple(losses.shape)}")
    if not torch.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("sample_weights must be finite and non-negative")
    return weights


def _masked_mean(
    losses: torch.Tensor,
    mask: torch.Tensor,
    sample_weights=None,
) -> torch.Tensor:
    weights = _sample_weights(sample_weights, losses)
    if not mask.any():
        return losses[mask].sum()
    if weights is None:
        return losses[mask].mean()
    supervised_weights = weights[mask]
    weight_sum = supervised_weights.sum()
    if weight_sum <= 0:
        raise ValueError("supervised sample_weights must have a positive sum")
    return (supervised_weights * losses[mask]).sum() / weight_sum


def _offence_component_mean(
    binary_losses: torch.Tensor,
    sanction_losses: torch.Tensor,
    mask: torch.Tensor,
    sample_weights=None,
) -> torch.Tensor:
    if binary_losses.shape != sanction_losses.shape:
        raise ValueError("binary and sanction losses must have matching shapes")
    weights = _sample_weights(sample_weights, binary_losses)
    if not mask.any():
        return (binary_losses[mask] + sanction_losses[mask]).sum()
    if weights is None:
        return (binary_losses[mask] + sanction_losses[mask]).mean()
    supervised_weights = weights[mask]
    weight_sum = supervised_weights.sum()
    if weight_sum <= 0:
        raise ValueError("supervised sample_weights must have a positive sum")
    weighted_losses = weights * binary_losses + sanction_losses
    return weighted_losses[mask].sum() / weight_sum


def _indices_to_mask(indices: torch.Tensor, batch_shape: torch.Size) -> torch.Tensor:
    if indices.dtype.is_floating_point or indices.dtype == torch.bool:
        raise TypeError("candidate-set indices must have an integer dtype")
    if indices.shape[:-1] != batch_shape:
        raise ValueError(
            "integer candidate_sets must have shape matching the logits' leading dimensions "
            "plus a final index dimension"
        )
    indices = indices.to(dtype=torch.long)
    if ((indices < -1) | (indices >= len(JOINT_LABELS))).any():
        raise ValueError("candidate-set indices must be in [0, 3], with -1 reserved for padding")
    joint_indices = torch.arange(len(JOINT_LABELS), device=indices.device)
    return (indices.unsqueeze(-1) == joint_indices).any(dim=-2)


def _flatten_candidate_rows(candidate_sets, batch_shape: torch.Size) -> list:
    if not batch_shape:
        return [candidate_sets]
    if not isinstance(candidate_sets, Sequence) or isinstance(candidate_sets, (str, bytes)):
        raise TypeError("nested candidate_sets must be sequences matching the logits' batch shape")
    if len(candidate_sets) != batch_shape[0]:
        raise ValueError("candidate_sets does not match the logits' batch shape")
    rows = []
    for value in candidate_sets:
        rows.extend(_flatten_candidate_rows(value, batch_shape[1:]))
    return rows


def _nested_candidate_mask(candidate_sets, batch_shape: torch.Size, device: torch.device) -> torch.Tensor:
    rows = []
    for row in _flatten_candidate_rows(candidate_sets, batch_shape):
        if row is None:
            rows.append(torch.zeros(len(JOINT_LABELS), dtype=torch.bool, device=device))
            continue
        if np.isscalar(row) and not isinstance(row, (str, bytes)):
            row = [row]
        values = torch.as_tensor(row, device=device)
        if values.dtype == torch.bool:
            if values.shape != (len(JOINT_LABELS),):
                raise ValueError("boolean candidate sets must contain exactly four entries")
            rows.append(values)
        else:
            if values.ndim == 0:
                values = values.unsqueeze(0)
            if values.ndim != 1:
                raise ValueError("each candidate set must be a one-dimensional sequence of joint indices")
            rows.append(_indices_to_mask(values, torch.Size([])))
    mask = torch.stack(rows)
    return mask.reshape(*batch_shape, len(JOINT_LABELS))


def _candidate_mask(candidate_sets, log_probabilities: torch.Tensor) -> torch.Tensor:
    batch_shape = log_probabilities.shape[:-1]
    if isinstance(candidate_sets, torch.Tensor):
        values = candidate_sets.to(device=log_probabilities.device)
        if values.dtype == torch.bool:
            expected_shape = (*batch_shape, len(JOINT_LABELS))
            if values.shape != expected_shape:
                raise ValueError(f"boolean candidate_sets must have shape {expected_shape}")
            return values
        return _indices_to_mask(values, batch_shape)
    if isinstance(candidate_sets, np.ndarray):
        return _candidate_mask(torch.as_tensor(candidate_sets), log_probabilities)
    return _nested_candidate_mask(candidate_sets, batch_shape, log_probabilities.device)


def candidate_set_nll(
    offence_logits: torch.Tensor,
    sanction_logits: torch.Tensor,
    candidate_sets,
    supervision_mask=None,
    *,
    sample_weights=None,
) -> torch.Tensor:
    log_probabilities = _joint_log_probabilities(offence_logits, sanction_logits)
    candidates = _candidate_mask(candidate_sets, log_probabilities)
    nonempty = candidates.any(dim=-1)
    if supervision_mask is None:
        supervised = nonempty
    else:
        requested_mask = _supervision_mask(
            supervision_mask,
            log_probabilities.shape[:-1],
            log_probabilities.device,
        )
        if (requested_mask & ~nonempty).any():
            raise ValueError("every supervised row must contain at least one candidate joint label")
        supervised = requested_mask
    allowed_log_mass = torch.logsumexp(
        log_probabilities.masked_fill(~candidates, float("-inf")),
        dim=-1,
    )
    return _masked_mean(-allowed_log_mass, supervised, sample_weights)


def soft_target_cross_entropy(
    offence_logits: torch.Tensor,
    sanction_logits: torch.Tensor,
    targets: torch.Tensor,
    supervision_mask=None,
    *,
    sample_weights=None,
) -> torch.Tensor:
    log_probabilities = _joint_log_probabilities(offence_logits, sanction_logits)
    expected_shape = log_probabilities.shape
    targets = torch.as_tensor(targets, dtype=log_probabilities.dtype, device=log_probabilities.device)
    if targets.shape != expected_shape:
        raise ValueError(f"targets must have shape {tuple(expected_shape)}")
    supervised = _supervision_mask(supervision_mask, log_probabilities.shape[:-1], log_probabilities.device)
    if not torch.isfinite(targets).all() or (targets < 0).any():
        raise ValueError("soft targets must be finite and non-negative")
    if supervised.any():
        target_masses = targets[supervised].sum(dim=-1)
        if not torch.allclose(target_masses, torch.ones_like(target_masses), atol=1e-5, rtol=1e-5):
            raise ValueError("every supervised soft target must sum to one")
    return _masked_mean(-(targets * log_probabilities).sum(dim=-1), supervised, sample_weights)


def joint_cross_entropy(
    offence_logits: torch.Tensor,
    sanction_logits: torch.Tensor,
    labels: torch.Tensor,
    supervision_mask=None,
    *,
    sample_weights=None,
) -> torch.Tensor:
    log_probabilities = _joint_log_probabilities(offence_logits, sanction_logits)
    labels = torch.as_tensor(labels, device=log_probabilities.device)
    if labels.dtype.is_floating_point or labels.dtype == torch.bool:
        raise TypeError("hard labels must have an integer dtype")
    labels = labels.to(dtype=torch.long)
    if labels.shape != log_probabilities.shape[:-1]:
        raise ValueError(f"labels must have shape {tuple(log_probabilities.shape[:-1])}")
    supervised = _supervision_mask(supervision_mask, labels.shape, labels.device)
    if supervised.any() and ((labels[supervised] < 0) | (labels[supervised] >= len(JOINT_LABELS))).any():
        raise ValueError("supervised hard labels must be in [0, 3]")
    losses = -log_probabilities.gather(-1, labels.clamp(min=0, max=3).unsqueeze(-1)).squeeze(-1)
    return _masked_mean(losses, supervised, sample_weights)


def candidate_set_offence_component_nll(
    offence_logits: torch.Tensor,
    sanction_logits: torch.Tensor,
    candidate_sets,
    supervision_mask=None,
    *,
    sample_weights=None,
) -> torch.Tensor:
    log_probabilities = _joint_log_probabilities(offence_logits, sanction_logits)
    candidates = _candidate_mask(candidate_sets, log_probabilities)
    nonempty = candidates.any(dim=-1)
    if supervision_mask is None:
        supervised = nonempty
    else:
        requested_mask = _supervision_mask(
            supervision_mask,
            log_probabilities.shape[:-1],
            log_probabilities.device,
        )
        if (requested_mask & ~nonempty).any():
            raise ValueError("every supervised row must contain at least one candidate joint label")
        supervised = requested_mask
    no_offence = candidates[..., 0]
    offence_candidates = candidates[..., 1:]
    has_offence = offence_candidates.any(dim=-1)
    if (supervised & no_offence & has_offence).any():
        raise ValueError(
            "offence-component candidate NLL supports only {No Offence} or offence-only candidate sets"
        )
    offence_log = torch.log_softmax(offence_logits, dim=-1)
    sanction_log = torch.log_softmax(sanction_logits, dim=-1)
    no_offence_rows = supervised & no_offence
    offence_rows = supervised & has_offence
    binary_losses = torch.where(no_offence_rows, -offence_log[..., 0], -offence_log[..., 1])
    safe_candidates = torch.where(
        offence_rows.unsqueeze(-1),
        offence_candidates,
        torch.ones_like(offence_candidates),
    )
    allowed_sanction_log_mass = torch.logsumexp(
        sanction_log.masked_fill(~safe_candidates, float("-inf")),
        dim=-1,
    )
    sanction_losses = torch.where(
        offence_rows,
        -allowed_sanction_log_mass,
        torch.zeros_like(allowed_sanction_log_mass),
    )
    return _offence_component_mean(binary_losses, sanction_losses, supervised, sample_weights)


def soft_target_offence_component_cross_entropy(
    offence_logits: torch.Tensor,
    sanction_logits: torch.Tensor,
    targets: torch.Tensor,
    supervision_mask=None,
    *,
    sample_weights=None,
) -> torch.Tensor:
    log_probabilities = _joint_log_probabilities(offence_logits, sanction_logits)
    expected_shape = log_probabilities.shape
    targets = torch.as_tensor(targets, dtype=log_probabilities.dtype, device=log_probabilities.device)
    if targets.shape != expected_shape:
        raise ValueError(f"targets must have shape {tuple(expected_shape)}")
    supervised = _supervision_mask(supervision_mask, log_probabilities.shape[:-1], log_probabilities.device)
    if not torch.isfinite(targets).all() or (targets < 0).any():
        raise ValueError("soft targets must be finite and non-negative")
    if supervised.any():
        target_masses = targets[supervised].sum(dim=-1)
        if not torch.allclose(target_masses, torch.ones_like(target_masses), atol=1e-5, rtol=1e-5):
            raise ValueError("every supervised soft target must sum to one")
    offence_log = torch.log_softmax(offence_logits, dim=-1)
    sanction_log = torch.log_softmax(sanction_logits, dim=-1)
    binary_losses = -(
        targets[..., 0] * offence_log[..., 0]
        + targets[..., 1:].sum(dim=-1) * offence_log[..., 1]
    )
    sanction_losses = -(targets[..., 1:] * sanction_log).sum(dim=-1)
    return _offence_component_mean(binary_losses, sanction_losses, supervised, sample_weights)


def joint_offence_component_cross_entropy(
    offence_logits: torch.Tensor,
    sanction_logits: torch.Tensor,
    labels: torch.Tensor,
    supervision_mask=None,
    *,
    sample_weights=None,
) -> torch.Tensor:
    log_probabilities = _joint_log_probabilities(offence_logits, sanction_logits)
    labels = torch.as_tensor(labels, device=log_probabilities.device)
    if labels.dtype.is_floating_point or labels.dtype == torch.bool:
        raise TypeError("hard labels must have an integer dtype")
    labels = labels.to(dtype=torch.long)
    if labels.shape != log_probabilities.shape[:-1]:
        raise ValueError(f"labels must have shape {tuple(log_probabilities.shape[:-1])}")
    supervised = _supervision_mask(supervision_mask, labels.shape, labels.device)
    if supervised.any() and ((labels[supervised] < 0) | (labels[supervised] >= len(JOINT_LABELS))).any():
        raise ValueError("supervised hard labels must be in [0, 3]")
    offence_log = torch.log_softmax(offence_logits, dim=-1)
    sanction_log = torch.log_softmax(sanction_logits, dim=-1)
    no_offence = labels == 0
    binary_losses = torch.where(no_offence, -offence_log[..., 0], -offence_log[..., 1])
    selected_sanction = sanction_log.gather(
        -1,
        (labels - 1).clamp(min=0, max=2).unsqueeze(-1),
    ).squeeze(-1)
    sanction_losses = torch.where(no_offence, torch.zeros_like(selected_sanction), -selected_sanction)
    return _offence_component_mean(binary_losses, sanction_losses, supervised, sample_weights)
