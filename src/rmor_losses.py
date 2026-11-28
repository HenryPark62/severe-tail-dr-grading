"""Losses and diagnostics for ordinal multi-resolution training."""

from __future__ import annotations

from itertools import combinations
from typing import Iterable

import torch
import torch.nn.functional as F
from torch import Tensor


APTOS_TRAIN_COUNTS = (1434, 300, 808, 154, 234)


def aptos_class_counts(device: torch.device) -> Tensor:
    """Return APTOS train-set class counts as a tensor."""

    return torch.tensor(APTOS_TRAIN_COUNTS, dtype=torch.float32, device=device)


def inverse_frequency_weights(class_counts: Tensor) -> Tensor:
    """Return inverse-frequency class weights normalized to mean one."""

    weights = class_counts.sum() / class_counts.clamp_min(1.0)
    return weights / weights.mean().clamp_min(1e-8)


def effective_number_weights(class_counts: Tensor, beta: float = 0.999) -> Tensor:
    """Return class-balanced weights from effective sample numbers."""

    weights = (1.0 - beta) / (1.0 - beta ** class_counts.clamp_min(1.0))
    return weights / weights.mean().clamp_min(1e-8)


def ordinal_error_tails(logits: Tensor, targets: Tensor) -> Tensor:
    """Return T_{i,d}=P(|C-y_i|>=d) for d=1..K-1.

    Args:
        logits: Tensor of shape ``[batch, num_classes]``.
        targets: Integer labels of shape ``[batch]``.

    Returns:
        Tensor of shape ``[batch, num_classes - 1]``.
    """

    if logits.ndim != 2:
        raise ValueError("logits must have shape [batch, num_classes]")
    if targets.ndim != 1:
        raise ValueError("targets must have shape [batch]")
    if logits.shape[0] != targets.shape[0]:
        raise ValueError("logits and targets must have the same batch size")

    probs = logits.softmax(dim=1)
    num_classes = logits.shape[1]
    classes = torch.arange(num_classes, device=logits.device)
    distances = (classes.unsqueeze(0) - targets.unsqueeze(1)).abs()
    thresholds = torch.arange(1, num_classes, device=logits.device)
    tail_mask = distances.unsqueeze(-1) >= thresholds
    return (probs.unsqueeze(-1) * tail_mask).sum(dim=1)


def batch_tail_risk(logits: Tensor, targets: Tensor) -> Tensor:
    """Return batch-level R_d = E[T_d] for d=1..K-1."""

    return ordinal_error_tails(logits, targets).mean(dim=0)


def paired_resolution_indices(num_resolutions: int) -> list[tuple[int, int]]:
    """Return all ordered high/low resolution index pairs.

    The caller should pass logits ordered from low to high resolution.
    Returned pairs use ``(high_index, low_index)``.
    """

    return [(high, low) for low, high in combinations(range(num_resolutions), 2)]


def rmor_loss(
    logits_by_resolution: Iterable[Tensor],
    targets: Tensor,
    *,
    stop_gradient_reference: bool = True,
) -> Tensor:
    """One-sided RMOR tail-vector ordering loss.

    ``logits_by_resolution`` must be ordered from low to high resolution.
    """

    logits_list = list(logits_by_resolution)
    if len(logits_list) < 2:
        raise ValueError("RMOR needs at least two resolutions")

    risks = [batch_tail_risk(logits, targets) for logits in logits_list]
    penalties = []
    for high, low in paired_resolution_indices(len(risks)):
        low_ref = risks[low].detach() if stop_gradient_reference else risks[low]
        penalties.append(F.relu(risks[high] - low_ref).mean())
    return torch.stack(penalties).mean()


def samplewise_rmor_loss(
    logits_by_resolution: Iterable[Tensor],
    targets: Tensor,
    *,
    stop_gradient_reference: bool = True,
) -> Tensor:
    """Paired sample-level RMOR.

    This penalizes each paired view before batch averaging:
    ``mean_{i,d} [T_{i,d}^h - sg(T_{i,d}^l)]_+``.
    """

    logits_list = list(logits_by_resolution)
    if len(logits_list) < 2:
        raise ValueError("samplewise RMOR needs at least two resolutions")

    tails = [ordinal_error_tails(logits, targets) for logits in logits_list]
    penalties = []
    for high, low in paired_resolution_indices(len(tails)):
        low_ref = tails[low].detach() if stop_gradient_reference else tails[low]
        penalties.append(F.relu(tails[high] - low_ref).mean())
    return torch.stack(penalties).mean()


def weighted_samplewise_rmor_loss(
    logits_by_resolution: Iterable[Tensor],
    targets: Tensor,
    *,
    stop_gradient_reference: bool = True,
    severe_only: bool = False,
) -> Tensor:
    """Severity-weighted paired sample-level RMOR.

    Uses tail-threshold weights proportional to ``2d - 1``, normalized to mean
    one. With ``severe_only=True``, the ``d=1`` tail is ignored.
    """

    logits_list = list(logits_by_resolution)
    if len(logits_list) < 2:
        raise ValueError("weighted samplewise RMOR needs at least two resolutions")

    tails = [ordinal_error_tails(logits, targets) for logits in logits_list]
    num_tails = tails[0].shape[1]
    weights = 2 * torch.arange(1, num_tails + 1, device=tails[0].device) - 1
    weights = weights.float()
    if severe_only and num_tails > 1:
        weights = weights.clone()
        weights[0] = 0.0
    weights = weights / weights.mean().clamp_min(1e-8)

    penalties = []
    for high, low in paired_resolution_indices(len(tails)):
        low_ref = tails[low].detach() if stop_gradient_reference else tails[low]
        penalties.append((F.relu(tails[high] - low_ref) * weights).mean())
    return torch.stack(penalties).mean()


def class_balanced_rmor_loss(
    logits_by_resolution: Iterable[Tensor],
    targets: Tensor,
    *,
    stop_gradient_reference: bool = True,
) -> Tensor:
    """Class-balanced batch RMOR.

    Computes the RMOR hinge within each class present in the batch, then averages
    over classes so majority grades do not dominate the population tail risk.
    """

    logits_list = list(logits_by_resolution)
    if len(logits_list) < 2:
        raise ValueError("class-balanced RMOR needs at least two resolutions")

    tails = [ordinal_error_tails(logits, targets) for logits in logits_list]
    class_penalties = []
    for class_id in targets.unique(sorted=True):
        mask = targets == class_id
        if not mask.any():
            continue
        class_risks = [tail[mask].mean(dim=0) for tail in tails]
        pair_penalties = []
        for high, low in paired_resolution_indices(len(class_risks)):
            low_ref = (
                class_risks[low].detach()
                if stop_gradient_reference
                else class_risks[low]
            )
            pair_penalties.append(F.relu(class_risks[high] - low_ref).mean())
        class_penalties.append(torch.stack(pair_penalties).mean())
    if not class_penalties:
        return logits_list[0].sum() * 0.0
    return torch.stack(class_penalties).mean()


def mixed_resolution_ce(logits_by_resolution: Iterable[Tensor], targets: Tensor) -> Tensor:
    """Mean cross-entropy across resolution branches."""

    losses = [F.cross_entropy(logits, targets) for logits in logits_by_resolution]
    if not losses:
        raise ValueError("expected at least one resolution")
    return torch.stack(losses).mean()


def weighted_ce_loss(
    logits_by_resolution: Iterable[Tensor],
    targets: Tensor,
    class_counts: Tensor | None = None,
) -> Tensor:
    """Inverse-frequency weighted cross-entropy across resolution branches."""

    logits_list = list(logits_by_resolution)
    if not logits_list:
        raise ValueError("expected at least one resolution")
    counts = class_counts if class_counts is not None else aptos_class_counts(targets.device)
    weights = inverse_frequency_weights(counts.to(targets.device))
    losses = [F.cross_entropy(logits, targets, weight=weights) for logits in logits_list]
    return torch.stack(losses).mean()


def label_smoothing_ce_loss(
    logits_by_resolution: Iterable[Tensor],
    targets: Tensor,
    *,
    smoothing: float = 0.1,
) -> Tensor:
    """Label-smoothed CE across resolution branches."""

    losses = [
        F.cross_entropy(logits, targets, label_smoothing=smoothing)
        for logits in logits_by_resolution
    ]
    if not losses:
        raise ValueError("expected at least one resolution")
    return torch.stack(losses).mean()


def focal_ce_loss(
    logits_by_resolution: Iterable[Tensor],
    targets: Tensor,
    *,
    gamma: float = 2.0,
    class_counts: Tensor | None = None,
    effective_number: bool = False,
) -> Tensor:
    """Multi-class focal cross-entropy, optionally class weighted."""

    logits_list = list(logits_by_resolution)
    if not logits_list:
        raise ValueError("expected at least one resolution")
    weights = None
    if class_counts is not None:
        counts = class_counts.to(targets.device)
        weights = (
            effective_number_weights(counts)
            if effective_number
            else inverse_frequency_weights(counts)
        )
    losses = []
    for logits in logits_list:
        log_probs = F.log_softmax(logits, dim=1)
        probs = log_probs.exp()
        target_log_probs = log_probs.gather(1, targets[:, None]).squeeze(1)
        target_probs = probs.gather(1, targets[:, None]).squeeze(1)
        loss = -((1.0 - target_probs).clamp_min(1e-8) ** gamma) * target_log_probs
        if weights is not None:
            loss = loss * weights[targets]
        losses.append(loss.mean())
    return torch.stack(losses).mean()


def balanced_softmax_ce_loss(
    logits_by_resolution: Iterable[Tensor],
    targets: Tensor,
    class_counts: Tensor | None = None,
) -> Tensor:
    """Balanced Softmax CE using train-set class counts."""

    counts = class_counts if class_counts is not None else aptos_class_counts(targets.device)
    log_counts = counts.to(targets.device).clamp_min(1.0).log()
    losses = [F.cross_entropy(logits + log_counts, targets) for logits in logits_by_resolution]
    if not losses:
        raise ValueError("expected at least one resolution")
    return torch.stack(losses).mean()


def logit_adjusted_ce_loss(
    logits_by_resolution: Iterable[Tensor],
    targets: Tensor,
    *,
    tau: float = 1.0,
    class_counts: Tensor | None = None,
) -> Tensor:
    """Logit-adjusted CE using log class priors."""

    counts = class_counts if class_counts is not None else aptos_class_counts(targets.device)
    priors = counts.to(targets.device) / counts.sum().clamp_min(1.0)
    adjustment = tau * priors.clamp_min(1e-8).log()
    losses = [F.cross_entropy(logits + adjustment, targets) for logits in logits_by_resolution]
    if not losses:
        raise ValueError("expected at least one resolution")
    return torch.stack(losses).mean()


def poly1_ce_loss(
    logits_by_resolution: Iterable[Tensor],
    targets: Tensor,
    *,
    epsilon: float = 1.0,
) -> Tensor:
    """Poly-1 cross-entropy."""

    losses = []
    for logits in logits_by_resolution:
        ce = F.cross_entropy(logits, targets, reduction="none")
        pt = logits.softmax(dim=1).gather(1, targets[:, None]).squeeze(1)
        losses.append((ce + epsilon * (1.0 - pt)).mean())
    if not losses:
        raise ValueError("expected at least one resolution")
    return torch.stack(losses).mean()


def generalized_ce_loss(
    logits_by_resolution: Iterable[Tensor],
    targets: Tensor,
    *,
    q: float = 0.7,
) -> Tensor:
    """Generalized cross-entropy, a robust CE/MAE interpolation."""

    losses = []
    for logits in logits_by_resolution:
        pt = logits.softmax(dim=1).gather(1, targets[:, None]).squeeze(1)
        losses.append(((1.0 - pt.clamp_min(1e-8).pow(q)) / q).mean())
    if not losses:
        raise ValueError("expected at least one resolution")
    return torch.stack(losses).mean()


def symmetric_ce_loss(
    logits_by_resolution: Iterable[Tensor],
    targets: Tensor,
    *,
    alpha: float = 1.0,
    beta: float = 0.1,
) -> Tensor:
    """Symmetric CE with a clipped reverse-CE component."""

    losses = []
    for logits in logits_by_resolution:
        probs = logits.softmax(dim=1).clamp(1e-7, 1.0)
        ce = F.cross_entropy(logits, targets)
        one_hot = F.one_hot(targets, num_classes=logits.shape[1]).float()
        clipped_labels = one_hot.clamp_min(1e-4)
        rce = -(probs * clipped_labels.log()).sum(dim=1).mean()
        losses.append(alpha * ce + beta * rce)
    if not losses:
        raise ValueError("expected at least one resolution")
    return torch.stack(losses).mean()


def ordinal_mse_loss(logits_by_resolution: Iterable[Tensor], targets: Tensor) -> Tensor:
    """MSE between expected class index and ordinal target."""

    losses = []
    for logits in logits_by_resolution:
        classes = torch.arange(logits.shape[1], device=logits.device).float()
        expected_class = (logits.softmax(dim=1) * classes).sum(dim=1)
        losses.append(F.mse_loss(expected_class, targets.float()))
    if not losses:
        raise ValueError("expected at least one resolution")
    return torch.stack(losses).mean()


def cdw_ce_loss(
    logits_by_resolution: Iterable[Tensor],
    targets: Tensor,
    *,
    alpha: float = 1.0,
) -> Tensor:
    """Class-distance weighted negative log probability over wrong classes.

    This follows the spirit of CDW-CE: probability assigned to farther wrong
    classes receives larger ordinal-distance weight.
    """

    losses = []
    for logits in logits_by_resolution:
        probs = logits.softmax(dim=1).clamp(1e-7, 1.0 - 1e-7)
        num_classes = logits.shape[1]
        classes = torch.arange(num_classes, device=logits.device)
        distances = (classes.unsqueeze(0) - targets.unsqueeze(1)).abs().float()
        weights = distances.pow(alpha)
        losses.append(-(torch.log(1.0 - probs) * weights).sum(dim=1).mean())
    return torch.stack(losses).mean()


def corn_loss(
    logits_by_resolution: Iterable[Tensor],
    targets: Tensor,
    num_classes: int = 5,
) -> Tensor:
    """CORN conditional binary loss (Shi, Cao and Raschka, 2023), averaged over views.

    The first ``num_classes - 1`` outputs are the conditional logits of
    P(y > k | y > k - 1). Task k is trained only on samples with y >= k, and
    the loss is normalized by the total number of task examples.
    """

    losses = []
    for logits in logits_by_resolution:
        task_logits = logits[:, : num_classes - 1]
        total, count = task_logits.new_zeros(()), 0
        for task in range(num_classes - 1):
            mask = targets >= task
            if not mask.any():
                continue
            labels = (targets[mask] > task).float()
            total = total + F.binary_cross_entropy_with_logits(
                task_logits[mask, task], labels, reduction="sum"
            )
            count += int(mask.sum())
        losses.append(total / count)
    if not losses:
        raise ValueError("expected at least one resolution")
    return torch.stack(losses).mean()


def corn_class_log_probs(logits: Tensor, num_classes: int = 5) -> Tensor:
    """Log class probabilities implied by CORN conditional logits.

    P(y > k) is the cumulative product of the conditional probabilities, and
    P(y = k) = P(y > k - 1) - P(y > k). Softmax of the result returns these
    probabilities exactly, so the shared evaluation code can be reused.
    """

    survival = torch.sigmoid(logits[:, : num_classes - 1]).cumprod(dim=1)
    ones = survival.new_ones(survival.shape[0], 1)
    zeros = survival.new_zeros(survival.shape[0], 1)
    upper = torch.cat([ones, survival], dim=1)
    lower = torch.cat([survival, zeros], dim=1)
    return (upper - lower).clamp_min(1e-12).log()


def emd_ordinal_loss(logits_by_resolution: Iterable[Tensor], targets: Tensor) -> Tensor:
    """Mean Wasserstein-1 / expected ordinal distance to one-hot targets."""

    losses = [ordinal_error_tails(logits, targets).sum(dim=1).mean() for logits in logits_by_resolution]
    return torch.stack(losses).mean()


def ce_plus_emd_loss(
    logits_by_resolution: Iterable[Tensor],
    targets: Tensor,
    lambda_emd: float,
) -> Tensor:
    """Mixed CE plus single-resolution EMD/expected-distance ordinal penalty."""

    logits_list = list(logits_by_resolution)
    return mixed_resolution_ce(logits_list, targets) + lambda_emd * emd_ordinal_loss(
        logits_list,
        targets,
    )


def squared_emd_loss(logits_by_resolution: Iterable[Tensor], targets: Tensor) -> Tensor:
    """Squared CDF distance between predicted and one-hot ordinal distributions."""

    losses = []
    for logits in logits_by_resolution:
        probs = logits.softmax(dim=1)
        target = F.one_hot(targets, num_classes=logits.shape[1]).to(probs.dtype)
        cdf_difference = probs.cumsum(dim=1) - target.cumsum(dim=1)
        losses.append(cdf_difference.square().mean(dim=1).mean())
    if not losses:
        raise ValueError("expected at least one resolution")
    return torch.stack(losses).mean()


def ce_plus_squared_emd_loss(
    logits_by_resolution: Iterable[Tensor],
    targets: Tensor,
    lambda_emd: float,
) -> Tensor:
    """Cross-entropy plus the squared Earth mover's distance baseline."""

    logits_list = list(logits_by_resolution)
    return mixed_resolution_ce(logits_list, targets) + lambda_emd * squared_emd_loss(
        logits_list,
        targets,
    )


def qu_lite_loss(
    logits_by_resolution: Iterable[Tensor],
    targets: Tensor,
    *,
    margin: float = 0.0,
) -> Tensor:
    """Lightweight quasi-unimodal probability-shape penalty.

    This is an implementation-friendly QUL-style ablation: for each sample,
    probabilities should not increase as classes move away from the true class.
    """

    losses = []
    for logits in logits_by_resolution:
        probs = logits.softmax(dim=1)
        num_classes = probs.shape[1]
        penalties = []
        for class_id in range(num_classes):
            mask = targets == class_id
            if not mask.any():
                continue
            class_probs = probs[mask]
            for left in range(class_id - 1, -1, -1):
                penalties.append(
                    F.relu(margin + class_probs[:, left] - class_probs[:, left + 1]).mean()
                )
            for right in range(class_id + 1, num_classes):
                penalties.append(
                    F.relu(margin + class_probs[:, right] - class_probs[:, right - 1]).mean()
                )
        if penalties:
            losses.append(torch.stack(penalties).mean())
        else:
            losses.append(logits.sum() * 0.0)
    return torch.stack(losses).mean()


def rahman_scale_consistency_loss(
    logits_by_resolution: Iterable[Tensor],
    targets: Tensor,
    *,
    stop_gradient_reference: bool = False,
) -> Tensor:
    """Scalar CE scale-consistency baseline.

    Penalizes cases where high-resolution CE exceeds low-resolution CE.
    Logits must be ordered from low to high resolution.
    """

    logits_list = list(logits_by_resolution)
    ce = torch.stack([F.cross_entropy(logits, targets) for logits in logits_list])
    penalties = []
    for high, low in paired_resolution_indices(len(logits_list)):
        low_ref = ce[low].detach() if stop_gradient_reference else ce[low]
        penalties.append(F.relu(ce[high] - low_ref))
    return torch.stack(penalties).mean()


def expected_distance_ordering_loss(
    logits_by_resolution: Iterable[Tensor],
    targets: Tensor,
    *,
    stop_gradient_reference: bool = True,
) -> Tensor:
    """Scalar expected-distance ordering ablation.

    Uses E[D] = sum_d P(D >= d), then applies a high-vs-low hinge.
    """

    logits_list = list(logits_by_resolution)
    expected_distances = [
        ordinal_error_tails(logits, targets).sum(dim=1).mean() for logits in logits_list
    ]
    penalties = []
    for high, low in paired_resolution_indices(len(expected_distances)):
        low_ref = (
            expected_distances[low].detach()
            if stop_gradient_reference
            else expected_distances[low]
        )
        penalties.append(F.relu(expected_distances[high] - low_ref))
    return torch.stack(penalties).mean()


def edo_loss(
    logits_by_resolution: Iterable[Tensor],
    targets: Tensor,
    *,
    stop_gradient_reference: bool = True,
) -> Tensor:
    """Resolution-monotone expected ordinal distance ordering.

    This is the current pivot candidate. It is equivalent to
    :func:`expected_distance_ordering_loss` and kept as a clearer method name
    for paper-facing code.
    """

    return expected_distance_ordering_loss(
        logits_by_resolution,
        targets,
        stop_gradient_reference=stop_gradient_reference,
    )


def samplewise_expected_distance_ordering_loss(
    logits_by_resolution: Iterable[Tensor],
    targets: Tensor,
    *,
    stop_gradient_reference: bool = True,
) -> Tensor:
    """Imagewise hinge; distinct from the legacy batch-mean EDO objective."""
    logits_list = list(logits_by_resolution)
    if len(logits_list) < 2:
        raise ValueError("samplewise EDO needs at least two resolutions")
    distances = [ordinal_error_tails(logits, targets).sum(dim=1) for logits in logits_list]
    penalties = []
    for high, low in paired_resolution_indices(len(distances)):
        reference = distances[low].detach() if stop_gradient_reference else distances[low]
        penalties.append(F.relu(distances[high] - reference).mean())
    return torch.stack(penalties).mean()


def class_balanced_edo_loss(
    logits_by_resolution: Iterable[Tensor],
    targets: Tensor,
    *,
    stop_gradient_reference: bool = True,
) -> Tensor:
    """Class-balanced expected ordinal distance ordering.

    Applies the EDO hinge within each class present in the batch, then averages
    across classes to reduce domination by majority grades.
    """

    logits_list = list(logits_by_resolution)
    if len(logits_list) < 2:
        raise ValueError("class-balanced EDO needs at least two resolutions")

    tails = [ordinal_error_tails(logits, targets) for logits in logits_list]
    expected_distances = [tail.sum(dim=1) for tail in tails]
    class_penalties = []
    for class_id in targets.unique(sorted=True):
        mask = targets == class_id
        if not mask.any():
            continue
        class_expected = [distance[mask].mean() for distance in expected_distances]
        pair_penalties = []
        for high, low in paired_resolution_indices(len(class_expected)):
            low_ref = (
                class_expected[low].detach()
                if stop_gradient_reference
                else class_expected[low]
            )
            pair_penalties.append(F.relu(class_expected[high] - low_ref))
        class_penalties.append(torch.stack(pair_penalties).mean())
    if not class_penalties:
        return logits_list[0].sum() * 0.0
    return torch.stack(class_penalties).mean()


def high_resolution_severe_tail_loss(
    logits_by_resolution: Iterable[Tensor],
    targets: Tensor,
    *,
    threshold: int = 2,
    class_balanced: bool = False,
) -> Tensor:
    """Penalize severe-tail probability on the highest-resolution branch.

    This is a guardrail term for EDO. With ``class_balanced=True``, it averages
    the severe-tail probability within each class present in the batch before
    averaging across classes.
    """

    logits_list = list(logits_by_resolution)
    if not logits_list:
        raise ValueError("expected at least one resolution")
    tails = ordinal_error_tails(logits_list[-1], targets)
    if threshold < 1 or threshold > tails.shape[1]:
        raise ValueError("threshold must be in 1..num_classes-1")
    severe_tail = tails[:, threshold - 1]
    if not class_balanced:
        return severe_tail.mean()

    class_terms = []
    for class_id in targets.unique(sorted=True):
        mask = targets == class_id
        if mask.any():
            class_terms.append(severe_tail[mask].mean())
    if not class_terms:
        return logits_list[-1].sum() * 0.0
    return torch.stack(class_terms).mean()


def high_resolution_missed_referral_loss(
    logits_by_resolution: Iterable[Tensor],
    targets: Tensor,
    *,
    boundary: int = 2,
) -> Tensor:
    """Expected missed-referral cost on the highest-resolution branch.

    Returns the batch mean of ``1{y >= boundary} * P(C < boundary)``, the
    expected cost of ``A_yk = 1{y >= boundary, k < boundary}`` (advisor N2/N9).
    """

    logits_list = list(logits_by_resolution)
    if not logits_list:
        raise ValueError("expected at least one resolution")
    logits = logits_list[-1]
    if boundary < 1 or boundary >= logits.shape[1]:
        raise ValueError("boundary must be in 1..num_classes-1")
    below = logits.softmax(dim=1)[:, :boundary].sum(dim=1)
    return (below * (targets >= boundary)).mean()


def edo_total_loss(
    logits_by_resolution: Iterable[Tensor],
    targets: Tensor,
    lambda_edo: float,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Return mixed CE plus EDO and detached logging components."""

    logits_list = list(logits_by_resolution)
    ce = mixed_resolution_ce(logits_list, targets)
    edo = edo_loss(logits_list, targets, stop_gradient_reference=True)
    total = ce + lambda_edo * edo
    logs = {
        "loss_total": total.detach(),
        "loss_ce": ce.detach(),
        "loss_edo": edo.detach(),
    }
    return total, logs


def rmor_total_loss(
    logits_by_resolution: Iterable[Tensor],
    targets: Tensor,
    lambda_rmor: float,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Return total loss and detached logging components."""

    logits_list = list(logits_by_resolution)
    ce = mixed_resolution_ce(logits_list, targets)
    rmor = rmor_loss(logits_list, targets, stop_gradient_reference=True)
    total = ce + lambda_rmor * rmor
    logs = {
        "loss_total": total.detach(),
        "loss_ce": ce.detach(),
        "loss_rmor": rmor.detach(),
    }
    return total, logs


@torch.no_grad()
def tail_diagnostics(logits_by_resolution: Iterable[Tensor], targets: Tensor) -> dict[str, Tensor]:
    """Compute global tail diagnostics for each resolution."""

    logits_list = list(logits_by_resolution)
    risks = torch.stack([batch_tail_risk(logits, targets) for logits in logits_list])
    expected_abs = risks.sum(dim=1)
    weights = 2 * torch.arange(1, risks.shape[1] + 1, device=risks.device) - 1
    expected_sq = (risks * weights).sum(dim=1)
    severe_r2 = risks[:, 1] if risks.shape[1] > 1 else torch.zeros_like(expected_abs)

    return {
        "tail_risks": risks,
        "expected_abs_error_from_tails": expected_abs,
        "expected_sq_error_from_tails": expected_sq,
        "severe_tail_r2": severe_r2,
    }
