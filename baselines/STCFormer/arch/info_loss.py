"""Within-patch mutual information between spatial tokens and cluster labels."""

import torch


def patch_cluster_info_loss(assignments: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """mean_{b,p} [mean_s H(R[b,p,s,:]) - H(mean_s R[b,p,s,:])].

    N denotes spatial patches, not raw stations if spatial_patch_len > 1.
    Marginals are independent per sample/time patch; there is no adjacent-time
    joint. The encoder sums these per-layer means across layers.
    The caller applies cluster_loss_weight once.
    """
    if assignments.ndim != 4 or any(size == 0 for size in assignments.shape):
        raise ValueError("assignments must have nonempty shape [B, T, N, K]")
    probabilities = assignments.float()
    conditional_entropy = -(probabilities * probabilities.clamp_min(eps).log()).sum(-1).mean(-1)
    marginal = probabilities.mean(dim=-2)
    marginal_entropy = -(marginal * marginal.clamp_min(eps).log()).sum(-1)
    return (conditional_entropy - marginal_entropy).mean()


def temporal_cluster_info_loss(assignments: torch.Tensor, mi_weight=None, alpha=None,
                               eps: float = 1e-8) -> torch.Tensor:
    """Compatibility alias; legacy mi_weight/alpha no longer change the loss."""
    return patch_cluster_info_loss(assignments, eps=eps)
