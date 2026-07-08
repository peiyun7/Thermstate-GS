from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn.functional as F


def _subsample(
    xyz: torch.Tensor,
    *tensors: torch.Tensor,
    sample_size: int,
):
    n = xyz.shape[0]
    if n <= sample_size:
        return (xyz, *tensors)

    idx = torch.randperm(n, device=xyz.device)[:sample_size]
    sampled = [xyz[idx]]
    for t in tensors:
        sampled.append(t[idx])
    return tuple(sampled)


def _pairwise_knn_indices(xyz: torch.Tensor, knn_k: int):
    """
    Build KNN graph without autograd.
    This graph is only used to define local neighborhoods / weights,
    and should NOT backprop through xyz.
    """
    with torch.no_grad():
        xyz_detached = xyz.detach()
        dist = torch.cdist(xyz_detached, xyz_detached, p=2)
        diag_mask = torch.eye(dist.size(0), device=dist.device, dtype=torch.bool)
        dist = dist.masked_fill(diag_mask, float("inf"))
        knn_dist, knn_idx = torch.topk(dist, k=knn_k, dim=-1, largest=False, sorted=False)
    return knn_idx, knn_dist


def temperature_smoothness_loss(
    xyz: torch.Tensor,
    temperature: torch.Tensor,
    sample_size: int = 4096,
    knn_k: int = 8,
) -> torch.Tensor:
    """
    Encourage the temperature field to remain spatially smooth.
    This replaces the need for a view-consistency loss in the first stage,
    because the current temperature branch is already xyz-based and view-independent.

    Args:
        xyz: [N, 3]
        temperature: [N, 1]

    Returns:
        scalar loss
    """
    assert xyz.dim() == 2 and xyz.size(-1) == 3
    assert temperature.dim() == 2 and temperature.size(-1) == 1 and temperature.size(0) == xyz.size(0)

    xyz_s, temp_s = _subsample(xyz, temperature, sample_size=sample_size)
    k_eff = min(knn_k, max(xyz_s.size(0) - 1, 1))
    knn_idx, knn_dist = _pairwise_knn_indices(xyz_s, knn_k=k_eff)

    neigh_temp = temp_s[knn_idx]                    # [N, K, 1]
    center_temp = temp_s.unsqueeze(1)               # [N, 1, 1]

    sigma = knn_dist.median().clamp_min(1e-6)
    weights = torch.exp(-knn_dist / sigma).unsqueeze(-1)  # [N, K, 1]

    loss = (weights * (center_temp - neigh_temp).abs()).sum() / weights.sum().clamp_min(1e-6)
    return loss


def emissivity_spatial_tv_loss(
    xyz: torch.Tensor,
    emissivity: torch.Tensor,
    guidance: Optional[torch.Tensor] = None,
    sample_size: int = 4096,
    knn_k: int = 8,
    guidance_gamma: float = 5.0,
) -> torch.Tensor:
    """
    Edge-aware TV on emissivity.
    If guidance is provided, emissivity smoothing becomes weaker across strong guidance changes.

    Args:
        xyz: [N, 3]
        emissivity: [N, 1]
        guidance: optional [N, C] anchor guidance signal (e.g. coarse rendered thermal feature)

    Returns:
        scalar loss
    """
    assert xyz.dim() == 2 and xyz.size(-1) == 3
    assert emissivity.dim() == 2 and emissivity.size(-1) == 1 and emissivity.size(0) == xyz.size(0)

    if guidance is not None:
        xyz_s, eps_s, guide_s = _subsample(xyz, emissivity, guidance, sample_size=sample_size)
    else:
        xyz_s, eps_s = _subsample(xyz, emissivity, sample_size=sample_size)
        guide_s = None

    k_eff = min(knn_k, max(xyz_s.size(0) - 1, 1))
    knn_idx, knn_dist = _pairwise_knn_indices(xyz_s, knn_k=k_eff)

    neigh_eps = eps_s[knn_idx]                      # [N, K, 1]
    center_eps = eps_s.unsqueeze(1)                 # [N, 1, 1]

    sigma = knn_dist.median().clamp_min(1e-6)
    spatial_w = torch.exp(-knn_dist / sigma).unsqueeze(-1)

    if guide_s is not None:
        neigh_guide = guide_s[knn_idx]              # [N, K, C]
        center_guide = guide_s.unsqueeze(1)         # [N, 1, C]
        guide_diff = torch.norm(center_guide - neigh_guide, dim=-1, keepdim=True)
        guide_w = torch.exp(-guidance_gamma * guide_diff)
        weights = spatial_w * guide_w
    else:
        weights = spatial_w

    loss = (weights * (center_eps - neigh_eps).abs()).sum() / weights.sum().clamp_min(1e-6)
    return loss


def prototype_commitment_loss(
    emissivity: torch.Tensor,
    proto_weights: torch.Tensor,
    proto_values: torch.Tensor,
) -> torch.Tensor:
    """
    Reconstruction consistency for ε = A * E.
    """
    recon = proto_weights @ proto_values
    return F.mse_loss(emissivity, recon)


def prototype_entropy_loss(
    proto_weights: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """
    Low-weight entropy regularization.
    Use a small positive coefficient to encourage slightly crisper prototype assignment.
    """
    entropy = -(proto_weights * (proto_weights.clamp_min(eps).log())).sum(dim=-1).mean()
    return entropy


def thermo_factorization_regularizers(
    xyz: torch.Tensor,
    temperature: torch.Tensor,
    emissivity: torch.Tensor,
    proto_weights: torch.Tensor,
    proto_values: torch.Tensor,
    guidance: Optional[torch.Tensor] = None,
    lambda_temp_smooth: float = 1e-3,
    lambda_eps_tv: float = 1e-3,
    lambda_proto_commit: float = 1e-3,
    lambda_proto_entropy: float = 1e-4,
    sample_size: int = 4096,
    knn_k: int = 8,
    guidance_gamma: float = 5.0,
) -> Dict[str, torch.Tensor]:
    """
    Convenience wrapper that returns all regularization terms.
    """
    l_temp = temperature_smoothness_loss(
        xyz=xyz,
        temperature=temperature,
        sample_size=sample_size,
        knn_k=knn_k,
    )
    l_eps = emissivity_spatial_tv_loss(
        xyz=xyz,
        emissivity=emissivity,
        guidance=guidance,
        sample_size=sample_size,
        knn_k=knn_k,
        guidance_gamma=guidance_gamma,
    )
    l_commit = prototype_commitment_loss(
        emissivity=emissivity,
        proto_weights=proto_weights,
        proto_values=proto_values,
    )
    l_entropy = prototype_entropy_loss(proto_weights)

    l_total = (
        lambda_temp_smooth * l_temp
        + lambda_eps_tv * l_eps
        + lambda_proto_commit * l_commit
        + lambda_proto_entropy * l_entropy
    )

    return {
        "loss_thermo_total": l_total,
        "loss_temp_smooth": l_temp,
        "loss_eps_tv": l_eps,
        "loss_proto_commit": l_commit,
        "loss_proto_entropy": l_entropy,
    }
