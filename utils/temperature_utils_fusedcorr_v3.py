from typing import Tuple

import torch
import torch.nn.functional as F


def inverse_softplus(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    x = torch.clamp(x, min=eps)
    return torch.log(torch.expm1(x) + eps)


def temp_activation(temp_raw: torch.Tensor, temp_min: float = 0.0) -> torch.Tensor:
    return F.softplus(temp_raw) + float(temp_min)


def emissivity_activation(eps_raw: torch.Tensor, eps_min: float = 1e-4, eps_max: float = 0.9999) -> torch.Tensor:
    eps01 = torch.sigmoid(eps_raw)
    return eps01 * (float(eps_max) - float(eps_min)) + float(eps_min)


def compute_thermal_scale(
    temperature: torch.Tensor,
    emissivity: torch.Tensor,
    temp_ref: float = 1.0,
    temp_power: float = 1.0,
    temp_scale: float = 1.0,
    clamp_min: float = 1e-6,
) -> torch.Tensor:
    t = torch.clamp(temperature / float(temp_ref), min=clamp_min)
    return emissivity * float(temp_scale) * (t ** float(temp_power))


@torch.no_grad()
def sampled_knn_indices(xyz: torch.Tensor, sample_size: int = 2048, k: int = 8) -> Tuple[torch.Tensor, torch.Tensor]:
    n = xyz.shape[0]
    if n <= 1:
        return (
            torch.empty(0, device=xyz.device, dtype=torch.long),
            torch.empty(0, device=xyz.device, dtype=torch.long),
        )

    m = min(int(sample_size), n)
    sample_idx = torch.randperm(n, device=xyz.device)[:m]
    xyz_s = xyz[sample_idx].detach()

    dist = torch.cdist(xyz_s, xyz_s, p=2)
    dist.fill_diagonal_(float("inf"))

    kk = min(int(k), max(m - 1, 1))
    _, knn_idx = torch.topk(dist, k=kk, largest=False, dim=1)
    return sample_idx, knn_idx


def sampled_knn_smoothness(
    xyz: torch.Tensor,
    value: torch.Tensor,
    sample_size: int = 2048,
    k: int = 8,
    sigma: float = 0.1,
    robust: bool = True,
) -> torch.Tensor:
    if value.dim() == 1:
        value = value.unsqueeze(-1)
    elif not (value.dim() == 2 and value.shape[1] == 1):
        raise ValueError(f"value must have shape (N,) or (N,1), got {tuple(value.shape)}")

    n = xyz.shape[0]
    if n <= 2:
        return torch.zeros((), device=xyz.device, dtype=value.dtype)

    sample_idx, knn_idx = sampled_knn_indices(xyz, sample_size=sample_size, k=k)
    if sample_idx.numel() == 0:
        return torch.zeros((), device=xyz.device, dtype=value.dtype)

    xyz_s = xyz[sample_idx].detach()
    v = value[sample_idx]
    dist = torch.cdist(xyz_s, xyz_s, p=2)
    dist.fill_diagonal_(float("inf"))

    neighbor_v = v[knn_idx]
    v_center = v.unsqueeze(1)
    diff = v_center - neighbor_v
    diff = diff.abs() if robust else diff.pow(2)

    if sigma and sigma > 0:
        neighbor_d = dist.gather(1, knn_idx)
        w = torch.exp(-neighbor_d / float(sigma)).unsqueeze(-1)
        diff = diff * w

    return diff.mean()
