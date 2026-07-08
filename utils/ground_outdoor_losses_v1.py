from typing import Optional

import torch
import torch.nn.functional as F


def _odd(k: int) -> int:
    k = int(k)
    return k if k % 2 == 1 else k + 1


def _blur_gray(x: torch.Tensor, kernel_size: int = 9) -> torch.Tensor:
    kernel_size = max(1, _odd(kernel_size))
    if kernel_size == 1:
        return x
    if x.dim() == 2:
        x = x.unsqueeze(0).unsqueeze(0)
    elif x.dim() == 3:
        x = x.unsqueeze(0)
    c = x.shape[1]
    weight = torch.ones((c, 1, kernel_size, kernel_size), device=x.device, dtype=x.dtype)
    weight = weight / float(kernel_size * kernel_size)
    y = F.conv2d(x, weight, stride=1, padding=kernel_size // 2, groups=c)
    return y.squeeze(0)


def compute_near_footprint_loss(
    xyz: torch.Tensor,
    cam_center: torch.Tensor,
    radii: torch.Tensor,
    visibility_filter: torch.Tensor,
    near_power: float = 1.0,
    radius_thresh: float = 10.0,
    eps: float = 1e-6,
) -> torch.Tensor:
    if xyz.numel() == 0:
        return torch.zeros((), device=xyz.device, dtype=xyz.dtype)

    vis = visibility_filter
    if vis.dtype != torch.bool:
        vis = vis > 0
    vis = vis & torch.isfinite(radii) & (radii > 0)
    if vis.sum() == 0:
        return torch.zeros((), device=xyz.device, dtype=xyz.dtype)

    cam_center = cam_center.to(xyz.device, xyz.dtype).view(1, 3)
    d = torch.norm(xyz[vis] - cam_center, dim=-1)
    if near_power > 0:
        w = 1.0 / torch.clamp(d, min=eps).pow(float(near_power))
        w = w / (w.mean().detach() + 1e-6)
    else:
        w = torch.ones_like(d)

    excess = torch.relu(radii[vis].to(xyz.dtype) - float(radius_thresh))
    if excess.numel() == 0:
        return torch.zeros((), device=xyz.device, dtype=xyz.dtype)
    return (w * excess.pow(2)).mean()


def compute_bottom_haze_loss(
    pred: torch.Tensor,
    gt: torch.Tensor,
    blur_kernel: int = 9,
    start_ratio: float = 0.45,
    gamma: float = 2.0,
) -> torch.Tensor:
    if pred.dim() != 3 or gt.dim() != 3:
        raise ValueError(f"pred/gt must be (C,H,W), got {tuple(pred.shape)} and {tuple(gt.shape)}")

    pred_gray = pred.mean(dim=0, keepdim=True)
    gt_gray = gt.mean(dim=0, keepdim=True)
    pred_blur = _blur_gray(pred_gray, blur_kernel)
    gt_blur = _blur_gray(gt_gray, blur_kernel)
    residual_pos = torch.relu(pred_blur - gt_blur)

    H, W = pred.shape[-2], pred.shape[-1]
    y = torch.linspace(0.0, 1.0, H, device=pred.device, dtype=pred.dtype).view(1, H, 1)
    bottom = ((y - float(start_ratio)) / max(1e-6, 1.0 - float(start_ratio))).clamp(0.0, 1.0)
    bottom = bottom.pow(float(gamma)).expand(1, H, W)
    return (bottom * residual_pos).mean()
