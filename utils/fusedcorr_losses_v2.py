from typing import Tuple

import torch
import torch.nn.functional as F


def _odd(k: int) -> int:
    k = int(k)
    return k if k % 2 == 1 else k + 1


def blur_image(image: torch.Tensor, kernel_size: int = 5) -> torch.Tensor:
    kernel_size = max(1, _odd(kernel_size))
    if kernel_size == 1:
        return image
    if image.dim() == 3:
        x = image.unsqueeze(0)
    else:
        x = image
    c = x.shape[1]
    weight = torch.ones((c, 1, kernel_size, kernel_size), device=x.device, dtype=x.dtype)
    weight = weight / float(kernel_size * kernel_size)
    y = F.conv2d(x, weight, stride=1, padding=kernel_size // 2, groups=c)
    return y.squeeze(0) if image.dim() == 3 else y


def gradient_magnitude(image: torch.Tensor) -> torch.Tensor:
    if image.dim() == 3:
        x = image.unsqueeze(0)
    else:
        x = image
    gray = x.mean(dim=1, keepdim=True)
    sobel_x = torch.tensor([[[[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]]], device=gray.device, dtype=gray.dtype)
    sobel_y = torch.tensor([[[[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]]], device=gray.device, dtype=gray.dtype)
    gx = F.conv2d(gray, sobel_x, padding=1)
    gy = F.conv2d(gray, sobel_y, padding=1)
    g = torch.sqrt(gx.pow(2) + gy.pow(2) + 1e-12)
    return g.squeeze(0) if image.dim() == 3 else g


def compute_edge_mask(image: torch.Tensor, floor: float = 0.05, gain: float = 6.0, blur_kernel: int = 3, detach_input: bool = True) -> torch.Tensor:
    x = image.detach() if detach_input else image
    g = gradient_magnitude(x)
    if g.dim() == 4:
        g = g.squeeze(0)
    if blur_kernel > 1:
        g = blur_image(g, kernel_size=blur_kernel)
    g = g / (g.mean().detach() + 1e-6)
    mask = 1.0 - torch.exp(-float(gain) * g)
    return mask.clamp(float(floor), 1.0)


def gradient_l1_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return (gradient_magnitude(pred) - gradient_magnitude(target)).abs().mean()


def lowpass_energy(residual: torch.Tensor, kernel_size: int = 9) -> torch.Tensor:
    lp = blur_image(residual, kernel_size=kernel_size)
    return lp.abs().mean()


def highpass_energy(field: torch.Tensor, kernel_size: int = 5) -> torch.Tensor:
    hp = field - blur_image(field, kernel_size=kernel_size)
    return hp.abs().mean()
