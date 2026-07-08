import os
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.system_utils import searchForMaxIteration


def apply_spatial_gain_bias(image: torch.Tensor, gain_map: torch.Tensor, bias_map: torch.Tensor, clamp: bool = True) -> torch.Tensor:
    if gain_map.dim() == 4:
        gain_map = gain_map.squeeze(0)
    if bias_map.dim() == 4:
        bias_map = bias_map.squeeze(0)
    if gain_map.dim() == 2:
        gain_map = gain_map.unsqueeze(0)
    if bias_map.dim() == 2:
        bias_map = bias_map.unsqueeze(0)
    out = image * gain_map + bias_map
    return out.clamp(0.0, 1.0) if clamp else out


class ContentAwareLowFreqGBField(nn.Module):
    """
    Content-aware low-frequency gain/bias field.
    Input: low-resolution pooled image + xy grid + optional fid channel.
    Output: low-resolution bounded gain/bias maps, then bilinear upsampled to full resolution.
    Designed to be zero-initialized so training starts exactly from identity mapping.
    """
    def __init__(self, res: int = 8, hidden: int = 16, delta_g: float = 0.08, delta_b: float = 0.05,
                 use_fid: bool = True, constrain: bool = True):
        super().__init__()
        self.res = int(res)
        self.hidden = int(hidden)
        self.delta_g = float(delta_g)
        self.delta_b = float(delta_b)
        self.use_fid = bool(use_fid)
        self.constrain = bool(constrain)

        in_ch = 3 + 2 + (1 if self.use_fid else 0)
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, hidden, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, hidden, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, 2, 1),
        )
        # Zero init final layer => exact identity at startup.
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

        self.optimizer = None
        self._lr = None

    def _fid_channel(self, fid: torch.Tensor, dtype, device) -> torch.Tensor:
        t = fid.float().reshape(1)
        if torch.all((t >= 0) & (t <= 1)):
            t = 2.0 * t - 1.0
        else:
            t = torch.tanh(t)
        return t.to(device=device, dtype=dtype).view(1, 1, 1, 1).expand(1, 1, self.res, self.res)

    def _grid(self, dtype, device) -> torch.Tensor:
        ys = torch.linspace(-1.0, 1.0, self.res, device=device, dtype=dtype)
        xs = torch.linspace(-1.0, 1.0, self.res, device=device, dtype=dtype)
        yy, xx = torch.meshgrid(ys, xs, indexing='ij')
        return torch.stack([xx, yy], dim=0).unsqueeze(0)

    def forward(self, image: torch.Tensor, fid: torch.Tensor, alpha: float = 1.0, return_lowres: bool = False):
        if image.dim() == 3:
            x = image.unsqueeze(0)
        else:
            x = image
        dtype = x.dtype
        device = x.device

        img_low = F.adaptive_avg_pool2d(x, (self.res, self.res))
        feats = [img_low, self._grid(dtype, device)]
        if self.use_fid:
            feats.append(self._fid_channel(fid, dtype, device))
        inp = torch.cat(feats, dim=1)
        raw = self.net(inp)
        raw_g, raw_b = raw[:, :1], raw[:, 1:2]

        alpha = float(alpha)
        if self.constrain:
            g_low = 1.0 + alpha * self.delta_g * torch.tanh(raw_g)
            b_low = alpha * self.delta_b * torch.tanh(raw_b)
        else:
            g_low = 1.0 + alpha * raw_g
            b_low = alpha * raw_b

        if image.dim() == 3:
            H, W = image.shape[-2], image.shape[-1]
        else:
            H, W = x.shape[-2], x.shape[-1]
        if (H, W) != (self.res, self.res):
            g_map = F.interpolate(g_low, size=(H, W), mode='bilinear', align_corners=False)
            b_map = F.interpolate(b_low, size=(H, W), mode='bilinear', align_corners=False)
        else:
            g_map, b_map = g_low, b_low

        if image.dim() == 3:
            g_map = g_map.squeeze(0)
            b_map = b_map.squeeze(0)
        if return_lowres:
            return g_map, b_map, g_low, b_low
        return g_map, b_map

    def regularization(self, g_low: torch.Tensor, b_low: torch.Tensor, coeff_l2: bool = True):
        Lg = (g_low - 1.0).pow(2).mean()
        Lb = b_low.pow(2).mean()
        if g_low.shape[-1] > 1 and g_low.shape[-2] > 1:
            tv_g = (g_low[..., 1:, :] - g_low[..., :-1, :]).abs().mean() + (g_low[..., :, 1:] - g_low[..., :, :-1]).abs().mean()
            tv_b = (b_low[..., 1:, :] - b_low[..., :-1, :]).abs().mean() + (b_low[..., :, 1:] - b_low[..., :, :-1]).abs().mean()
            Ltv = tv_g + tv_b
        else:
            Ltv = torch.zeros_like(Lg)
        if coeff_l2:
            Lcoeff = torch.zeros_like(Lg)
            for p in self.net.parameters():
                Lcoeff = Lcoeff + p.pow(2).mean()
        else:
            Lcoeff = torch.zeros_like(Lg)
        return Lg, Lb, Ltv, Lcoeff

    def train_setting(self, training_args):
        base_lr = float(getattr(training_args, 'fused_lf_lr', -1.0))
        if base_lr <= 0:
            base_lr = float(getattr(training_args, 'feature_lr', 0.0025))
        self._lr = base_lr
        self.optimizer = torch.optim.Adam([
            {'params': self.net.parameters(), 'lr': base_lr, 'name': 'fusedcorr_lf'}
        ], lr=0.0, eps=1e-15)

    def update_learning_rate(self, iteration: int):
        if self.optimizer is None:
            return None
        for group in self.optimizer.param_groups:
            group['lr'] = self._lr
        return self._lr

    def save_weights(self, model_path: str, iteration: int):
        out_dir = os.path.join(model_path, 'FusedCorrLF/iteration_{}'.format(iteration))
        os.makedirs(out_dir, exist_ok=True)
        torch.save({
            'state_dict': self.state_dict(),
            'res': self.res,
            'hidden': self.hidden,
            'delta_g': self.delta_g,
            'delta_b': self.delta_b,
            'use_fid': self.use_fid,
            'constrain': self.constrain,
        }, os.path.join(out_dir, 'FusedCorrLF.pth'))

    def load_weights(self, model_path: str, iteration: int = -1):
        if iteration == -1:
            loaded_iter = searchForMaxIteration(os.path.join(model_path, 'FusedCorrLF'))
        else:
            loaded_iter = iteration
        state = torch.load(os.path.join(model_path, 'FusedCorrLF', 'iteration_{}'.format(loaded_iter), 'FusedCorrLF.pth'))
        sd = state['state_dict'] if 'state_dict' in state else state
        self.load_state_dict(sd, strict=False)
