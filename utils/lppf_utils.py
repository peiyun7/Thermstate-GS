
import math
import os
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


class LPPFModel(nn.Module):
    """
    Latent Path Proxy Field (LPPF)

    Main idea:
        Learn a latent positive path proxy proxy(x, t) instead of hard-coding
        the path term to Euclidean distance only, while keeping a weak trend
        toward true camera-to-point distance.

    Formula:
        h         = MLP(FourierEncode([xyz_norm, fid]))
        kappa     = softplus(head_k(h))                    >= 0
        proxy     = softplus(head_p(h))                    >= 0
        bias      = bias_scale * tanh(head_b(h))           small residual
        log_drgb  = -kappa * proxy + bias
        d_rgb     = exp(clamp(log_drgb, -delta_clip, delta_clip))
    """

    def __init__(
        self,
        hidden_dim: int = 64,
        n_freqs: int = 6,
        delta_clip: float = 0.40,
        bias_scale: float = 0.10,
        lr_init: float = 1e-3,
        lr_final: float = 1e-4,
        lr_delay_mult: float = 1.0,
        max_steps: int = 30_000,
    ):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.n_freqs = int(n_freqs)
        self.delta_clip = float(delta_clip)
        self.bias_scale = float(bias_scale)
        self.lr_init = float(lr_init)
        self.lr_final = float(lr_final)
        self.lr_delay_mult = float(lr_delay_mult)
        self.max_steps = int(max_steps)

        base_dim = 3 + 1 + 1  # xyz_norm + fid + dist_true_n
        enc_dim = base_dim + base_dim * 2 * self.n_freqs

        self.backbone = nn.Sequential(
            nn.Linear(enc_dim, self.hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ReLU(inplace=True),
        )
        self.head_k = nn.Linear(self.hidden_dim, 1)
        self.head_p = nn.Linear(self.hidden_dim, 1)
        self.head_b = nn.Linear(self.hidden_dim, 1)

        # weak-start gates for stability
        self.kappa_gate = nn.Parameter(torch.tensor(-0.5))
        self.bias_gate = nn.Parameter(torch.tensor(-1.0))
        self.proxy_res_scale = 0.25

        self.optimizer = None

    @staticmethod
    def _as_column(x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 0:
            return x.view(1, 1)
        if x.ndim == 1:
            return x.view(-1, 1)
        return x

    @staticmethod
    def _safe_camera_center(viewpoint_cam, device, dtype) -> torch.Tensor:
        candidates = ["camera_center", "cam_center", "camera_center_world", "camera_position"]
        for name in candidates:
            if hasattr(viewpoint_cam, name):
                center = getattr(viewpoint_cam, name)
                if torch.is_tensor(center):
                    return center.to(device=device, dtype=dtype).reshape(-1)[:3]
        return torch.zeros(3, device=device, dtype=dtype)

    def _fourier_encode(self, x: torch.Tensor) -> torch.Tensor:
        feats = [x]
        for i in range(self.n_freqs):
            freq = (2.0 ** i) * math.pi
            feats.append(torch.sin(freq * x))
            feats.append(torch.cos(freq * x))
        return torch.cat(feats, dim=-1)

    def _build_features(self, xyz: torch.Tensor, fid: torch.Tensor, dist_true_n: torch.Tensor) -> torch.Tensor:
        device = xyz.device
        dtype = xyz.dtype
        xyz_scale = xyz.detach().abs().mean(dim=0, keepdim=True).clamp_min(1e-3)
        xyz_norm = xyz / xyz_scale

        fid = self._as_column(fid.to(device=device, dtype=dtype))
        if fid.shape[0] == 1:
            fid = fid.expand(xyz.shape[0], 1)
        elif fid.shape[0] != xyz.shape[0]:
            fid = fid[:1].expand(xyz.shape[0], 1)

        base = torch.cat([xyz_norm, fid, dist_true_n], dim=-1)
        return self._fourier_encode(base)

    def train_setting(self, opt):
        lr = float(getattr(opt, "lppf_lr", getattr(opt, "feature_lr", 1e-3)))
        self.lr_init = lr
        self.lr_final = float(getattr(opt, "lppf_lr_final", max(lr * 0.1, 1e-5)))
        self.lr_delay_mult = float(getattr(opt, "lppf_lr_delay_mult", 1.0))
        self.max_steps = int(getattr(opt, "iterations", self.max_steps))
        self.optimizer = torch.optim.Adam(self.parameters(), lr=self.lr_init)

    def update_learning_rate(self, iteration: int):
        if self.optimizer is None or self.max_steps <= 0:
            return None
        t = min(max(float(iteration) / float(self.max_steps), 0.0), 1.0)
        if self.lr_delay_mult != 1.0:
            delay_rate = self.lr_delay_mult + (1.0 - self.lr_delay_mult) * math.sin(0.5 * math.pi * t)
        else:
            delay_rate = 1.0
        lr = math.exp(math.log(self.lr_init) * (1.0 - t) + math.log(self.lr_final) * t)
        lr = delay_rate * lr
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        return lr

    def step(self, xyz: torch.Tensor, viewpoint_cam, fid: torch.Tensor, return_aux: bool = False):
        device = xyz.device
        dtype = xyz.dtype

        cam_center = self._safe_camera_center(viewpoint_cam, device, dtype).view(1, 3)
        dist_true = torch.norm(xyz - cam_center, dim=-1, keepdim=True).clamp_min(1e-6)
        dist_true_n = torch.log1p(dist_true)

        h = self.backbone(self._build_features(xyz, fid, dist_true_n))

        kappa_gate = torch.sigmoid(self.kappa_gate)
        bias_gate = torch.sigmoid(self.bias_gate)

        kappa = F.softplus(self.head_k(h)) * kappa_gate
        proxy_res = self.proxy_res_scale * torch.tanh(self.head_p(h))
        proxy = dist_true_n * (1.0 + proxy_res)
        proxy = proxy.clamp_min(1e-6)

        bias = self.bias_scale * torch.tanh(self.head_b(h)) * bias_gate

        log_drgb = -kappa * proxy + bias
        log_drgb = torch.clamp(log_drgb, -self.delta_clip, self.delta_clip)
        d_rgb = torch.exp(log_drgb)

        if not return_aux:
            return d_rgb

        aux = {
            "kappa": kappa,
            "proxy": proxy,
            "proxy_res": proxy_res,
            "bias": bias,
            "dist_true": dist_true,
            "dist_true_n": dist_true_n,
            "log_drgb": log_drgb,
            "d_rgb": d_rgb,
            "kappa_gate": kappa_gate.detach(),
            "bias_gate": bias_gate.detach(),
        }
        return d_rgb, aux

    def regularization(self, aux: Dict[str, torch.Tensor]):
        device = aux["d_rgb"].device
        dtype = aux["d_rgb"].dtype

        L_kappa = aux["kappa"].mean()
        L_bias = (aux["bias"] ** 2).mean()

        proxy_ratio = aux["proxy"] / (aux["dist_true_n"] + 1e-6)
        L_proxy = ((proxy_ratio - 1.0) ** 2).mean()

        L_param = torch.zeros((), device=device, dtype=dtype)
        for p in self.parameters():
            L_param = L_param + (p ** 2).mean()

        return {
            "kappa": L_kappa,
            "bias": L_bias,
            "proxy": L_proxy,
            "param": L_param,
        }

    def save_weights(self, model_path: str, iteration: int):
        save_dir = os.path.join(model_path, "LPPF", f"iteration_{iteration}")
        os.makedirs(save_dir, exist_ok=True)
        torch.save({"state_dict": self.state_dict()}, os.path.join(save_dir, "lppf.pth"))

    def load_weights(self, ckpt_path: str, map_location: str = "cpu"):
        data = torch.load(ckpt_path, map_location=map_location)
        if isinstance(data, dict) and "state_dict" in data:
            self.load_state_dict(data["state_dict"])
        else:
            self.load_state_dict(data)
        return self
