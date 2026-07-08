import os
import numpy as np
import torch
from torch import nn
from plyfile import PlyData, PlyElement

from scene.gaussian_model import GaussianModel
from utils.general_utils import inverse_sigmoid, build_rotation
from utils.system_utils import mkdir_p
from utils.temperature_utils import (
    inverse_softplus,
    temp_activation,
    emissivity_activation,
    compute_thermal_scale,
)


class GaussianModelTempEmiss(GaussianModel):
    """
    Extension of the original GaussianModel with per-Gaussian learnable:
        - temperature proxy T_k > 0
        - emissivity eps_k in (0, 1)

    The thermal image intensity is modeled by scaling SH features with:
        scale_k = eps_k * f(T_k)
    (implemented by overriding get_features).
    """

    def __init__(
        self,
        sh_degree: int,
        use_tempemiss: bool = True,
        temp_init: float = 1.0,
        emiss_init: float = 0.9,
        temp_min: float = 0.0,
        eps_min: float = 1e-4,
        eps_max: float = 0.9999,
        temp_ref: float = 1.0,
        temp_power: float = 1.0,
        temp_scale: float = 1.0,
    ):
        super().__init__(sh_degree)
        self.use_tempemiss = bool(use_tempemiss)

        self.temp_min = float(temp_min)
        self.eps_min = float(eps_min)
        self.eps_max = float(eps_max)

        self.temp_ref = float(temp_ref)
        self.temp_power = float(temp_power)
        self.temp_scale = float(temp_scale)

        # Raw (unconstrained) parameters; activations applied in getters
        self._temp_raw = torch.empty(0)
        self._eps_raw = torch.empty(0)

        # Initial values (in activated domain)
        self._temp_init = float(temp_init)
        self._eps_init = float(emiss_init)

    # ----------------------- Temp/Emiss getters -----------------------
    @property
    def get_temperature(self) -> torch.Tensor:
        if (not self.use_tempemiss) or (self._temp_raw.numel() == 0):
            return torch.ones((self.get_xyz.shape[0], 1), device=self.get_xyz.device, dtype=self.get_xyz.dtype)
        return temp_activation(self._temp_raw, temp_min=self.temp_min)

    @property
    def get_emissivity(self) -> torch.Tensor:
        if (not self.use_tempemiss) or (self._eps_raw.numel() == 0):
            return torch.ones((self.get_xyz.shape[0], 1), device=self.get_xyz.device, dtype=self.get_xyz.dtype)
        return emissivity_activation(self._eps_raw, eps_min=self.eps_min, eps_max=self.eps_max)

    @property
    def get_thermal_scale(self) -> torch.Tensor:
        if not self.use_tempemiss:
            return torch.ones((self.get_xyz.shape[0], 1), device=self.get_xyz.device, dtype=self.get_xyz.dtype)
        return compute_thermal_scale(
            self.get_temperature,
            self.get_emissivity,
            temp_ref=self.temp_ref,
            temp_power=self.temp_power,
            temp_scale=self.temp_scale,
        )

    # Override SH features to include per-Gaussian scale
    @property
    def get_features(self) -> torch.Tensor:
        # Base GaussianModel returns features as (N, (deg+1)^2, 3)
        feats = torch.cat((self._features_dc, self._features_rest), dim=1)

        if not self.use_tempemiss:
            return feats.contiguous()

        # thermal scale is (N, 1); we need (N, 1, 1) to broadcast over (C, 3)
        scale = self.get_thermal_scale  # (N, 1)
        feats_scaled = feats * scale[:, :, None]  # (N, C, 3)

        # ensure contiguous for downstream transpose+view
        return feats_scaled.contiguous()


    # ----------------------- Initialization & IO -----------------------
    def _init_tempemiss_params(self, n_points: int, device: str = "cuda"):
        if not self.use_tempemiss:
            self._temp_raw = nn.Parameter(torch.empty((n_points, 1), device=device))
            self._eps_raw = nn.Parameter(torch.empty((n_points, 1), device=device))
            with torch.no_grad():
                self._temp_raw.fill_(0.0)
                self._eps_raw.fill_(0.0)
            return

        t0 = torch.full((n_points, 1), self._temp_init, device=device, dtype=torch.float32)
        e0 = torch.full((n_points, 1), self._eps_init, device=device, dtype=torch.float32)

        # Convert to raw domain
        t_raw = inverse_softplus(torch.clamp(t0 - self.temp_min, min=1e-6))

        # Guard emissivity to avoid inf
        e0 = torch.clamp(e0, min=self.eps_min + 1e-6, max=self.eps_max - 1e-6)
        e01 = (e0 - self.eps_min) / (self.eps_max - self.eps_min)
        e_raw = inverse_sigmoid(torch.clamp(e01, min=1e-6, max=1 - 1e-6))

        self._temp_raw = nn.Parameter(t_raw.requires_grad_(True))
        self._eps_raw = nn.Parameter(e_raw.requires_grad_(True))

    def create_from_pcd(self, pcd, spatial_lr_scale: float):
        super().create_from_pcd(pcd, spatial_lr_scale)
        self._init_tempemiss_params(self.get_xyz.shape[0], device="cuda")

    def training_setup(self, training_args):
        """
        Extend the original optimizer with temp/emiss param groups.
        Custom args expected (optional, will fallback):
            - temp_lr, eps_lr
        """
        self.percent_dense = training_args.percent_dense
        self.xyz_gradient_accum = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.denom = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")

        self.spatial_lr_scale = 5

        temp_lr = getattr(training_args, "temp_lr", training_args.feature_lr)
        eps_lr = getattr(training_args, "eps_lr", training_args.feature_lr)

        l = [
            {'params': [self._xyz], 'lr': training_args.position_lr_init * self.spatial_lr_scale, "name": "xyz"},
            {'params': [self._features_dc], 'lr': training_args.feature_lr, "name": "f_dc"},
            {'params': [self._features_rest], 'lr': training_args.feature_lr / 20.0, "name": "f_rest"},
            {'params': [self._opacity], 'lr': training_args.opacity_lr, "name": "opacity"},
            {'params': [self._scaling], 'lr': training_args.scaling_lr * self.spatial_lr_scale, "name": "scaling"},
            {'params': [self._rotation], 'lr': training_args.rotation_lr, "name": "rotation"},
        ]

        if self.use_tempemiss:
            l.append({'params': [self._temp_raw], 'lr': temp_lr, "name": "temp_raw"})
            l.append({'params': [self._eps_raw], 'lr': eps_lr, "name": "eps_raw"})

        self.optimizer = torch.optim.Adam(l, lr=0.0, eps=1e-15)

        from utils.general_utils import get_expon_lr_func
        self.xyz_scheduler_args = get_expon_lr_func(
            lr_init=training_args.position_lr_init * self.spatial_lr_scale,
            lr_final=training_args.position_lr_final * self.spatial_lr_scale,
            lr_delay_mult=training_args.position_lr_delay_mult,
            max_steps=training_args.position_lr_max_steps
        )

    def construct_list_of_attributes(self):
        l = super().construct_list_of_attributes()
        if self.use_tempemiss:
            l.append("temp")
            l.append("emiss")
        return l

    def save_ply(self, path: str):
        mkdir_p(os.path.dirname(path))

        xyz = self._xyz.detach().cpu().numpy()
        normals = np.zeros_like(xyz)
        f_dc = self._features_dc.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
        f_rest = self._features_rest.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
        opacities = self._opacity.detach().cpu().numpy()
        scale = self._scaling.detach().cpu().numpy()
        rotation = self._rotation.detach().cpu().numpy()

        if self.use_tempemiss:
            temp = self.get_temperature.detach().cpu().numpy()
            emiss = self.get_emissivity.detach().cpu().numpy()

        dtype_full = [(attribute, 'f4') for attribute in self.construct_list_of_attributes()]
        elements = np.empty(xyz.shape[0], dtype=dtype_full)

        if self.use_tempemiss:
            attributes = np.concatenate((xyz, normals, f_dc, f_rest, opacities, scale, rotation, temp, emiss), axis=1)
        else:
            attributes = np.concatenate((xyz, normals, f_dc, f_rest, opacities, scale, rotation), axis=1)

        elements[:] = list(map(tuple, attributes))
        el = PlyElement.describe(elements, 'vertex')
        PlyData([el]).write(path)

    def load_ply(self, path: str, og_number_points: int = -1):
        """
        Load original Gaussian attributes; if temp/emiss exist, load them,
        otherwise initialize to defaults.
        """
        self.og_number_points = og_number_points
        plydata = PlyData.read(path)

        xyz = np.stack((np.asarray(plydata.elements[0]["x"]),
                        np.asarray(plydata.elements[0]["y"]),
                        np.asarray(plydata.elements[0]["z"])), axis=1)
        opacities = np.asarray(plydata.elements[0]["opacity"])[..., np.newaxis]

        # DC
        features_dc = np.zeros((xyz.shape[0], 3, 1))
        features_dc[:, 0, 0] = np.asarray(plydata.elements[0]["f_dc_0"])
        features_dc[:, 1, 0] = np.asarray(plydata.elements[0]["f_dc_1"])
        features_dc[:, 2, 0] = np.asarray(plydata.elements[0]["f_dc_2"])

        # Rest SH
        extra_f_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("f_rest_")]
        assert len(extra_f_names) == 3 * (self.max_sh_degree + 1) ** 2 - 3
        features_extra = np.zeros((xyz.shape[0], len(extra_f_names)))
        for idx, attr_name in enumerate(extra_f_names):
            features_extra[:, idx] = np.asarray(plydata.elements[0][attr_name])
        features_extra = features_extra.reshape((features_extra.shape[0], 3, (self.max_sh_degree + 1) ** 2 - 1))

        # Scaling
        scale_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("scale_")]
        scales = np.zeros((xyz.shape[0], len(scale_names)))
        for idx, attr_name in enumerate(scale_names):
            scales[:, idx] = np.asarray(plydata.elements[0][attr_name])

        # Rotation
        rot_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("rot")]
        rots = np.zeros((xyz.shape[0], len(rot_names)))
        for idx, attr_name in enumerate(rot_names):
            rots[:, idx] = np.asarray(plydata.elements[0][attr_name])

        device = "cuda"
        self._xyz = nn.Parameter(torch.tensor(xyz, dtype=torch.float, device=device).requires_grad_(True))
        self._features_dc = nn.Parameter(
            torch.tensor(features_dc, dtype=torch.float, device=device).transpose(1, 2).contiguous().requires_grad_(True)
        )
        self._features_rest = nn.Parameter(
            torch.tensor(features_extra, dtype=torch.float, device=device).transpose(1, 2).contiguous().requires_grad_(True)
        )
        self._opacity = nn.Parameter(torch.tensor(opacities, dtype=torch.float, device=device).requires_grad_(True))
        self._scaling = nn.Parameter(torch.tensor(scales, dtype=torch.float, device=device).requires_grad_(True))
        self._rotation = nn.Parameter(torch.tensor(rots, dtype=torch.float, device=device).requires_grad_(True))
        self.active_sh_degree = self.max_sh_degree
        self.max_radii2D = torch.zeros((self.get_xyz.shape[0]), device=device)

        # Optional temp/emiss
        names = plydata.elements[0].data.dtype.names
        if self.use_tempemiss and ("temp" in names) and ("emiss" in names):
            temp = np.asarray(plydata.elements[0]["temp"])[..., np.newaxis].astype(np.float32)
            emiss = np.asarray(plydata.elements[0]["emiss"])[..., np.newaxis].astype(np.float32)

            temp_t = torch.tensor(temp, device=device)
            emiss_t = torch.tensor(emiss, device=device)

            # Back to raw
            t_raw = inverse_softplus(torch.clamp(temp_t - self.temp_min, min=1e-6))
            emiss_t = torch.clamp(emiss_t, min=self.eps_min + 1e-6, max=self.eps_max - 1e-6)
            e01 = (emiss_t - self.eps_min) / (self.eps_max - self.eps_min)
            e_raw = inverse_sigmoid(torch.clamp(e01, min=1e-6, max=1 - 1e-6))

            self._temp_raw = nn.Parameter(t_raw.requires_grad_(True))
            self._eps_raw = nn.Parameter(e_raw.requires_grad_(True))
        else:
            self._init_tempemiss_params(self.get_xyz.shape[0], device=device)

    # ----------------------- Densification / pruning -----------------------
    def prune_points(self, mask):
        valid_points_mask = ~mask
        optimizable_tensors = self._prune_optimizer(valid_points_mask)

        self._xyz = optimizable_tensors["xyz"]
        self._features_dc = optimizable_tensors["f_dc"]
        self._features_rest = optimizable_tensors["f_rest"]
        self._opacity = optimizable_tensors["opacity"]
        self._scaling = optimizable_tensors["scaling"]
        self._rotation = optimizable_tensors["rotation"]

        if self.use_tempemiss:
            self._temp_raw = optimizable_tensors["temp_raw"]
            self._eps_raw = optimizable_tensors["eps_raw"]

        self.xyz_gradient_accum = self.xyz_gradient_accum[valid_points_mask]
        self.denom = self.denom[valid_points_mask]
        self.max_radii2D = self.max_radii2D[valid_points_mask]

    def densification_postfix(
        self,
        new_xyz,
        new_features_dc,
        new_features_rest,
        new_opacities,
        new_scaling,
        new_rotation,
        new_temp_raw=None,
        new_eps_raw=None,
    ):
        d = {
            "xyz": new_xyz,
            "f_dc": new_features_dc,
            "f_rest": new_features_rest,
            "opacity": new_opacities,
            "scaling": new_scaling,
            "rotation": new_rotation,
        }
        if self.use_tempemiss:
            assert new_temp_raw is not None and new_eps_raw is not None, "temp/emiss tensors must be provided"
            d["temp_raw"] = new_temp_raw
            d["eps_raw"] = new_eps_raw

        optimizable_tensors = self.cat_tensors_to_optimizer(d)
        self._xyz = optimizable_tensors["xyz"]
        self._features_dc = optimizable_tensors["f_dc"]
        self._features_rest = optimizable_tensors["f_rest"]
        self._opacity = optimizable_tensors["opacity"]
        self._scaling = optimizable_tensors["scaling"]
        self._rotation = optimizable_tensors["rotation"]

        if self.use_tempemiss:
            self._temp_raw = optimizable_tensors["temp_raw"]
            self._eps_raw = optimizable_tensors["eps_raw"]

        self.xyz_gradient_accum = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.denom = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.max_radii2D = torch.zeros((self.get_xyz.shape[0]), device="cuda")

    def densify_and_split(self, grads, grad_threshold, scene_extent, N=2):
        n_init_points = self.get_xyz.shape[0]
        padded_grad = torch.zeros((n_init_points), device="cuda")
        padded_grad[:grads.shape[0]] = grads.squeeze()
        selected_pts_mask = torch.where(padded_grad >= grad_threshold, True, False)
        selected_pts_mask = torch.logical_and(
            selected_pts_mask,
            torch.max(self.get_scaling, dim=1).values > self.percent_dense * scene_extent
        )

        stds = self.get_scaling[selected_pts_mask].repeat(N, 1)
        means = torch.zeros((stds.size(0), 3), device="cuda")
        samples = torch.normal(mean=means, std=stds)
        rots = build_rotation(self._rotation[selected_pts_mask]).repeat(N, 1, 1)

        new_xyz = torch.bmm(rots, samples.unsqueeze(-1)).squeeze(-1) + self.get_xyz[selected_pts_mask].repeat(N, 1)
        new_scaling = self.scaling_inverse_activation(self.get_scaling[selected_pts_mask].repeat(N, 1) / (0.8 * N))
        new_rotation = self._rotation[selected_pts_mask].repeat(N, 1)
        new_features_dc = self._features_dc[selected_pts_mask].repeat(N, 1, 1)
        new_features_rest = self._features_rest[selected_pts_mask].repeat(N, 1, 1)
        new_opacity = self._opacity[selected_pts_mask].repeat(N, 1)

        if self.use_tempemiss:
            new_temp_raw = self._temp_raw[selected_pts_mask].repeat(N, 1)
            new_eps_raw = self._eps_raw[selected_pts_mask].repeat(N, 1)
            self.densification_postfix(
                new_xyz, new_features_dc, new_features_rest, new_opacity, new_scaling, new_rotation,
                new_temp_raw=new_temp_raw, new_eps_raw=new_eps_raw
            )
        else:
            self.densification_postfix(new_xyz, new_features_dc, new_features_rest, new_opacity, new_scaling, new_rotation)

        prune_filter = torch.cat((selected_pts_mask, torch.zeros(N * selected_pts_mask.sum(), device="cuda", dtype=bool)))
        self.prune_points(prune_filter)

    def densify_and_clone(self, grads, grad_threshold, scene_extent):
        selected_pts_mask = torch.where(torch.norm(grads, dim=-1) >= grad_threshold, True, False)
        selected_pts_mask = torch.logical_and(
            selected_pts_mask,
            torch.max(self.get_scaling, dim=1).values <= self.percent_dense * scene_extent
        )

        new_xyz = self._xyz[selected_pts_mask]
        new_features_dc = self._features_dc[selected_pts_mask]
        new_features_rest = self._features_rest[selected_pts_mask]
        new_opacities = self._opacity[selected_pts_mask]
        new_scaling = self._scaling[selected_pts_mask]
        new_rotation = self._rotation[selected_pts_mask]

        if self.use_tempemiss:
            new_temp_raw = self._temp_raw[selected_pts_mask]
            new_eps_raw = self._eps_raw[selected_pts_mask]
            self.densification_postfix(
                new_xyz, new_features_dc, new_features_rest, new_opacities, new_scaling, new_rotation,
                new_temp_raw=new_temp_raw, new_eps_raw=new_eps_raw
            )
        else:
            self.densification_postfix(new_xyz, new_features_dc, new_features_rest, new_opacities, new_scaling, new_rotation)
