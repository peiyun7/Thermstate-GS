
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.

import math
import torch
from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer
from scene.gaussian_model import GaussianModel
from utils.sh_utils import eval_sh


def _normalize_color_multiplier(d_rgb, num_points, device, dtype):
    if d_rgb is None:
        return None

    if not torch.is_tensor(d_rgb):
        d_rgb = torch.tensor(d_rgb, device=device, dtype=dtype)

    d_rgb = d_rgb.to(device=device, dtype=dtype)

    if d_rgb.ndim == 0:
        d_rgb = d_rgb.view(1, 1).expand(num_points, 3)
    elif d_rgb.ndim == 1:
        if d_rgb.numel() == 1:
            d_rgb = d_rgb.view(1, 1).expand(num_points, 3)
        elif d_rgb.numel() == 3:
            d_rgb = d_rgb.view(1, 3).expand(num_points, 3)
        else:
            raise ValueError(f"d_rgb 1D tensor must have 1 or 3 elements, got {d_rgb.numel()}")
    elif d_rgb.ndim == 2:
        if d_rgb.shape[0] != num_points:
            raise ValueError(f"d_rgb first dim must equal num_points ({num_points}), got {d_rgb.shape[0]}")
        if d_rgb.shape[1] == 1:
            d_rgb = d_rgb.expand(num_points, 3)
        elif d_rgb.shape[1] == 3:
            pass
        else:
            raise ValueError(f"d_rgb second dim must be 1 or 3, got {d_rgb.shape[1]}")
    else:
        raise ValueError(f"d_rgb must be scalar / [3] / [N,1] / [N,3], got shape {tuple(d_rgb.shape)}")

    return d_rgb


def render(viewpoint_camera, pc: GaussianModel, pipe, bg_color: torch.Tensor, d_rgb=None,
           scaling_modifier=1.0, override_color=None):
    """
    Render the scene.

    Notes:
    1) If override_color is provided, it must be [N, 3] and directly replaces SH-based colors.
    2) If d_rgb is provided, it is always applied as a multiplicative color modulation.
       To guarantee this, SH->RGB is precomputed in Python whenever d_rgb is not None.
    """

    screenspace_points = torch.zeros_like(
        pc.get_xyz, dtype=pc.get_xyz.dtype, requires_grad=True, device="cuda"
    ) + 0
    try:
        screenspace_points.retain_grad()
    except Exception:
        pass

    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)

    raster_settings = GaussianRasterizationSettings(
        image_height=int(viewpoint_camera.image_height),
        image_width=int(viewpoint_camera.image_width),
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        bg=bg_color,
        scale_modifier=scaling_modifier,
        viewmatrix=viewpoint_camera.world_view_transform,
        projmatrix=viewpoint_camera.full_proj_transform,
        sh_degree=pc.active_sh_degree,
        campos=viewpoint_camera.camera_center,
        prefiltered=False,
        debug=pipe.debug,
    )

    rasterizer = GaussianRasterizer(raster_settings=raster_settings)

    means3D = pc.get_xyz
    means2D = screenspace_points
    opacity = pc.get_opacity

    scales = None
    rotations = None
    cov3D_precomp = None
    if pipe.compute_cov3D_python:
        cov3D_precomp = pc.get_covariance(scaling_modifier)
    else:
        scales = pc.get_scaling
        rotations = pc.get_rotation

    shs = None
    colors_precomp = None

    color_multiplier = _normalize_color_multiplier(
        d_rgb,
        num_points=pc.get_xyz.shape[0],
        device=pc.get_xyz.device,
        dtype=pc.get_xyz.dtype,
    )

    if override_color is not None:
        if override_color.dim() != 2 or override_color.shape[0] != pc.get_xyz.shape[0] or override_color.shape[1] != 3:
            raise ValueError(
                f"override_color must be [N, 3], got {tuple(override_color.shape)}"
            )
        colors_precomp = override_color.to(device=pc.get_xyz.device, dtype=pc.get_xyz.dtype)
        if color_multiplier is not None:
            colors_precomp = colors_precomp * color_multiplier
    else:
        need_python_color = pipe.convert_SHs_python or (color_multiplier is not None)
        if need_python_color:
            shs_view = pc.get_features.transpose(1, 2).view(
                -1, 3, (pc.max_sh_degree + 1) ** 2
            )
            dir_pp = pc.get_xyz - viewpoint_camera.camera_center.repeat(pc.get_features.shape[0], 1)
            dir_pp_normalized = dir_pp / dir_pp.norm(dim=1, keepdim=True).clamp_min(1e-6)
            sh2rgb = eval_sh(pc.active_sh_degree, shs_view, dir_pp_normalized)
            colors_precomp = torch.clamp_min(sh2rgb + 0.5, 0.0)
            if color_multiplier is not None:
                colors_precomp = colors_precomp * color_multiplier
        else:
            shs = pc.get_features

    raster_out = rasterizer(
        means3D=means3D,
        means2D=means2D,
        shs=shs,
        colors_precomp=colors_precomp,
        opacities=opacity,
        scales=scales,
        rotations=rotations,
        cov3D_precomp=cov3D_precomp,
    )

    if not isinstance(raster_out, (tuple, list)):
        raise TypeError(f"rasterizer() should return tuple/list, got {type(raster_out)}")

    if len(raster_out) == 2:
        rendered_image, radii = raster_out
        depth = None
    else:
        rendered_image, radii, depth, *extras = raster_out

    return {
        "render": rendered_image,
        "viewspace_points": screenspace_points,
        "visibility_filter": radii > 0,
        "radii": radii,
        "depth": depth,
    }
