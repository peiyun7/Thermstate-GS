import math
import torch
from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer

from utils.sh_utils import eval_sh
from utils.graphics_utils import getWorld2View2, getProjectionMatrix
from utils.general_utils import strip_symmetric, build_scaling_rotation


def render_vshrmax(viewpoint_camera, pc, pipe, bg_color, scaling_modifier=1.0, override_color=None,
                   d_rgb=1.0, res_rgb=None, d_dc=None):
    """
    render with optional:
      - d_rgb: ATF multiplicative factor (as before)
      - res_rgb: legacy rgb residual (optional)
      - d_dc: SH DC residual [N,1,3] (NEW, max-perf path)
    """

    # Create zero tensors to make gradients flow
    screenspace_points = torch.zeros_like(pc.get_xyz, dtype=pc.get_xyz.dtype, requires_grad=True, device="cuda")
    try:
        screenspace_points.retain_grad()
    except Exception:
        pass

    # Setup rasterization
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
        debug=getattr(pipe, "debug", False),
    )

    rasterizer = GaussianRasterizer(raster_settings=raster_settings)

    means3D = pc.get_xyz
    means2D = screenspace_points
    opacity = pc.get_opacity

    # Covariance / scaling
    scales = pc.get_scaling
    rotations = pc.get_rotation
    cov3D_precomp = None
    if getattr(pipe, "compute_cov3D_python", False):
        cov3D_precomp = pc.get_covariance(scaling_modifier)
        scales = None
        rotations = None

    # Colors
    shs = None
    colors_precomp = None

    if override_color is not None:
        colors_precomp = override_color
    else:
        if getattr(pipe, "convert_SHs_python", False):
            shs_view = pc.get_features.transpose(1, 2).contiguous().view(-1, 3, (pc.max_sh_degree + 1) ** 2)
            dir_pp = (means3D - viewpoint_camera.camera_center.repeat(means3D.shape[0], 1))
            dir_pp_normalized = dir_pp / dir_pp.norm(dim=1, keepdim=True)

            # ---- NEW: inject DC residual in SH space ----
            if d_dc is not None:
                # d_dc: [N,1,3] -> [N,3]
                dc_add = d_dc.squeeze(1)
                if dc_add.device != shs_view.device:
                    dc_add = dc_add.to(shs_view.device)
                if dc_add.dtype != shs_view.dtype:
                    dc_add = dc_add.to(shs_view.dtype)
                shs_view[:, :, 0] = shs_view[:, :, 0] + dc_add

            sh2rgb = eval_sh(pc.active_sh_degree, shs_view, dir_pp_normalized)
            colors_precomp = torch.clamp_min((sh2rgb + 0.5), 0.0) * d_rgb

            if res_rgb is not None:
                colors_precomp = colors_precomp + res_rgb
                colors_precomp = torch.clamp(colors_precomp, 0.0, 1.0)
        else:
            shs = pc.get_features

    rendered_image, radii, depth = rasterizer(
        means3D=means3D,
        means2D=means2D,
        shs=shs,
        colors_precomp=colors_precomp,
        opacities=opacity,
        scales=scales,
        rotations=rotations,
        cov3D_precomp=cov3D_precomp
    )

    visibility_filter = radii > 0

    return {
        "render": rendered_image,
        "viewspace_points": screenspace_points,
        "visibility_filter": visibility_filter,
        "radii": radii,
        "depth": depth
    }
