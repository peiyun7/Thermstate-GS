import os
import time
import random
import uuid
from argparse import ArgumentParser, Namespace
from typing import Dict, Optional, Tuple

import numpy as np
import torch
from tqdm import tqdm

from utils.loss_utils import l1_loss, ssim, corners_loss
from utils.image_utils import psnr
from gaussian_renderer import render, network_gui
from scene import Scene, ATFModel, TCMModel
from scene.gaussian_model import GaussianModel
from scene.gaussian_model_tempemiss import GaussianModelTempEmiss
from utils.general_utils import safe_state
from utils.temperature_utils_fusedcorr_v3 import sampled_knn_smoothness
from models.outdoor_fused_correction_v2 import ContentAwareLowFreqGBField, apply_spatial_gain_bias
from utils.fusedcorr_losses_v2 import blur_image, compute_edge_mask, gradient_l1_loss, lowpass_energy, highpass_energy
from utils.ground_outdoor_losses_v1 import compute_near_footprint_loss, compute_bottom_haze_loss
from utils.efficiency_metrics import perf_counter_synced, save_training_efficiency

try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_FOUND = True
except ImportError:
    TENSORBOARD_FOUND = False


def _opt_step(m):
    if m is None:
        return
    if hasattr(m, "optimizer") and (m.optimizer is not None):
        m.optimizer.step()
    elif hasattr(m, "optimizer_step"):
        m.optimizer_step()


def _opt_zero_grad(m):
    if m is None:
        return
    if hasattr(m, "optimizer") and (m.optimizer is not None):
        m.optimizer.zero_grad(set_to_none=True)
    elif hasattr(m, "zero_grad"):
        m.zero_grad()


def _update_lr(m, iteration: int):
    if m is None:
        return
    if hasattr(m, "update_learning_rate"):
        m.update_learning_rate(iteration)


class DummyATF(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.optimizer = None

    def train_setting(self, *args, **kwargs):
        return

    def step(self, xyz, time_input):
        n = xyz.shape[0]
        z = torch.zeros((n, 1), device=xyz.device, dtype=xyz.dtype)
        o = torch.ones((n, 1), device=xyz.device, dtype=xyz.dtype)
        return z, z, o

    def update_learning_rate(self, iteration):
        return None

    def save_weights(self, *args, **kwargs):
        return


class DummyTCM(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.optimizer = None

    def train_setting(self, *args, **kwargs):
        return

    def step(self, image, *args, **kwargs):
        return torch.zeros_like(image)

    def update_learning_rate(self, iteration):
        return None

    def save_weights(self, *args, **kwargs):
        return


class DummyLF(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.optimizer = None

    def train_setting(self, *args, **kwargs):
        return

    def forward(self, image, fid, alpha=1.0, return_lowres=False):
        device = image.device
        H, W = image.shape[-2], image.shape[-1]
        g_map = torch.ones((1, H, W), device=device, dtype=image.dtype)
        b_map = torch.zeros((1, H, W), device=device, dtype=image.dtype)
        g_low = torch.ones((1, 1, 1, 1), device=device, dtype=image.dtype)
        b_low = torch.zeros((1, 1, 1, 1), device=device, dtype=image.dtype)
        if return_lowres:
            return g_map, b_map, g_low, b_low
        return g_map, b_map

    def regularization(self, g_low, b_low, coeff_l2=True):
        z = torch.zeros((), device=g_low.device, dtype=g_low.dtype)
        return z, z, z, z

    def update_learning_rate(self, iteration):
        return None

    def save_weights(self, *args, **kwargs):
        return



class FusedHFResidualNet(torch.nn.Module):
    """Image-space high-frequency residual branch.

    The old TCM branch expects a two-channel internal feature and returns zero for
    the actual rendered image tensor with shape [3, H, W].  This module is designed
    for the fused-correction path: it directly consumes a rendered thermal image
    and predicts a bounded 3-channel residual.
    """

    def __init__(
        self,
        hidden: int = 16,
        res_clip: float = 0.05,
        use_edge: bool = True,
        use_highpass: bool = True,
        blur_kernel: int = 5,
    ):
        super().__init__()
        self.optimizer = None
        self.res_clip = float(res_clip)
        self.use_edge = bool(use_edge)
        self.use_highpass = bool(use_highpass)
        self.blur_kernel = int(blur_kernel)
        if self.blur_kernel < 3:
            self.blur_kernel = 3
        if self.blur_kernel % 2 == 0:
            self.blur_kernel += 1

        in_ch = 3
        if self.use_highpass:
            in_ch += 3
        if self.use_edge:
            in_ch += 1

        self.net = torch.nn.Sequential(
            torch.nn.Conv2d(in_ch, hidden, kernel_size=3, padding=1),
            torch.nn.ReLU(inplace=True),
            torch.nn.Conv2d(hidden, hidden, kernel_size=3, padding=1),
            torch.nn.ReLU(inplace=True),
            torch.nn.Conv2d(hidden, 3, kernel_size=3, padding=1),
        )

        # Start from a near-identity correction path. Gradients still update the
        # last layer immediately, and the earlier layers receive gradients after
        # the last layer moves away from zero.
        torch.nn.init.zeros_(self.net[-1].weight)
        torch.nn.init.zeros_(self.net[-1].bias)

    def _to_bchw(self, image: torch.Tensor) -> Tuple[torch.Tensor, bool]:
        if image.ndim == 3:
            x = image.unsqueeze(0)
            squeeze_back = True
        elif image.ndim == 4:
            x = image
            squeeze_back = False
        else:
            raise ValueError(f"Expected image tensor with shape [C,H,W] or [B,C,H,W], got {tuple(image.shape)}")

        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        elif x.shape[1] > 3:
            x = x[:, :3]
        elif x.shape[1] != 3:
            raise ValueError(f"Expected 1 or 3 image channels, got {x.shape[1]}")

        return x, squeeze_back

    def _edge_to_bchw(self, edge_mask: Optional[torch.Tensor], x: torch.Tensor) -> torch.Tensor:
        if edge_mask is None:
            return torch.ones((x.shape[0], 1, x.shape[2], x.shape[3]), device=x.device, dtype=x.dtype)

        e = edge_mask
        if e.ndim == 2:
            e = e.unsqueeze(0).unsqueeze(0)
        elif e.ndim == 3:
            e = e.unsqueeze(0)
        elif e.ndim == 4:
            pass
        else:
            raise ValueError(f"Unexpected edge mask shape {tuple(edge_mask.shape)}")

        if e.shape[1] != 1:
            e = e[:, :1]
        if e.shape[0] != x.shape[0]:
            e = e.expand(x.shape[0], -1, -1, -1)
        if e.shape[-2:] != x.shape[-2:]:
            e = torch.nn.functional.interpolate(e, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return e.to(device=x.device, dtype=x.dtype).clamp(0.0, 1.0)

    def _highpass(self, x: torch.Tensor) -> torch.Tensor:
        pad = self.blur_kernel // 2
        blur = torch.nn.functional.avg_pool2d(x, kernel_size=self.blur_kernel, stride=1, padding=pad)
        return x - blur

    def forward(self, image: torch.Tensor, edge_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        x, squeeze_back = self._to_bchw(image)
        feats = [x]
        if self.use_highpass:
            feats.append(self._highpass(x))
        if self.use_edge:
            feats.append(self._edge_to_bchw(edge_mask, x))

        inp = torch.cat(feats, dim=1)
        residual = torch.tanh(self.net(inp)) * self.res_clip
        if squeeze_back:
            residual = residual.squeeze(0)
        return residual

    def step(self, image: torch.Tensor, edge_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        return self.forward(image, edge_mask=edge_mask)

    def train_setting(self, training_args):
        lr = float(getattr(training_args, "fused_hf_lr", -1.0))
        if lr <= 0:
            lr = float(getattr(training_args, "feature_lr", 0.0025))
        self.optimizer = torch.optim.Adam(self.parameters(), lr=lr, eps=1e-15)

    def update_learning_rate(self, iteration: int):
        return None

    def save_weights(self, model_path: str, iteration: int):
        out_dir = os.path.join(model_path, "FusedCorrHF", f"iteration_{iteration}")
        os.makedirs(out_dir, exist_ok=True)
        torch.save(self.state_dict(), os.path.join(out_dir, "FusedCorrHF.pth"))

    def load_weights(self, model_path: str, iteration: int = -1):
        if iteration is None or int(iteration) < 0:
            base = os.path.join(model_path, "FusedCorrHF")
            if not os.path.isdir(base):
                raise FileNotFoundError(base)
            iters = []
            for name in os.listdir(base):
                if name.startswith("iteration_"):
                    try:
                        iters.append(int(name.split("_")[-1]))
                    except ValueError:
                        pass
            if not iters:
                raise FileNotFoundError(f"No FusedCorrHF iterations under {base}")
            iteration = max(iters)

        weight_path = os.path.join(model_path, "FusedCorrHF", f"iteration_{int(iteration)}", "FusedCorrHF.pth")
        state = torch.load(weight_path, map_location="cuda" if torch.cuda.is_available() else "cpu")
        self.load_state_dict(state, strict=True)



def prepare_output_and_logger(args):
    if not args.model_path:
        unique_str = os.getenv('OAR_JOB_ID', str(uuid.uuid4()))
        args.model_path = os.path.join("./output/", unique_str[0:10])

    print(f"Optimizing {args.model_path}")
    os.makedirs(args.model_path, exist_ok=True)
    with open(os.path.join(args.model_path, "cfg_args"), 'w') as cfg_log_f:
        cfg_log_f.write(str(Namespace(**vars(args))))

    tb_writer = None
    if TENSORBOARD_FOUND:
        tb_writer = SummaryWriter(args.model_path)
    else:
        print("Tensorboard not available: not logging progress")
    return tb_writer


def resolve_fused_flags(scene_type: str, use_fusedcorr: bool, fused_use_lf: int, fused_use_hf: int) -> Tuple[bool, bool]:
    if not use_fusedcorr:
        return False, False
    if scene_type == "indoor":
        auto_lf, auto_hf = False, False
    elif scene_type == "uav":
        auto_lf, auto_hf = True, False
    else:
        auto_lf, auto_hf = True, True
    lf = auto_lf if int(fused_use_lf) < 0 else bool(int(fused_use_lf))
    hf = auto_hf if int(fused_use_hf) < 0 else bool(int(fused_use_hf))
    return lf, hf


def compute_branch_alpha(iteration: int, warmup: int, ramp: int, strength: float = 1.0) -> float:
    if iteration < warmup:
        return 0.0
    if ramp <= 0:
        return float(strength)
    prog = min(1.0, max(0.0, (iteration - warmup + 1) / float(ramp)))
    return float(strength) * prog


def apply_fused_correction(image: torch.Tensor, fid: torch.Tensor, iteration: int, opt, fused_use_lf: bool, fused_use_hf: bool,
                           LFModule, HFModule):
    extra = {}
    g_low = b_low = None
    image_lf = image
    alpha_lf = compute_branch_alpha(iteration, int(getattr(opt, 'fused_lf_warmup', 3000)), int(getattr(opt, 'fused_lf_ramp', 2000)), float(getattr(opt, 'fused_lf_strength', 1.0)))
    if fused_use_lf and alpha_lf > 0:
        g_map, b_map, g_low, b_low = LFModule(image, fid, alpha=alpha_lf, return_lowres=True)
        image_lf = apply_spatial_gain_bias(image, g_map, b_map, clamp=True)
        extra['fused/lf_alpha'] = torch.tensor(alpha_lf, device=image.device)

    edge_mask = None
    hf_raw = None
    image_out = image_lf
    alpha_hf = compute_branch_alpha(iteration, int(getattr(opt, 'fused_hf_warmup', 6000)), int(getattr(opt, 'fused_hf_ramp', 2000)), float(getattr(opt, 'fused_hf_strength', 1.0)))
    if fused_use_hf and alpha_hf > 0:
        edge_mask = compute_edge_mask(
            image_lf,
            floor=float(getattr(opt, 'fused_edge_floor', 0.05)),
            gain=float(getattr(opt, 'fused_edge_gain', 6.0)),
            blur_kernel=int(getattr(opt, 'fused_edge_blur', 3)),
            detach_input=True,
        )
        hf_raw = HFModule.step(image_lf, edge_mask=edge_mask)
        image_out = (image_lf + alpha_hf * edge_mask * hf_raw).clamp(0.0, 1.0)
        extra['fused/hf_alpha'] = torch.tensor(alpha_hf, device=image.device)
        extra['fused/edge_mean'] = edge_mask.mean().detach()

    return image_out, image_lf, g_low, b_low, hf_raw, edge_mask, extra


def training_report(tb_writer, iteration, Ll1, loss, l1_loss_fn, elapsed, testing_iterations, scene: Scene, renderFunc, renderArgs,
                    use_atf: bool, use_tcm: bool, use_fusedcorr: bool, fused_use_lf: bool, fused_use_hf: bool,
                    ATF, TCM, LFModule, opt, extra_scalars: Optional[Dict[str, torch.Tensor]] = None):
    if tb_writer:
        tb_writer.add_scalar('train_loss_patches/l1_loss', Ll1.item(), iteration)
        tb_writer.add_scalar('train_loss_patches/total_loss', loss.item(), iteration)
        tb_writer.add_scalar('iter_time', elapsed, iteration)
        if extra_scalars:
            for k, v in extra_scalars.items():
                tb_writer.add_scalar(k, float(v.item() if isinstance(v, torch.Tensor) else v), iteration)

    if iteration not in testing_iterations:
        return

    torch.cuda.empty_cache()
    validation_configs = (
        {'name': 'test', 'cameras': scene.getTestCameras()},
        {'name': 'train', 'cameras': [scene.getTrainCameras()[idx % len(scene.getTrainCameras())] for idx in range(5, 30, 5)]},
    )

    for config in validation_configs:
        if not config['cameras']:
            continue
        l1_test = 0.0
        psnr_test = 0.0
        for idx, viewpoint in enumerate(config['cameras']):
            d_rgb = 1.0
            if use_atf:
                fid = viewpoint.fid
                N = scene.gaussians.get_xyz.shape[0]
                time_input = fid.unsqueeze(0).expand(N, -1)
                abs_, sca, d = ATF.step(scene.gaussians._xyz.detach(), time_input)
                d_rgb = torch.exp((abs_ + sca) * d)

            image = renderFunc(viewpoint, scene.gaussians, *renderArgs, d_rgb)["render"]
            if use_fusedcorr:
                image, *_ = apply_fused_correction(image, viewpoint.fid, iteration, opt, fused_use_lf, fused_use_hf, LFModule, TCM)
            elif use_tcm:
                image = (image + TCM.step(image)).clamp(0.0, 1.0)

            gt_image = viewpoint.original_image.to("cuda")
            l1_test += l1_loss_fn(image, gt_image).mean().double()
            psnr_test += psnr(image, gt_image).mean().double()

            if tb_writer and (idx < 5):
                tb_writer.add_images(config['name'] + f"_view_{viewpoint.image_name}/render", image[None], global_step=iteration)
                if iteration == testing_iterations[0]:
                    tb_writer.add_images(config['name'] + f"_view_{viewpoint.image_name}/ground_truth", gt_image[None], global_step=iteration)

        psnr_test /= len(config['cameras'])
        l1_test /= len(config['cameras'])
        print(f"\n[ITER {iteration}] Evaluating {config['name']}: L1 {l1_test:.4f} PSNR {psnr_test:.2f}")
        if tb_writer:
            tb_writer.add_scalar(config['name'] + '/loss_viewpoint - l1_loss', l1_test, iteration)
            tb_writer.add_scalar(config['name'] + '/loss_viewpoint - psnr', psnr_test, iteration)

    if tb_writer:
        tb_writer.add_histogram("scene/opacity_histogram", scene.gaussians.get_opacity, iteration)
        tb_writer.add_scalar('total_points', scene.gaussians.get_xyz.shape[0], iteration)
    torch.cuda.empty_cache()


def training(full_args, dataset, opt, pipe, testing_iterations, saving_iterations, checkpoint_iterations, checkpoint, debug_from,
             use_atf: bool, use_tcm: bool, use_tempemiss: bool, use_fusedcorr: bool, fused_use_lf: bool, fused_use_hf: bool):
    first_iter = 0
    tb_writer = prepare_output_and_logger(full_args)
    training_start_time = perf_counter_synced()

    if use_tempemiss:
        gaussians = GaussianModelTempEmiss(dataset.sh_degree, use_tempemiss=True)
    else:
        gaussians = GaussianModel(dataset.sh_degree)

    scene = Scene(dataset, gaussians)
    gaussians.training_setup(opt)

    if checkpoint:
        (model_params, first_iter) = torch.load(checkpoint)
        gaussians.restore(model_params, opt)

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    lambda_temp_smooth = float(getattr(opt, 'lambda_temp_smooth', 0.01))
    lambda_eps_smooth = float(getattr(opt, 'lambda_eps_smooth', 0.01))
    temp_anchor = float(getattr(opt, 'temp_anchor', 0.5))
    eps_anchor = float(getattr(opt, 'eps_anchor', 0.9))
    lambda_temp_anchor = float(getattr(opt, 'lambda_temp_anchor', 0.01))
    lambda_eps_anchor = float(getattr(opt, 'lambda_eps_anchor', 0.01))
    smooth_k = int(getattr(opt, 'smooth_k', 8))
    smooth_sigma = float(getattr(opt, 'smooth_sigma', 0.25))

    # Modules
    ATF = ATFModel(dataset.is_blender) if use_atf else DummyATF()
    standalone_tcm = (use_tcm and not use_fusedcorr)
    TCM = TCMModel() if standalone_tcm else (
        FusedHFResidualNet(
            hidden=int(getattr(opt, 'fused_hf_hidden', 16)),
            res_clip=float(getattr(opt, 'fused_hf_res_clip', 0.05)),
            use_edge=bool(int(getattr(opt, 'fused_hf_use_edge', 1))),
            use_highpass=bool(int(getattr(opt, 'fused_hf_use_highpass', 1))),
            blur_kernel=int(getattr(opt, 'fused_blur_kernel', 5)),
        ).cuda() if fused_use_hf else DummyTCM()
    )
    LFModule = ContentAwareLowFreqGBField(
        res=int(getattr(opt, 'fused_lf_res', 8)),
        hidden=int(getattr(opt, 'fused_lf_hidden', 16)),
        delta_g=float(getattr(opt, 'fused_lf_delta_g', 0.08)),
        delta_b=float(getattr(opt, 'fused_lf_delta_b', 0.05)),
        use_fid=bool(int(getattr(opt, 'fused_lf_use_fid', 1))),
        constrain=True,
    ).cuda() if fused_use_lf else DummyLF()

    if use_atf:
        ATF.train_setting(opt)
    if standalone_tcm or fused_use_hf:
        TCM.train_setting(opt)
    if fused_use_lf:
        LFModule.train_setting(opt)

    iter_start = torch.cuda.Event(enable_timing=True)
    iter_end = torch.cuda.Event(enable_timing=True)

    viewpoint_stack = None
    ema_loss_for_log = 0.0
    missing_grad_warned = False
    first_iter += 1

    for iteration in range(first_iter, opt.iterations + 1):
        if network_gui.conn is None:
            network_gui.try_connect()
        while network_gui.conn is not None:
            try:
                net_image_bytes = None
                custom_cam, do_training, pipe.convert_SHs_python, pipe.compute_cov3D_python, keep_alive, scaling_modifer = network_gui.receive()
                if custom_cam is not None:
                    net_image = render(custom_cam, gaussians, pipe, background, scaling_modifer=scaling_modifer)["render"]
                    net_image_bytes = memoryview((torch.clamp(net_image, min=0, max=1.0) * 255).byte().permute(1, 2, 0).contiguous().cpu().numpy())
                network_gui.send(net_image_bytes, dataset.source_path)
                if do_training and ((iteration < int(opt.iterations)) or not keep_alive):
                    break
            except Exception:
                network_gui.conn = None

        iter_start.record()
        gaussians.update_learning_rate(iteration)
        _update_lr(ATF if use_atf else None, iteration)
        _update_lr(TCM if (standalone_tcm or fused_use_hf) else None, iteration)
        _update_lr(LFModule if fused_use_lf else None, iteration)

        if iteration % 1000 == 0:
            gaussians.oneupSHdegree()

        if not viewpoint_stack:
            viewpoint_stack = scene.getTrainCameras().copy()
        viewpoint_cam = viewpoint_stack.pop(random.randint(0, len(viewpoint_stack) - 1))

        if (iteration - 1) == debug_from:
            pipe.debug = True

        # ATF factor
        d_rgb = 1.0
        if use_atf:
            fid = viewpoint_cam.fid
            N = gaussians.get_xyz.shape[0]
            time_input = fid.unsqueeze(0).expand(N, -1)
            abs_, sca, d = ATF.step(gaussians._xyz.detach(), time_input)
            d_rgb = torch.exp((abs_ + sca) * d)

        render_pkg = render(viewpoint_cam, gaussians, pipe, background, d_rgb)
        image = render_pkg["render"]
        viewspace_point_tensor = render_pkg["viewspace_points"]
        visibility_filter = render_pkg["visibility_filter"]
        radii = render_pkg["radii"]

        cam_center = viewpoint_cam.camera_center
        if not torch.is_tensor(cam_center):
            cam_center = torch.tensor(cam_center, device=gaussians.get_xyz.device, dtype=gaussians.get_xyz.dtype)
        else:
            cam_center = cam_center.to(device=gaussians.get_xyz.device, dtype=gaussians.get_xyz.dtype)

        extra_scalars = {}
        image_lf = image
        g_low = b_low = None
        hf_raw = edge_mask = None
        if use_fusedcorr:
            image, image_lf, g_low, b_low, hf_raw, edge_mask, fused_extra = apply_fused_correction(
                image, viewpoint_cam.fid, iteration, opt, fused_use_lf, fused_use_hf, LFModule, TCM
            )
            extra_scalars.update(fused_extra)
        elif standalone_tcm:
            image = (image + TCM.step(image)).clamp(0.0, 1.0)

        gt_image = viewpoint_cam.original_image.cuda()

        Ll1 = l1_loss(image, gt_image)
        base_photometric = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * (1.0 - ssim(image, gt_image))
        corners_term = corners_loss(image, gt_image) if getattr(opt, 'lambda_corners', 0.0) > 0 else torch.zeros((), device=image.device)
        if getattr(opt, 'lambda_corners', 0.0) > 0:
            base_photometric = base_photometric + opt.lambda_corners * corners_term

        reg_term = torch.zeros((), device=image.device)

        # temp/emiss regularizers (same baseline logic, with optional warmup)
        if use_tempemiss:
            reg_enabled = True
            if use_fusedcorr and int(getattr(opt, 'outdoor_tempemiss_reg_warmup', 0)) > 0:
                reg_enabled = iteration >= int(getattr(opt, 'outdoor_tempemiss_reg_warmup', 0))
            if reg_enabled:
                temperature = gaussians.get_temperature.squeeze(-1)
                emissivity = gaussians.get_emissivity.squeeze(-1)
                Ltemp_anchor = (temperature.mean() - temp_anchor).pow(2)
                Leps_anchor = (emissivity.mean() - eps_anchor).pow(2)
                Ltemp_smooth = sampled_knn_smoothness(gaussians.get_xyz.detach(), temperature, k=smooth_k, sigma=smooth_sigma)
                Leps_smooth = sampled_knn_smoothness(gaussians.get_xyz.detach(), emissivity, k=smooth_k, sigma=smooth_sigma)
                reg_term = reg_term + lambda_temp_anchor * Ltemp_anchor + lambda_eps_anchor * Leps_anchor + lambda_temp_smooth * Ltemp_smooth + lambda_eps_smooth * Leps_smooth
                extra_scalars['temp/Ltemp_anchor'] = Ltemp_anchor.detach()
                extra_scalars['temp/Leps_anchor'] = Leps_anchor.detach()
                extra_scalars['temp/Ltemp_smooth'] = Ltemp_smooth.detach()
                extra_scalars['temp/Leps_smooth'] = Leps_smooth.detach()

        if use_fusedcorr:
            blur_kernel = int(getattr(opt, 'fused_blur_kernel', 5))
            if fused_use_lf and g_low is not None and b_low is not None:
                lambda_fused_lf = float(getattr(opt, 'lambda_fused_lf', 0.05))
                if lambda_fused_lf > 0:
                    lf_loss = (blur_image(image_lf, blur_kernel) - blur_image(gt_image, blur_kernel)).abs().mean()
                    reg_term = reg_term + lambda_fused_lf * lf_loss
                    extra_scalars['fused/l_lf_recon'] = lf_loss.detach()

                lambda_lfg = float(getattr(opt, 'lambda_fused_lf_g', 0.1))
                lambda_lfb = float(getattr(opt, 'lambda_fused_lf_b', 0.1))
                lambda_lftv = float(getattr(opt, 'lambda_fused_lf_tv', 0.01))
                lambda_lfcoeff = float(getattr(opt, 'lambda_fused_lf_coeff', 0.01))
                lambda_lfhp = float(getattr(opt, 'lambda_fused_lf_highpass', 0.01))
                Lg_map, Lb_map, Ltv_map, Lcoeff_map = LFModule.regularization(g_low, b_low, coeff_l2=True)
                Lhp_map = highpass_energy(g_low - 1.0, kernel_size=int(getattr(opt, 'fused_lf_highpass_kernel', 5))) + highpass_energy(b_low, kernel_size=int(getattr(opt, 'fused_lf_highpass_kernel', 5)))
                reg_term = reg_term + lambda_lfg * Lg_map + lambda_lfb * Lb_map + lambda_lftv * Ltv_map + lambda_lfcoeff * Lcoeff_map + lambda_lfhp * Lhp_map
                extra_scalars['fused/lf_Lg'] = Lg_map.detach()
                extra_scalars['fused/lf_Lb'] = Lb_map.detach()
                extra_scalars['fused/lf_Ltv'] = Ltv_map.detach()
                extra_scalars['fused/lf_Lcoeff'] = Lcoeff_map.detach()
                extra_scalars['fused/lf_Lhp'] = Lhp_map.detach()

            if fused_use_hf and hf_raw is not None:
                lambda_fused_hf = float(getattr(opt, 'lambda_fused_hf', 0.05))
                if lambda_fused_hf > 0:
                    hf_loss = gradient_l1_loss(image, gt_image)
                    reg_term = reg_term + lambda_fused_hf * hf_loss
                    extra_scalars['fused/l_hf_grad'] = hf_loss.detach()
                lambda_fused_hf_lowpass = float(getattr(opt, 'lambda_fused_hf_lowpass', 0.01))
                if lambda_fused_hf_lowpass > 0:
                    residual_for_pen = hf_raw if edge_mask is None else edge_mask.detach() * hf_raw
                    lp_pen = lowpass_energy(residual_for_pen, kernel_size=int(getattr(opt, 'fused_hf_lowpass_kernel', 9)))
                    reg_term = reg_term + lambda_fused_hf_lowpass * lp_pen
                    extra_scalars['fused/l_hf_lowpass'] = lp_pen.detach()

        if opt.scene_type == "ground_outdoor":
            L_near_foot = compute_near_footprint_loss(
                xyz=gaussians.get_xyz,
                cam_center=cam_center,
                radii=radii,
                visibility_filter=visibility_filter,
                near_power=float(getattr(opt, 'ground_near_power', 1.0)),
                radius_thresh=float(getattr(opt, 'ground_radius_thresh', 10.0)),
                eps=float(getattr(opt, 'ground_near_eps', 1e-6)),
            )
            reg_term = reg_term + float(getattr(opt, 'lambda_ground_near_foot', 0.01)) * L_near_foot
            extra_scalars['ground/L_near_foot'] = L_near_foot.detach()

            L_bottom_haze = compute_bottom_haze_loss(
                pred=image,
                gt=gt_image,
                blur_kernel=int(getattr(opt, 'ground_bottom_blur_kernel', 9)),
                start_ratio=float(getattr(opt, 'ground_bottom_start_ratio', 0.45)),
                gamma=float(getattr(opt, 'ground_bottom_gamma', 2.0)),
            )
            reg_term = reg_term + float(getattr(opt, 'lambda_ground_bottom_haze', 0.02)) * L_bottom_haze
            extra_scalars['ground/L_bottom_haze'] = L_bottom_haze.detach()

        loss = base_photometric + reg_term
        loss.backward()

        iter_end.record()

        with torch.no_grad():
            ema_loss_for_log = 0.4 * loss.item() + 0.6 * ema_loss_for_log
            if iteration % 10 == 0:
                print(f"Training progress: {iteration/opt.iterations:.0%} | {iteration}/{opt.iterations} [{iter_start.elapsed_time(iter_end)/1000:.2f}s, Loss={ema_loss_for_log:.7f}]", end='\r')
            if iteration == opt.iterations:
                print()

            training_report(
                tb_writer, iteration, Ll1, loss, l1_loss, iter_start.elapsed_time(iter_end), testing_iterations, scene, render, (pipe, background),
                use_atf, standalone_tcm, use_fusedcorr, fused_use_lf, fused_use_hf,
                ATF, TCM, LFModule, opt, extra_scalars=extra_scalars
            )

            if iteration in saving_iterations:
                print(f"\n[ITER {iteration}] Saving Gaussians")
                scene.save(iteration)
                if use_atf:
                    print(f"\n[ITER {iteration}] Saving ATF")
                    ATF.save_weights(full_args.model_path, iteration)
                if standalone_tcm or fused_use_hf:
                    print(f"\n[ITER {iteration}] Saving TCM/HF")
                    TCM.save_weights(full_args.model_path, iteration)
                if fused_use_lf:
                    print(f"\n[ITER {iteration}] Saving FusedCorrLF")
                    LFModule.save_weights(full_args.model_path, iteration)

            # Densification / pruning from baseline, but guard against missing grad.
            if iteration < opt.densify_until_iter:
                gaussians.max_radii2D[visibility_filter] = torch.max(gaussians.max_radii2D[visibility_filter], radii[visibility_filter])
                if viewspace_point_tensor.grad is not None:
                    gaussians.add_densification_stats(viewspace_point_tensor, visibility_filter)
                else:
                    if not missing_grad_warned:
                        print("[WARN] viewspace_point_tensor.grad is None, skipping densification stats this iteration.")
                        missing_grad_warned = True
                if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
                    size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                    gaussians.densify_and_prune(opt.densify_grad_threshold, 0.005, scene.cameras_extent, size_threshold)
                if iteration % opt.opacity_reset_interval == 0 or (dataset.white_background and iteration == opt.densify_from_iter):
                    gaussians.reset_opacity()

            if iteration < opt.iterations:
                gaussians.optimizer.step()
                gaussians.optimizer.zero_grad(set_to_none=True)
                if use_atf:
                    _opt_step(ATF)
                    _opt_zero_grad(ATF)
                if standalone_tcm or fused_use_hf:
                    _opt_step(TCM)
                    _opt_zero_grad(TCM)
                if fused_use_lf:
                    _opt_step(LFModule)
                    _opt_zero_grad(LFModule)

            if iteration in checkpoint_iterations:
                print(f"\n[ITER {iteration}] Saving Checkpoint")
                torch.save((gaussians.capture(), iteration), scene.model_path + "/chkpnt" + str(iteration) + ".pth")

    training_efficiency_path = save_training_efficiency(
        full_args.model_path,
        training_start_time,
        int(opt.iterations),
        extra={
            "script": os.path.basename(__file__),
            "use_atf": bool(use_atf),
            "use_tcm": bool(use_tcm),
            "use_tempemiss": bool(use_tempemiss),
            "use_fusedcorr": bool(use_fusedcorr),
            "fused_use_lf": bool(fused_use_lf),
            "fused_use_hf": bool(fused_use_hf),
        },
    )
    print(f"[Efficiency] Training time saved to: {training_efficiency_path}")


def main():
    parser = ArgumentParser(description="Thermal3DGS training (fused correction v2)")
    from arguments import ModelParams, OptimizationParams, PipelineParams
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)

    parser.add_argument('--ip', type=str, default="127.0.0.1")
    parser.add_argument('--port', type=int, default=6009)
    parser.add_argument('--debug_from', type=int, default=-1)
    parser.add_argument('--detect_anomaly', action='store_true', default=False)
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[1000, 7000, 15000, 30000])
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[1000, 7000, 15000, 30000])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--start_checkpoint", type=str, default=None)

    parser.add_argument("--use_atf", type=int, choices=[0, 1], default=1)
    parser.add_argument("--use_tcm", type=int, choices=[0, 1], default=1, help="Used only when --use_fusedcorr 0 or as HF backbone")
    parser.add_argument("--use_tempemiss", type=int, choices=[0, 1], default=1)
    parser.add_argument("--use_fusedcorr", type=int, choices=[0, 1], default=1)
    parser.add_argument("--scene_type", type=str, choices=["indoor", "ground_outdoor", "uav"], default="ground_outdoor")
    parser.add_argument("--fused_use_lf", type=int, choices=[-1, 0, 1], default=-1)
    parser.add_argument("--fused_use_hf", type=int, choices=[-1, 0, 1], default=-1)

    parser.add_argument("--outdoor_tempemiss_reg_warmup", type=int, default=4000)

    parser.add_argument("--fused_lf_res", type=int, default=8)
    parser.add_argument("--fused_lf_hidden", type=int, default=16)
    parser.add_argument("--fused_lf_use_fid", type=int, choices=[0, 1], default=1)
    parser.add_argument("--fused_lf_delta_g", type=float, default=0.08)
    parser.add_argument("--fused_lf_delta_b", type=float, default=0.05)
    parser.add_argument("--fused_lf_lr", type=float, default=-1.0)
    parser.add_argument("--fused_lf_strength", type=float, default=1.0)
    parser.add_argument("--fused_lf_warmup", type=int, default=3000)
    parser.add_argument("--fused_lf_ramp", type=int, default=2000)
    parser.add_argument("--lambda_fused_lf", type=float, default=0.05)
    parser.add_argument("--lambda_fused_lf_g", type=float, default=0.1)
    parser.add_argument("--lambda_fused_lf_b", type=float, default=0.1)
    parser.add_argument("--lambda_fused_lf_tv", type=float, default=0.01)
    parser.add_argument("--lambda_fused_lf_coeff", type=float, default=0.01)
    parser.add_argument("--lambda_fused_lf_highpass", type=float, default=0.01)
    parser.add_argument("--fused_lf_highpass_kernel", type=int, default=5)

    parser.add_argument("--fused_hf_strength", type=float, default=1.0)
    parser.add_argument("--fused_hf_hidden", type=int, default=16)
    parser.add_argument("--fused_hf_lr", type=float, default=-1.0)
    parser.add_argument("--fused_hf_res_clip", type=float, default=0.05)
    parser.add_argument("--fused_hf_use_edge", type=int, choices=[0, 1], default=1)
    parser.add_argument("--fused_hf_use_highpass", type=int, choices=[0, 1], default=1)
    parser.add_argument("--fused_hf_warmup", type=int, default=6000)
    parser.add_argument("--fused_hf_ramp", type=int, default=2000)
    parser.add_argument("--fused_edge_floor", type=float, default=0.05)
    parser.add_argument("--fused_edge_gain", type=float, default=6.0)
    parser.add_argument("--fused_edge_blur", type=int, default=3)
    parser.add_argument("--fused_blur_kernel", type=int, default=5)
    parser.add_argument("--lambda_fused_hf", type=float, default=0.05)
    parser.add_argument("--lambda_fused_hf_lowpass", type=float, default=0.01)
    parser.add_argument("--fused_hf_lowpass_kernel", type=int, default=9)

    parser.add_argument("--lambda_ground_near_foot", type=float, default=0.01)
    parser.add_argument("--ground_near_power", type=float, default=1.0)
    parser.add_argument("--ground_radius_thresh", type=float, default=10.0)
    parser.add_argument("--ground_near_eps", type=float, default=1e-6)

    parser.add_argument("--lambda_ground_bottom_haze", type=float, default=0.02)
    parser.add_argument("--ground_bottom_blur_kernel", type=int, default=9)
    parser.add_argument("--ground_bottom_start_ratio", type=float, default=0.45)
    parser.add_argument("--ground_bottom_gamma", type=float, default=2.0)

    args = parser.parse_args()
    args.save_iterations.append(args.iterations)

    print("Optimizing " + args.model_path)
    safe_state(args.quiet)
    try:
        network_gui.init(args.ip, args.port)
    except OSError as e:
        print(f"[network_gui] init failed: {e}. Continue without GUI.")
    torch.autograd.set_detect_anomaly(args.detect_anomaly)

    dataset = lp.extract(args)
    opt = op.extract(args)
    pipe = pp.extract(args)

    opt.use_fusedcorr = bool(args.use_fusedcorr)
    opt.scene_type = args.scene_type
    opt.fused_use_lf = args.fused_use_lf
    opt.fused_use_hf = args.fused_use_hf
    opt.fused_lf_res = args.fused_lf_res
    opt.fused_lf_hidden = args.fused_lf_hidden
    opt.fused_lf_use_fid = args.fused_lf_use_fid
    opt.fused_lf_delta_g = args.fused_lf_delta_g
    opt.fused_lf_delta_b = args.fused_lf_delta_b
    opt.fused_lf_lr = (opt.feature_lr if args.fused_lf_lr <= 0 else args.fused_lf_lr)
    opt.fused_lf_strength = args.fused_lf_strength
    opt.fused_lf_warmup = args.fused_lf_warmup
    opt.fused_lf_ramp = args.fused_lf_ramp
    opt.lambda_fused_lf = args.lambda_fused_lf
    opt.lambda_fused_lf_g = args.lambda_fused_lf_g
    opt.lambda_fused_lf_b = args.lambda_fused_lf_b
    opt.lambda_fused_lf_tv = args.lambda_fused_lf_tv
    opt.lambda_fused_lf_coeff = args.lambda_fused_lf_coeff
    opt.lambda_fused_lf_highpass = args.lambda_fused_lf_highpass
    opt.fused_lf_highpass_kernel = args.fused_lf_highpass_kernel
    opt.fused_hf_strength = args.fused_hf_strength
    opt.fused_hf_hidden = args.fused_hf_hidden
    opt.fused_hf_lr = (opt.feature_lr if args.fused_hf_lr <= 0 else args.fused_hf_lr)
    opt.fused_hf_res_clip = args.fused_hf_res_clip
    opt.fused_hf_use_edge = args.fused_hf_use_edge
    opt.fused_hf_use_highpass = args.fused_hf_use_highpass
    opt.fused_hf_warmup = args.fused_hf_warmup
    opt.fused_hf_ramp = args.fused_hf_ramp
    opt.fused_edge_floor = args.fused_edge_floor
    opt.fused_edge_gain = args.fused_edge_gain
    opt.fused_edge_blur = args.fused_edge_blur
    opt.fused_blur_kernel = args.fused_blur_kernel
    opt.lambda_fused_hf = args.lambda_fused_hf
    opt.lambda_fused_hf_lowpass = args.lambda_fused_hf_lowpass
    opt.fused_hf_lowpass_kernel = args.fused_hf_lowpass_kernel
    opt.lambda_ground_near_foot = args.lambda_ground_near_foot
    opt.ground_near_power = args.ground_near_power
    opt.ground_radius_thresh = args.ground_radius_thresh
    opt.ground_near_eps = args.ground_near_eps
    opt.lambda_ground_bottom_haze = args.lambda_ground_bottom_haze
    opt.ground_bottom_blur_kernel = args.ground_bottom_blur_kernel
    opt.ground_bottom_start_ratio = args.ground_bottom_start_ratio
    opt.ground_bottom_gamma = args.ground_bottom_gamma
    opt.outdoor_tempemiss_reg_warmup = args.outdoor_tempemiss_reg_warmup

    fused_use_lf, fused_use_hf = resolve_fused_flags(args.scene_type, bool(args.use_fusedcorr), args.fused_use_lf, args.fused_use_hf)
    print(f"[Switch] ATF={'ON' if args.use_atf else 'OFF'} | TempEmiss={'ON' if args.use_tempemiss else 'OFF'} | FusedCorr={'ON' if args.use_fusedcorr else 'OFF'} | scene={args.scene_type} | LF={'ON' if fused_use_lf else 'OFF'} | HF={'ON' if fused_use_hf else 'OFF'} | StandaloneTCM={'ON' if (args.use_tcm and not args.use_fusedcorr) else 'OFF'}")

    training(
        args, dataset, opt, pipe,
        args.test_iterations, args.save_iterations, args.checkpoint_iterations, args.start_checkpoint, args.debug_from,
        use_atf=bool(args.use_atf),
        use_tcm=bool(args.use_tcm),
        use_tempemiss=bool(args.use_tempemiss),
        use_fusedcorr=bool(args.use_fusedcorr),
        fused_use_lf=fused_use_lf,
        fused_use_hf=fused_use_hf,
    )


if __name__ == "__main__":
    main()
