# Debug render entry: exports LF/HF intermediate visualization for TI-NSD outdoor analysis.
import os
import time
from argparse import ArgumentParser
from typing import Tuple, Optional

import numpy as np
import torch
import torchvision
from tqdm import tqdm

from scene import Scene, ATFModel, TCMModel
from gaussian_renderer import render, GaussianModel
from arguments import ModelParams, PipelineParams, get_combined_args
from utils.general_utils import safe_state
from models.outdoor_fused_correction_v2 import ContentAwareLowFreqGBField, apply_spatial_gain_bias
from utils.fusedcorr_losses_v2 import compute_edge_mask
from utils.efficiency_metrics import save_render_efficiency


class DummyATF:
    def step(self, xyz, time_input):
        n = xyz.shape[0]
        z = torch.zeros((n, 1), device=xyz.device, dtype=xyz.dtype)
        o = torch.ones((n, 1), device=xyz.device, dtype=xyz.dtype)
        return z, z, o

    def load_weights(self, *args, **kwargs):
        return


class DummyTCM:
    def step(self, x, *args, **kwargs):
        return torch.zeros_like(x)

    def load_weights(self, *args, **kwargs):
        return


class DummyLF:
    def __call__(self, image, fid, alpha=1.0, return_lowres=False):
        device = image.device
        H, W = image.shape[-2], image.shape[-1]
        g_map = torch.ones((1, H, W), device=device, dtype=image.dtype)
        b_map = torch.zeros((1, H, W), device=device, dtype=image.dtype)
        g_low = torch.ones((1, 1, 1, 1), device=device, dtype=image.dtype)
        b_low = torch.zeros((1, 1, 1, 1), device=device, dtype=image.dtype)
        if return_lowres:
            return g_map, b_map, g_low, b_low
        return g_map, b_map

    def load_weights(self, *args, **kwargs):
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



def resolve_fused_flags(scene_type: str, use_fusedcorr: bool, fused_use_lf: int, fused_use_hf: int):
    if not use_fusedcorr:
        return False, False
    if scene_type == 'indoor':
        auto_lf, auto_hf = False, False
    elif scene_type == 'uav':
        auto_lf, auto_hf = True, False
    else:
        auto_lf, auto_hf = True, True
    lf = auto_lf if int(fused_use_lf) < 0 else bool(int(fused_use_lf))
    hf = auto_hf if int(fused_use_hf) < 0 else bool(int(fused_use_hf))
    return lf, hf


# ==================== Debug visualization helpers ====================
def _ensure_3ch(x):
    x = x.detach().float().cpu()
    if x.ndim == 2:
        x = x.unsqueeze(0)
    if x.ndim == 3 and x.shape[0] == 1:
        x = x.repeat(3, 1, 1)
    if x.ndim == 4:
        x = x[0]
        if x.shape[0] == 1:
            x = x.repeat(3, 1, 1)
    return x


def _norm01(x):
    x = x.detach().float()
    x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    mn = x.min()
    mx = x.max()
    return (x - mn) / (mx - mn + 1e-8)


def _save_img(x, path, normalize=False):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if normalize:
        x = _norm01(x)
    x = _ensure_3ch(x).clamp(0.0, 1.0)
    torchvision.utils.save_image(x, path)


def _save_fusedcorr_debug(save_root, idx, base_img, lf_img, final_img, gt, g_map=None, b_map=None, edge_mask=None, hf_res=None, hf_term=None):
    cur = os.path.join(save_root, f'{idx:05d}')
    os.makedirs(cur, exist_ok=True)

    _save_img(base_img, os.path.join(cur, '01_base.png'))
    if g_map is not None:
        _save_img(g_map, os.path.join(cur, '02_lf_gain_norm.png'), normalize=True)
        torch.save(g_map.detach().cpu(), os.path.join(cur, '02_lf_gain.pt'))
    if b_map is not None:
        _save_img(b_map, os.path.join(cur, '03_lf_bias_norm.png'), normalize=True)
        torch.save(b_map.detach().cpu(), os.path.join(cur, '03_lf_bias.pt'))
    _save_img(lf_img, os.path.join(cur, '04_lf_corrected.png'))
    if edge_mask is not None:
        _save_img(edge_mask, os.path.join(cur, '05_edge_mask.png'), normalize=True)
        torch.save(edge_mask.detach().cpu(), os.path.join(cur, '05_edge_mask.pt'))
    if hf_res is not None:
        _save_img(torch.abs(hf_res), os.path.join(cur, '06_hf_residual_abs_norm.png'), normalize=True)
        torch.save(hf_res.detach().cpu(), os.path.join(cur, '06_hf_residual.pt'))
    if hf_term is not None:
        _save_img(torch.abs(hf_term), os.path.join(cur, '06_hf_term_abs_norm.png'), normalize=True)
        torch.save(hf_term.detach().cpu(), os.path.join(cur, '06_hf_term.pt'))
    _save_img(final_img, os.path.join(cur, '07_final.png'))
    _save_img(gt, os.path.join(cur, '08_gt.png'))


def _should_save_fused_vis(args, idx):
    if not bool(getattr(args, 'save_fused_vis', False)):
        return False
    indices = getattr(args, 'fused_vis_indices', [])
    if indices is None or len(indices) == 0:
        return True
    return int(idx) in set(int(i) for i in indices)
# ==================== End debug helpers ====================


def render_set(model_path, load2gpu_on_the_fly: bool, name: str, iteration: int, views, gaussians, pipeline, background,
               use_atf: bool, use_fusedcorr: bool, fused_use_lf: bool, fused_use_hf: bool,
               ATF, TCM, LFModule, args):
    out_root = os.path.join(model_path, name, f"ours_{iteration}")
    render_path = os.path.join(out_root, "renders")
    gts_path = os.path.join(out_root, "gt")
    os.makedirs(render_path, exist_ok=True)
    os.makedirs(gts_path, exist_ok=True)

    render_time_list = []
    for idx, view in enumerate(tqdm(views, desc=f"Rendering {name}")):
        if load2gpu_on_the_fly:
            view.load2device()

        d_rgb = 1.0
        if use_atf:
            fid = view.fid
            xyz = gaussians.get_xyz
            time_input = fid.unsqueeze(0).expand(xyz.shape[0], -1)
            torch.cuda.synchronize()
            start = time.time()
            abs_v, sca_v, d = ATF.step(xyz, time_input)
            d_rgb = torch.exp((abs_v + sca_v) * d)
        else:
            torch.cuda.synchronize()
            start = time.time()

        results = render(view, gaussians, pipeline, background, d_rgb)
        base_img = torch.clamp(results['render'], 0.0, 1.0)
        img = base_img
        lf_img = base_img
        g_map = None
        b_map = None
        edge_mask = None
        hf_res = None
        hf_term = None

        if use_fusedcorr:
            if fused_use_lf:
                g_map, b_map = LFModule(img, view.fid, alpha=float(getattr(args, 'fused_lf_strength', 1.0)))
                lf_img = apply_spatial_gain_bias(img, g_map, b_map, clamp=True)
                img = lf_img
            if fused_use_hf:
                edge_mask = compute_edge_mask(
                    img,
                    floor=float(getattr(args, 'fused_edge_floor', 0.05)),
                    gain=float(getattr(args, 'fused_edge_gain', 6.0)),
                    blur_kernel=int(getattr(args, 'fused_edge_blur', 3)),
                    detach_input=True,
                )
                hf_res = TCM.step(img, edge_mask=edge_mask)
                hf_term = float(getattr(args, 'fused_hf_strength', 1.0)) * edge_mask * hf_res
                img = (img + hf_term).clamp(0.0, 1.0)

        torch.cuda.synchronize()
        end = time.time()
        render_time_list.append((end - start) * 1000)

        gt = view.original_image[0:3, :, :]
        torchvision.utils.save_image(img, os.path.join(render_path, '{0:05d}.png'.format(idx)))
        torchvision.utils.save_image(gt, os.path.join(gts_path, '{0:05d}.png'.format(idx)))

        if _should_save_fused_vis(args, idx):
            vis_root = getattr(args, 'fused_vis_dir', '')
            if vis_root is None or vis_root == '':
                vis_root = os.path.join(out_root, 'fusedcorr_vis')
            _save_fusedcorr_debug(
                vis_root,
                idx,
                base_img=base_img,
                lf_img=lf_img,
                final_img=img,
                gt=gt,
                g_map=g_map,
                b_map=b_map,
                edge_mask=edge_mask,
                hf_res=hf_res,
                hf_term=hf_term,
            )

    with open(os.path.join(out_root, "render_time.txt"), 'w') as f:
        for t in render_time_list:
            f.write(f"{t:.2f}ms\n")
        if len(render_time_list) > 5:
            f.write(f"Mean time: {np.mean(render_time_list[5:]):.2f}ms\n")
        else:
            f.write(f"Mean time: {np.mean(render_time_list):.2f}ms\n")

    render_efficiency_path = save_render_efficiency(
        out_root,
        name,
        int(iteration),
        render_time_list,
        warmup=5,
        extra={
            "script": os.path.basename(__file__),
            "use_atf": bool(use_atf),
            "use_fusedcorr": bool(use_fusedcorr),
            "fused_use_lf": bool(fused_use_lf),
            "fused_use_hf": bool(fused_use_hf),
        },
    )
    print(f"[Efficiency] Render FPS saved to: {render_efficiency_path}")


def main():
    parser = ArgumentParser('Render (temp/emiss + fused correction v2)')
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)

    parser.add_argument('--iteration', default=-1, type=int)
    parser.add_argument('--skip_train', action='store_true', default=False)
    parser.add_argument('--skip_test', action='store_true', default=False)
    parser.add_argument('--quiet', action='store_true')
    parser.add_argument('--use_atf', type=int, choices=[0, 1], default=1)
    parser.add_argument('--use_tempemiss', type=int, choices=[0, 1], default=0)
    parser.add_argument('--use_fusedcorr', type=int, choices=[0, 1], default=1)
    parser.add_argument('--scene_type', type=str, choices=['indoor', 'ground_outdoor', 'uav'], default='ground_outdoor')
    parser.add_argument('--fused_use_lf', type=int, choices=[-1, 0, 1], default=-1)
    parser.add_argument('--fused_use_hf', type=int, choices=[-1, 0, 1], default=-1)
    parser.add_argument('--fused_lf_res', type=int, default=8)
    parser.add_argument('--fused_lf_hidden', type=int, default=16)
    parser.add_argument('--fused_lf_use_fid', type=int, choices=[0,1], default=1)
    parser.add_argument('--fused_lf_delta_g', type=float, default=0.08)
    parser.add_argument('--fused_lf_delta_b', type=float, default=0.05)
    parser.add_argument('--fused_lf_strength', type=float, default=1.0)
    parser.add_argument('--fused_hf_strength', type=float, default=1.0)
    parser.add_argument('--fused_hf_hidden', type=int, default=16)
    parser.add_argument('--fused_hf_res_clip', type=float, default=0.05)
    parser.add_argument('--fused_hf_use_edge', type=int, choices=[0, 1], default=1)
    parser.add_argument('--fused_hf_use_highpass', type=int, choices=[0, 1], default=1)
    parser.add_argument('--fused_edge_floor', type=float, default=0.05)
    parser.add_argument('--fused_edge_gain', type=float, default=6.0)
    parser.add_argument('--fused_edge_blur', type=int, default=3)
    parser.add_argument('--save_fused_vis', action='store_true', default=False)
    parser.add_argument('--fused_vis_dir', type=str, default='')
    parser.add_argument('--fused_vis_indices', type=int, nargs='*', default=[])

    args = get_combined_args(parser)
    safe_state(args.quiet)

    use_atf = bool(args.use_atf)
    use_tempemiss = bool(args.use_tempemiss)
    use_fusedcorr = bool(args.use_fusedcorr)
    fused_use_lf, fused_use_hf = resolve_fused_flags(args.scene_type, use_fusedcorr, args.fused_use_lf, args.fused_use_hf)

    print(f"[Switch] ATF={'ON' if use_atf else 'OFF'} | TempEmiss={'ON' if use_tempemiss else 'OFF'} | FusedCorr={'ON' if use_fusedcorr else 'OFF'} | scene={args.scene_type} | LF={'ON' if fused_use_lf else 'OFF'} | HF={'ON' if fused_use_hf else 'OFF'}")

    dataset = model.extract(args)
    pipe = pipeline.extract(args)

    if use_tempemiss:
        from scene.gaussian_model_tempemiss import GaussianModelTempEmiss
        gaussians = GaussianModelTempEmiss(dataset.sh_degree, use_tempemiss=True)
    else:
        gaussians = GaussianModel(dataset.sh_degree)

    scene = Scene(dataset, gaussians, load_iteration=args.iteration, shuffle=False)
    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device='cuda')

    ATF = ATFModel(dataset.is_blender) if use_atf else DummyATF()
    TCM = FusedHFResidualNet(
        hidden=int(args.fused_hf_hidden),
        res_clip=float(args.fused_hf_res_clip),
        use_edge=bool(int(args.fused_hf_use_edge)),
        use_highpass=bool(int(args.fused_hf_use_highpass)),
        blur_kernel=int(args.fused_edge_blur),
    ).cuda() if fused_use_hf else DummyTCM()
    LFModule = ContentAwareLowFreqGBField(
        res=int(args.fused_lf_res),
        hidden=int(args.fused_lf_hidden),
        delta_g=float(args.fused_lf_delta_g),
        delta_b=float(args.fused_lf_delta_b),
        use_fid=bool(int(args.fused_lf_use_fid)),
        constrain=True,
    ).cuda() if fused_use_lf else DummyLF()

    if use_atf:
        try:
            ATF.load_weights(dataset.model_path)
        except Exception as e:
            print(f"[WARN] ATF load failed ({e}), fallback OFF")
            use_atf = False
            ATF = DummyATF()
    if fused_use_hf:
        try:
            TCM.load_weights(dataset.model_path, iteration=scene.loaded_iter)
        except Exception as e:
            print(f"[WARN] TCM load failed ({e}), fallback HF OFF")
            fused_use_hf = False
            TCM = DummyTCM()
    if fused_use_lf:
        try:
            LFModule.load_weights(dataset.model_path, iteration=scene.loaded_iter)
        except Exception as e:
            print(f"[WARN] FusedCorrLF load failed ({e}), fallback LF OFF")
            fused_use_lf = False
            LFModule = DummyLF()

    load2gpu_on_the_fly = bool(getattr(dataset, 'load2gpu_on_the_fly', False))

    if not args.skip_train:
        render_set(dataset.model_path, load2gpu_on_the_fly, 'train', scene.loaded_iter, scene.getTrainCameras(), gaussians, pipe, background,
                   use_atf, use_fusedcorr, fused_use_lf, fused_use_hf, ATF, TCM, LFModule, args)
    if not args.skip_test:
        render_set(dataset.model_path, load2gpu_on_the_fly, 'test', scene.loaded_iter, scene.getTestCameras(), gaussians, pipe, background,
                   use_atf, use_fusedcorr, fused_use_lf, fused_use_hf, ATF, TCM, LFModule, args)
    print('Rendering complete.')


if __name__ == '__main__':
    main()
