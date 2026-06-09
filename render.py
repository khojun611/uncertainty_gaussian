#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import os
from os import makedirs
from argparse import ArgumentParser

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
import matplotlib.cm as cm
from tqdm import tqdm

from scene import Scene
from gaussian_renderer import render, GaussianModel
from utils.general_utils import safe_state
from arguments import ModelParams, PipelineParams, get_combined_args

try:
    from diff_gaussian_rasterization import SparseGaussianAdam
    SPARSE_ADAM_AVAILABLE = True
except:
    SPARSE_ADAM_AVAILABLE = False
from typing import Optional


# -----------------------------
# Uncertainty visualization utils
# -----------------------------
def apply_colormap_unc(
    tensor_gray: torch.Tensor,
    cmap: str = "magma",
    robust: bool = True,
    qmin: float = 1.0,
    qmax: float = 99.0,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    mode: str = "log",
    gamma: float = 0.6,
    eps: float = 1e-8,
):
    """
    tensor_gray: (1,H,W) or (H,W) or (C,H,W)
    returns: (3,H,W) on same device as input
    """
    if not isinstance(tensor_gray, torch.Tensor) or tensor_gray.numel() == 0:
        H = tensor_gray.shape[-2] if getattr(tensor_gray, "ndim", 0) >= 2 else 256
        W = tensor_gray.shape[-1] if getattr(tensor_gray, "ndim", 0) >= 2 else 256
        return torch.zeros(3, H, W, device="cuda")

    x = tensor_gray.detach()
    if x.ndim == 3 and x.shape[0] != 1:
        x = x.mean(dim=0, keepdim=True)
    if x.ndim == 2:
        x = x[None, ...]

    device = x.device
    x_cpu = x.squeeze(0).float().cpu().numpy()

    # robust range
    if robust:
        lo = float(np.percentile(x_cpu, qmin))
        hi = float(np.percentile(x_cpu, qmax))
        if hi <= lo + eps:
            lo, hi = float(x_cpu.min()), float(x_cpu.max())
    else:
        lo = float(x_cpu.min()) if vmin is None else float(vmin)
        hi = float(x_cpu.max()) if vmax is None else float(vmax)

    if vmin is not None:
        lo = float(vmin)
    if vmax is not None:
        hi = float(vmax)

    hi = max(hi, lo + eps)

    # normalize [0,1]
    x_cpu = np.clip(x_cpu, lo, hi)
    x_cpu = (x_cpu - lo) / (hi - lo)

    # perceptual transform
    if mode == "log":
        x_cpu = np.log1p(9.0 * x_cpu) / np.log1p(9.0)
    elif mode == "gamma":
        x_cpu = np.power(x_cpu, gamma)

    colormap = cm.get_cmap(cmap)
    colored = colormap(x_cpu)[..., :3]  # (H,W,3)

    out = torch.from_numpy(colored).permute(2, 0, 1).to(device=device)
    return out


def overlay_heatmap_on_rgb(rgb: torch.Tensor, heat_rgb: torch.Tensor, alpha: float = 0.55):
    """
    rgb: (3,H,W) in [0,1]
    heat_rgb: (3,H,W) in [0,1]
    """
    rgb = rgb.clamp(0.0, 1.0)
    heat_rgb = heat_rgb.clamp(0.0, 1.0)
    return (1.0 - alpha) * rgb + alpha * heat_rgb


# -----------------------------
# Rendering
# -----------------------------
def render_set(model_path, name, iteration, views, gaussians, pipeline, background, train_test_exp, separate_sh):
    render_path = os.path.join(model_path, name, f"ours_{iteration}", "renders")
    gts_path = os.path.join(model_path, name, f"ours_{iteration}", "gt")
    uncertainty_path = os.path.join(model_path, name, f"ours_{iteration}", "uncertainty")

    makedirs(render_path, exist_ok=True)
    makedirs(gts_path, exist_ok=True)
    makedirs(uncertainty_path, exist_ok=True)

    for _, view in enumerate(tqdm(views, desc=f"Rendering {name}")):
        render_pkg = render(view, gaussians, pipeline, background, use_trained_exp=train_test_exp, separate_sh=separate_sh)
        rendering = render_pkg["render"]  # (3,H,W) in [0,1]
        gt = view.original_image[0:3, :, :]

        base_name, _ = os.path.splitext(view.image_name)
        file_name = base_name + ".png"
        npy_file_name = base_name + ".npy"

        # If train_test_exp is enabled, take right half (GraphDECO convention)
        if train_test_exp:
            rendering = rendering[..., rendering.shape[-1] // 2:]
            gt = gt[..., gt.shape[-1] // 2:]

        torchvision.utils.save_image(rendering, os.path.join(render_path, file_name))
        torchvision.utils.save_image(gt, os.path.join(gts_path, file_name))

        # Uncertainty save (npy + colored png + overlay)
        unc = render_pkg.get("rgb_uncertainty_map", None)
        if unc is not None:
            # Match crop if needed
            if train_test_exp:
                unc = unc[..., unc.shape[-1] // 2:]

            # Save raw .npy
            unc_np = unc.squeeze().detach().float().cpu().numpy()
            np.save(os.path.join(uncertainty_path, npy_file_name), unc_np)

            # Colored heatmap (magma)
            heat = apply_colormap_unc(
                unc,
                cmap="magma",
                robust=False,     # <- 핵심
                vmin=0.0,
                vmax=0.1,         # <- 너가 원래 쓰던 범위
                mode="linear"     # <- log 끄기
            )
            torchvision.utils.save_image(heat, os.path.join(uncertainty_path, base_name + "_magma.png"))

            # Overlay on rendered RGB
            overlay = overlay_heatmap_on_rgb(rendering.detach(), heat, alpha=0.55)
            torchvision.utils.save_image(overlay, os.path.join(uncertainty_path, base_name + "_overlay.png"))


def render_sets(dataset: ModelParams, iteration: int, pipeline: PipelineParams, skip_train: bool, skip_test: bool, separate_sh: bool):
    with torch.no_grad():
        gaussians = GaussianModel(dataset.sh_degree)
        scene = Scene(dataset, gaussians, load_iteration=iteration, shuffle=False)

        bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
        background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

        if not skip_train:
            render_set(
                dataset.model_path, "train", scene.loaded_iter, scene.getTrainCameras(),
                gaussians, pipeline, background, dataset.train_test_exp, separate_sh
            )

        if not skip_test:
            render_set(
                dataset.model_path, "test", scene.loaded_iter, scene.getTestCameras(),
                gaussians, pipeline, background, dataset.train_test_exp, separate_sh
            )


if __name__ == "__main__":
    parser = ArgumentParser(description="Rendering script parameters")
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--skip_train", action="store_true")
    parser.add_argument("--skip_test", action="store_true")
    parser.add_argument("--quiet", action="store_true")

    args = get_combined_args(parser)
    print("Rendering " + args.model_path)

    safe_state(args.quiet)

    render_sets(
        model.extract(args),
        args.iteration,
        pipeline.extract(args),
        args.skip_train,
        args.skip_test,
        SPARSE_ADAM_AVAILABLE
    )
