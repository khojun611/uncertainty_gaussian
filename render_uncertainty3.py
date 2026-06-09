"""
render_uncertainty3.py
- Uncertainty × Visibility × SH Higher-order Energy
- SH 고차 성분 에너지가 큰 Gaussian = view-dependent appearance가 강함 = 반사 가능성 높음
- 이 세 가지를 결합하여 반사 영역을 더 강인하게 감지
"""

import torch
from scene import Scene
import os
from tqdm import tqdm
from os import makedirs
from gaussian_renderer import render
import torchvision
from utils.general_utils import safe_state
from argparse import ArgumentParser
from arguments import ModelParams, PipelineParams, get_combined_args
from gaussian_renderer import GaussianModel
import numpy as np
import matplotlib.cm as cm
import torch.nn.functional as F
import cv2

try:
    from diff_gaussian_rasterization import SparseGaussianAdam
    SPARSE_ADAM_AVAILABLE = True
except:
    SPARSE_ADAM_AVAILABLE = False

def apply_colormap(tensor_gray, cmap='turbo', vmin=None, vmax=None, robust=True):
    if not isinstance(tensor_gray, torch.Tensor) or tensor_gray.numel() == 0:
        return torch.zeros(3, 256, 256)

    x = tensor_gray.squeeze().detach().float().cpu().numpy()

    if vmin is None or vmax is None:
        if robust:
            finite = x[np.isfinite(x)]
            if len(finite) == 0:
                vmin2, vmax2 = 0.0, 1.0
            else:
                vmin2, vmax2 = np.percentile(finite, (1, 99))
        else:
            vmin2, vmax2 = float(np.nanmin(x)), float(np.nanmax(x))
        if vmin is None: vmin = vmin2
        if vmax is None: vmax = vmax2

    x = np.clip((x - vmin) / (vmax - vmin + 1e-8), 0, 1)
    colormap = cm.get_cmap(cmap)
    colored = colormap(x)[..., :3]
    return torch.from_numpy(colored).permute(2, 0, 1).cuda()


# --- SH Higher-order Energy ---

def get_sh_energy(gaussians):
    """
    SH 고차 성분(features_rest)의 L2 norm을 per-Gaussian으로 계산.
    고차 에너지가 클수록 view-dependent appearance가 강함 → 반사 가능성 높음.
    반환: (N,) tensor, 0~1 정규화
    """
    sh_rest = gaussians.get_features_rest  # (N, num_coeffs, 3)
    # per-Gaussian L2 norm across all higher-order coefficients
    energy = (sh_rest ** 2).sum(dim=(1, 2))  # (N,)
    # robust normalization
    e_min = torch.quantile(energy, 0.01)
    e_max = torch.quantile(energy, 0.99)
    energy_norm = ((energy - e_min) / (e_max - e_min + 1e-8)).clamp(0, 1)
    return energy_norm


# --- Visibility ---

def get_visibility_counts(gaussians, views, pipeline, background):
    device = torch.device("cuda")
    vis_counts = torch.zeros(gaussians.get_xyz.shape[0], device=device)

    print("[INFO] Pre-calculating visibility across all views...")
    with torch.no_grad():
        for view in tqdm(views, desc="Visibility pass"):
            render_pkg = render(view, gaussians, pipeline, background)
            radii = render_pkg["radii"]
            vis_counts[radii > 0] += 1

    return vis_counts


# --- Advanced NMS with SH energy ---

def get_advanced_nms_prompts(gaussians, viewpoint_cam, vis_counts, sh_energy,
                              top_k_points=10, dist_threshold=0.1, min_vis_ratio=0.3):
    """
    Score = Uncertainty × Visibility × SH_energy
    - Uncertainty 높음: 학습이 어려운 영역
    - Visibility 높음: 노이즈가 아닌 실제 영역
    - SH energy 높음: view-dependent → 반사
    """
    xyz = gaussians.get_xyz
    uncertainty = gaussians.get_uncertainty.squeeze()

    max_vis = vis_counts.max()
    vis_ratio = vis_counts / (max_vis + 1e-8)

    # 3중 결합 점수
    combined_score = uncertainty * vis_ratio * sh_energy

    # 최소 가시성 필터
    valid_mask = vis_ratio > min_vis_ratio
    combined_score[~valid_mask] = 0

    # 1. 정렬
    conf_scores, indices = torch.sort(combined_score, descending=True)
    sorted_xyz = xyz[indices]

    selected_xyz = []
    check_limit = min(5000, len(sorted_xyz))
    remaining_indices = list(range(check_limit))

    # 2. 3D NMS
    while len(remaining_indices) > 0 and len(selected_xyz) < top_k_points:
        best_idx = remaining_indices.pop(0)
        if conf_scores[best_idx] <= 0: break

        current_point = sorted_xyz[best_idx]
        selected_xyz.append(current_point)

        if len(remaining_indices) == 0: break

        other_points = sorted_xyz[remaining_indices]
        dists = torch.norm(other_points - current_point.unsqueeze(0), dim=1)

        mask = dists > dist_threshold
        remaining_indices = [remaining_indices[i] for i, m in enumerate(mask) if m]

    if not selected_xyz: return None

    # 3. 2D 투영
    points_3d = torch.stack(selected_xyz)
    points_homo = torch.cat([points_3d, torch.ones((points_3d.shape[0], 1), device="cuda")], dim=-1)
    points_ndc = points_homo @ viewpoint_cam.full_proj_transform
    points_ndc = points_ndc[:, :3] / (points_ndc[:, 3:4] + 1e-8)

    w, h = viewpoint_cam.image_width, viewpoint_cam.image_height
    px = (points_ndc[:, 0] + 1.0) * w / 2.0
    py = (points_ndc[:, 1] + 1.0) * h / 2.0

    valid_mask = (px >= 0) & (px < w) & (py >= 0) & (py < h)
    if valid_mask.sum() == 0: return None

    return torch.stack([px[valid_mask], py[valid_mask]], dim=-1).detach().cpu().numpy()


# --- Main Rendering Loop ---

def render_set(model_path, name, iteration, views, gaussians, pipeline, background, train_test_exp, separate_sh):
    base_out = os.path.join(model_path, name, f"ours_{iteration}")
    paths = {k: os.path.join(base_out, k) for k in [
        "renders", "gt", "uncertainty", "uncertainty_raw", "sh_energy", "prompts_npy", "prompts_vis"
    ]}
    for p in paths.values(): makedirs(p, exist_ok=True)

    # 1. 사전 계산
    vis_counts = get_visibility_counts(gaussians, views, pipeline, background)
    sh_energy = get_sh_energy(gaussians)

    max_vis = vis_counts.max()
    vis_ratio = vis_counts / (max_vis + 1e-8)

    print(f"[INFO] SH energy: min={sh_energy.min():.4f}, max={sh_energy.max():.4f}, mean={sh_energy.mean():.4f}")
    print(f"[INFO] Vis ratio: min={vis_ratio.min():.4f}, max={vis_ratio.max():.4f}, mean={vis_ratio.mean():.4f}")

    for idx, view in enumerate(tqdm(views, desc="Final rendering")):
        render_pkg = render(view, gaussians, pipeline, background, use_trained_exp=train_test_exp, separate_sh=separate_sh)
        rendering = render_pkg["render"]
        gt_image = view.original_image[0:3, :, :]
        base_name, _ = os.path.splitext(view.image_name)

        # --- Uncertainty map (weighted: unc × vis × sh_energy) ---
        if "rgb_uncertainty_map" in render_pkg:
            unc = render_pkg["rgb_uncertainty_map"]
            if unc.ndim == 2:
                unc = unc.unsqueeze(0)

            # Raw uncertainty map 저장
            unc_raw_color = apply_colormap(unc, cmap="turbo")
            torchvision.utils.save_image(
                unc_raw_color, os.path.join(paths["uncertainty_raw"], base_name + ".png")
            )

            # Weighted uncertainty map (unc × vis × sh_energy) splatting
            uncertainty_3d = gaussians.get_uncertainty.squeeze()
            weighted_unc_3d = uncertainty_3d * vis_ratio * sh_energy

            original_unc = gaussians._uncertainty.data.clone()
            gaussians._uncertainty.data = weighted_unc_3d.unsqueeze(-1)
            weighted_render_pkg = render(view, gaussians, pipeline, background, use_trained_exp=train_test_exp, separate_sh=separate_sh)
            gaussians._uncertainty.data = original_unc

            if "rgb_uncertainty_map" in weighted_render_pkg:
                unc_weighted = weighted_render_pkg["rgb_uncertainty_map"]
                if unc_weighted.ndim == 2:
                    unc_weighted = unc_weighted.unsqueeze(0)
                unc_color = apply_colormap(unc_weighted, cmap="turbo")
            else:
                unc_color = apply_colormap(unc, cmap="turbo")

            torchvision.utils.save_image(
                unc_color, os.path.join(paths["uncertainty"], base_name + ".png")
            )

            # npy 저장 (weighted uncertainty map)
            if "rgb_uncertainty_map" in weighted_render_pkg:
                unc_npy = weighted_render_pkg["rgb_uncertainty_map"].squeeze().detach().cpu().numpy()
            else:
                unc_npy = unc.squeeze().detach().cpu().numpy()
            np.save(os.path.join(paths["uncertainty"], base_name + ".npy"), unc_npy)

        # --- SH energy map splatting ---
        # SH energy를 uncertainty 채널에 임시 넣어서 2D로 splatting
        original_unc = gaussians._uncertainty.data.clone()
        gaussians._uncertainty.data = sh_energy.unsqueeze(-1)
        sh_render_pkg = render(view, gaussians, pipeline, background, use_trained_exp=train_test_exp, separate_sh=separate_sh)
        gaussians._uncertainty.data = original_unc

        if "rgb_uncertainty_map" in sh_render_pkg:
            sh_map = sh_render_pkg["rgb_uncertainty_map"]
            if sh_map.ndim == 2:
                sh_map = sh_map.unsqueeze(0)
            sh_color = apply_colormap(sh_map, cmap="magma")
            torchvision.utils.save_image(
                sh_color, os.path.join(paths["sh_energy"], base_name + ".png")
            )

        # 이미지 저장
        torchvision.utils.save_image(rendering, os.path.join(paths["renders"], base_name + ".png"))
        torchvision.utils.save_image(gt_image, os.path.join(paths["gt"], base_name + ".png"))

        # --- Prompt 추출 (3중 score: unc × vis × sh_energy) ---
        prompts = get_advanced_nms_prompts(
            gaussians, view, vis_counts, sh_energy,
            top_k_points=8, dist_threshold=0.1, min_vis_ratio=0.3
        )

        if prompts is not None:
            np.save(os.path.join(paths["prompts_npy"], base_name + ".npy"), prompts)

            vis_img = (gt_image.detach().cpu().permute(1, 2, 0).numpy().clip(0, 1) * 255).astype(np.uint8)
            vis_img = cv2.cvtColor(vis_img, cv2.COLOR_RGB2BGR)

            for p in prompts:
                px, py = int(p[0]), int(p[1])
                cv2.drawMarker(vis_img, (px, py), (0, 255, 255),
                               markerType=cv2.MARKER_TILTED_CROSS,
                               markerSize=30, thickness=5)
                cv2.circle(vis_img, (px, py), radius=15, color=(0, 0, 255), thickness=4)

            cv2.imwrite(os.path.join(paths["prompts_vis"], base_name + ".png"), vis_img)


def render_sets(dataset, iteration, pipeline, skip_train, skip_test, separate_sh):
    with torch.no_grad():
        gaussians = GaussianModel(dataset.sh_degree)
        scene = Scene(dataset, gaussians, load_iteration=iteration, shuffle=False)
        bg = torch.tensor([1,1,1] if dataset.white_background else [0,0,0], dtype=torch.float32, device="cuda")

        if not skip_train:
             render_set(dataset.model_path, "train", scene.loaded_iter, scene.getTrainCameras(), gaussians, pipeline, bg, dataset.train_test_exp, separate_sh)
        if not skip_test:
             render_set(dataset.model_path, "test", scene.loaded_iter, scene.getTestCameras(), gaussians, pipeline, bg, dataset.train_test_exp, separate_sh)


if __name__ == "__main__":
    parser = ArgumentParser()
    lp = ModelParams(parser, sentinel=True)
    pp = PipelineParams(parser)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--skip_train", action="store_true")
    parser.add_argument("--skip_test", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    args = get_combined_args(parser)
    safe_state(args.quiet)
    render_sets(lp.extract(args), args.iteration, pp.extract(args), args.skip_train, args.skip_test, SPARSE_ADAM_AVAILABLE)
