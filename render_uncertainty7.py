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
            vmin2, vmax2 = np.percentile(x[np.isfinite(x)], (1, 99))
        else:
            vmin2, vmax2 = float(np.nanmin(x)), float(np.nanmax(x))
        if vmin is None: vmin = vmin2
        if vmax is None: vmax = vmax2

    x = np.clip((x - vmin) / (vmax - vmin + 1e-8), 0, 1)
    colormap = cm.get_cmap(cmap)
    colored = colormap(x)[..., :3]
    return torch.from_numpy(colored).permute(2, 0, 1).cuda()


# --- [Advanced] Visibility & NMS Logic ---

def get_visibility_counts(gaussians, views, pipeline, background):
    """
    모든 카메라 시점에서 각 가우시안이 렌더링에 몇 번 참여했는지 계산합니다.
    논문용 명칭: Multi-view Observation Consistency Filter
    """
    device = torch.device("cuda")
    vis_counts = torch.zeros(gaussians.get_xyz.shape[0], device=device)

    print("[INFO] Pre-calculating visibility across all views...")
    with torch.no_grad():
        for view in tqdm(views, desc="Visibility pass"):
            render_pkg = render(view, gaussians, pipeline, background)
            radii = render_pkg["radii"]
            vis_counts[radii > 0] += 1

    return vis_counts

def get_advanced_nms_prompts(gaussians, viewpoint_cam, vis_counts, top_k_points=10, dist_threshold=0.1, min_vis_ratio=0.3):
    """
    1. Uncertainty * Visibility 가중치 계산
    2. 다수 시점에서 관찰되지 않은 가우시안(노이즈) 제거
    3. 3D NMS 수행
    """
    xyz = gaussians.get_xyz
    uncertainty = gaussians.get_uncertainty.squeeze()

    max_vis = vis_counts.max()
    vis_ratio = vis_counts / (max_vis + 1e-8)

    combined_score = uncertainty * vis_ratio

    valid_mask = vis_ratio > min_vis_ratio
    combined_score[~valid_mask] = 0

    conf_scores, indices = torch.sort(combined_score, descending=True)
    sorted_xyz = xyz[indices]

    selected_xyz = []
    check_limit = min(5000, len(sorted_xyz))
    remaining_indices = list(range(check_limit))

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
    paths = {k: os.path.join(base_out, k) for k in ["renders", "gt", "uncertainty", "uncertainty_overlay", "prompts_npy", "prompts_vis"]}
    for p in paths.values(): makedirs(p, exist_ok=True)

    # 1. 시점 가시성 사전 계산 (전체 뷰 활용)
    vis_counts = get_visibility_counts(gaussians, views, pipeline, background)

    for idx, view in enumerate(tqdm(views, desc="Final rendering")):
        render_pkg = render(view, gaussians, pipeline, background, use_trained_exp=train_test_exp, separate_sh=separate_sh)
        rendering = render_pkg["render"]

        gt_image = view.original_image[0:3, :, :]

        base_name, _ = os.path.splitext(view.image_name)


        # --- uncertainty map 시각화 (UC 높은 영역 어둡게) ---
        if "rgb_uncertainty_map" in render_pkg:
            unc = render_pkg["rgb_uncertainty_map"]
            if unc.ndim == 2:
                unc = unc.unsqueeze(0)

            # raw uncertainty npy 저장
            np.save(os.path.join(paths["uncertainty"], base_name + ".npy"),
                    unc.squeeze().detach().cpu().numpy())

            # percentile 정규화
            x = unc.squeeze().detach().float().cpu().numpy()
            finite = x[np.isfinite(x)]
            vmin, vmax = np.percentile(finite, (1, 99))
            x_norm = np.clip((x - vmin) / (vmax - vmin + 1e-8), 0, 1)
            # 0.5 이상 → 선형으로 파란색까지 감소 (0.5→0.2, 1.0→0.0)
            high_mask = x_norm >= 0.3
            x_norm[high_mask] = 0.2 * (1.0 - (x_norm[high_mask] - 0.5) / 0.5)
            colormap = cm.get_cmap("turbo")
            colored = colormap(x_norm)[..., :3]
            # UC가 높은 영역을 더 어둡게: 원본 정규화값 기준으로 darkening factor 적용
            x_orig = np.clip((x - vmin) / (vmax - vmin + 1e-8), 0, 1)
            # UC 0.5 이상부터 점점 어두워짐 (0.5→1.0 밝기, 1.0→0.15 밝기)
            dark_factor = np.where(x_orig >= 0.5, 1.0 - 0.95 * (x_orig - 0.5) / 0.5, 1.0)
            colored = colored * dark_factor[..., np.newaxis]
            unc_color = torch.from_numpy(colored).permute(2, 0, 1).float().cuda()
            torchvision.utils.save_image(
                unc_color, os.path.join(paths["uncertainty"], base_name + ".png")
            )

            # GT + uncertainty 오버레이 저장
            alpha = 0.4  # uncertainty 오버레이 투명도 (0=GT만, 1=UC맵만)
            overlay = (1 - alpha) * gt_image.float().cpu() + alpha * unc_color.cpu()
            overlay = overlay.clamp(0, 1)
            torchvision.utils.save_image(
                overlay, os.path.join(paths["uncertainty_overlay"], base_name + ".png")
            )
        # 이미지 저장
        torchvision.utils.save_image(rendering, os.path.join(paths["renders"], base_name + ".png"))
        torchvision.utils.save_image(gt_image, os.path.join(paths["gt"], base_name + ".png"))

        # 2. Advanced NMS 추출 (Visibility 가중치 적용)
        prompts = get_advanced_nms_prompts(gaussians, view, vis_counts, top_k_points=10, dist_threshold=0.1, min_vis_ratio=0.3)

        if prompts is not None:
            np.save(os.path.join(paths["prompts_npy"], base_name + ".npy"), prompts)

            vis_img = (gt_image.detach().cpu().permute(1, 2, 0).numpy().clip(0, 1) * 255).astype(np.uint8)
            vis_img = cv2.cvtColor(vis_img, cv2.COLOR_RGB2BGR)

            for p in prompts:
                px, py = int(p[0]), int(p[1])

                cv2.drawMarker(vis_img, (px, py), (0, 255, 255),
                               markerType=cv2.MARKER_TILTED_CROSS,
                               markerSize=30,
                               thickness=5)

                cv2.circle(vis_img, (px, py),
                           radius=15,
                           color=(0, 0, 255),
                           thickness=4)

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
