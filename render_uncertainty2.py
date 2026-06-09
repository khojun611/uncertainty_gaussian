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
            # 렌더링 결과에서 radii(가우시안의 2D 크기)를 가져옴
            render_pkg = render(view, gaussians, pipeline, background)
            radii = render_pkg["radii"]
            # 화면 내에 존재(radii > 0)하는 가우시안 카운트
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
    
    # 가시성 비율 계산 (전체 시점 중 몇 %나 보였는가)
    max_vis = vis_counts.max()
    vis_ratio = vis_counts / (max_vis + 1e-8)
    
    # 최종 점수 계산: Uncertainty * Visibility
    # 배경 노이즈(낮은 가시성)는 점수가 급격히 깎임
    combined_score = uncertainty * vis_ratio
    
    # 최소 가시성 필터: 너무 적은 시점에서만 보이는 점은 노이즈로 간주하고 제거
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
        if conf_scores[best_idx] <= 0: break # 점수가 0이면 중단
        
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
    paths = {k: os.path.join(base_out, k) for k in ["renders", "gt", "uncertainty", "prompts_npy", "prompts_vis"]}
    for p in paths.values(): makedirs(p, exist_ok=True)

    # 1. 시점 가시성 사전 계산 (전체 뷰 활용)
    vis_counts = get_visibility_counts(gaussians, views, pipeline, background)

    for idx, view in enumerate(tqdm(views, desc="Final rendering")):
        render_pkg = render(view, gaussians, pipeline, background, use_trained_exp=train_test_exp, separate_sh=separate_sh)
        rendering = render_pkg["render"]
        
        # GT 이미지 가져오기 (0:3 채널 사용)
        gt_image = view.original_image[0:3, :, :] 
        
        base_name, _ = os.path.splitext(view.image_name)
        
        
        # --- uncertainty map 컬러 시각화 저장 (순수 uncertainty, visibility weighting 없음) ---
        if "rgb_uncertainty_map" in render_pkg:
            unc = render_pkg["rgb_uncertainty_map"]  # shape: (1,H,W) 또는 (H,W)일 수 있음
            if unc.ndim == 2:
                unc = unc.unsqueeze(0)

            np.save(os.path.join(paths["uncertainty"], base_name + ".npy"),
                    unc.squeeze().detach().cpu().numpy())

            unc_color = apply_colormap(unc, cmap="turbo")
            torchvision.utils.save_image(
                unc_color, os.path.join(paths["uncertainty"], base_name + ".png")
            )
        # 이미지 저장
        torchvision.utils.save_image(rendering, os.path.join(paths["renders"], base_name + ".png"))
        torchvision.utils.save_image(gt_image, os.path.join(paths["gt"], base_name + ".png")) # GT 저장

        # 2. Advanced NMS 추출 (Visibility 가중치 적용)
        # min_vis_ratio는 전체 카메라 중 최소 30%는 봐야 한다는 뜻 (조절 가능)
        prompts = get_advanced_nms_prompts(gaussians, view, vis_counts, top_k_points=10, dist_threshold=0.1, min_vis_ratio=0.3)

        if prompts is not None:
            np.save(os.path.join(paths["prompts_npy"], base_name + ".npy"), prompts)
            
            # --- ▼ 이 부분이 수정되었습니다 ▼ ---
            # 시각화 베이스 이미지를 rendering이 아닌 gt_image로 설정
            # gt_image는 대개 [0, 1] 범위의 텐서이므로 동일하게 처리
            vis_img = (gt_image.detach().cpu().permute(1, 2, 0).numpy().clip(0, 1) * 255).astype(np.uint8)
            
            # OpenCV는 BGR을 사용하므로 RGB에서 BGR로 변환
            vis_img = cv2.cvtColor(vis_img, cv2.COLOR_RGB2BGR)
            
            for p in prompts:
                # 좌표를 정수로 변환
                px, py = int(p[0]), int(p[1])

                # 1. 십자 마커 크기 키우기 (markerSize: 15 -> 80, thickness: 2 -> 5)
                cv2.drawMarker(vis_img, (px, py), (0, 255, 255), 
                               markerType=cv2.MARKER_TILTED_CROSS, 
                               markerSize=30,    # 이 값을 키우면 별 모양이 커집니다.
                               thickness=5)      # 선의 굵기도 함께 키워야 선명합니다.

                # 2. 원 크기 키우기 (radius: 8 -> 50, thickness: 1 -> 4)
                cv2.circle(vis_img, (px, py), 
                           radius=15,            # 원의 반지름입니다.
                           color=(0, 0, 255), 
                           thickness=4)          # 선의 굵기입니다.
            
            # 시각화 결과 저장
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