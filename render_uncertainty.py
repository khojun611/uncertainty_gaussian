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

def apply_colormap(tensor_gray, cmap='viridis', vmin=None, vmax=None):
    if not isinstance(tensor_gray, torch.Tensor) or tensor_gray.numel() == 0:
        return torch.zeros(3, tensor_gray.shape[-2] if tensor_gray.ndim >= 2 else 256, tensor_gray.shape[-1] if tensor_gray.ndim >= 2 else 256)
    
    tensor_np = tensor_gray.squeeze().cpu().numpy()
    if vmin is None: vmin = tensor_np.min()
    if vmax is None: vmax = tensor_np.max()
    
    tensor_np = np.clip(tensor_np, vmin, vmax)
    if vmax > vmin:
        tensor_np = (tensor_np - vmin) / (vmax - vmin)
    
    colormap = cm.get_cmap(cmap)
    colored_image = colormap(tensor_np)[:, :, :3]
    return torch.from_numpy(colored_image).permute(2, 0, 1).cuda()

def get_nms_3d_prompts(gaussians, viewpoint_cam, top_k_points=10, dist_threshold=0.1):
    """
    3D NMS 기반 프롬프트 추출:
    1. Uncertainty가 높은 순서대로 가우시안 정렬
    2. 가장 높은 점을 선택하고 반경 dist_threshold 내의 다른 점들은 제거(억제)
    3. 중복되지 않는 핵심 포인트들만 2D로 투영
    """
    xyz = gaussians.get_xyz  # [N, 3]
    uncertainty = gaussians.get_uncertainty.squeeze()  # [N]

    # 1. Uncertainty 기준으로 내림차순 정렬
    conf_scores, indices = torch.sort(uncertainty, descending=True)
    sorted_xyz = xyz[indices]

    selected_xyz = []
    
    # 계산 효율을 위해 상위 10,000개만 후보군으로 검사
    check_limit = min(10000, len(sorted_xyz))
    remaining_indices = list(range(check_limit))

    # 2. 3D NMS 로직 수행
    while len(remaining_indices) > 0 and len(selected_xyz) < top_k_points:
        best_idx = remaining_indices.pop(0) # 현재 남은 점 중 최고 uncertainty
        current_point = sorted_xyz[best_idx]
        selected_xyz.append(current_point)
        
        if len(remaining_indices) == 0:
            break
            
        # 남은 점들과의 거리 계산
        other_points = sorted_xyz[remaining_indices]
        dists = torch.norm(other_points - current_point.unsqueeze(0), dim=1)
        
        # 거리 임계값보다 가까운 점들은 인덱스에서 제거 (억제)
        # mask가 True인 것(멀리 있는 것)만 유지
        mask = dists > dist_threshold
        new_remaining = []
        for i, keep in enumerate(mask):
            if keep:
                new_remaining.append(remaining_indices[i])
        remaining_indices = new_remaining

    if not selected_xyz:
        return None

    # 3. 선택된 3D 핵심 포인트들을 2D 투영
    points_3d = torch.stack(selected_xyz)
    points_homo = torch.cat([points_3d, torch.ones((points_3d.shape[0], 1), device="cuda")], dim=-1)
    points_ndc = points_homo @ viewpoint_cam.full_proj_transform
    points_ndc = points_ndc[:, :3] / points_ndc[:, 3:4]
    
    width, height = viewpoint_cam.image_width, viewpoint_cam.image_height
    pixel_x = (points_ndc[:, 0] + 1.0) * width / 2.0
    pixel_y = (points_ndc[:, 1] + 1.0) * height / 2.0
    
    # 카메라 화각(FOV) 내부에 들어오는 점만 필터링
    valid_mask = (pixel_x >= 0) & (pixel_x < width) & (pixel_y >= 0) & (pixel_y < height)
    if valid_mask.sum() == 0: return None
    
    return torch.stack([pixel_x[valid_mask], pixel_y[valid_mask]], dim=-1).detach().cpu().numpy()

def render_set(model_path, name, iteration, views, gaussians, pipeline, background, train_test_exp, separate_sh):
    render_path = os.path.join(model_path, name, "ours_{}".format(iteration), "renders")
    gts_path = os.path.join(model_path, name, "ours_{}".format(iteration), "gt")
    uncertainty_path = os.path.join(model_path, name, "ours_{}".format(iteration), "uncertainty")
    prompt_npy_path = os.path.join(model_path, name, "ours_{}".format(iteration), "prompts_npy")
    prompt_vis_path = os.path.join(model_path, name, "ours_{}".format(iteration), "prompts_vis")

    makedirs(render_path, exist_ok=True); makedirs(gts_path, exist_ok=True)
    makedirs(uncertainty_path, exist_ok=True); makedirs(prompt_npy_path, exist_ok=True); makedirs(prompt_vis_path, exist_ok=True)

    for idx, view in enumerate(tqdm(views, desc="Rendering progress")):
        render_pkg = render(view, gaussians, pipeline, background, use_trained_exp=train_test_exp, separate_sh=separate_sh)
        rendering = render_pkg["render"]
        gt = view.original_image[0:3, :, :]
        base_name, _ = os.path.splitext(view.image_name)
        
        # 1. 렌더링 결과 저장
        torchvision.utils.save_image(rendering, os.path.join(render_path, base_name + ".png"))
        torchvision.utils.save_image(gt, os.path.join(gts_path, base_name + ".png"))
        
        # Uncertainty 맵 저장 (Raw & Colored)
        if "rgb_uncertainty_map" in render_pkg and render_pkg["rgb_uncertainty_map"] is not None:
            u_map = render_pkg["rgb_uncertainty_map"]
            np.save(os.path.join(uncertainty_path, base_name + ".npy"), u_map.squeeze().cpu().numpy())
            torchvision.utils.save_image(apply_colormap(u_map, cmap='jet', vmin=0.0, vmax=0.1), os.path.join(uncertainty_path, base_name + ".png"))

        # 2. [Refined] 3D NMS 기반 프롬프트 추출
        # dist_threshold(0.1)를 조절하여 점들 사이의 최소 간격을 설정할 수 있습니다.
        prompts = get_nms_3d_prompts(gaussians, view, top_k_points=8, dist_threshold=0.1)

        if prompts is not None:
            # SAM 프롬프트용 2D 좌표 저장
            np.save(os.path.join(prompt_npy_path, base_name + ".npy"), prompts)
            
            # 시각화 이미지 생성
            vis_img = (rendering.detach().cpu().permute(1, 2, 0).numpy().clip(0, 1) * 255).astype(np.uint8)
            vis_img = cv2.cvtColor(vis_img, cv2.COLOR_RGB2BGR)
            
            for p in prompts:
                # 강조된 십자 마커와 원 그리기
                px, py = int(p[0]), int(p[1])
                cv2.drawMarker(vis_img, (px, py), (0, 255, 255), markerType=cv2.MARKER_CROSS, markerSize=12, thickness=2)
                cv2.circle(vis_img, (px, py), 6, (0, 0, 255), 1)
                
            cv2.imwrite(os.path.join(prompt_vis_path, base_name + ".png"), vis_img)

def render_sets(dataset : ModelParams, iteration : int, pipeline : PipelineParams, skip_train : bool, skip_test : bool, separate_sh: bool):
    with torch.no_grad():
        gaussians = GaussianModel(dataset.sh_degree)
        scene = Scene(dataset, gaussians, load_iteration=iteration, shuffle=False)
        bg_color = [1,1,1] if dataset.white_background else [0, 0, 0]
        background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

        if not skip_train:
             render_set(dataset.model_path, "train", scene.loaded_iter, scene.getTrainCameras(), gaussians, pipeline, background, dataset.train_test_exp, separate_sh)
        if not skip_test:
             render_set(dataset.model_path, "test", scene.loaded_iter, scene.getTestCameras(), gaussians, pipeline, background, dataset.train_test_exp, separate_sh)

if __name__ == "__main__":
    parser = ArgumentParser(description="Testing script parameters")
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--skip_train", action="store_true")
    parser.add_argument("--skip_test", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    args = get_combined_args(parser)
    safe_state(args.quiet)
    render_sets(model.extract(args), args.iteration, pipeline.extract(args), args.skip_train, args.skip_test, SPARSE_ADAM_AVAILABLE)