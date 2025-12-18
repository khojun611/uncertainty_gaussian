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
try:
    from diff_gaussian_rasterization import SparseGaussianAdam
    SPARSE_ADAM_AVAILABLE = True
except:
    SPARSE_ADAM_AVAILABLE = False
# --- ▼▼▼ 이 부분을 추가하세요 ▼▼▼ ---
import numpy as np
import matplotlib.cm as cm
import torch.nn.functional as F

def apply_colormap(tensor_gray, cmap='viridis', vmin=None, vmax=None):
    """단일 채널 텐서에 컬러맵을 적용하여 시각화용 이미지로 변환합니다."""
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
# --- ▲▲▲ 여기까지 추가 ▲▲▲ ---

def render_set(model_path, name, iteration, views, gaussians, pipeline, background, train_test_exp, separate_sh):
    render_path = os.path.join(model_path, name, "ours_{}".format(iteration), "renders")
    gts_path = os.path.join(model_path, name, "ours_{}".format(iteration), "gt")
    # <<-- 1. Uncertainty 맵 저장 경로 추가 -->>
    uncertainty_path = os.path.join(model_path, name, "ours_{}".format(iteration), "uncertainty")

    makedirs(render_path, exist_ok=True)
    makedirs(gts_path, exist_ok=True)
    # <<-- 2. Uncertainty 폴더 생성 -->>
    makedirs(uncertainty_path, exist_ok=True)

    for idx, view in enumerate(tqdm(views, desc="Rendering progress")):
        # <<-- 3. render 함수가 전체 딕셔너리를 반환하도록 수정 -->>
        render_pkg = render(view, gaussians, pipeline, background, use_trained_exp=train_test_exp, separate_sh=separate_sh)
        rendering = render_pkg["render"]
        gt = view.original_image[0:3, :, :]
        
        

         # --- ▼▼▼ 이 부분을 수정하세요 ▼▼▼ ---
        
        # 1. 원본 파일명에서 확장자를 분리합니다.
        base_name, _ = os.path.splitext(view.image_name)
        
        # 2. 새로운 파일명을 생성합니다.
        file_name = base_name + ".png" 
        npy_file_name = base_name + ".npy"

        if args.train_test_exp:
            rendering = rendering[..., rendering.shape[-1] // 2:]
            gt = gt[..., gt.shape[-1] // 2:]
        
        # 1. 렌더링된 RGB 이미지 저장
        torchvision.utils.save_image(rendering, os.path.join(render_path, file_name))
        
        # 2. 원본 GT 이미지 저장
        torchvision.utils.save_image(gt, os.path.join(gts_path, file_name))
        
        # 3. Uncertainty 맵 저장
        if "rgb_uncertainty_map" in render_pkg and render_pkg["rgb_uncertainty_map"] is not None:
            uncertainty_map = render_pkg["rgb_uncertainty_map"]
            
            # .npy 파일 저장 (파일명 변경)
            uncertainty_numpy = uncertainty_map.squeeze().cpu().numpy()
            npy_path = os.path.join(uncertainty_path, npy_file_name)
            np.save(npy_path, uncertainty_numpy)
            
            # .png 파일 저장 (파일명 변경)
            uncertainty_colored = apply_colormap(uncertainty_map, cmap='jet', vmin=0.0, vmax=0.1)
            png_path = os.path.join(uncertainty_path, file_name)
            torchvision.utils.save_image(uncertainty_colored, png_path)

        # --- ▲▲▲ 여기까지 수정 ▲▲▲ ---
            
            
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
    # Set up command line argument parser
    parser = ArgumentParser(description="Testing script parameters")
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--skip_train", action="store_true")
    parser.add_argument("--skip_test", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    args = get_combined_args(parser)
    print("Rendering " + args.model_path)

    # Initialize system state (RNG)
    safe_state(args.quiet)

    render_sets(model.extract(args), args.iteration, pipeline.extract(args), args.skip_train, args.skip_test, SPARSE_ADAM_AVAILABLE)