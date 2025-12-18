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
import torch.nn.functional as F
from torch.autograd import Variable
from math import exp
try:
    from diff_gaussian_rasterization._C import fusedssim, fusedssim_backward
except:
    pass

C1 = 0.01 ** 2
C2 = 0.03 ** 2

class FusedSSIMMap(torch.autograd.Function):
    @staticmethod
    def forward(ctx, C1, C2, img1, img2):
        ssim_map = fusedssim(C1, C2, img1, img2)
        ctx.save_for_backward(img1.detach(), img2)
        ctx.C1 = C1
        ctx.C2 = C2
        return ssim_map

    @staticmethod
    def backward(ctx, opt_grad):
        img1, img2 = ctx.saved_tensors
        C1, C2 = ctx.C1, ctx.C2
        grad = fusedssim_backward(C1, C2, img1, img2, opt_grad)
        return None, None, grad, None

def l1_loss(network_output, gt):
    return torch.abs((network_output - gt)).mean()

def hybrid_loss(rendered_image, gt_image, uncertainty_map, lambda_hybrid=0.8):
    """
    안정적인 학습을 위해 L1 손실과 NLL(Negative Log-Likelihood) 손실을 결합합니다.

    Args:
        rendered_image (torch.Tensor): 렌더링된 이미지.
        gt_image (torch.Tensor): 원본 이미지.
        uncertainty_map (torch.Tensor): 렌더링된 불확실성(분산) 맵.
        lambda_hybrid (float): NLL 손실의 가중치. 0.0이면 순수 L1, 1.0이면 순수 NLL.

    Returns:
        torch.Tensor: 최종 하이브리드 손실 값.
        dict: 로깅을 위한 개별 손실 값 딕셔너리.
    """
    # 안정적인 계산을 위해 작은 epsilon 추가
    uncertainty_map_stable = uncertainty_map + 1e-8
    
    # 1. NLL 손실 계산
    # NLL = 0.5 * (오차^2 / 분산 + log(분산))
    l2_error = (rendered_image - gt_image) ** 2
    nll_loss_map = 0.5 * (l2_error / uncertainty_map_stable**2 + torch.log(uncertainty_map_stable**2))
    nll = nll_loss_map.mean()
    
    # 2. L1 손실 계산
    l1 = l1_loss(rendered_image, gt_image)
    
    # 3. 두 손실을 가중 평균하여 최종 하이브리드 손실 계산
    final_loss = (1.0 - lambda_hybrid) * l1 + lambda_hybrid * nll
    
    # Tensorboard 로깅을 위한 딕셔너리 반환
    loss_dict = {
        "l1_loss_in_hybrid": l1.item(),
        "nll_loss": nll.item()
    }
    
    return final_loss, loss_dict

def l2_loss(network_output, gt):
    return ((network_output - gt) ** 2).mean()

def gaussian(window_size, sigma):
    gauss = torch.Tensor([exp(-(x - window_size // 2) ** 2 / float(2 * sigma ** 2)) for x in range(window_size)])
    return gauss / gauss.sum()

def create_window(window_size, channel):
    _1D_window = gaussian(window_size, 1.5).unsqueeze(1)
    _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
    window = Variable(_2D_window.expand(channel, 1, window_size, window_size).contiguous())
    return window

def ssim(img1, img2, window_size=11, size_average=True):
    channel = img1.size(-3)
    window = create_window(window_size, channel)

    if img1.is_cuda:
        window = window.cuda(img1.get_device())
    window = window.type_as(img1)

    return _ssim(img1, img2, window, window_size, channel, size_average)

def _ssim(img1, img2, window, window_size, channel, size_average=True):
    mu1 = F.conv2d(img1, window, padding=window_size // 2, groups=channel)
    mu2 = F.conv2d(img2, window, padding=window_size // 2, groups=channel)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(img1 * img1, window, padding=window_size // 2, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=window_size // 2, groups=channel) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=window_size // 2, groups=channel) - mu1_mu2

    C1 = 0.01 ** 2
    C2 = 0.03 ** 2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))

    if size_average:
        return ssim_map.mean()
    else:
        return ssim_map.mean(1).mean(1).mean(1)


def fast_ssim(img1, img2):
    ssim_map = FusedSSIMMap.apply(C1, C2, img1, img2)
    return ssim_map.mean()
