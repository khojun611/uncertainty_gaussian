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

def hybrid_loss(rendered_image, gt_image, uncertainty_map, lambda_hybrid=0.8, lambda_unc_reg=0.01):
    """
    L1 + NLL + Uncertainty Regularization 결합 손실.

    Args:
        rendered_image: 렌더링된 이미지
        gt_image: GT 이미지
        uncertainty_map: 렌더링된 불확실성(σ) 맵
        lambda_hybrid: NLL 가중치 (0=순수L1, 1=순수NLL)
        lambda_unc_reg: uncertainty regularization 가중치 (σ 무한 증가 방지)
    """
    uncertainty_map_stable = uncertainty_map + 1e-8

    # 1. NLL: 0.5 * (error²/σ² + log(σ²))
    l2_error = (rendered_image - gt_image) ** 2
    nll_loss_map = 0.5 * (l2_error / uncertainty_map_stable**2 + torch.log(uncertainty_map_stable**2))
    nll = nll_loss_map.mean()

    # 2. L1
    l1 = l1_loss(rendered_image, gt_image)

    # 3. Uncertainty regularization: σ가 무한히 커지는 trivial solution 방지
    unc_reg = uncertainty_map_stable.mean()

    # 4. 최종 손실
    final_loss = (1.0 - lambda_hybrid) * l1 + lambda_hybrid * nll + lambda_unc_reg * unc_reg

    loss_dict = {
        "l1_loss_in_hybrid": l1.item(),
        "nll_loss": nll.item(),
        "unc_reg": unc_reg.item()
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

def uncertainty_weighted_ssim(img1, img2, uncertainty_map, window_size=11):
    """
    Uncertainty-aware SSIM: σ가 높은 영역은 SSIM 패널티를 줄임.
    weight = 1/σ (정규화) → 확실한 영역의 SSIM 오차에 더 집중.
    """
    channel = img1.size(-3)
    window = create_window(window_size, channel)
    if img1.is_cuda:
        window = window.cuda(img1.get_device())
    window = window.type_as(img1)

    ssim_map = _ssim(img1, img2, window, window_size, channel, size_average=False)  # (B,) or (C,H,W)

    # ssim_map: (C, H, W) → per-pixel SSIM
    # uncertainty_map: (1, H, W) → broadcast
    inv_unc = 1.0 / (uncertainty_map + 1e-8)  # 확실할수록 가중치 높음
    inv_unc = inv_unc / (inv_unc.mean() + 1e-8)  # 정규화 (평균=1)

    weighted_ssim = (ssim_map * inv_unc).mean()
    return weighted_ssim
