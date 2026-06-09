import torch
import argparse
from PIL import Image
import numpy as np
from torchvision.transforms import functional as TF
import os
from PIL import Image, ImageOps
# 이 스크립트를 실행하려면 timm과 scikit-image가 필요합니다.
# pip install timm scikit-image


def pad_to_multiple_pil(pil_img, mult_h, mult_w):
    W, H = pil_img.size
    pad_h = (mult_h - (H % mult_h)) % mult_h
    pad_w = (mult_w - (W % mult_w)) % mult_w
    if pad_h == 0 and pad_w == 0:
        return pil_img, (0, 0)
    # 오른쪽/아래 방향으로만 패딩
    padded = ImageOps.expand(pil_img, border=(0, 0, pad_w, pad_h), fill=0)
    return padded, (pad_h, pad_w)

def pad_to_multiple_tensor_chw(tensor_chw, mult_h, mult_w, mode='constant', value=0.0):
    # tensor: (C,H,W)
    _, H, W = tensor_chw.shape
    pad_h = (mult_h - (H % mult_h)) % mult_h
    pad_w = (mult_w - (W % mult_w)) % mult_w
    if pad_h == 0 and pad_w == 0:
        return tensor_chw, (0, 0)
    # pad = (left, right, top, bottom)
    padded = TF.pad(tensor_chw, (0, pad_w, 0, pad_h), padding_mode=mode, fill=value if mode=='constant' else None)
    return padded, (pad_h, pad_w)

def unpad_chw(tensor_chw, pad_hw):
    # pad_hw: (pad_h, pad_w), crop 원본 크기로 되돌리기
    pad_h, pad_w = pad_hw
    if pad_h == 0 and pad_w == 0:
        return tensor_chw
    C, H, W = tensor_chw.shape
    return tensor_chw[:, :H - pad_h, :W - pad_w]

def load_dinov2_model(model_name='dinov2_vitl14'):
    """사전 학습된 DINOv2 모델을 로드합니다."""
    print(f"Loading DINOv2 model: {model_name}...")
    try:
        dinov2_model = torch.hub.load('facebookresearch/dinov2', model_name).cuda().eval()
        print("DINOv2 model loaded successfully.")
        return dinov2_model
    except Exception as e:
        print(f"Error loading DINOv2 model: {e}")
        exit()

def prepare_image_for_dino(pil_image):
    """PIL 이미지를 DINO 입력 형식에 맞는 텐서로 변환합니다."""
    img_tensor = TF.to_tensor(pil_image).unsqueeze(0).cuda()
    return img_tensor



@torch.no_grad()
def create_metallic_map_patchwise(args):
    """패치 단위 DINO 특징을 이용해 Metallic 맵을 생성합니다."""
    
    dino_model = load_dinov2_model()
    patch_size = dino_model.patch_embed.patch_size[0]
    
    print(f"Loading RGB image from: {args.rgb_image_path}")
    rgb_image_pil = Image.open(args.rgb_image_path).convert("RGB")
    
    # --- ▼▼▼ 이 부분을 추가/수정하세요 ▼▼▼ ---

    # 1. 원래 이미지 크기 저장
    original_H, original_W = rgb_image_pil.height, rgb_image_pil.width
    print(f"Original image size: {original_W}x{original_H}")

    # 2) 패치 크기
    patch_size = dino_model.patch_embed.patch_size[0]

    # 3) PIL 이미지 패딩 (오른쪽/아래) → 14의 배수 보장
    rgb_image_pil_padded, pad_hw = pad_to_multiple_pil(rgb_image_pil, patch_size, patch_size)
    H, W = rgb_image_pil_padded.height, rgb_image_pil_padded.width
    print(f"Padded image size (to multiple of {patch_size}): {W}x{H}")

    print(f"Loading uncertainty map from: {args.uncertainty_map_path}")
    uncertainty_array = np.load(args.uncertainty_map_path)  # (H0,W0) 또는 (C,H0,W0)
    uncertainty = torch.from_numpy(uncertainty_array).float()

    # 4) Uncertainty 맵 텐서화 (C,H,W)로 맞추기
    if uncertainty.ndim == 2:
        uncertainty = uncertainty.unsqueeze(0)  # (1,H0,W0)
    elif uncertainty.ndim == 3 and uncertainty.shape[0] not in (1,3):
        # (H,W,C)로 들어왔다면 (C,H,W)로 permute
        uncertainty = uncertainty.permute(2,0,1).contiguous()

    # 5) Uncertainty도 동일 패딩
    uncertainty, _ = pad_to_multiple_tensor_chw(uncertainty, patch_size, patch_size, mode='constant', value=0.0)
    uncertainty = uncertainty.cuda()

    # 6) DINO 입력 준비 (패딩된 PIL → 텐서)
    dino_input_tensor = TF.to_tensor(rgb_image_pil_padded).unsqueeze(0).cuda()  # (1,3,H,W)
    
    # ... (이하 코드는 거의 동일) ...

    features_dict = dino_model.forward_features(dino_input_tensor)
    patch_features = features_dict['x_norm_patchtokens']
    num_patches_h = H // patch_size
    num_patches_w = W // patch_size
    patch_features = patch_features.reshape(num_patches_h, num_patches_w, -1)
    
    print("Identifying seed patches from uncertainty map...")
    # 리사이즈된 uncertainty 맵 사용
    uncertainty_patches = uncertainty_tensor_resized.unfold(0, patch_size, patch_size).unfold(1, patch_size, patch_size)
    mean_uncertainty_per_patch = uncertainty_patches.mean(dim=(2, 3))
    
    threshold = torch.quantile(mean_uncertainty_per_patch, args.seed_quantile)
    seed_patch_mask = mean_uncertainty_per_patch > threshold
    
    seed_features = patch_features[seed_patch_mask]
    if seed_features.shape[0] == 0:
        print(f"Error: No seed patches found with quantile {args.seed_quantile}. Try a lower value.")
        return
        
    target_feature = torch.mean(seed_features, dim=0)
    
    print("Calculating patch-wise similarity...")
    similarity_map_patchwise = torch.nn.functional.cosine_similarity(
        patch_features, target_feature.unsqueeze(0).unsqueeze(0), dim=-1
    )

    metallic_patch_mask = (similarity_map_patchwise > args.similarity_thresh).float()
    
    print("Generating final pixel-level mask...")
    # ... metallic_patch_mask -> final_mask (패딩된 해상도 기준) ...
    final_mask = metallic_patch_mask.unsqueeze(0).unsqueeze(0)  # (1,1,Hp,Wp)
    # 패치→픽셀 업샘플 (여기서는 이미 패딩된 해상도와 맞다면 생략 가능)
    final_mask_px = torch.nn.functional.interpolate(final_mask, size=(H, W), mode='nearest').squeeze(0).squeeze(0)  # (Hp, Wp)

    # 7) 원본 크기로 언패딩(크롭)
    final_mask_px = final_mask_px.unsqueeze(0)  # (1,Hp,Wp) -> unpad 함수는 (C,H,W) 기대
    final_mask_px = unpad_chw(final_mask_px, pad_hw).squeeze(0)  # (H0,W0)

    # 8) 저장
    os.makedirs(os.path.dirname(args.output_path), exist_ok=True)
    TF.to_pil_image(final_mask_px.cpu().clamp(0,1)).save(args.output_path)
    print(f"✅ Success! Patch-wise metallic map saved to: {args.output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate a patch-wise metallic/reflection map using DINO.")
    
    parser.add_argument("--rgb_image_path", type=str, required=True, help="Path to the input RGB image file.")
    parser.add_argument("--uncertainty_map_path", type=str, required=True, help="Path to the input uncertainty map .npy file.")
    parser.add_argument("--output_path", type=str, default="output/metallic_map_patchwise.png", help="Path to save the final metallic map.")
    
    parser.add_argument("--seed_quantile", type=float, default=0.90, help="Quantile (0.0 to 1.0) to select seed patches. Default is 0.95 (top 5%).")
    parser.add_argument("--similarity_thresh", type=float, default=0.8, help="Cosine similarity threshold (0.0 to 1.0) for patch classification.")
    
    args = parser.parse_args()
    create_metallic_map_patchwise(args)