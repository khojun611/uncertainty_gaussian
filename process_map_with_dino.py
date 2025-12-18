import os
import sys
import time
import math
import argparse
import numpy as np
import torch
from PIL import Image
from torchvision.transforms import functional as TF
from skimage.measure import label
from skimage import color, filters, morphology, segmentation


# pip install timm scikit-image
# (옵션) timm을 사용할 수 있게 하려면 설치 필요

def compute_specular_prior(rgb_np):
    """
    rgb_np: HxWx3, [0,1]
    반환: specular_score (HxW, 0~1)
    아이디어: 밝음↑(V), 채도↓(1-S), 국소 하이라이트(밝음-블러), 엣지(소벨)
    """
    hsv = color.rgb2hsv(rgb_np)
    H_, S, V = hsv[...,0], hsv[...,1], hsv[...,2]

    # 저주파 제거로 하이라이트 잔차 추출
    V_blur = filters.gaussian(V, sigma=3.0, preserve_range=True)
    highlight = np.clip(V - V_blur, 0, None)

    # 엣지(소벨)로 경계 강조
    edges = filters.sobel(V)

    # 스코어 결합: 밝음 * (1-채도) * (하이라이트 + 엣지)
    score = (V.clip(0,1)) * (1.0 - S.clip(0,1)) * (0.6*highlight + 0.4*edges)
    # 정규화
    smin, smax = np.percentile(score, 1), np.percentile(score, 99)
    spec = (score - smin) / (smax - smin + 1e-8)
    spec = np.clip(spec, 0, 1)
    return spec

def fuse_prob_map(sim_map, unc_map, spec_map, w_sim=1.2, w_unc=0.8, w_spec=1.0, bias=-0.5):
    """
    sim_map, unc_map, spec_map: HxW float in [0,1]
    로지스틱 결합으로 확률 출력
    """
    z = w_sim*sim_map + w_unc*unc_map + w_spec*spec_map + bias
    prob = 1.0/(1.0 + np.exp(-z))
    return prob

def postprocess_mask(prob, seed_mask, min_size=500, hole_size=800, close_radius=3, use_crf=True, rgb_np=None):
    """
    확률맵→마스크 후처리:
      - 시드 보존
      - Otsu로 자동 임계
      - 팽창/닫기, 작은 조각 제거/구멍 메움
      - (옵션) DenseCRF 경계 스냅
    """
    from skimage.filters import threshold_otsu

    # 1) 초기 이진화
    try:
        t = threshold_otsu(prob)
    except ValueError:
        t = 0.5
    init = (prob > t).astype(np.uint8)

    # 2) 시드 강제 포함
    init[seed_mask.cpu().numpy().astype(bool)] = 1

    # 3) 모폴로지
    selem = morphology.disk(close_radius)
    closed = morphology.closing(init, selem)
    closed = morphology.remove_small_holes(closed.astype(bool), area_threshold=hole_size)
    closed = morphology.remove_small_objects(closed.astype(bool), min_size=min_size)

    mask = closed.astype(np.uint8)

    # 4) (옵션) DenseCRF
    if use_crf and rgb_np is not None:
        try:
            import pydensecrf.densecrf as dcrf
            from pydensecrf.utils import unary_from_softmax, create_pairwise_bilateral

            H, W = mask.shape
            # 두 클래스 소프트맥스: [2, H*W]
            # 클래스1(반사체) 확률=prob, 클래스0=1-prob
            Q = np.stack([1.0 - prob, prob], axis=0).reshape(2, -1).astype(np.float32)
            d = dcrf.DenseCRF2D(W, H, 2)
            U = unary_from_softmax(Q)
            d.setUnaryEnergy(U)
            feats = create_pairwise_bilateral(sdims=(3,3), schan=(5,5,5), img=(rgb_np*255).astype(np.uint8), chdim=2)
            d.addPairwiseEnergy(feats, compat=3)
            Q2 = d.inference(5)
            prob_crf = np.array(Q2[1]).reshape(H, W)
            mask = (prob_crf > 0.5).astype(np.uint8)
        except Exception:
            # CRF 미설치/실패 시 그대로 사용
            pass

    return mask


def log(msg):
    print(msg, flush=True)

def load_dinov2_model(model_name='dinov2_vitl14', source='hub'):
    """
    source: 'hub' | 'timm' | 'skip'
    'hub'  -> torch.hub (facebookresearch/dinov2)
    'timm' -> timm vit-large dinov2 가중치
    'skip' -> DINO를 건너뜀 (seed mask만 출력)
    """
    if source == 'skip':
        log("[DINO] Skipping model load (source=skip).")
        return None, None

    if source == 'hub':
        log(f"[DINO] Loading via torch.hub: {model_name} ...")
        try:
            # hub 로딩이 막혀 무한대기하는 환경을 대비해, 1분 타임아웃 안내 로그
            start = time.time()
            model = torch.hub.load('facebookresearch/dinov2', model_name).cuda().eval()
            elapsed = time.time() - start
            log(f"[DINO] Loaded (hub) in {elapsed:.1f}s")
            # hub 모델은 대체로 patch_embed와 forward_features dict를 제공합니다.
            return model, 'hub'
        except Exception as e:
            log(f"[DINO][hub] Failed: {e}")
            log("[DINO] Falling back to timm ...")
            source = 'timm'  # fallthrough

    if source == 'timm':
        try:
            import timm
        except ImportError:
            log("[DINO][timm] timm not installed. Run: pip install timm")
            return None, None

        # timm 모델 이름은 다음 중 하나를 권장 (가중치 자동 다운로드 필요)
        # 'vit_large_patch14_dinov2'
        model_name_timm = 'vit_large_patch14_dinov2'
        log(f"[DINO] Loading via timm: {model_name_timm} ...")
        try:
            model = timm.create_model(model_name_timm, pretrained=True).cuda().eval()
            log("[DINO] Loaded (timm).")
            return model, 'timm'
        except Exception as e:
            log(f"[DINO][timm] Failed: {e}")
            return None, None

def prepare_image_for_dino(pil_image, size_hw):
    """
    DINO 입력 이미지를 (H,W)로 resize하여 Uncertainty와 정렬되게 만듭니다.
    """
    H, W = size_hw
    pil_resized = pil_image.resize((W, H), Image.BICUBIC)
    # ViT는 [0,1] 텐서로 줘도 OK (정규화 더 하려면 mean/std 적용 가능)
    img_tensor = TF.to_tensor(pil_resized).unsqueeze(0).cuda()
    return img_tensor

@torch.no_grad()
def extract_dino_features(model, model_source, x):
    """
    x: [1,3,H,W]
    반환: feat_map [C, h, w], 그리고 내부 token grid (h,w)
    """
    if model is None:
        return None, None

    if model_source == 'hub':
        # facebookresearch/dinov2 인터페이스
        # --- ▼▼▼ 이 부분을 수정하세요 ▼▼▼ ---
        
        # 1. get_intermediate_layers는 [B, C, H_feat, W_feat] 형태의 4D 텐서를 반환합니다.
        patch_tokens_grid = model.get_intermediate_layers(x, n=1, reshape=True)[0]
        
        # 2. 4개의 차원을 올바르게 언패킹합니다.
        B, C, H_feat, W_feat = patch_tokens_grid.shape
        
        # 3. 이미 올바른 [C, H_feat, W_feat] 형태이므로, 배치 차원만 제거합니다.
        #    B는 항상 1이므로 squeeze(0)를 사용합니다.
        feat = patch_tokens_grid.squeeze(0)
        
        return feat, (H_feat, W_feat)
        
        # --- ▲▲▲ 여기까지 수정 ▲▲▲ ---

    elif model_source == 'timm':
        # timm ViT의 공통 접근: forward_features가 dict or tensor로 나올 수 있음
        out = model.forward_features(x)
        if isinstance(out, dict):
            # timm 최신은 dict에 'x' 또는 'tokens'가 있을 수 있음
            t = None
            for key in ('x_norm_patchtokens', 'x', 'tokens'):
                if key in out and isinstance(out[key], torch.Tensor) and out[key].ndim == 3:
                    t = out[key]
                    break
            if t is None:
                raise RuntimeError("timm forward_features dict has no [B,L,C] tokens.")
        elif isinstance(out, torch.Tensor) and out.ndim == 3:
            t = out
        else:
            # 일부 timm 모델은 get_intermediate_layers 필요
            try:
                feats = model.get_intermediate_layers(x, n=1, reshape=True)[0]  # [B, N, C]
                t = feats
            except Exception as e:
                raise RuntimeError(f"timm feature extraction failed: {e}")

        B, L, C = t.shape
        gh = int(round(math.sqrt(L)))
        gw = L // gh
        feat = t.reshape(B, gh, gw, C).permute(0, 3, 1, 2).contiguous()
        return feat[0], (gh, gw)

    else:
        raise ValueError(f"Unknown model_source: {model_source}")

def save_debug_map(tensor_2d, path):
    arr = tensor_2d.detach().float().cpu().clamp_min(0)
    arr = (arr - arr.min()) / (arr.max() - arr.min() + 1e-8)
    TF.to_pil_image(arr).save(path)

@torch.no_grad()
def create_metallic_map(args):
    # 1) 입력 불러오기
    if not os.path.exists(args.rgb_image_path):
        log(f"[ERR] RGB not found: {args.rgb_image_path}")
        sys.exit(1)
    if not os.path.exists(args.uncertainty_map_path):
        log(f"[ERR] Uncertainty not found: {args.uncertainty_map_path}")
        sys.exit(1)

    log(f"[IO] RGB: {args.rgb_image_path}")
    log(f"[IO] UNC: {args.uncertainty_map_path}")

    rgb_image_pil = Image.open(args.rgb_image_path).convert("RGB")
    uncertainty_array = np.load(args.uncertainty_map_path)
    unc = torch.from_numpy(uncertainty_array).float().cuda()
    if unc.ndim == 2:
        unc = unc.unsqueeze(0)

    original_H, original_W = unc.shape[-2], unc.shape[-1]
    log(f"[SHAPE] Original Uncertainty: {original_H}x{original_W}")

    # 2) DINO 준비 및 입력 이미지 리사이즈
    model, model_source = load_dinov2_model(source=args.model_source)
    
    if model is not None:
        patch_size = 14 # DINOv2는 보통 14
        
        # 14의 배수가 되도록 새로운 크기 계산
        new_H = (original_H // patch_size) * patch_size
        new_W = (original_W // patch_size) * patch_size
        
        if new_H == 0 or new_W == 0:
            log(f"[ERR] Image size ({original_W}x{original_H}) is too small for patch size {patch_size}.")
            sys.exit(1)

        log(f"[RESIZE] Resizing inputs to nearest multiple of {patch_size}: {new_W}x{new_H}")
        
        # RGB 이미지와 Uncertainty 맵 모두 리사이즈
        rgb_pil_resized = rgb_image_pil.resize((new_W, new_H), Image.Resampling.LANCZOS)
        unc_resized = TF.resize(unc, (new_H, new_W), interpolation=TF.InterpolationMode.BILINEAR)
        
        # 리사이즈된 이미지로 DINO 입력 생성
        x = prepare_image_for_dino(rgb_pil_resized, (new_H, new_W))
        feat, (gh, gw) = extract_dino_features(model, model_source, x)
        log(f"[DINO] feature map: C={feat.shape[0]}, grid={gh}x{gw}")
        
        # upsample -> [C, new_H, new_W]
        feat_up = torch.nn.functional.interpolate(feat.unsqueeze(0), size=(new_H, new_W), mode='bilinear', align_corners=False)[0]
    else:
        feat_up = None
        log("[DINO] skipped; will output seed mask only.")

    # 3) Seed mask from uncertainty (리사이즈된 맵 사용)
    q = torch.quantile(unc_resized, args.seed_quantile)
    seed = (unc_resized > q).squeeze(0)
    log(f"[SEED] quantile={args.seed_quantile} -> {(seed.float().mean()*100).item():.2f}% pixels")


    if args.use_largest_component:
        lbl = label(seed.detach().cpu().numpy())
        if lbl.max() > 0:
            largest = np.argmax(np.bincount(lbl.flat)[1:]) + 1
            seed = torch.from_numpy(lbl == largest).to(seed.device)
            log("[SEED] kept largest CC")

    if seed.sum() == 0:
        log(f"[ERR] no seed pixels (try lower --seed_quantile)")
        sys.exit(2)

    # 4) 확장 (DINO 사용 시)
    os.makedirs(os.path.dirname(args.output_path), exist_ok=True)
    if feat_up is None:
        # DINO 없음 → seed mask 그대로 저장
        TF.to_pil_image(seed.float().cpu()).save(args.output_path)
        log(f"[DONE] saved seed-only metallic map: {args.output_path}")
        return

    seed_features = feat_up[:, seed]  # [C, #seed]
    target_feature = seed_features.mean(dim=1, keepdim=True)  # [C,1]

    # cosine sim over channel dim
    sim = torch.nn.functional.cosine_similarity(feat_up, target_feature.unsqueeze(-1), dim=0)
    metallic = (sim > args.similarity_thresh).float()
    TF.to_pil_image(metallic.cpu()).save(args.output_path)
    log(f"[DONE] saved metallic map: {args.output_path}")

    if args.save_debug_maps:
        dbg_dir = os.path.join(os.path.dirname(args.output_path), "debug")
        os.makedirs(dbg_dir, exist_ok=True)
        save_debug_map(seed.float(), os.path.join(dbg_dir, "seed_mask.png"))
        save_debug_map(sim, os.path.join(dbg_dir, "similarity_map.png"))
        log(f"[DEBUG] saved to {dbg_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate a metallic/reflection map from an RGB image and an Uncertainty map using DINO.")
    parser.add_argument("--rgb_image_path", type=str, required=True)
    parser.add_argument("--uncertainty_map_path", type=str, required=True)
    parser.add_argument("--output_path", type=str, default="output/metallic_map.png")
    # 하이퍼파라미터
    parser.add_argument("--seed_quantile", type=float, default=0.85)
    parser.add_argument("--similarity_thresh", type=float, default=0.4)
    parser.add_argument("--use_largest_component", action='store_true')
    parser.add_argument("--save_debug_maps", action='store_true')
    # DINO 로딩 소스 선택
    parser.add_argument("--model_source", type=str, default="hub", choices=["hub", "timm", "skip"])
    args = parser.parse_args()
    create_metallic_map(args)
