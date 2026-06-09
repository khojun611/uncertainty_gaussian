import os
import sys
import time
import math
import argparse
import warnings
import pathlib
import numpy as np
import torch
from PIL import Image
from torchvision.transforms import functional as TF
from skimage.measure import label
from skimage import color, filters, morphology

# ---------------------------
# Utilities
# ---------------------------
from torchvision.transforms import functional as TF

def _get_patch_hw(model, default=14):
    ps = getattr(model, "patch_embed", None)
    if ps is not None and hasattr(ps, "patch_size"):
        s = ps.patch_size
        if isinstance(s, (tuple, list)):
            return int(s[0]), int(s[1] if len(s)>1 else s[0])
        return int(s), int(s)
    return default, default

def _pad_pil_to_multiple(pil_img, mult_h, mult_w):
    """오른쪽/아래 0패딩으로 (H,W)를 (mult_h, mult_w)의 배수로 맞춤"""
    W, H = pil_img.size
    pad_w = (mult_w - (W % mult_w)) % mult_w
    pad_h = (mult_h - (H % mult_h)) % mult_h
    if pad_w == 0 and pad_h == 0:
        return pil_img, (H, W), (H, W)
    # padding = [left, top, right, bottom]
    padded = TF.pad(pil_img, padding=[0, 0, pad_w, pad_h], fill=0)
    return padded, (H, W), (H + pad_h, W + pad_w)

def log(msg):
    print(msg, flush=True)

def load_uncertainty_array(path: str):
    """
    Robust loader for uncertainty map:
    - clean .npy (float)
    - .npz (first array)
    - torch .pt/.pth or .npy saved via torch.save
    - object npy (allow_pickle=True)  [trusted files only]
    Returns: np.ndarray float32
    """
    p = pathlib.Path(path)
    # 1) standard npy
    try:
        arr = np.load(path, allow_pickle=False)
        return np.asarray(arr, dtype=np.float32)
    except ValueError:
        pass
    except Exception:
        pass
    # 2) npz
    if p.suffix.lower() == ".npz":
        with np.load(path) as z:
            if len(z.files) == 0:
                raise ValueError(f"{path} contains no arrays.")
            arr = np.asarray(z[z.files[0]], dtype=np.float32)
            return arr
    # 3) torch
    try:
        t = torch.load(path, map_location="cpu")
        if isinstance(t, torch.Tensor):
            return t.detach().float().numpy()
        if isinstance(t, dict):
            for v in t.values():
                if isinstance(v, torch.Tensor):
                    return v.detach().float().numpy()
    except Exception:
        pass
    # 4) last resort
    warnings.warn(f"[load_uncertainty_array] allow_pickle=True fallback for {path} (trusted only).",
                  RuntimeWarning)
    arr = np.load(path, allow_pickle=True)
    if arr.dtype == object:
        try:
            arr = np.asarray(arr.tolist(), dtype=np.float32)
        except Exception:
            if arr.shape == () and isinstance(arr.item(), np.ndarray):
                arr = arr.item().astype(np.float32)
            else:
                raise ValueError(f"{path}: object array could not be converted to float.")
    return np.asarray(arr, dtype=np.float32)

def save_debug_gray(np2d, path):
    arr = np2d.astype(np.float32)
    arr = (arr - arr.min()) / (arr.max() - arr.min() + 1e-8)
    TF.to_pil_image(torch.from_numpy(arr)).save(path)

# ---------------------------
# Priors / Fusion / Postprocess
# ---------------------------
def compute_specular_prior(rgb_np):
    """
    rgb_np: HxWx3, [0,1]
    반환: specular_score (HxW, 0~1)
    밝음↑(V), 채도↓(1-S), 하이라이트 잔차, 엣지(소벨) 결합
    """
    hsv = color.rgb2hsv(rgb_np)
    S, V = hsv[...,1], hsv[...,2]
    V_blur = filters.gaussian(V, sigma=3.0, preserve_range=True)
    highlight = np.clip(V - V_blur, 0, None)
    edges = filters.sobel(V)
    score = V.clip(0,1) * (1.0 - S.clip(0,1)) * (0.6*highlight + 0.4*edges)
    smin, smax = np.percentile(score, 1), np.percentile(score, 99)
    spec = (score - smin) / (smax - smin + 1e-8)
    return np.clip(spec, 0, 1)

def fuse_prob_map(sim_map, unc_map, spec_map, w_sim=1.2, w_unc=0.8, w_spec=1.0, bias=-0.5):
    """
    sim_map, unc_map, spec_map: HxW in [0,1]
    로지스틱 결합 확률
    """
    z = w_sim*sim_map + w_unc*unc_map + w_spec*spec_map + bias
    prob = 1.0/(1.0 + np.exp(-z))
    return prob

def postprocess_mask(prob, seed_mask, min_size=500, hole_size=800, close_radius=3, use_crf=True, rgb_np=None):
    """
    확률맵→마스크 후처리:
      - 시드 보존
      - Otsu 임계 후 이진화
      - closing + 구멍 메움 + 작은 조각 제거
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
    if isinstance(seed_mask, torch.Tensor):
        seed_np = seed_mask.detach().cpu().numpy().astype(bool)
    else:
        seed_np = seed_mask.astype(bool)
    init[seed_np] = 1

    # 3) 모폴로지
    selem = morphology.disk(close_radius)
    closed = morphology.closing(init, selem)
    closed = morphology.remove_small_holes(closed.astype(bool), area_threshold=hole_size)
    closed = morphology.remove_small_objects(closed.astype(bool), min_size=min_size)

    mask = closed.astype(np.uint8)

    # 4) DenseCRF (옵션)
    if use_crf and rgb_np is not None:
        try:
            import pydensecrf.densecrf as dcrf
            from pydensecrf.utils import unary_from_softmax, create_pairwise_bilateral

            H, W = mask.shape
            Q = np.stack([1.0 - prob, prob], axis=0).reshape(2, -1).astype(np.float32)
            d = dcrf.DenseCRF2D(W, H, 2)
            U = unary_from_softmax(Q)
            d.setUnaryEnergy(U)
            feats = create_pairwise_bilateral(sdims=(3,3), schan=(5,5,5),
                                              img=(rgb_np*255).astype(np.uint8), chdim=2)
            d.addPairwiseEnergy(feats, compat=3)
            Q2 = d.inference(5)
            prob_crf = np.array(Q2[1]).reshape(H, W)
            mask = (prob_crf > 0.5).astype(np.uint8)
        except Exception:
            pass

    return mask

# ---------------------------
# DINO
# ---------------------------
def load_dinov2_model(model_name='dinov2_vitl14', source='hub'):
    """
    source: 'hub' | 'timm' | 'skip'
    'hub'  -> torch.hub (facebookresearch/dinov2)
    'timm' -> timm vit-large dinov2
    'skip' -> DINO 생략 (sim=0으로 처리)
    """
    if source == 'skip':
        log("[DINO] Skipping model load (source=skip).")
        return None, None

    if source == 'hub':
        log(f"[DINO] Loading via torch.hub: {model_name} ...")
        try:
            start = time.time()
            model = torch.hub.load('facebookresearch/dinov2', model_name).cuda().eval()
            elapsed = time.time() - start
            log(f"[DINO] Loaded (hub) in {elapsed:.1f}s")
            return model, 'hub'
        except Exception as e:
            log(f"[DINO][hub] Failed: {e}")
            log("[DINO] Falling back to timm ...")
            source = 'timm'

    if source == 'timm':
        try:
            import timm
        except ImportError:
            log("[DINO][timm] timm not installed. Run: pip install timm")
            return None, None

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
    H, W = size_hw
    pil_resized = pil_image.resize((W, H), Image.BICUBIC)
    img_tensor = TF.to_tensor(pil_resized).unsqueeze(0).cuda()
    return img_tensor

@torch.no_grad()
def extract_dino_features(model, model_source, x):
    """
    x: [1,3,Hp,Wp] (이미 패치 배수로 패딩된 입력)
    반환: feat_map [C, gh, gw], (gh, gw)
    """
    if model is None:
        return None, None

    def _patch_hw_from_model(m):
        ps = getattr(m, "patch_embed", None)
        if ps is not None and hasattr(ps, "patch_size"):
            s = ps.patch_size
            if isinstance(s, (tuple, list)):
                return int(s[0]), int(s[1] if len(s)>1 else s[0])
            return int(s), int(s)
        return 14, 14

    Hp, Wp = x.shape[-2], x.shape[-1]
    ph, pw = _patch_hw_from_model(model)
    gh_from_shape = Hp // ph
    gw_from_shape = Wp // pw

    if model_source == 'hub':
        feats = model.forward_features(x)
        tokens = feats.get('x_norm_patchtokens', None)
        if tokens is None:
            for v in feats.values():
                if isinstance(v, torch.Tensor) and v.ndim == 3:
                    tokens = v; break
        if tokens is None:
            raise RuntimeError("DINO forward_features returned no patch tokens.")

        B, L, C = tokens.shape
        gh, gw = gh_from_shape, gw_from_shape
        if gh*gw != L:
            gh = int(round(math.sqrt(L))); gw = L // gh
        if gh*gw != L:
            gh, gw = 1, L  # 마지막 폴백

        feat = tokens.reshape(B, gh, gw, C).permute(0, 3, 1, 2).contiguous()
        return feat[0], (gh, gw)

    elif model_source == 'timm':
        out = model.forward_features(x)
        if isinstance(out, dict):
            t = None
            for key in ('x_norm_patchtokens','x','tokens'):
                if key in out and isinstance(out[key], torch.Tensor) and out[key].ndim==3:
                    t = out[key]; break
            if t is None:
                t = model.get_intermediate_layers(x, n=1, reshape=True)[0]
        elif isinstance(out, torch.Tensor) and out.ndim==3:
            t = out
        else:
            t = model.get_intermediate_layers(x, n=1, reshape=True)[0]

        B, L, C = t.shape
        gh, gw = gh_from_shape, gw_from_shape
        if gh*gw != L:
            gh = int(round(math.sqrt(L))); gw = L // gh
        if gh*gw != L:
            gh, gw = 1, L

        feat = t.reshape(B, gh, gw, C).permute(0, 3, 1, 2).contiguous()
        return feat[0], (gh, gw)

    else:
        raise ValueError(f"Unknown model_source: {model_source}")

# ---------------------------
# Main
# ---------------------------
@torch.no_grad()
def create_metallic_map(args):
    # 1) 입력
    if not os.path.exists(args.rgb_image_path):
        log(f"[ERR] RGB not found: {args.rgb_image_path}"); sys.exit(1)
    if not os.path.exists(args.uncertainty_map_path):
        log(f"[ERR] Uncertainty not found: {args.uncertainty_map_path}"); sys.exit(1)

    log(f"[IO] RGB: {args.rgb_image_path}")
    log(f"[IO] UNC: {args.uncertainty_map_path}")

    rgb_image_pil = Image.open(args.rgb_image_path).convert("RGB")
    # 안전 로더(피클/pt/npz 모두 처리)
    uncertainty_array = load_uncertainty_array(args.uncertainty_map_path)

    # uncertainty -> [1,H,W]
    unc = torch.from_numpy(uncertainty_array).float().cuda()
    if unc.ndim == 2:
        unc = unc.unsqueeze(0)
    elif unc.ndim == 3 and unc.shape[0] != 1:
        unc = unc.mean(0, keepdim=True)
    H, W = unc.shape[-2], unc.shape[-1]
    log(f"[SHAPE] Uncertainty: {H}x{W}")

    # 2) DINO
    model, model_source = load_dinov2_model(source=args.model_source)
    if model is not None:
        rgb_resized = rgb_image_pil.resize((W, H), Image.BICUBIC)

        # 모델 패치 크기 읽기
        ph, pw = _get_patch_hw(model, default=14)

        # 패딩으로 (Hp,Wp)를 패치 배수로 맞춤
        rgb_padded, (H0, W0), (Hp, Wp) = _pad_pil_to_multiple(rgb_resized, ph, pw)

        # 텐서 변환 후 피처 추출
        x = TF.to_tensor(rgb_padded).unsqueeze(0).cuda()  # [1,3,Hp,Wp]
        feat, (gh, gw) = extract_dino_features(model, model_source, x)  # [C, gh, gw]
        # 원래 (H,W)로 업샘플
        feat_up = torch.nn.functional.interpolate(feat.unsqueeze(0), size=(H, W), mode='bilinear', align_corners=False)[0]
        log(f"[DINO] C={feat_up.shape[0]} grid={gh}x{gw} (padded {Hp}x{Wp} → back {H}x{W})")
    else:
        feat_up = None
        log("[DINO] skipped; sim_map will be zeros (use w_sim=0 for clarity).")

    # 3) 시드 (uncertainty 상위)
    q = torch.quantile(unc, args.seed_quantile)
    seed = (unc > q).squeeze(0)
    log(f"[SEED] quantile={args.seed_quantile} -> {(seed.float().mean()*100).item():.2f}% pixels")

    if args.use_largest_component:
        lbl = label(seed.detach().cpu().numpy())
        if lbl.max() > 0:
            largest = np.argmax(np.bincount(lbl.flat)[1:]) + 1
            seed = torch.from_numpy(lbl == largest).to(seed.device)
            log("[SEED] kept largest CC")

    if seed.sum() == 0:
        log(f"[ERR] no seed pixels (try lower --seed_quantile)"); sys.exit(2)

    # 4) 힌트맵들 계산
    # DINO similarity (0~1)
    if feat_up is not None:
        # feat_up: [C,H,W], seed: [H,W] (bool), H,W는 unc와 동일
        seed_features = feat_up[:, seed]  # [C, #seed]
        if seed_features.numel() == 0:
            # 시드가 없으면 유사도 0 (혹은 아주 낮게)
            sim_t = torch.zeros((H, W), device=feat_up.device, dtype=feat_up.dtype)
        else:
            # 타깃 벡터 t: [C]
            t = seed_features.mean(dim=1)                # [C]
            t = t / (t.norm() + 1e-8)

            # 피처 채널 정규화: [C,H,W]
            Fnorm = feat_up / (feat_up.norm(dim=0, keepdim=True) + 1e-8)

            # 픽셀별 코사인 유사도: (C,H,W) · (C,) -> (H,W)
            sim_t = (Fnorm * t[:, None, None]).sum(dim=0)    # [-1,1]
            sim_t = (sim_t + 1.0) * 0.5                      # -> [0,1]
    else:
        # DINO를 skip했거나 추출 실패 시, 0 맵으로
        sim_t = torch.zeros((H, W), device=unc.device, dtype=unc.dtype)

    # ✅ 항상 numpy로 내리기 (아래 fuse에서 사용)
    sim_map = sim_t.detach().cpu().numpy().astype(np.float32)

    # Uncertainty 정규화 (분위수로 robust scale)
    unc_map = unc.squeeze(0).detach().cpu().numpy().astype(np.float32)
    u_lo, u_hi = np.percentile(unc_map, args.unc_pct_low), np.percentile(unc_map, args.unc_pct_high)
    unc_map = np.clip((unc_map - u_lo) / (u_hi - u_lo + 1e-8), 0, 1)

    # Specular prior
    rgb_np = np.asarray(rgb_image_pil.resize((W, H), Image.BICUBIC), dtype=np.float32) / 255.0
    spec_map = compute_specular_prior(rgb_np)

    # 5) 융합 확률
    prob = fuse_prob_map(sim_map, unc_map, spec_map,
                         w_sim=args.w_sim, w_unc=args.w_unc, w_spec=args.w_spec, bias=args.bias)

    # 6) 후처리
    mask = postprocess_mask(prob, seed,
                            min_size=args.min_size,
                            hole_size=args.hole_size,
                            close_radius=args.close_radius,
                            use_crf=not args.no_crf,
                            rgb_np=rgb_np)

    # 7) 저장
    os.makedirs(os.path.dirname(args.output_path), exist_ok=True)
    TF.to_pil_image(torch.from_numpy(mask).float()).save(args.output_path)
    log(f"✅ Fancy map saved to: {args.output_path}")

    # 8) 디버그 저장
    if args.save_debug_maps:
        dbg = os.path.join(os.path.dirname(args.output_path), "debug")
        os.makedirs(dbg, exist_ok=True)
        save_debug_gray(seed.detach().cpu().numpy().astype(np.float32), os.path.join(dbg, "seed_mask.png"))
        save_debug_gray(sim_map,  os.path.join(dbg, "sim_map.png"))
        save_debug_gray(unc_map,  os.path.join(dbg, "unc_map.png"))
        save_debug_gray(spec_map, os.path.join(dbg, "spec_map.png"))
        save_debug_gray(prob,     os.path.join(dbg, "prob_fused.png"))
        log(f"[DEBUG] saved to: {dbg}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate a metallic/reflection map from an RGB image and an Uncertainty map using multi-hint fusion + post-processing."
    )
    parser.add_argument("--rgb_image_path", type=str, required=True)
    parser.add_argument("--uncertainty_map_path", type=str, required=True)
    parser.add_argument("--output_path", type=str, default="output/metallic_map.png")

    # DINO
    parser.add_argument("--model_source", type=str, default="hub", choices=["hub", "timm", "skip"])

    # 시드/정규화
    parser.add_argument("--seed_quantile", type=float, default=0.99)
    parser.add_argument("--unc_pct_low",  type=float, default=1.0,  help="uncertainty percentile low for normalization")
    parser.add_argument("--unc_pct_high", type=float, default=99.0, help="uncertainty percentile high for normalization")
    parser.add_argument("--use_largest_component", action='store_true')

    # 융합 가중치
    parser.add_argument("--w_sim",  type=float, default=1.2, help="weight for DINO similarity")
    parser.add_argument("--w_unc",  type=float, default=0.8, help="weight for uncertainty prior")
    parser.add_argument("--w_spec", type=float, default=1.2, help="weight for specular prior")
    parser.add_argument("--bias",   type=float, default=-0.6, help="logistic bias (lower -> stricter)")

    # 후처리
    parser.add_argument("--min_size",     type=int, default=1500, help="remove components < min_size px")
    parser.add_argument("--hole_size",    type=int, default=2500, help="fill holes smaller than this")
    parser.add_argument("--close_radius", type=int, default=4,    help="morphology closing radius")
    parser.add_argument("--no_crf", action="store_true", help="disable DenseCRF refinement")
    parser.add_argument("--tau", type=float, default=1.3, help="logistic temperature (larger=more conservative)")
    parser.add_argument("--max_pos_frac", type=float, default=0.12, help="cap positive pixel fraction by percentile cut")
    parser.add_argument("--neg_quantile", type=float, default=0.20, help="low-uncertainty quantile for negative prior")
    parser.add_argument("--neg_weight", type=float, default=0.6, help="strength of negative prior suppression")
    parser.add_argument("--seed_link_only", action="store_true", help="drop CCs that don't touch seeds")
    parser.add_argument("--spec_top_pct", type=float, default=97.0, help="clip spec prior to upper percentile")
    # 디버그
    parser.add_argument("--save_debug_maps", action='store_true')

    args = parser.parse_args()
    create_metallic_map(args)
