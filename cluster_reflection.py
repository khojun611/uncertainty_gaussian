# cluster_reflection.py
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
# Utils
# ---------------------------
def log(msg): print(msg, flush=True)

def load_uncertainty_array(path: str):
    p = pathlib.Path(path)
    try:
        arr = np.load(path, allow_pickle=False)
        return np.asarray(arr, dtype=np.float32)
    except Exception:
        pass
    if p.suffix.lower() == ".npz":
        with np.load(path) as z:
            if len(z.files)==0: raise ValueError(f"{path} contains no arrays.")
            return np.asarray(z[z.files[0]], dtype=np.float32)
    try:
        t = torch.load(path, map_location="cpu")
        if isinstance(t, torch.Tensor): return t.detach().float().numpy()
        if isinstance(t, dict):
            for v in t.values():
                if isinstance(v, torch.Tensor): return v.detach().float().numpy()
    except Exception:
        pass
    warnings.warn(f"[load_uncertainty_array] allow_pickle=True fallback for {path}.", RuntimeWarning)
    arr = np.load(path, allow_pickle=True)
    if arr.dtype == object:
        if arr.shape == () and isinstance(arr.item(), np.ndarray):
            arr = arr.item()
        else:
            arr = np.asarray(arr.tolist())
    return arr.astype(np.float32)

def save_gray(np2d, path):
    a = np2d.astype(np.float32)
    a = (a - a.min())/(a.max()-a.min()+1e-8)
    TF.to_pil_image(torch.from_numpy(a)).save(path)

# ---------------------------
# Priors
# ---------------------------
def compute_luma(rgb_np):
    return (0.2126*rgb_np[...,0] + 0.7152*rgb_np[...,1] + 0.0722*rgb_np[...,2]).clip(0,1)

def compute_specular_prior(rgb_np):
    hsv = color.rgb2hsv(rgb_np)
    S, V = hsv[...,1], hsv[...,2]
    V_blur = filters.gaussian(V, sigma=3.0, preserve_range=True)
    highlight = np.clip(V - V_blur, 0, None)
    edges = filters.sobel(V)
    score = V.clip(0,1) * (1.0 - S.clip(0,1)) * (0.6*highlight + 0.4*edges)
    smin, smax = np.percentile(score, 1), np.percentile(score, 99)
    spec = (score - smin) / (smax - smin + 1e-8)
    return np.clip(spec, 0, 1)

# ---------------------------
# DINO
# ---------------------------
def load_dinov2_model(model_name='dinov2_vitl14', source='hub'):
    if source == 'skip':
        log("[DINO] Skipping."); return None, None
    if source == 'hub':
        try:
            log("[DINO] torch.hub loading ...")
            m = torch.hub.load('facebookresearch/dinov2', model_name).cuda().eval()
            return m, 'hub'
        except Exception as e:
            log(f"[DINO][hub] failed: {e}; fallback to timm")
            source = 'timm'
    if source == 'timm':
        try:
            import timm
        except ImportError:
            log("[DINO][timm] pip install timm"); return None, None
        try:
            m = timm.create_model('vit_large_patch14_dinov2', pretrained=True).cuda().eval()
            return m, 'timm'
        except Exception as e:
            log(f"[DINO][timm] failed: {e}")
            return None, None

def prepare_image_for_dino(pil_image, size_hw):
    H, W = size_hw
    return TF.to_tensor(pil_image.resize((W,H), Image.BICUBIC)).unsqueeze(0).cuda()

@torch.no_grad()
def extract_dino_features(model, model_source, x):
    if model is None: return None, None
    if model_source == 'hub':
        feats = model.forward_features(x)
        tokens = feats.get('x_norm_patchtokens', None)
        if tokens is None:
            for k,v in feats.items():
                if isinstance(v, torch.Tensor) and v.ndim==3: tokens=v; break
        if tokens is None: raise RuntimeError("No patch tokens.")
        B,L,C = tokens.shape
        if hasattr(model,'patch_embed') and getattr(model.patch_embed,'grid_size',None) is not None:
            gh,gw = model.patch_embed.grid_size
        else:
            gh = int(round(math.sqrt(L))); gw = L//gh
        feat = tokens.reshape(B,gh,gw,C).permute(0,3,1,2).contiguous()
        return feat[0], (gh,gw)
    else:
        out = model.forward_features(x)
        if isinstance(out, dict):
            t=None
            for key in ('x_norm_patchtokens','x','tokens'):
                if key in out and isinstance(out[key], torch.Tensor) and out[key].ndim==3:
                    t=out[key]; break
            if t is None:
                t = model.get_intermediate_layers(x, n=1, reshape=True)[0]
        elif isinstance(out, torch.Tensor) and out.ndim==3:
            t=out
        else:
            t = model.get_intermediate_layers(x, n=1, reshape=True)[0]
        B,L,C = t.shape
        gh = int(round(math.sqrt(L))); gw = L//gh
        feat = t.reshape(B,gh,gw,C).permute(0,3,1,2).contiguous()
        return feat[0], (gh,gw)

# ---------------------------
# Clustering core
# ---------------------------
def zscore(x): m=x.mean(0,keepdims=True); s=x.std(0,keepdims=True)+1e-6; return (x-m)/s

def kmeans_torch(X, init_centers, iters=20):
    device=X.device
    C=init_centers.to(device)
    for _ in range(iters):
        d2=((X[:,None,:]-C[None,:,:])**2).sum(-1)
        labels=d2.argmin(1)
        for k in range(C.shape[0]):
            mk = labels==k
            if mk.any(): C[k]=X[mk].mean(0)
    return labels.cpu().numpy(), C.cpu().numpy()

def choose_reflection_cluster(labels, F, idxs_per_cluster, idx_luma, idx_unc, idx_spec=None):
    # 반사는 보통 luma/unc/spec 평균이 높음
    best=(-1e9,-1)
    for c, idx in idxs_per_cluster.items():
        if len(idx)==0: continue
        score = F[idx, idx_luma].mean() + F[idx, idx_unc].mean()
        if idx_spec is not None: score += F[idx, idx_spec].mean()
        if score>best[0]: best=(score,c)
    return best[1]

def build_feature_matrix(feat_up, unc_map, rgb_np, use_spec, use_xy, pca_dim, w_dino, w_luma, w_unc, w_spec, w_xy):
    C,H,W = feat_up.shape
    Fd = feat_up.reshape(C,-1).T.detach().cpu().float().numpy()  # [N,C]
    # PCA (sklearn 있으면 사용)
    use_sklearn=False
    try:
        from sklearn.decomposition import PCA
        use_sklearn=True
    except Exception:
        pass
    if use_sklearn and pca_dim>0 and C>pca_dim:
        Fd = PCA(n_components=pca_dim, svd_solver='randomized').fit_transform(Fd)
    else:
        if pca_dim>0: Fd = Fd[:,:min(C,pca_dim)]
    Fd = w_dino*zscore(Fd)

    Y = compute_luma(rgb_np).astype(np.float32).reshape(-1,1)
    u_lo,u_hi = np.percentile(unc_map,1), np.percentile(unc_map,99)
    Un = np.clip((unc_map - u_lo)/(u_hi-u_lo+1e-8),0,1).reshape(-1,1)
    feats=[Fd, w_luma*Y, w_unc*Un]
    idx_luma = Fd.shape[1]
    idx_unc  = idx_luma+1
    idx_spec=None
    if use_spec:
        S = compute_specular_prior(rgb_np).astype(np.float32).reshape(-1,1)
        idx_spec = idx_unc+1
        feats.append(w_spec*S)
    if use_xy:
        yy,xx=np.mgrid[0:H,0:W]
        xx=(xx/max(1,W-1)).astype(np.float32).reshape(-1,1)
        yy=(yy/max(1,H-1)).astype(np.float32).reshape(-1,1)
        feats += [w_xy*xx, w_xy*yy]
    F = np.concatenate(feats, axis=1).astype(np.float32)
    return F, idx_luma, idx_unc, idx_spec

def postprocess(mask, min_size, hole_size, close_radius, rgb_np=None, use_crf=True, prob_hint=None):
    selem=morphology.disk(close_radius)
    m=morphology.closing(mask, selem)
    m=morphology.remove_small_holes(m.astype(bool), area_threshold=hole_size)
    m=morphology.remove_small_objects(m.astype(bool), min_size=min_size).astype(np.uint8)

    if use_crf and rgb_np is not None:
        try:
            import pydensecrf.densecrf as dcrf
            from pydensecrf.utils import unary_from_softmax, create_pairwise_bilateral
            H,W=m.shape
            if prob_hint is None:
                prob_hint = m.astype(np.float32)
            Q=np.stack([1.0-prob_hint, prob_hint], axis=0).reshape(2,-1).astype(np.float32)
            d=dcrf.DenseCRF2D(W,H,2)
            U=unary_from_softmax(Q); d.setUnaryEnergy(U)
            feats=create_pairwise_bilateral(sdims=(3,3), schan=(5,5,5), img=(rgb_np*255).astype(np.uint8), chdim=2)
            d.addPairwiseEnergy(feats, compat=3)
            Q2=d.inference(5)
            prob=np.array(Q2[1]).reshape(H,W)
            m=(prob>0.5).astype(np.uint8)
        except Exception:
            pass
    return m

# ---------------------------
# Main
# ---------------------------
@torch.no_grad()
def run(args):
    # IO
    if not os.path.exists(args.rgb_image_path): log("RGB not found"); sys.exit(1)
    if not os.path.exists(args.uncertainty_map_path): log("UNC not found"); sys.exit(1)

    rgb_pil = Image.open(args.rgb_image_path).convert("RGB")
    unc_np  = load_uncertainty_array(args.uncertainty_map_path)

    # shape align
    unc = torch.from_numpy(unc_np).float().cuda()
    if unc.ndim==2: unc=unc.unsqueeze(0)
    elif unc.ndim==3 and unc.shape[0]!=1: unc=unc.mean(0,keepdim=True)
    H,W = unc.shape[-2], unc.shape[-1]

    rgb_np = np.asarray(rgb_pil.resize((W,H), Image.BICUBIC), dtype=np.float32)/255.0

    # DINO
    model, src = load_dinov2_model(source=args.model_source)
    if model is not None:
        x = prepare_image_for_dino(rgb_pil, (H,W))
        feat,(gh,gw) = extract_dino_features(model, src, x)
        feat_up = torch.nn.functional.interpolate(feat.unsqueeze(0), size=(H,W), mode='bilinear', align_corners=False)[0]
        log(f"[DINO] C={feat_up.shape[0]} grid={gh}x{gw}")
    else:
        # DINO 없음 → 1채널 dummy (0)
        feat_up = torch.zeros(1,H,W, device="cuda")
        log("[DINO] skipped; set dummy feature.")

    # Seed (unc 상위)
    q = torch.quantile(unc, args.seed_quantile)
    seed = (unc > q).squeeze(0)
    if args.use_largest_component:
        lbl = label(seed.detach().cpu().numpy())
        if lbl.max()>0:
            largest = np.argmax(np.bincount(lbl.flat)[1:]) + 1
            seed = torch.from_numpy(lbl==largest).to(seed.device)
    if seed.sum()==0:
        log("[ERR] no seed pixels (raise --seed_quantile)"); sys.exit(2)

    # Optional downsample for speed
    if args.downsample_factor>1:
        s=args.downsample_factor
        Hs,Ws = H//s, W//s
        rgb_small = np.asarray(Image.fromarray((rgb_np*255).astype(np.uint8)).resize((Ws,Hs), Image.BICUBIC), dtype=np.float32)/255.0
        unc_small = torch.nn.functional.interpolate(unc, size=(Hs,Ws), mode='bilinear', align_corners=False)[0].detach().cpu().numpy()
        feat_small = torch.nn.functional.interpolate(feat_up.unsqueeze(0), size=(Hs,Ws), mode='bilinear', align_corners=False)[0]
        seed_small = torch.nn.functional.interpolate(seed.float().unsqueeze(0).unsqueeze(0), size=(Hs,Ws), mode='nearest')[0,0]>0.5
        H_,W_ = Hs,Ws
    else:
        rgb_small=rgb_np; unc_small=unc.squeeze(0).detach().cpu().numpy(); feat_small=feat_up; seed_small=seed; H_,W_=H,W

    # Feature matrix
    F, idx_luma, idx_unc, idx_spec = build_feature_matrix(
        feat_small, unc_small, rgb_small,
        use_spec=not args.no_spec, use_xy=not args.no_xy,
        pca_dim=args.pca_dim,
        w_dino=args.w_dino, w_luma=args.w_luma, w_unc=args.w_unc, w_spec=args.w_spec, w_xy=args.w_xy
    )

    # Init centers (seed=reflection / background=unc,luma 하위)
    ref_idx = np.where(seed_small.detach().cpu().numpy().reshape(-1))[0]
    un = F[:, idx_unc]
    y  = F[:, idx_luma]
    bg_cand = (un < np.quantile(un, 0.2)) & (y < np.quantile(y, 0.4))
    bg_idx = np.where(bg_cand)[0]
    if len(ref_idx)==0: ref_idx = np.where(un > np.quantile(un, 0.9))[0]
    if len(bg_idx)==0:  bg_idx  = np.where(un < np.quantile(un, 0.1))[0]

    ref_center = F[ref_idx].mean(0, keepdims=True)
    bg_center  = F[bg_idx].mean(0, keepdims=True)
    init_centers = np.vstack([bg_center, ref_center]).astype(np.float32)
    if args.k == 3:
        init_centers = np.vstack([init_centers, F.mean(0, keepdims=True)])

    # K-Means (sklearn → fallback torch)
    use_sklearn=False
    try:
        from sklearn.cluster import KMeans
        use_sklearn=True
    except Exception:
        pass
    if use_sklearn:
        km = KMeans(n_clusters=args.k, init=init_centers, n_init=1, max_iter=40, random_state=0)
        labels = km.fit_predict(F)
        centers = km.cluster_centers_
    else:
        labels, centers = kmeans_torch(torch.from_numpy(F), torch.from_numpy(init_centers), iters=30)

    # pick reflection cluster
    idxs = {c: np.where(labels==c)[0] for c in range(args.k)}
    refl_c = choose_reflection_cluster(labels, F, idxs, idx_luma, idx_unc, idx_spec)
    mask_small = (labels.reshape(H_,W_)==refl_c).astype(np.uint8)

    # Upsample back if needed
    if args.downsample_factor>1:
        mask = np.asarray(Image.fromarray(mask_small*255).resize((W,H), Image.NEAREST)>127, dtype=np.uint8)
    else:
        mask = mask_small

    # Postprocess
    mask = postprocess(
        mask,
        min_size=args.min_size,
        hole_size=args.hole_size,
        close_radius=args.close_radius,
        rgb_np=rgb_np,
        use_crf=not args.no_crf,
        prob_hint=None
    )

    os.makedirs(os.path.dirname(args.output_path), exist_ok=True)
    TF.to_pil_image(torch.from_numpy(mask).float()).save(args.output_path)
    log(f"✅ Clustered map saved to: {args.output_path}")

    if args.save_debug_maps:
        dbg=os.path.join(os.path.dirname(args.output_path),"debug_cluster")
        os.makedirs(dbg, exist_ok=True)
        save_gray(seed.detach().cpu().numpy().astype(np.float32), os.path.join(dbg,"seed.png"))
        if feat_up.shape[0]>1:
            # 대충 첫 채널만 저장(참고용)
            ch = feat_up[0].detach().cpu().numpy()
            save_gray(ch, os.path.join(dbg,"dino_ch0.png"))
        save_gray(compute_luma(rgb_np), os.path.join(dbg,"luma.png"))
        save_gray(unc.squeeze(0).detach().cpu().numpy(), os.path.join(dbg,"unc_raw.png"))
        if not args.no_spec: save_gray(compute_specular_prior(rgb_np), os.path.join(dbg,"spec.png"))
        TF.to_pil_image(torch.from_numpy(mask)).save(os.path.join(dbg,"mask_final.png"))
        log(f"[DEBUG] saved to {dbg}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser("Clustering-based reflection/metallic mask")
    parser.add_argument("--rgb_image_path", type=str, required=True)
    parser.add_argument("--uncertainty_map_path", type=str, required=True)
    parser.add_argument("--output_path", type=str, default="output/metallic_cluster.png")

    # DINO
    parser.add_argument("--model_source", type=str, default="hub", choices=["hub","timm","skip"])
    parser.add_argument("--pca_dim", type=int, default=16)

    # Seeds
    parser.add_argument("--seed_quantile", type=float, default=0.99)
    parser.add_argument("--use_largest_component", action="store_true")

    # Features & weights
    parser.add_argument("--k", type=int, default=2, choices=[2,3])
    parser.add_argument("--no_spec", action="store_true")
    parser.add_argument("--no_xy", action="store_true")
    parser.add_argument("--w_dino", type=float, default=1.0)
    parser.add_argument("--w_luma", type=float, default=1.0)
    parser.add_argument("--w_unc",  type=float, default=1.0)
    parser.add_argument("--w_spec", type=float, default=1.0)
    parser.add_argument("--w_xy",   type=float, default=0.05)

    # Speed
    parser.add_argument("--downsample_factor", type=int, default=1)  # 1=off, 2~4 추천

    # Postprocess
    parser.add_argument("--min_size",     type=int, default=2000)
    parser.add_argument("--hole_size",    type=int, default=3000)
    parser.add_argument("--close_radius", type=int, default=4)
    parser.add_argument("--no_crf", action="store_true")

    parser.add_argument("--save_debug_maps", action="store_true")

    args = parser.parse_args()
    run(args)
