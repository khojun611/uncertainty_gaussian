# cluster_reflection_all.py
import os, sys, time, math, argparse, warnings, pathlib
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms import functional as TF
from skimage.measure import label
from skimage import color, filters, morphology, segmentation

# =========================
# Utils
# =========================
def log(msg): print(msg, flush=True)


def pad_to_multiple_pil(pil_img, mult):
    """오른쪽/아래로 0패딩하여 (높이,너비)를 mult의 배수로 맞춤"""
    from torchvision.transforms import functional as TF
    W, H = pil_img.size
    pad_w = (mult - (W % mult)) % mult
    pad_h = (mult - (H % mult)) % mult
    if pad_w == 0 and pad_h == 0:
        return pil_img, (H, W), (H, W)  # (패딩 전, 패딩 후)
    padded = TF.pad(pil_img, padding=[0, 0, pad_w, pad_h], fill=0)  # (left, top, right, bottom)
    return padded, (H, W), (H + pad_h, W + pad_w)


def get_patch_multiple(model, default=14):
    try:
        ps = getattr(model, "patch_embed", None)
        if ps is not None and hasattr(ps, "patch_size"):
            # hub: tuple, timm: int/tuple일 수 있음
            sz = ps.patch_size
            if isinstance(sz, (list, tuple)):
                return int(sz[0])
            return int(sz)
    except Exception:
        pass
    return default

def load_uncertainty_array(path: str):
    p = pathlib.Path(path)
    # 1) standard npy
    try:
        arr = np.load(path, allow_pickle=False)
        return np.asarray(arr, dtype=np.float32)
    except Exception:
        pass
    # 2) npz
    if p.suffix.lower() == ".npz":
        with np.load(path) as z:
            if len(z.files)==0: raise ValueError(f"{path} contains no arrays.")
            return np.asarray(z[z.files[0]], dtype=np.float32)
    # 3) torch (pt/pth or npy via torch.save)
    try:
        t = torch.load(path, map_location="cpu")
        if isinstance(t, torch.Tensor): return t.detach().float().numpy()
        if isinstance(t, dict):
            for v in t.values():
                if isinstance(v, torch.Tensor): return v.detach().float().numpy()
    except Exception:
        pass
    # 4) fallback (trusted files only)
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

# =========================
# Priors
# =========================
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

# =========================
# DINO
# =========================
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
            source='timm'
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
    """
    x: [1,3,Hp,Wp] (이미 patch size의 배수로 패딩된 입력)
    반환: feat_map [C, gh, gw], (gh, gw)
    """
    if model is None:
        return None, None

    def _patch_hw_from_model(m):
        # patch size (h,w) 얻기 (tuple/int 모두 대응)
        ps = getattr(m, "patch_embed", None)
        if ps is not None and hasattr(ps, "patch_size"):
            sz = ps.patch_size
            if isinstance(sz, (tuple, list)):
                return int(sz[0]), int(sz[1] if len(sz) > 1 else sz[0])
            else:
                return int(sz), int(sz)
        # 디폴트 14x14
        return 14, 14

    Hp, Wp = x.shape[-2], x.shape[-1]
    ph, pw = _patch_hw_from_model(model)
    gh_from_shape = Hp // ph
    gw_from_shape = Wp // pw

    if model_source == 'hub':
        feats = model.forward_features(x)  # dict
        tokens = feats.get('x_norm_patchtokens', None)  # [B, L, C] (CLS 제외)
        if tokens is None:
            # 안전 폴백: dict 안에서 [B,L,C] 텐서 찾기
            for v in feats.values():
                if isinstance(v, torch.Tensor) and v.ndim == 3:
                    tokens = v
                    break
        if tokens is None:
            raise RuntimeError("DINO forward_features returned no patch tokens.")

        B, L, C = tokens.shape

        # 1) 우선 패딩으로부터 계산한 gh,gw 사용
        gh, gw = gh_from_shape, gw_from_shape

        # 2) 그래도 길이가 안 맞으면 sqrt(L) 폴백
        if gh * gw != L:
            gh = int(round(math.sqrt(L)))
            gw = L // gh
        if gh * gw != L:
            # 마지막 안전장치: 1행으로라도 reshape
            gh, gw = 1, L

        feat = tokens.reshape(B, gh, gw, C).permute(0, 3, 1, 2).contiguous()  # [1,C,gh,gw]
        return feat[0], (gh, gw)

    elif model_source == 'timm':
        out = model.forward_features(x)
        if isinstance(out, dict):
            t = None
            for key in ('x_norm_patchtokens', 'x', 'tokens'):
                if key in out and isinstance(out[key], torch.Tensor) and out[key].ndim == 3:
                    t = out[key]
                    break
            if t is None:
                # 일부 timm 모델: intermediate에서 토큰 뽑기
                t = model.get_intermediate_layers(x, n=1, reshape=True)[0]  # [B,L,C]
        elif isinstance(out, torch.Tensor) and out.ndim == 3:
            t = out
        else:
            t = model.get_intermediate_layers(x, n=1, reshape=True)[0]

        B, L, C = t.shape
        gh, gw = gh_from_shape, gw_from_shape
        if gh * gw != L:
            gh = int(round(math.sqrt(L)))
            gw = L // gh
        if gh * gw != L:
            gh, gw = 1, L

        feat = t.reshape(B, gh, gw, C).permute(0, 3, 1, 2).contiguous()
        return feat[0], (gh, gw)

    else:
        raise ValueError(f"Unknown model_source: {model_source}")
# =========================
# KMeans helpers
# =========================
def kmeans_torch(X, init_centers, iters=30):
    C = init_centers.clone()
    for _ in range(iters):
        d2 = ((X[:,None,:]-C[None,:,:])**2).sum(-1)
        lab = d2.argmin(1)
        for k in range(C.shape[0]):
            mk = (lab==k)
            if mk.any(): C[k] = X[mk].mean(0)
    return lab.numpy(), C.numpy()

def choose_reflection_cluster(labels, F, idx_luma, idx_unc, idx_spec=None, K=2):
    best_score, best_c = -1e9, 0
    for c in range(K):
        idx = np.where(labels==c)[0]
        if len(idx)==0: continue
        sc = F[idx, idx_luma].mean() + F[idx, idx_unc].mean()
        if idx_spec is not None: sc += F[idx, idx_spec].mean()
        if sc > best_score: best_score, best_c = sc, c
    return best_c

# =========================
# Grid Patch method
# =========================
def _unfold_avg(map_2d_t, patch, stride):
    B,C,H,W = map_2d_t.shape
    unfold = torch.nn.Unfold(kernel_size=patch, stride=stride)
    patches = unfold(map_2d_t)          # [B, C*patch*patch, L]
    L = patches.shape[-1]
    patches = patches.view(B, C, patch*patch, L).mean(dim=2)  # [B,C,L]
    patches = patches.squeeze(0).transpose(0,1)               # [L,C]
    H_out = (H - patch)//stride + 1
    W_out = (W - patch)//stride + 1
    return patches, (H_out, W_out)

def run_patch_method(feat_up, unc_t, rgb_np, args):
    C,H,W = feat_up.shape
    device = feat_up.device

    # 1) patch 평균
    Fd_patch, (Hg,Wg) = _unfold_avg(feat_up.unsqueeze(0), args.patch_size, args.stride)  # [L,C]
    L = Fd_patch.shape[0]

    Unp,_ = _unfold_avg(unc_t[None,None], args.patch_size, args.stride)   # [L,1]
    Un = Unp.squeeze(1).cpu().numpy().astype(np.float32)

    Y = compute_luma(rgb_np).astype(np.float32)
    Yt = torch.from_numpy(Y).to(device)[None,None]
    Yp,_ = _unfold_avg(Yt, args.patch_size, args.stride)                  # [L,1]
    Yp = Yp.squeeze(1).cpu().numpy()

    Spatch=None; idx_spec=None
    if not args.no_spec:
        Sfull = compute_specular_prior(rgb_np).astype(np.float32)
        St = torch.from_numpy(Sfull).to(device)[None,None]
        Spatch,_ = _unfold_avg(St, args.patch_size, args.stride)
        Spatch = Spatch.squeeze(1).cpu().numpy()

    # 2) DINO 차축 & 표준화
    Fd = Fd_patch.cpu().numpy().astype(np.float32)
    if args.pca_dim>0 and C>args.pca_dim:
        try:
            from sklearn.decomposition import PCA
            Fd = PCA(n_components=args.pca_dim, svd_solver='randomized').fit_transform(Fd)
        except Exception:
            Fd = Fd[:, :args.pca_dim]
    elif args.pca_dim>0:
        Fd = Fd[:, :args.pca_dim]
    mu, sd = Fd.mean(0, keepdims=True), Fd.std(0, keepdims=True)+1e-6
    Fd = (Fd-mu)/sd

    # 3) 좌표
    yy,xx = np.mgrid[0:Hg,0:Wg]
    cx = (xx*args.stride + args.patch_size/2) / max(1,W-1)
    cy = (yy*args.stride + args.patch_size/2) / max(1,H-1)
    XY = np.stack([cx.reshape(-1), cy.reshape(-1)], axis=1).astype(np.float32)

    # 4) 정규화된 unc
    u_lo,u_hi = np.percentile(Un,1), np.percentile(Un,99)
    Un = np.clip((Un - u_lo)/(u_hi - u_lo + 1e-8), 0, 1)

    # 5) 임베딩
    feats = [args.w_dino*Fd, args.w_luma*Yp, args.w_unc*Un[:,None]]
    idx_luma = Fd.shape[1]
    idx_unc  = idx_luma + 1
    if not args.no_spec:
        idx_spec = idx_unc + 1
        feats.append(args.w_spec*Spatch)
    if not args.no_xy:
        feats.append(args.w_xy*XY)
    Fpatch = np.concatenate(feats, axis=1).astype(np.float32)

    # 6) 시드 기반 초기 중심
    q = np.quantile(Un, args.seed_quantile)
    ref_idx = np.where(Un > q)[0]
    bg_idx  = np.where((Un < np.quantile(Un,0.2)) & (Yp[:,0] < np.quantile(Yp[:,0],0.4)))[0]
    if len(ref_idx)==0: ref_idx = np.where(Un > np.quantile(Un,0.9))[0]
    if len(bg_idx)==0:  bg_idx  = np.where(Un < np.quantile(Un,0.1))[0]
    ref_center = Fpatch[ref_idx].mean(0, keepdims=True)
    bg_center  = Fpatch[bg_idx ].mean(0, keepdims=True)
    init_centers = np.vstack([bg_center, ref_center]).astype(np.float32)
    if args.k==3: init_centers = np.vstack([init_centers, Fpatch.mean(0, keepdims=True)])

    # 7) KMeans
    labels = None
    try:
        from sklearn.cluster import KMeans
        labels = KMeans(n_clusters=args.k, init=init_centers, n_init=1, max_iter=40, random_state=0).fit_predict(Fpatch)
    except Exception:
        Xt = torch.from_numpy(Fpatch); Ct = torch.from_numpy(init_centers)
        labels,_ = kmeans_torch(Xt, Ct, iters=30)

    # 8) 반사 클러스터 선택
    refl_c = choose_reflection_cluster(labels, Fpatch, idx_luma, idx_unc, idx_spec, K=args.k)
    grid_mask = (labels.reshape(Hg,Wg)==refl_c).astype(np.uint8)

    # 9) 업샘플 & 후처리
    grid_img = torch.from_numpy(grid_mask*255)[None,None].float()
    mask = F.interpolate(grid_img, size=(H,W), mode='nearest')[0,0].numpy()>127
    mask = postprocess(mask, rgb_np, args)
    return mask.astype(np.uint8)

# =========================
# Superpixel (SLIC) method
# =========================
def run_superpixel_method(feat_up, unc_t, rgb_np, args):
    C,H,W = feat_up.shape
    device = feat_up.device
    seg = segmentation.slic((rgb_np*255).astype(np.uint8),
                            n_segments=args.sp_segments,
                            compactness=args.sp_compactness,
                            start_label=0)
    S = seg.max()+1

    feat_np = feat_up.detach().cpu().numpy()     # [C,H,W]
    unc_np  = unc_t.detach().cpu().numpy()       # [H,W]
    Y       = compute_luma(rgb_np).astype(np.float32)

    # 누적 평균
    counts = np.bincount(seg.reshape(-1), minlength=S).astype(np.float32)[:,None]
    Fd = np.zeros((S, C), np.float32)
    for c in range(C):
        Fd[:,c] = np.bincount(seg.reshape(-1), weights=feat_np[c].reshape(-1), minlength=S)
    Fd /= counts

    Uy = np.zeros((S, 2), np.float32)
    Uy[:,0] = np.bincount(seg.reshape(-1), weights=Y.reshape(-1), minlength=S)
    Uy[:,1] = np.bincount(seg.reshape(-1), weights=unc_np.reshape(-1), minlength=S)
    Uy /= counts

    Sp = None; idx_spec=None
    if not args.no_spec:
        spec = compute_specular_prior(rgb_np).astype(np.float32)
        Sp = (np.bincount(seg.reshape(-1), weights=spec.reshape(-1), minlength=S) / counts[:,0]).reshape(S,1)

    # DINO 차축 & 표준화
    if args.pca_dim>0 and C>args.pca_dim:
        try:
            from sklearn.decomposition import PCA
            Fd = PCA(n_components=args.pca_dim, svd_solver='randomized').fit_transform(Fd)
        except Exception:
            Fd = Fd[:, :args.pca_dim]
    elif args.pca_dim>0:
        Fd = Fd[:, :args.pca_dim]
    mu, sd = Fd.mean(0, keepdims=True), Fd.std(0, keepdims=True)+1e-6
    Fd = (Fd-mu)/sd

    # 좌표(슈퍼픽셀 중심)
    ys, xs = np.indices((H,W))
    cx = np.bincount(seg.reshape(-1), weights=xs.reshape(-1), minlength=S)/counts[:,0]
    cy = np.bincount(seg.reshape(-1), weights=ys.reshape(-1), minlength=S)/counts[:,0]
    cx = (cx/(W-1)).astype(np.float32).reshape(S,1)
    cy = (cy/(H-1)).astype(np.float32).reshape(S,1)

    # 정규화된 unc
    Un = Uy[:,1:2]  # [S,1]
    u_lo,u_hi = np.percentile(Un,1), np.percentile(Un,99)
    Un = np.clip((Un - u_lo)/(u_hi - u_lo + 1e-8), 0, 1)

    # 임베딩
    feats = [args.w_dino*Fd, args.w_luma*Uy[:,0:1], args.w_unc*Un]
    idx_luma = Fd.shape[1]
    idx_unc  = idx_luma + 1
    if not args.no_spec and Sp is not None:
        idx_spec = idx_unc + 1
        feats.append(args.w_spec*Sp)
    if not args.no_xy:
        feats.append(args.w_xy*np.concatenate([cx,cy], axis=1))
    Fsp = np.concatenate(feats, axis=1).astype(np.float32)

    # 시드 기반 초기 중심
    Un1d = Un.reshape(-1)
    q = np.quantile(Un1d, args.seed_quantile)
    ref_idx = np.where(Un1d > q)[0]
    bg_idx  = np.where((Un1d < np.quantile(Un1d,0.2)) & (Uy[:,0] < np.quantile(Uy[:,0],0.4)))[0]
    if len(ref_idx)==0: ref_idx = np.where(Un1d > np.quantile(Un1d,0.9))[0]
    if len(bg_idx)==0:  bg_idx  = np.where(Un1d < np.quantile(Un1d,0.1))[0]
    ref_center = Fsp[ref_idx].mean(0, keepdims=True)
    bg_center  = Fsp[bg_idx ].mean(0, keepdims=True)
    init_centers = np.vstack([bg_center, ref_center]).astype(np.float32)
    if args.k==3: init_centers = np.vstack([init_centers, Fsp.mean(0, keepdims=True)])

    # KMeans
    labels = None
    try:
        from sklearn.cluster import KMeans
        labels = KMeans(n_clusters=args.k, init=init_centers, n_init=1, max_iter=40, random_state=0).fit_predict(Fsp)
    except Exception:
        Xt = torch.from_numpy(Fsp); Ct = torch.from_numpy(init_centers)
        labels,_ = kmeans_torch(Xt, Ct, iters=30)

    # 반사 클러스터 선택
    refl_c = choose_reflection_cluster(labels, Fsp, idx_luma, idx_unc, (idx_spec if not args.no_spec else None), K=args.k)

    # 픽셀로 펼치기
    mask = (labels[seg] == refl_c).astype(np.uint8)

    # 후처리
    mask = postprocess(mask, rgb_np, args)
    return mask.astype(np.uint8)

# =========================
# Postprocess
# =========================
def postprocess(mask, rgb_np, args):
    selem = morphology.disk(args.close_radius)
    m = morphology.closing(mask.astype(np.uint8), selem)
    m = morphology.remove_small_holes(m.astype(bool), area_threshold=args.hole_size)
    m = morphology.remove_small_objects(m.astype(bool), min_size=args.min_size).astype(np.uint8)
    if not args.no_crf:
        try:
            import pydensecrf.densecrf as dcrf
            from pydensecrf.utils import unary_from_softmax, create_pairwise_bilateral
            H,W = m.shape
            Q = np.stack([1.0 - m, m], axis=0).reshape(2,-1).astype(np.float32)
            d = dcrf.DenseCRF2D(W,H,2)
            U = unary_from_softmax(Q); d.setUnaryEnergy(U)
            feats = create_pairwise_bilateral(sdims=(3,3), schan=(5,5,5),
                                              img=(rgb_np*255).astype(np.uint8), chdim=2)
            d.addPairwiseEnergy(feats, compat=3)
            Q2 = d.inference(5)
            prob = np.array(Q2[1]).reshape(H,W)
            m = (prob>0.5).astype(np.uint8)
        except Exception:
            pass
    return m

# =========================
# Main
# =========================
@torch.no_grad()
def run(args):
    # IO
    if not os.path.exists(args.rgb_image_path): log(f"[ERR] RGB not found: {args.rgb_image_path}"); sys.exit(1)
    if not os.path.exists(args.uncertainty_map_path): log(f"[ERR] UNC not found: {args.uncertainty_map_path}"); sys.exit(1)

    rgb_pil = Image.open(args.rgb_image_path).convert("RGB")
    unc_np  = load_uncertainty_array(args.uncertainty_map_path)

    # Align shapes
    unc_t = torch.from_numpy(unc_np).float().cuda()
    if unc_t.ndim==2: unc_t=unc_t.unsqueeze(0)
    elif unc_t.ndim==3 and unc_t.shape[0]!=1: unc_t=unc_t.mean(0,keepdim=True)
    H,W = unc_t.shape[-2], unc_t.shape[-1]
    rgb_np = np.asarray(rgb_pil.resize((W,H), Image.BICUBIC), dtype=np.float32)/255.0

    # DINO
    model, src = load_dinov2_model(source=args.model_source)
    if model is not None:
        # 1) 먼저 RGB를 (W,H)로 리사이즈해 불확실성과 정렬
        rgb_resized = rgb_pil.resize((W, H), Image.BICUBIC)

        # 2) 모델 patch 크기 가져와서 다중수 패딩
        mult = get_patch_multiple(model, default=14)
        rgb_padded, (H0, W0), (Hp, Wp) = pad_to_multiple_pil(rgb_resized, mult)

        # 3) 텐서로 변환 후 피쳐 추출
        x = TF.to_tensor(rgb_padded).unsqueeze(0).cuda()  # [1,3,Hp,Wp]
        feat,(gh,gw) = extract_dino_features(model, src, x)  # feat: [C, gh, gw] with Hp=gh*mult, Wp=gw*mult

        # 4) 원래 크기(H,W)로 업샘플
        feat_up = F.interpolate(feat.unsqueeze(0), size=(H, W), mode='bilinear', align_corners=False)[0]
        log(f"[DINO] C={feat_up.shape[0]} grid={gh}x{gw} (padded {Hp}x{Wp}, back to {H}x{W})")
    else:
        feat_up = torch.zeros(1, H, W, device="cuda")
        log("[DINO] skipped; dummy feature used.")

    # Seed for logs (optional)
    q = torch.quantile(unc_t, args.seed_quantile)
    seed = (unc_t > q).squeeze(0)
    if args.use_largest_component:
        lbl = label(seed.detach().cpu().numpy())
        if lbl.max()>0:
            largest = np.argmax(np.bincount(lbl.flat)[1:]) + 1
            seed = torch.from_numpy(lbl==largest).to(seed.device)
    log(f"[SEED] quantile={args.seed_quantile} -> {(seed.float().mean()*100).item():.2f}%")

    # Run method
    if args.method == "patch":
        mask = run_patch_method(feat_up, unc_t.squeeze(0), rgb_np, args)
    elif args.method == "superpixel":
        mask = run_superpixel_method(feat_up, unc_t.squeeze(0), rgb_np, args)
    else:
        log("[ERR] Unknown method"); sys.exit(2)

    # Save
    os.makedirs(os.path.dirname(args.output_path), exist_ok=True)
    TF.to_pil_image(torch.from_numpy(mask).float()).save(args.output_path)
    log(f"✅ Saved: {args.output_path}")

    if args.save_debug_maps:
        dbg = os.path.join(os.path.dirname(args.output_path), f"debug_{args.method}")
        os.makedirs(dbg, exist_ok=True)
        save_gray(seed.detach().cpu().numpy().astype(np.float32), os.path.join(dbg,"seed.png"))
        save_gray(compute_luma(rgb_np), os.path.join(dbg,"luma.png"))
        save_gray(unc_t.squeeze(0).detach().cpu().numpy(), os.path.join(dbg,"unc_raw.png"))
        if not args.no_spec: save_gray(compute_specular_prior(rgb_np), os.path.join(dbg,"spec.png"))
        TF.to_pil_image(torch.from_numpy(mask)).save(os.path.join(dbg,"mask_final.png"))
        log(f"[DEBUG] saved to {dbg}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser("Clustering-based reflection/metallic mask with Superpixel alternative")
    parser.add_argument("--rgb_image_path", type=str, required=True)
    parser.add_argument("--uncertainty_map_path", type=str, required=True)
    parser.add_argument("--output_path", type=str, default="output/metallic_cluster.png")

    # Method
    parser.add_argument("--method", type=str, default="superpixel", choices=["patch","superpixel"])

    # DINO
    parser.add_argument("--model_source", type=str, default="hub", choices=["hub","timm","skip"])
    parser.add_argument("--pca_dim", type=int, default=16)

    # Seeds
    parser.add_argument("--seed_quantile", type=float, default=0.97)
    parser.add_argument("--use_largest_component", action="store_true")

    # Common weights
    parser.add_argument("--k", type=int, default=2, choices=[2,3])
    parser.add_argument("--no_spec", action="store_true")
    parser.add_argument("--no_xy", action="store_true")
    parser.add_argument("--w_dino", type=float, default=1.0)
    parser.add_argument("--w_luma", type=float, default=1.0)
    parser.add_argument("--w_unc",  type=float, default=1.0)
    parser.add_argument("--w_spec", type=float, default=1.0)
    parser.add_argument("--w_xy",   type=float, default=0.05)

    # Patch method params
    parser.add_argument("--patch_size", type=int, default=16)
    parser.add_argument("--stride",     type=int, default=8)

    # Superpixel params
    parser.add_argument("--sp_segments",    type=int, default=800)
    parser.add_argument("--sp_compactness", type=float, default=10.0)

    # Postprocess
    parser.add_argument("--min_size",     type=int, default=2500)
    parser.add_argument("--hole_size",    type=int, default=4000)
    parser.add_argument("--close_radius", type=int, default=3)
    parser.add_argument("--no_crf", action="store_true")

    parser.add_argument("--save_debug_maps", action="store_true")

    args = parser.parse_args()
    run(args)
