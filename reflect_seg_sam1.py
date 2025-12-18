import os
import numpy as np
import cv2
from segment_anything import sam_model_registry, SamPredictor

# --------------------------
# 1) SAM1 모델 로드
# --------------------------
def load_sam1(checkpoint_path, model_type="vit_h"):
    sam = sam_model_registry[model_type](checkpoint=checkpoint_path)
    predictor = SamPredictor(sam)
    return predictor


# --------------------------
# 2) Top-K uncertainty 픽셀 → point prompt
# --------------------------
def get_topk_point_prompt(unc, k=20):
    # normalize
    u = (unc - unc.min()) / (unc.max() - unc.min() + 1e-8)

    flat = u.flatten()

    # Top-K highest uncertainty indices
    idx = np.argpartition(flat, -k)[-k:]
    ys, xs = np.unravel_index(idx, unc.shape)

    pts = np.stack([xs, ys], axis=1)   # [[x,y], ...]
    labels = np.ones(len(pts), dtype=np.int32)

    return pts, labels


# --------------------------
# 3) SAM1 Segmentation
# --------------------------
def sam1_segment(predictor, img, points, labels):
    predictor.set_image(img)
    masks, scores, logits = predictor.predict(
        point_coords=points,
        point_labels=labels,
        multimask_output=True
    )

    best = scores.argmax()
    return masks[best]


# --------------------------
# 4) 전체 처리 함수
# --------------------------
def process_folder(img_folder, unc_folder, out_folder, checkpoint):
    os.makedirs(out_folder, exist_ok=True)

    print("[INFO] Loading SAM...")
    predictor = load_sam1(checkpoint)
    print("[INFO] SAM loaded.")

    unc_files = sorted(os.listdir(unc_folder))
    print("[INFO] Found", len(unc_files), "uncertainty files")

    for fname in unc_files:
        print("\n[DEBUG] ===== Processing:", fname, "=====")

        if not fname.endswith(".npy"):
            print("[DEBUG] Skip non-npy:", fname)
            continue

        # Load uncertainty
        unc_path = os.path.join(unc_folder, fname)
        print("[DEBUG] Loading uncertainty:", unc_path)
        unc = np.load(unc_path)
        print("[DEBUG] Uncertainty shape:", unc.shape,
              "min:", unc.min(), "max:", unc.max())

        # Load corresponding RGB
        img_name = fname.replace(".npy", ".png")
        img_path = os.path.join(img_folder, img_name)
        print("[DEBUG] Loading image:", img_path)

        img = cv2.imread(img_path)
        if img is None:
            print("[ERROR] Image missing:", img_path)
            continue

        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Top-K prompt 생성
        pts, labels = get_topk_point_prompt(unc, k=20)
        print("[DEBUG] Using", len(pts), "prompt points")

        # SAM segmentation
        print("[DEBUG] Running SAM segmentation...")
        seg_mask = sam1_segment(predictor, img_rgb, pts, labels)
        print("[DEBUG] Segmentation done. Mask sum:",
              np.sum(seg_mask.astype(np.uint8)))

        # Save
        out_path = os.path.join(out_folder, fname.replace(".npy", "_mask.png"))
        cv2.imwrite(out_path, (seg_mask * 255).astype(np.uint8))
        print("[INFO] Saved:", out_path)


# --------------------------
# 실행 예시
# --------------------------
if __name__ == "__main__":
    IMG = "/home/iris/mount1/marigold/pcc_pot4/images"
    UNC = "/home/iris/gaussian-splatting/output/pcc_pot4_uncertainty/train/ours_3000/uncertainty"
    OUT = "/home/iris/gaussian-splatting/output/pcc_pot4_uncertainty/mask"
    CKPT = "/home/iris/Hi-SAM/pretrained_checkpoint/sam_vit_h_4b8939.pth"

    process_folder(IMG, UNC, OUT, CKPT)
