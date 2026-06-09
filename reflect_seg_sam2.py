import os
import numpy as np
import cv2
import torch
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

# --------------------------
# 1) SAM2 모델 로드
# --------------------------
def load_sam2(checkpoint_path, model_cfg):
    print(f"[INFO] Loading SAM2 from {checkpoint_path}...")
    sam2_model = build_sam2(model_cfg, checkpoint_path)
    predictor = SAM2ImagePredictor(sam2_model)
    return predictor

# --------------------------
# 2) SAM2 Segmentation 수행
# --------------------------
def sam2_segment(predictor, img, points, labels):
    predictor.set_image(img)

    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        masks, scores, logits = predictor.predict(
            point_coords=points,
            point_labels=labels,
            multimask_output=True,
        )

    best_idx = scores.argmax()
    return masks[best_idx]

# --------------------------
# 3) 폴더 일괄 처리 로직
# --------------------------
def process_folder(img_folder, prompt_folder, out_folder, checkpoint, model_cfg):
    os.makedirs(out_folder, exist_ok=True)

    predictor = load_sam2(checkpoint, model_cfg)
    print("[INFO] SAM2 loaded successfully.")

    prompt_files = sorted([f for f in os.listdir(prompt_folder) if f.endswith(".npy")])
    print(f"[INFO] Found {len(prompt_files)} prompt files.")

    for fname in prompt_files:
        prompt_path = os.path.join(prompt_folder, fname)
        pts = np.load(prompt_path)

        if pts is None or len(pts) == 0:
            print(f"[SKIP] No points in {fname}")
            continue

        img_name = fname.replace(".npy", ".png")
        img_path = os.path.join(img_folder, img_name)

        img = cv2.imread(img_path)
        if img is None:
            print(f"[ERROR] Image not found: {img_path}")
            continue

        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        labels = np.ones(len(pts), dtype=np.int32)

        print(f"[DEBUG] Processing {img_name} | Points: {len(pts)}")

        try:
            seg_mask = sam2_segment(predictor, img_rgb, pts, labels)

            out_path = os.path.join(out_folder, img_name)
            cv2.imwrite(out_path, (seg_mask * 255).astype(np.uint8))
            print(f"[INFO] Saved mask: {out_path}")

        except Exception as e:
            print(f"[ERROR] Failed to segment {img_name}: {e}")

# --------------------------
# 4) 경로 설정 및 실행
# --------------------------
if __name__ == "__main__":
    IMG_DIR = "/home/iris/mount1/marigold/blender_new/unmetal/images"
    PROMPT_DIR = "/home/iris/gaussian-splatting/output/blender_new3/unmetal/test/ours_30000/prompts_npy"
    OUTPUT_DIR = "/home/iris/mount1/marigold/blender_new/unmetal/sam_mask"

    SAM2_CHECKPOINT = "/home/iris/sam2/checkpoints/sam2.1_hiera_large.pt"
    SAM2_MODEL_CFG  = "configs/sam2.1/sam2.1_hiera_l.yaml"

    process_folder(IMG_DIR, PROMPT_DIR, OUTPUT_DIR, SAM2_CHECKPOINT, SAM2_MODEL_CFG)
