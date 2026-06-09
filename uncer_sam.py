import os
import cv2
import glob
import numpy as np
import torch
import traceback
from tqdm import tqdm
from segment_anything import sam_model_registry, SamAutomaticMaskGenerator

# ---------------------------------------------------
# 0. 하드코딩 경로 설정 (네 환경에 맞게 수정하면 됨)
# ---------------------------------------------------
IMAGE_DIR = "/home/iris/mount1/marigold/pcc_pot4/images"
UNC_DIR    = "/home/iris/gaussian-splatting/output/pcc_pot4_uncertainty/train/ours_3000/uncertainty"
OUT_DIR    = "/home/iris/gaussian-splatting/output/pcc_pot4_uncertainty/train/ours_3000/mask"

os.makedirs(OUT_DIR, exist_ok=True)

print("\n===== SAM1 + Uncertainty 기반 Reflective Segmentation Batch 시작 =====")
print(f"📌 이미지 폴더      : {IMAGE_DIR}")
print(f"📌 Uncertainty 폴더 : {UNC_DIR}")
print(f"📌 출력 폴더        : {OUT_DIR}\n")

# ---------------------------------------------------
# 1. 장치 설정
# ---------------------------------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"✅ Using device: {device}")

# ---------------------------------------------------
# 2. SAM 모델 로드 (AMG 방식)
# ---------------------------------------------------
SAM_CKPT = "/home/iris/Hi-SAM/pretrained_checkpoint/sam_vit_h_4b8939.pth"

try:
    sam = sam_model_registry["vit_h"](checkpoint=SAM_CKPT).to(device)
    mask_generator = SamAutomaticMaskGenerator(sam)
    print("✅ SAM 모델 로드 성공\n")
except Exception as e:
    print("❌ SAM 로드 오류:", e)
    traceback.print_exc()
    exit()

# ---------------------------------------------------
# 3. 이미지 리스트 가져오기
# ---------------------------------------------------
image_list = sorted(
    glob.glob(os.path.join(IMAGE_DIR, "*.png")) +
    glob.glob(os.path.join(IMAGE_DIR, "*.jpg"))
)

# ---------------------------------------------------
# 4. 메인 처리 루프
# ---------------------------------------------------
for img_path in tqdm(image_list, desc="Processing images"):
    try:
        name = os.path.basename(img_path)
        base, _ = os.path.splitext(name)

        # uncertainty 파일 자동 검색
        unc_matches = glob.glob(os.path.join(UNC_DIR, f"{base}*.npy"))
        if len(unc_matches) == 0:
            print(f"⚠️ {base}: uncertainty 파일 없음 → skip")
            continue

        unc_path = unc_matches[0]

        # ---------- 로드 ----------
        image = cv2.imread(img_path)
        if image is None:
            print(f"❌ 이미지 로딩 실패: {img_path}")
            continue
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        unc = np.load(unc_path)

        # ---------- 크기 맞추기 ----------
        if unc.shape[:2] != image_rgb.shape[:2]:
            unc = cv2.resize(unc, (image_rgb.shape[1], image_rgb.shape[0]), interpolation=cv2.INTER_NEAREST)

        # ---------- 모든 객체 segmentation ----------
        masks = mask_generator.generate(image_rgb)

        if len(masks) == 0:
            print(f"⚠️ {base}: SAM이 객체를 찾지 못함 → skip")
            continue

        # ---------- uncertainty 기반 객체 선택 ----------
        best_score = -1
        best_mask = None

        for m in masks:
            seg = m["segmentation"]   # bool mask
            values = unc[seg]

            if len(values) == 0:
                continue

            # 점수 규칙 선택
            score = values.max()    # 가장 높은 uncertainty를 가진 객체 선택

            if score > best_score:
                best_score = score
                best_mask = seg

        if best_mask is None:
            print(f"⚠️ {base}: 유효한 객체 없음 → skip")
            continue

        # ---------- Mask 저장 ----------
        final_mask = (best_mask.astype(np.uint8) * 255)
        out_mask_path = os.path.join(OUT_DIR, f"{base}_mask.png")
        cv2.imwrite(out_mask_path, final_mask)

        # ---------- Prob map 저장 ----------
        # uncertainty 자체를 prob map으로 저장 가능
        prob = unc.copy()
        prob -= prob.min()
        prob /= (prob.max() + 1e-6)
        prob_img = (prob * 255).astype(np.uint8)
        prob_img_color = cv2.applyColorMap(prob_img, cv2.COLORMAP_JET)

        out_prob_path = os.path.join(OUT_DIR, f"{base}_prob.png")
        cv2.imwrite(out_prob_path, prob_img_color)

    except Exception as e:
        print(f"🚨 오류 발생 ({name}): {e}")
        traceback.print_exc()
        continue

print("\n🎉 전체 처리 완료!")
