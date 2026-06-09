import os
import numpy as np
import cv2
import torch
from segment_anything import sam_model_registry, SamPredictor

# --------------------------
# 1) SAM1 모델 로드 및 GPU 설정
# --------------------------
def load_sam1(checkpoint_path, model_type="vit_h"):
    print(f"[INFO] Loading SAM ({model_type}) from {checkpoint_path}...")
    sam = sam_model_registry[model_type](checkpoint=checkpoint_path)
    
    # GPU 사용이 가능한 경우 CUDA로 이동
    device = "cuda" if torch.cuda.is_available() else "cpu"
    sam.to(device=device)
    
    predictor = SamPredictor(sam)
    return predictor

# --------------------------
# 2) SAM1 Segmentation 수행
# --------------------------
def sam1_segment(predictor, img, points, labels):
    """
    이미지와 좌표 프롬프트를 받아 마스크를 생성합니다.
    """
    predictor.set_image(img)
    
    # multimask_output=True로 설정하여 가장 점수가 높은 마스크 선택
    masks, scores, logits = predictor.predict(
        point_coords=points,
        point_labels=labels,
        multimask_output=True
    )

    # 가장 신뢰도가 높은(score가 큰) 마스크의 인덱스 추출
    best_idx = scores.argmax()
    return masks[best_idx]

# --------------------------
# 3) 폴더 일괄 처리 로직
# --------------------------
def process_folder(img_folder, prompt_folder, out_folder, checkpoint):
    # 결과 저장 폴더 생성
    os.makedirs(out_folder, exist_ok=True)

    # SAM 모델 로드
    predictor = load_sam1(checkpoint)
    print("[INFO] SAM loaded successfully.")

    # 추출된 포인트(.npy) 파일 목록 가져오기
    prompt_files = sorted([f for f in os.listdir(prompt_folder) if f.endswith(".npy")])
    print(f"[INFO] Found {len(prompt_files)} prompt files.")

    for fname in prompt_files:
        # 1. 3D NMS로 정제된 포인트 좌표 로드
        prompt_path = os.path.join(prompt_folder, fname)
        pts = np.load(prompt_path)
        
        # 포인트가 없으면 스킵
        if pts is None or len(pts) == 0:
            print(f"[SKIP] No points in {fname}")
            continue

        # 2. 해당 좌표에 대응하는 원본 이미지 로드
        img_name = fname.replace(".npy", ".png")
        img_path = os.path.join(img_folder, img_name)
        
        img = cv2.imread(img_path)
        if img is None:
            print(f"[ERROR] Image not found: {img_path}")
            continue
            
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # 3. 프롬프트 레이블 생성 (모든 포인트는 '전경(1)'으로 취급)
        # pts는 이미 (N, 2) 형태이므로 그대로 사용합니다.
        labels = np.ones(len(pts), dtype=np.int32)

        print(f"[DEBUG] Processing {img_name} | Points: {len(pts)}")

        # 4. SAM 실행
        try:
            seg_mask = sam1_segment(predictor, img_rgb, pts, labels)
            
            # 5. 결과 저장 (바이너리 마스크를 PNG로 변환)
            out_path = os.path.join(out_folder, img_name)
            cv2.imwrite(out_path, (seg_mask * 255).astype(np.uint8))
            print(f"[INFO] Saved mask: {out_path}")
            
        except Exception as e:
            print(f"[ERROR] Failed to segment {img_name}: {e}")

# --------------------------
# 4) 경로 설정 및 실행
# --------------------------
if __name__ == "__main__":
    # 사용자 환경에 맞춰 경로를 수정하세요.
    IMG_DIR = "/home/iris/mount1/marigold/blender_new/apple/images"
    
    # render.py에서 3D NMS로 추출한 포인트들이 저장된 폴더
    PROMPT_DIR = "/home/iris/gaussian-splatting/output/blender_new2/apple_wopcc/test/ours_30000/prompts_npy"
    
    # 마스크 결과가 저장될 폴더
    OUTPUT_DIR = "/home/iris/gaussian-splatting/output/blender_new2/apple_wopcc/test/ours_30000/mask2"
    
    # SAM 체크포인트 경로
    SAM_CHECKPOINT = "/home/iris/Hi-SAM/pretrained_checkpoint/sam_vit_h_4b8939.pth"

    process_folder(IMG_DIR, PROMPT_DIR, OUTPUT_DIR, SAM_CHECKPOINT)