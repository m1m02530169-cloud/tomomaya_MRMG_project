# foreground_batch_extract.py

import os
import cv2
import numpy as np
import torch
from segment_anything import sam_model_registry, SamPredictor

# =============================
# SAMモデルのロード
# =============================
sam_checkpoint = "sam_vit_b_01ec64.pth"   # 事前ダウンロード
model_type = "vit_b"

sam = sam_model_registry[model_type](checkpoint=sam_checkpoint)
predictor = SamPredictor(sam)

# =============================
# 前景抽出関数
# =============================
def extract_foreground(image_path):
    image = cv2.imread(image_path)
    if image is None:
        return None, None

    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    predictor.set_image(image_rgb)

    # 中心点をプロンプトに使用
    h, w = image_rgb.shape[:2]
    input_point = np.array([[w // 2, h // 2]])
    input_label = np.array([1])

    masks, scores, _ = predictor.predict(
        point_coords=input_point,
        point_labels=input_label,
        multimask_output=True
    )

    best_mask = masks[np.argmax(scores)]
    fg_img = image.copy()
    fg_img[best_mask == 0] = 0
    return fg_img, best_mask

# =============================
# 一括処理
# =============================
def batch_extract(input_dir, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    for fname in os.listdir(input_dir):
        if not fname.lower().endswith((".jpg", ".png", ".jpeg")):
            continue

        in_path = os.path.join(input_dir, fname)
        out_path = os.path.join(output_dir, fname)

        fg, mask = extract_foreground(in_path)
        if fg is not None:
            cv2.imwrite(out_path, fg)
            print(f"[OK] {fname} → 保存")
        else:
            print(f"[ERROR] {fname}")

if __name__ == "__main__":
    batch_extract("raw_images", "foreground_images")
