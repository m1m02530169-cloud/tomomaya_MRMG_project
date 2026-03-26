# visualize_sam_preprocess.py
## 事前処理×SAM前処理の効果を比較・可視化するスクリプト

import os
import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt
from segment_anything import sam_model_registry, SamPredictor

# --- 設定 ---
SAM_CHECKPOINT = "./sam_vit_b_01ec64.pth"  # パスを確認してください
MODEL_TYPE = "vit_b"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CLASS_NAME = "cashew" # 検証したいクラス
IMAGE_PATH = f"/home/tomomaya/visa/visa_dataset/{CLASS_NAME}/train/normal/pict/000.JPG" # 存在する画像パスに合わせて変更
OUTPUT_FILE = "sam_preprocess_comparison.JPG"

def apply_preprocess(image):
    """輝度調整(CLAHE)とエッジ強調(Unsharp Mask)を適用"""
    # 輝度調整
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
    l = clahe.apply(l)
    lab = cv2.merge((l,a,b))
    img_adj = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    
    # エッジ強調
    gaussian = cv2.GaussianBlur(img_adj, (0, 0), 2.0)
    img_enhanced = cv2.addWeighted(img_adj, 1.5, gaussian, -0.5, 0)
    return img_enhanced

def get_sam_mask(predictor, image):
    """画像の中央をプロンプトとしてSAMでマスクを生成"""
    predictor.set_image(image)
    h, w = image.shape[:2]
    input_point = np.array([[w // 2, h // 2]])
    input_label = np.array([1])
    masks, scores, _ = predictor.predict(point_coords=input_point, point_labels=input_label, multimask_output=False)
    return masks[0]

# --- メイン処理 ---
# 1. SAMの準備
print("Loading SAM...")
sam = sam_model_registry[MODEL_TYPE](checkpoint=SAM_CHECKPOINT).to(device=DEVICE)
predictor = SamPredictor(sam)

# 2. 画像の読み込み
if not os.path.exists(IMAGE_PATH):
    print(f"Error: Image not found at {IMAGE_PATH}")
    exit()
image_orig = cv2.cvtColor(cv2.imread(IMAGE_PATH), cv2.COLOR_BGR2RGB)

# 3. 前処理の適用
image_preprocessed = apply_preprocess(image_orig)

# 4. それぞれでマスク生成
print("Generating masks...")
mask_orig = get_sam_mask(predictor, image_orig)
mask_pre = get_sam_mask(predictor, image_preprocessed)

# 5. 可視化
fig, axes = plt.subplots(2, 3, figsize=(15, 10))

# 上段: オリジナルフロー
axes[0, 0].imshow(image_orig)
axes[0, 0].set_title("Original Image")
axes[0, 1].imshow(mask_orig, cmap='gray')
axes[0, 1].set_title("SAM Mask (Original)")
axes[0, 2].imshow(image_orig * mask_orig[:, :, None])
axes[0, 2].set_title("Result (Original)")

# 下段: 前処理ありフロー
axes[1, 0].imshow(image_preprocessed)
axes[1, 0].set_title("Preprocessed (CLAHE+Edge)")
axes[1, 1].imshow(mask_pre, cmap='gray')
axes[1, 1].set_title("SAM Mask (Preprocessed)")
axes[1, 2].imshow(image_orig * mask_pre[:, :, None]) # マスク適用はオリジナル画像に対して行うのが一般的
axes[1, 2].set_title("Result (Proposed)")

for ax in axes.ravel():
    ax.axis('off')

plt.tight_layout()
plt.savefig(OUTPUT_FILE)
print(f"Comparison saved to {OUTPUT_FILE}")