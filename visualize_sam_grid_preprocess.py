# visualize_sam_grid_preprocess.py 

## 事前処理×SAMグリッドポイント前処理の効果を比較・可視化するスクリプト
import os
import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt
from segment_anything import sam_model_registry, SamPredictor

# --- 設定 ---
SAM_CHECKPOINT = "./sam_vit_b_01ec64.pth"
MODEL_TYPE = "vit_b"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CLASS_NAME = "capsules"
IMAGE_PATH = f"/home/tomomaya/visa/visa_dataset/{CLASS_NAME}/train/normal/pict/000.JPG"
OUTPUT_FILE = "sam_optimized_grid_comparison.JPG"
GRID_DENSITY = 20 # 密度を20x20（400点）にアップ

def apply_preprocess(image):
    """輝度調整(CLAHE)とエッジ強調を適用"""
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
    l = clahe.apply(l)
    img_adj = cv2.cvtColor(cv2.merge((l,a,b)), cv2.COLOR_LAB2RGB)
    gaussian = cv2.GaussianBlur(img_adj, (0, 0), 2.0)
    img_enhanced = cv2.addWeighted(img_adj, 1.5, gaussian, -0.5, 0)
    return img_enhanced

def get_grid_mask_optimized(predictor, image, grid_size=20):
    """密なグリッドと穴埋め処理による最適化マスク生成"""
    predictor.set_image(image)
    h, w = image.shape[:2]
    
    # 1. グリッドポイントの生成
    x = np.linspace(w // (grid_size * 2), w - w // (grid_size * 2), grid_size)
    y = np.linspace(h // (grid_size * 2), h - h // (grid_size * 2), grid_size)
    xv, yv = np.meshgrid(x, y)
    input_points = np.vstack([xv.ravel(), yv.ravel()]).T
    input_labels = np.ones(len(input_points))

    # 2. SAMで予測
    masks, scores, _ = predictor.predict(
        point_coords=input_points,
        point_labels=input_labels,
        multimask_output=True
    )
    
    # 全マスクの論理和をとり、uint8形式(0 or 255)に変換
    combined_mask = np.any(masks, axis=0).astype(np.uint8) * 255

    # 3. 穴埋め処理 (モルフォロジー演算)
    # 小さな隙間を埋める
    kernel = np.ones((5, 5), np.uint8)
    closed_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, kernel)
    
    # 輪郭を見つけて内部を完全に塗りつぶす
    contours, _ = cv2.findContours(closed_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    final_mask = np.zeros_like(closed_mask)
    for cnt in contours:
        cv2.drawContours(final_mask, [cnt], -1, 255, -1)
    
    return final_mask, input_points

# --- メイン処理 ---
print("Loading SAM...")
sam = sam_model_registry[MODEL_TYPE](checkpoint=SAM_CHECKPOINT).to(device=DEVICE)
predictor = SamPredictor(sam)

if not os.path.exists(IMAGE_PATH):
    print(f"Error: Image not found at {IMAGE_PATH}")
    exit()

image_orig = cv2.cvtColor(cv2.imread(IMAGE_PATH), cv2.COLOR_BGR2RGB)
image_pre = apply_preprocess(image_orig)

print(f"Generating optimized grid masks ({GRID_DENSITY}x{GRID_DENSITY})...")
mask_orig, points = get_grid_mask_optimized(predictor, image_orig, grid_size=GRID_DENSITY)
mask_pre, _ = get_grid_mask_optimized(predictor, image_pre, grid_size=GRID_DENSITY)

# --- 可視化 ---
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# オリジナル側の結果
axes[0, 0].imshow(image_orig)
axes[0, 0].scatter(points[:, 0], points[:, 1], s=2, c='red', alpha=0.5)
axes[0, 0].set_title(f"Original + Grid ({GRID_DENSITY}x{GRID_DENSITY})")
axes[0, 1].imshow(image_orig * (mask_orig[:, :, None] // 255))
axes[0, 1].set_title("Result (Original + Optimization)")

# 前処理側の結果
axes[1, 0].imshow(image_pre)
axes[1, 0].set_title("Preprocessed Image")
axes[1, 1].imshow(image_orig * (mask_pre[:, :, None] // 255))
axes[1, 1].set_title("Result (Preprocessed + Optimization)")

for ax in axes.ravel():
    ax.axis('off')

plt.tight_layout()
plt.savefig(OUTPUT_FILE)
print(f"Optimized comparison saved to {OUTPUT_FILE}")