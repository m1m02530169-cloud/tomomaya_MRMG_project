#!/usr/bin/env python3
"""
SAMのマスキングが正しく機能しているか診断するスクリプト
結果を画像で視覚化して確認可能
"""

import os
import cv2
import numpy as np
import torch
from segment_anything import sam_model_registry, SamPredictor

# SAM Setup
device = "cuda" if torch.cuda.is_available() else "cpu"
sam_checkpoint = "./sam_vit_b_01ec64.pth"
sam = sam_model_registry["vit_b"](checkpoint=sam_checkpoint).to(device)
sam_predictor = SamPredictor(sam)

def visualize_sam_mask(img_path, classname, output_dir="./sam_debug_output"):
    """SAMマスキングの結果を視覚化"""
    os.makedirs(output_dir, exist_ok=True)
    
    # 画像読み込み
    img_bgr = cv2.imread(img_path)
    if img_bgr is None:
        print(f"❌ 画像が読み込めません: {img_path}")
        return
    
    h, w = img_bgr.shape[:2]
    print(f"画像サイズ: {w}x{h}")
    
    # bbox設定（中央70%）
    scale = 0.70
    box_w = int(w * scale)
    box_h = int(h * scale)
    x1 = (w - box_w) // 2
    y1 = (h - box_h) // 2
    x2 = x1 + box_w
    y2 = y1 + box_h
    bbox = np.array([x1, y1, x2, y2], dtype=np.float32)
    
    print(f"BBox: [{x1}, {y1}, {x2}, {y2}]")
    
    # RGB変換
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    sam_predictor.set_image(img_rgb)
    
    # SAM推論
    masks, scores, _ = sam_predictor.predict(
        box=bbox[None, :],
        point_coords=None,
        point_labels=None,
        multimask_output=True,  # 複数のマスク候補を返す
    )
    
    print(f"マスク数: {len(masks)}")
    print(f"スコア: {scores}")
    
    # 結果を画像で保存
    base_name = os.path.splitext(os.path.basename(img_path))[0]

    diagnostics = {"image": img_path, "masks": []}
    
    for idx, (mask, score) in enumerate(zip(masks, scores)):
        # 元画像にbboxを描画
        img_with_bbox = img_bgr.copy()
        cv2.rectangle(img_with_bbox, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.imwrite(os.path.join(output_dir, f"{base_name}_00_bbox.jpg"), img_with_bbox)
        
        # マスクそのもの（白黒画像）
        mask_vis = (mask * 255).astype(np.uint8)
        cv2.imwrite(os.path.join(output_dir, f"{base_name}_01_mask_{idx}_raw.jpg"), mask_vis)
        
        # マスク反転
        mask_inv = (~mask).astype(bool)
        mask_inv_vis = (mask_inv.astype(np.uint8) * 255)
        cv2.imwrite(os.path.join(output_dir, f"{base_name}_02_mask_{idx}_inverted.jpg"), mask_inv_vis)
        
        # 元画像 x マスク（物体を保持）
        img_fg = (img_bgr * mask[..., None]).astype(np.uint8)
        cv2.imwrite(os.path.join(output_dir, f"{base_name}_03_foreground_{idx}_mask.jpg"), img_fg)
        
        # 元画像 x 反転マスク（背景を保持）
        img_bg = (img_bgr * mask_inv[..., None]).astype(np.uint8)
        cv2.imwrite(os.path.join(output_dir, f"{base_name}_04_background_{idx}_inverted.jpg"), img_bg)
        
        # 半透明オーバーレイ（マスク領域を緑で表示）
        img_overlay = img_bgr.copy().astype(np.float32)
        overlay_green = np.zeros_like(img_bgr, dtype=np.float32)
        overlay_green[:, :, 1] = 255  # 緑チャンネル
        img_overlay = np.where(mask[..., None], overlay_green * 0.5 + img_overlay * 0.5, img_overlay)
        img_overlay = img_overlay.astype(np.uint8)
        cv2.imwrite(os.path.join(output_dir, f"{base_name}_05_overlay_{idx}_mask.jpg"), img_overlay)
        
        # 半透明オーバーレイ（反転マスク領域を赤で表示）
        img_overlay_inv = img_bgr.copy().astype(np.float32)
        overlay_red = np.zeros_like(img_bgr, dtype=np.float32)
        overlay_red[:, :, 2] = 255  # 赤チャンネル
        img_overlay_inv = np.where(mask_inv[..., None], overlay_red * 0.5 + img_overlay_inv * 0.5, img_overlay_inv)
        img_overlay_inv = img_overlay_inv.astype(np.uint8)
        cv2.imwrite(os.path.join(output_dir, f"{base_name}_06_overlay_{idx}_inverted.jpg"), img_overlay_inv)

        # compute additional metrics
        mask_bool = mask.astype(bool)
        h2, w2 = img_bgr.shape[:2]
        area = mask_bool.sum()
        area_ratio = float(area) / (h2 * w2)
        ys, xs = np.where(mask_bool)
        if len(xs) == 0:
            centroid_dist_norm = 1.0
        else:
            cx = xs.mean(); cy = ys.mean()
            bx1, by1, bx2, by2 = x1, y1, x2, y2
            bx_c = (bx1 + bx2) / 2.0; by_c = (by1 + by2) / 2.0
            diag = np.hypot(bx2 - bx1, by2 - by1)
            centroid_dist_norm = min(np.hypot(cx - bx_c, cy - by_c) / (diag if diag>0 else 1.0), 1.0)

        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 100, 200) > 0
        in_edges = edges[mask_bool]
        out_edges = edges[~mask_bool]
        in_area = max(mask_bool.sum(), 1)
        out_area = max((~mask_bool).sum(), 1)
        in_edge_density = float(in_edges.sum()) / in_area
        out_edge_density = float(out_edges.sum()) / out_area
        edge_ratio = (in_edge_density + 1e-8) / (out_edge_density + 1e-8)

        mean_in = float(gray[mask_bool].mean()) if mask_bool.any() else 0.0
        mean_out = float(gray[~mask_bool].mean()) if (~mask_bool).any() else 0.0
        contrast = abs(mean_in - mean_out)

        diagnostics["masks"].append({
            "idx": idx,
            "sam_score": float(score),
            "area_ratio": float(area_ratio),
            "centroid_dist_norm": float(centroid_dist_norm),
            "edge_ratio": float(edge_ratio),
            "contrast": float(contrast),
        })

        print(f"\n✅ マスク {idx} (スコア: {score:.3f}) を保存しました")
        print(f"   - {base_name}_03_foreground_{idx}_mask.jpg (マスク×画像)")
        print(f"   - {base_name}_04_background_{idx}_inverted.jpg (反転マスク×画像)")
        print(f"   - {base_name}_05_overlay_{idx}_mask.jpg (マスク領域を緑でハイライト)")
        print(f"   - {base_name}_06_overlay_{idx}_inverted.jpg (反転マスク領域を赤でハイライト)")

    # save diagnostics JSON
    import json
    json_path = os.path.join(output_dir, f"{base_name}_diagnostics.json")
    with open(json_path, 'w') as jf:
        json.dump(diagnostics, jf, indent=2)
    print(f"✅ Diagnostics saved: {json_path}")

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--img", required=True, help="テスト画像のパス")
    parser.add_argument("--class", dest="classname", default="unknown")
    parser.add_argument("--output", default="./sam_debug_output")
    
    args = parser.parse_args()
    
    print("="*60)
    print("SAM Masking Diagnostic Tool")
    print("="*60)
    visualize_sam_mask(args.img, args.classname, args.output)
    print("\n" + "="*60)
    print(f"結果は {args.output} に保存されました")
    print("="*60)
