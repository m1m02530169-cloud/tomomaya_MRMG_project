#!/usr/bin/env python3
import os
import cv2
import numpy as np
from pathlib import Path

# Ensure parent project directory is on sys.path so imports work when running from scripts/
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Import SAM predictor and helper config from the project
from preprocessing_experiments import sam_predictor

OUTDIR = "./sam_debug_vis"
os.makedirs(OUTDIR, exist_ok=True)

# Process cashew images 000..009 (train normal pict)
images = [("cashew", f"{i:03d}.JPG") for i in range(10)]

for classname, fname in images:
    img_path = f"/home/tomomaya/visa/visa_dataset/{classname}/train/normal/pict/{fname}"
    if not os.path.exists(img_path):
        print(f"Missing: {img_path}")
        continue

    img_bgr = cv2.imread(img_path)
    if img_bgr is None:
        print(f"Failed to read: {img_path}")
        continue

    h, w = img_bgr.shape[:2]
    # central 70% bbox (same as apply_sam_foreground)
    scale = 0.70
    box_w = int(w * scale)
    box_h = int(h * scale)
    x1 = (w - box_w) // 2
    y1 = (h - box_h) // 2
    x2 = x1 + box_w
    y2 = y1 + box_h
    bbox = np.array([[x1, y1, x2, y2]], dtype=np.float32)

    if sam_predictor is None:
        print("SAM predictor not initialized. Please set SAM_CHECKPOINT and ensure SAM is available.")
        continue

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    sam_predictor.set_image(img_rgb)
    masks, scores, _ = sam_predictor.predict(box=bbox, multimask_output=True)

    base = f"{classname}_{Path(fname).stem}"
    # save original resized for convenience
    cv2.imwrite(os.path.join(OUTDIR, f"{base}_orig.png"), img_bgr)

    for idx, mask in enumerate(masks):
        mask_u8 = (mask * 255).astype('uint8')
        mask_fname = os.path.join(OUTDIR, f"{base}_mask_{idx}.png")
        cv2.imwrite(mask_fname, mask_u8)

        # fg (masked image)
        fg = cv2.bitwise_and(img_bgr, img_bgr, mask=mask_u8)
        cv2.imwrite(os.path.join(OUTDIR, f"{base}_fg_{idx}.png"), fg)

        # overlay colored mask on original
        color = np.zeros_like(img_bgr)
        color[:, :, 1] = mask_u8  # green channel
        overlay = cv2.addWeighted(img_bgr, 0.7, color, 0.3, 0)
        # draw boundary
        contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        overlay = overlay.copy()
        cv2.drawContours(overlay, contours, -1, (0, 0, 255), 2)
        cv2.imwrite(os.path.join(OUTDIR, f"{base}_overlay_{idx}.png"), overlay)

    # save scores and a simple text summary
    with open(os.path.join(OUTDIR, f"{base}_scores.txt"), 'w') as f:
        for idx, s in enumerate(scores):
            f.write(f"mask_{idx}: score={s}\n")

    print(f"Saved visualizations for {base} to {OUTDIR}")
