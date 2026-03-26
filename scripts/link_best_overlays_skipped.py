#!/usr/bin/env python3
import json
import os
from pathlib import Path

SRC_VIS_DIR = Path("./sam_debug_vis")
DEBUG_DIR = Path("./sam_batch_results_margin0.002_full")
OUTDIR = SRC_VIS_DIR

os.makedirs(OUTDIR, exist_ok=True)

# Skipped images
skipped_images = [
    ("candle", "0031"),
    ("candle", "0046"),
    ("candle", "0054"),
    ("candle", "0055"),
    ("fryum", "006"),
    ("macaroni2", "0040"),
    ("pcb3", "0051"),
]

for cls, img_id in skipped_images:
    jf = DEBUG_DIR / f"{cls}_{img_id}_samdebug.json"
    if not jf.exists():
        print(f"Debug JSON not found: {jf}")
        continue
    
    with open(jf) as f:
        data = json.load(f)
    
    base = f"{cls}_{img_id}"
    chosen_idx = data.get('chosen_idx')
    
    # For skipped images, chosen_idx is None, so we pick the best candidate
    candidates = data.get('candidates', [])
    if candidates:
        best_idx = candidates[0].get('idx')
        best_score = candidates[0].get('combined_score', 0)
        print(f"{base}: skipped (best_candidate_idx={best_idx}, score={best_score:.4f})")
        
        # Copy best overlay
        overlay_src = SRC_VIS_DIR / f"{base}_overlay_{best_idx}.png"
        chosen_dst = SRC_VIS_DIR / f"{base}_best_overlay.png"
        if overlay_src.exists():
            with open(overlay_src, 'rb') as sf, open(chosen_dst, 'wb') as df:
                df.write(sf.read())
            print(f"  → Saved best overlay to {chosen_dst.name}")
    else:
        print(f"{base}: no candidates")
