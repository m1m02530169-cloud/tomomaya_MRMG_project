#!/usr/bin/env python3
import json
from pathlib import Path

DEBUG_DIR = Path("./sam_batch_results_margin0.002_full")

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
        continue
    
    with open(jf) as f:
        data = json.load(f)
    
    candidates = data.get('candidates', [])
    print(f"\n=== {cls}_{img_id} ===")
    print(f"Top 4 candidates (delta from top):")
    for i, c in enumerate(candidates[:4]):
        idx = c.get('idx')
        score = c.get('combined_score', 0)
        delta = candidates[0].get('combined_score', 0) - score if i > 0 else 0
        print(f"  [{i}] mask_{idx}: score={score:.4f} (delta={delta:.4f})")
