#!/usr/bin/env python3
import os
import json
from pathlib import Path

SRC_VIS_DIR = Path("./sam_debug_vis")
SAM_DEBUG_DIR = Path("./sam_batch_results_margin0.002")
OUTDIR = SRC_VIS_DIR

os.makedirs(OUTDIR, exist_ok=True)

for jf in SAM_DEBUG_DIR.glob("cashew_*_samdebug.json"):
    with open(jf) as f:
        data = json.load(f)
    base = jf.stem.replace('_samdebug','')
    chosen_idx = data.get('chosen_idx')
    if chosen_idx is None:
        print(f"{base}: no chosen_idx")
        continue
    overlay_src = SRC_VIS_DIR / f"{base}_overlay_{chosen_idx}.png"
    chosen_dst = SRC_VIS_DIR / f"{base}_chosen_overlay.png"
    if overlay_src.exists():
        with open(overlay_src, 'rb') as sf, open(chosen_dst, 'wb') as df:
            df.write(sf.read())
        print(f"{base}: copied overlay_{chosen_idx} -> chosen_overlay")
    else:
        print(f"{base}: overlay_{chosen_idx}.png not found")
