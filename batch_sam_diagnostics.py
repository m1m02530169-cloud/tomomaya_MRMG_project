#!/usr/bin/env python3
"""
Run SAM diagnostics across classes/images, aggregate selection stats, and support quick parameter tuning.
"""
import os
import argparse
import json
import random
import csv
from glob import glob
from collections import defaultdict

from preprocessing_experiments import apply_sam_foreground, SAM_CONFIG
import cv2

DEFAULT_IMG_SUBPATH = "train/normal/pict"


def find_images_for_class(classname, max_images=10, mode="first"):
    base = os.path.join("/home/tomomaya/visa/visa_dataset", classname, DEFAULT_IMG_SUBPATH)
    if not os.path.isdir(base):
        print(f"Warning: path not found: {base}")
        return []
    imgs = sorted(glob(os.path.join(base, "*.JPG"))) + sorted(glob(os.path.join(base, "*.jpg")))
    if not imgs:
        return []
    if mode == "random":
        random.shuffle(imgs)
    return imgs[:max_images]


def run_diagnostics(classes, per_class=5, mode="first", outdir="./sam_batch_results"):
    os.makedirs(outdir, exist_ok=True)
    # Write SAM debug JSONs into the same output directory to avoid permission problems
    # (overrides SAM_CONFIG['debug_output_dir'] which may point to a protected path)
    SAM_CONFIG['debug_output_dir'] = outdir

    summary = {}
    csv_path = os.path.join(outdir, "summary.csv")
    rows = []

    for cls in classes:
        imgs = find_images_for_class(cls, per_class, mode)
        if not imgs:
            print(f"No images found for class: {cls}")
            continue

        class_stats = defaultdict(int)
        class_scores = []
        chosen_indices = defaultdict(int)

        for img_path in imgs:
            img_bgr = cv2.imread(img_path)
            if img_bgr is None:
                print(f"Failed to read: {img_path}")
                continue

            # run apply_sam_foreground with debug to get debug record
            _, debug = apply_sam_foreground(img_bgr, cls, debug=True)
            # Save per-image debug
            base = os.path.splitext(os.path.basename(img_path))[0]
            dbg_path = os.path.join(outdir, f"{cls}_{base}_samdebug.json")
            with open(dbg_path, 'w') as f:
                json.dump(debug, f, indent=2)

            if debug is None or debug.get("chosen_idx") is None:
                class_stats["skipped"] += 1
                rows.append([cls, base, "skipped", None, None])
                continue

            class_stats["selected"] += 1
            chosen_idx = debug["chosen_idx"]
            chosen_indices[chosen_idx] += 1
            chosen_score = debug["chosen_score"]
            class_scores.append(chosen_score)

            rows.append([cls, base, "selected", chosen_idx, chosen_score])

        # aggregate
        total = sum(class_stats.values())
        avg_score = sum(class_scores) / len(class_scores) if class_scores else 0.0
        summary[cls] = {
            "total": total,
            "selected": class_stats["selected"],
            "skipped": class_stats["skipped"],
            "avg_score": avg_score,
            "chosen_distribution": dict(chosen_indices),
        }

    # write CSV
    with open(csv_path, 'w', newline='') as cf:
        writer = csv.writer(cf)
        writer.writerow(["class", "image", "status", "chosen_idx", "chosen_score"])
        writer.writerows(rows)

    # write JSON
    with open(os.path.join(outdir, 'summary.json'), 'w') as jf:
        json.dump(summary, jf, indent=2)

    print(f"Done. Results: {os.path.abspath(outdir)}")
    for cls, info in summary.items():
        print(f"{cls}: total={info['total']} selected={info['selected']} skipped={info['skipped']} avg_score={info['avg_score']:.3f}")

    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--classes', nargs='+', default=['candle', 'capsules', 'cashew'])
    parser.add_argument('--per-class', type=int, default=5)
    parser.add_argument('--mode', choices=['first', 'random'], default='first')
    parser.add_argument('--outdir', default='./sam_batch_results')
    parser.add_argument('--min-confidence', type=float, default=None)
    parser.add_argument('--score-margin', type=float, default=None)
    parser.add_argument('--weights-json', type=str, default=None, help='Path to JSON with weights {sam,area,centroid,edge,contrast}')

    args = parser.parse_args()

    # apply optional overrides
    if args.min_confidence is not None:
        SAM_CONFIG['min_confidence'] = args.min_confidence
    if args.score_margin is not None:
        SAM_CONFIG['score_margin'] = args.score_margin
    if args.weights_json is not None:
        with open(args.weights_json) as wf:
            w = json.load(wf)
            SAM_CONFIG['weights'].update(w)

    run_diagnostics(args.classes, args.per_class, args.mode, args.outdir)
