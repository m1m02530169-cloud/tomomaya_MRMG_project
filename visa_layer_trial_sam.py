# visa_layer_trial_sam.py (SAM 前処理統合版)
# 指定レイヤーまでの特徴抽出を行い、LOFで異常検知を実施 + SAM 前景抽出

import argparse
import os
import numpy as np
import time
import cv2
import torch
import tensorflow as tf
from tensorflow.keras import backend as K
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.models import Model
from sklearn.neighbors import LocalOutlierFactor

from MRMG import (
    compute_and_log_metrics,
    reduce_one_by_one,
)
from data_load import load_train_data, load_seijou_data, load_ijou_data

# ============
# SAM 初期化
# ============
from segment_anything import sam_model_registry, SamPredictor

device = "cuda" if torch.cuda.is_available() else "cpu"
sam_checkpoint = os.environ.get("SAM_CHECKPOINT", "./sam_vit_b_01ec64.pth")
if os.path.exists(sam_checkpoint):
    sam = sam_model_registry["vit_b"](checkpoint=sam_checkpoint).to(device)
    sam_predictor = SamPredictor(sam)
else:
    sam = None
    sam_predictor = None
    print(f"Warning: SAM checkpoint not found at {sam_checkpoint}. SAM-based preprocessing will be skipped.\nSet SAM_CHECKPOINT env var or place checkpoint file to enable SAM.")


# ======================================
#  VisA クラスごとの最適プロンプト生成
# ======================================
def get_via_prompt(h, w, classname):
    simple = ["pcb1", "pcb2", "pcb3", "pcb4", "capsules"]
    complex_shape = ["candle", "macaroni1", "macaroni2", "chewinggum", "cashew"]
    small_obj = ["screw", "pill", "fryum", "pipe_fryum"]

    if classname in simple:
        bbox = [int(w*0.1), int(h*0.1), int(w*0.9), int(h*0.9)]
        pos = [(w*0.5, h*0.5)]
        neg = [(w*0.05, h*0.05), (w*0.95, h*0.95)]

    elif classname in complex_shape:
        bbox = [int(w*0.15), int(h*0.15), int(w*0.85), int(h*0.85)]
        pos = [
            (w*0.5, h*0.5),
            (w*0.4, h*0.3), (w*0.6, h*0.3),
            (w*0.4, h*0.7), (w*0.6, h*0.7),
        ]
        neg = [(w*0.02, h*0.02), (w*0.98, h*0.98)]

    elif classname in small_obj:
        bbox = [int(w*0.25), int(h*0.25), int(w*0.75), int(h*0.75)]
        pos = [(w*0.5, h*0.5)]
        neg = [(w*0.1, h*0.1), (w*0.9, h*0.9)]

    else:
        bbox = [int(w*0.1), int(h*0.1), int(w*0.9), int(h*0.9)]
        pos = [(w*0.5, h*0.5)]
        neg = [(w*0.05, h*0.05), (w*0.95, h*0.95)]

    points = np.array(pos + neg).astype(np.int32)
    labels = np.array([1]*len(pos) + [0]*len(neg))
    return points, labels, bbox

def get_default_bbox_for_class(classname, w, h):
    """
    VisA の各クラスに対して適切な初期 bbox を返す。
    まずは全クラス共通の '中央70%領域' を使用。
    後でクラス別最適化をここに追加可能。
    """

    # 中央70%領域
    scale = 0.70
    box_w = int(w * scale)
    box_h = int(h * scale)

    x1 = (w - box_w) // 2
    y1 = (h - box_h) // 2
    x2 = x1 + box_w
    y2 = y1 + box_h

    return x1, y1, x2, y2


# ======================================
# SAM 前景抽出（スコアリング選択）
# ======================================
SAM_CONFIG_LOCAL = {
    "ideal_area": 0.15,
    "min_area": 0.03,
    "max_area": 0.50,
    "min_confidence": 0.45,
    "score_margin": 0.05,
    "weights": {
        "sam": 0.40,
        "area": 0.20,
        "centroid": 0.15,
        "edge": 0.15,
        "contrast": 0.10,
    },
}


def _compute_mask_metrics_local(img_bgr, mask, bbox):
    h, w = img_bgr.shape[:2]
    area = mask.sum()
    area_ratio = float(area) / (h * w)

    ys, xs = np.where(mask)
    if len(xs) == 0:
        centroid_dist_norm = 1.0
    else:
        cx = xs.mean()
        cy = ys.mean()
        bx1, by1, bx2, by2 = bbox
        bx_c = (bx1 + bx2) / 2.0
        by_c = (by1 + by2) / 2.0
        diag = np.hypot(bx2 - bx1, by2 - by1)
        centroid_dist_norm = min(np.hypot(cx - bx_c, cy - by_c) / (diag if diag>0 else 1.0), 1.0)

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 100, 200) > 0
    in_edges = edges[mask]
    out_edges = edges[~mask]
    in_area = max(mask.sum(), 1)
    out_area = max((~mask).sum(), 1)
    in_edge_density = float(in_edges.sum()) / in_area
    out_edge_density = float(out_edges.sum()) / out_area
    edge_ratio = (in_edge_density + 1e-8) / (out_edge_density + 1e-8)

    mean_in = float(gray[mask].mean()) if mask.any() else 0.0
    mean_out = float(gray[~mask].mean()) if (~mask).any() else 0.0
    contrast = abs(mean_in - mean_out)

    return {"area_ratio": area_ratio, "centroid_dist_norm": centroid_dist_norm, "edge_ratio": edge_ratio, "contrast": contrast}


def _normalize_scores_local(metrics_list, scores):
    s = np.array(scores, dtype=float)
    if s.max() - s.min() < 1e-6:
        sam_norm = np.ones_like(s)
    else:
        sam_norm = (s - s.min()) / (s.max() - s.min())

    area_scores = []
    centroid_scores = []
    edge_scores = []
    contrast_scores = []
    ideal_area = SAM_CONFIG_LOCAL["ideal_area"]
    for m in metrics_list:
        ar = m["area_ratio"]
        area_score = max(0.0, 1.0 - abs(ar - ideal_area) / (SAM_CONFIG_LOCAL["max_area"] - SAM_CONFIG_LOCAL["min_area"]))
        area_scores.append(area_score)
        centroid_scores.append(1.0 - m["centroid_dist_norm"])
        er = m["edge_ratio"]
        edge_scores.append(1.0 / (1.0 + np.exp(-3.0 * (er - 1.0))))
        contrast_scores.append(min(max((m["contrast"] - 5.0) / 50.0, 0.0), 1.0))

    return {"sam": sam_norm.tolist(), "area": area_scores, "centroid": centroid_scores, "edge": edge_scores, "contrast": contrast_scores}


def apply_sam_foreground(img_bgr, classname):
    h, w = img_bgr.shape[:2]
    
    # 1. クラスごとのプロンプト（点とボックス）を取得
    points, labels, bbox = get_via_prompt(h, w, classname)
    box_np = np.array([bbox], dtype=np.float32)

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    sam_predictor.set_image(img_rgb)
    
    # 2. 点(point_coords)とラベル(point_labels)を予測に含める
    masks, scores, _ = sam_predictor.predict(
        box=box_np, 
        point_coords=points, 
        point_labels=labels, 
        multimask_output=True
    )

    metrics_list = []
    for mask in masks:
        metrics = _compute_mask_metrics_local(img_bgr, mask.astype(bool), bbox)
        metrics_list.append(metrics)

    norms = _normalize_scores_local(metrics_list, scores)

    candidates = []
    weights = SAM_CONFIG_LOCAL["weights"]
    for idx, m in enumerate(metrics_list):
        comp = {
            "idx": idx,
            "mask": masks[idx].astype(bool),
            "sam_score": float(norms["sam"][idx]),
            "area_score": float(norms["area"][idx]),
            "centroid_score": float(norms["centroid"][idx]),
            "edge_score": float(norms["edge"][idx]),
            "contrast_score": float(norms["contrast"][idx]),
        }
        comp_score = (weights["sam"] * comp["sam_score"] + weights["area"] * comp["area_score"] + 
                      weights["centroid"] * comp["centroid_score"] + weights["edge"] * comp["edge_score"] + 
                      weights["contrast"] * comp["contrast_score"])
        comp["combined_score"] = float(comp_score)
        candidates.append(comp)

        # 反転マスクの候補追加ロジック（必要に応じて残す）
        inv_mask = ~masks[idx].astype(bool)
        inv_metrics = _compute_mask_metrics_local(img_bgr, inv_mask, bbox)
        inv_norm = _normalize_scores_local([inv_metrics], [scores[idx]])
        inv_comp = {"idx": idx, "mask": inv_mask, "sam_score": float(inv_norm["sam"][0]), "area_score": float(inv_norm["area"][0]), "centroid_score": float(inv_norm["centroid"][0]), "edge_score": float(inv_norm["edge"][0]), "contrast_score": float(inv_norm["contrast"][0])}
        inv_comp_score = (weights["sam"] * inv_comp["sam_score"] + weights["area"] * inv_comp["area_score"] + weights["centroid"] * inv_comp["centroid_score"] + weights["edge"] * inv_comp["edge_score"] + weights["contrast"] * inv_comp["contrast_score"])
        inv_comp["combined_score"] = float(inv_comp_score)
        candidates.append(inv_comp)

    candidates_sorted = sorted(candidates, key=lambda x: x["combined_score"], reverse=True)
    if not candidates_sorted:
        return img_bgr.astype(np.float32)

    best = candidates_sorted[0]
    second = candidates_sorted[1] if len(candidates_sorted)>1 else {"combined_score":0.0}
    chosen_mask = best["mask"]
    chosen_score = best["combined_score"]
    other_score = second["combined_score"]

    # 3. 判定基準を少し緩める (marginを 0.05 -> 0.01 に変更)
    relaxed_margin = 0.01 
    if chosen_score < SAM_CONFIG_LOCAL["min_confidence"] or (chosen_score - other_score) < relaxed_margin:
        # デバッグ用に、なぜスキップされたか詳細を出すのも手です
        # print(f"  [Info] Skipped... score={chosen_score:.3f}")
        return img_bgr.astype(np.float32)

    # 前景を切り出し
    img_fg = (img_bgr * chosen_mask[..., None]).astype(np.float32)
    return img_fg

# ======================================================
#  SAM 前処理付き Dataset を作り直す（TensorFlow → Python）
# ======================================================
def sam_preprocess_dataset(tf_dataset, classname, size):
    result_images = []

    for batch in tf_dataset:
        # batch: (N, H, W, 3)
        batch_np = batch.numpy()
        for img in batch_np:
            img_bgr = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
            img_fg = apply_sam_foreground(img_bgr, classname)

            # サイズを統一
            img_fg = cv2.resize(img_fg, (size, size))
            img_fg = cv2.cvtColor(img_fg, cv2.COLOR_BGR2RGB)
            result_images.append(img_fg.astype(np.float32) / 255.0)

    return np.array(result_images)


# ======================================================
# 特徴抽出
# ======================================================
def extract_features_numpy(images, feature_model):
    feats = []
    batch_size = 16
    for i in range(0, len(images), batch_size):
        batch = images[i:i+batch_size]
        feat = feature_model(batch, training=False).numpy()
        feats.append(tf.reduce_mean(feat, axis=(1, 2)).numpy())
    return np.concatenate(feats, axis=0)


# ======================================================
# メイン処理
# ======================================================
def run_trial(classname, layer_index, output_dir, save_model=None):
    size = 224

    # 1. ResNet50 モデル構築
    base_model = ResNet50(weights="imagenet", include_top=False)
    target_layer_output = base_model.layers[layer_index].output
    feature_model = Model(inputs=base_model.input, outputs=target_layer_output)
    print(f"Feature model built up to layer {layer_index}")

    # 2. データロード（従来の TF dataset）
    train_ds = load_train_data(classname, size)
    test_normal_ds = load_seijou_data(classname, size)
    test_anomaly_ds = load_ijou_data(classname, size)

    # 3. SAM 前処理を適用し、NumPy 画像として再構築
    print("Applying SAM foreground extraction...")
    train_imgs = sam_preprocess_dataset(train_ds, classname, size)
    normal_imgs = sam_preprocess_dataset(test_normal_ds, classname, size)
    anomaly_imgs = sam_preprocess_dataset(test_anomaly_ds, classname, size)

    # 4. 特徴抽出
    feat_train = extract_features_numpy(train_imgs, feature_model)
    feat_test_normal = extract_features_numpy(normal_imgs, feature_model)
    feat_test_anomaly = extract_features_numpy(anomaly_imgs, feature_model)

    # 5. LOF 設定
    lof = LocalOutlierFactor(n_neighbors=3, novelty=True, contamination=0.1)

    # ログ設定
    reduce_step = 10
    target_num = 20
    csv_log_path = os.path.join(output_dir, f"{classname}_layer{layer_index}_scores.csv")
    if os.path.exists(csv_log_path):
        os.remove(csv_log_path)

    current_feats = feat_train.copy()
    results = []

    # 6. 削減ループ
    while len(current_feats) > target_num:
        current_feats = reduce_one_by_one(current_feats, num_to_remove=reduce_step)
        lof.fit(current_feats)

        start = time.time()
        scores_normal = -lof.decision_function(feat_test_normal)
        scores_anomaly = -lof.decision_function(feat_test_anomaly)
        elapsed = time.time() - start

        y_true = np.concatenate([np.ones(len(scores_anomaly)), np.zeros(len(scores_normal))])
        y_score = np.concatenate([scores_anomaly, scores_normal])

        auc, acc_norm, acc_anom = compute_and_log_metrics(
            y_true, y_score, len(current_feats), elapsed, csv_log_path
        )
        results.append((len(current_feats), auc))

        if len(current_feats) <= target_num:
            break

    best_auc = max(results, key=lambda x: x[1])[1]

    # モデル保存
    if save_model is not None:
        os.makedirs(os.path.dirname(save_model), exist_ok=True)
        feature_model.save(save_model)
        print(f"Saved feature extraction model to: {save_model}")

    K.clear_session()
    return best_auc


# CLI
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--classname', required=True)
    parser.add_argument('--layer_index', type=int, required=True)
    parser.add_argument('--output_dir', default='./results')
    parser.add_argument('--save_model', default=None)
    args = parser.parse_args()

    if args.save_model is None:
        model_dir = os.path.join("models", args.classname)
        os.makedirs(model_dir, exist_ok=True)
        save_model = os.path.join(model_dir, f"{args.classname}_layer{args.layer_index}.keras")
    else:
        save_model = args.save_model

    auc = run_trial(args.classname, args.layer_index, args.output_dir, save_model)
    print(f"AUC: {auc}")
