#!/usr/bin/env python3
"""
高優先度の前処理手法を個別・組合せで試験
各パイプラインのAUC改善を段階的に測定
"""

import os
import sys
import json
import cv2
import numpy as np
import requests
from datetime import datetime
from collections import OrderedDict

import torch
import tensorflow as tf
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.models import Model
from tensorflow.keras import backend as K
from sklearn.neighbors import LocalOutlierFactor

from segment_anything import sam_model_registry, SamPredictor
from data_load import load_train_data, load_seijou_data, load_ijou_data
from MRMG import compute_and_log_metrics, reduce_one_by_one

# ========================================
# Configuration
# ========================================
SLACK_WEBHOOK_URL = "https://hooks.slack.com/services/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"
OUTPUT_BASE_DIR = "./results_preprocessing"
os.makedirs(OUTPUT_BASE_DIR, exist_ok=True)

# SAM Setup
device = "cuda" if torch.cuda.is_available() else "cpu"
sam_checkpoint = os.environ.get("SAM_CHECKPOINT", "./sam_vit_b_01ec64.pth")
if os.path.exists(sam_checkpoint):
    sam = sam_model_registry["vit_b"](checkpoint=sam_checkpoint).to(device)
    sam_predictor = SamPredictor(sam)
else:
    sam = None
    sam_predictor = None
    print(f"Warning: SAM checkpoint not found at {sam_checkpoint}. SAM-based preprocessing will be skipped.\nSet SAM_CHECKPOINT env var or place checkpoint file to enable SAM.")

# ========================================
# 前処理パイプライン定義
# ========================================

def normalize_image(img):
    """基本的な画像正規化（チャンネル毎の平均・分散正規化）"""
    # ImageNet 平均・分散
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    
    if img.max() > 1.0:
        img = img / 255.0
    
    img_normalized = (img - mean) / std
    return img_normalized

def apply_clahe(img_bgr):
    """CLAHE によるコントラスト強調"""
    if img_bgr.max() <= 1.0:
        img_bgr = (img_bgr * 255).astype(np.uint8)
    else:
        img_bgr = img_bgr.astype(np.uint8)
    
    # LAB色空間に変換してL成分にCLAHEを適用
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_clahe = clahe.apply(l)
    
    lab_clahe = cv2.merge([l_clahe, a, b])
    img_clahe = cv2.cvtColor(lab_clahe, cv2.COLOR_LAB2BGR)
    
    return img_clahe.astype(np.float32) / 255.0

def augment_data(img_rgb):
    """データ拡張（訓練時のみ）"""
    # ランダム回転（-10～10度）
    angle = np.random.uniform(-10, 10)
    h, w = img_rgb.shape[:2]
    M = cv2.getRotationMatrix2D((w/2, h/2), angle, 1.0)
    img_aug = cv2.warpAffine(img_rgb, M, (w, h), borderMode=cv2.BORDER_REFLECT)
    
    # ランダムフリップ
    if np.random.rand() > 0.5:
        img_aug = cv2.flip(img_aug, 1)
    
    # ランダムクロップ＆リサイズ
    crop_size = int(h * 0.8)
    y1 = np.random.randint(0, h - crop_size)
    x1 = np.random.randint(0, w - crop_size)
    img_aug = img_aug[y1:y1+crop_size, x1:x1+crop_size, :]
    img_aug = cv2.resize(img_aug, (w, h))
    
    # ランダムノイズ追加
    noise = np.random.normal(0, 0.02, img_aug.shape)
    img_aug = np.clip(img_aug + noise, 0, 1)
    
    return img_aug

# Tunable parameters for SAM mask scoring
SAM_CONFIG = {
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
    "debug_output_dir": "./sam_debug_output",
}


def _compute_mask_metrics(img_bgr, mask, bbox):
    h, w = img_bgr.shape[:2]
    area = mask.sum()
    area_ratio = float(area) / (h * w)

    # centroid distance (normalized by bbox diagonal)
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
        if diag == 0:
            centroid_dist_norm = 1.0
        else:
            centroid_dist_norm = min(np.hypot(cx - bx_c, cy - by_c) / diag, 1.0)

    # edge density ratio via Canny
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 100, 200) > 0

    in_edges = edges[mask]
    out_edges = edges[~mask]
    in_area = max(mask.sum(), 1)
    out_area = max((~mask).sum(), 1)
    in_edge_density = float(in_edges.sum()) / in_area
    out_edge_density = float(out_edges.sum()) / out_area
    edge_ratio = (in_edge_density + 1e-8) / (out_edge_density + 1e-8)

    # contrast (mean brightness difference)
    mean_in = float(gray[mask].mean()) if mask.any() else 0.0
    mean_out = float(gray[~mask].mean()) if (~mask).any() else 0.0
    contrast = abs(mean_in - mean_out)

    return {
        "area_ratio": area_ratio,
        "centroid_dist_norm": centroid_dist_norm,
        "edge_ratio": edge_ratio,
        "contrast": contrast,
    }


def _normalize_scores(metrics_list, scores):
    # normalize SAM scores to 0..1 (min-max)
    s = np.array(scores, dtype=float)
    if s.max() - s.min() < 1e-6:
        sam_norm = np.ones_like(s)
    else:
        sam_norm = (s - s.min()) / (s.max() - s.min())

    area_scores = []
    centroid_scores = []
    edge_scores = []
    contrast_scores = []

    ideal_area = SAM_CONFIG["ideal_area"]
    for m in metrics_list:
        ar = m["area_ratio"]
        # area score: closer to ideal_area is better
        area_score = max(0.0, 1.0 - abs(ar - ideal_area) / (SAM_CONFIG["max_area"] - SAM_CONFIG["min_area"]))
        area_scores.append(area_score)

        centroid_scores.append(1.0 - m["centroid_dist_norm"])  # high is good

        # edge score: sigmoid around 1.0
        er = m["edge_ratio"]
        edge_scores.append(1.0 / (1.0 + np.exp(-3.0 * (er - 1.0))))

        # contrast score: normalize with simple clamp
        contrast_scores.append(min(max((m["contrast"] - 5.0) / 50.0, 0.0), 1.0))

    # stack
    return {
        "sam": sam_norm.tolist(),
        "area": area_scores,
        "centroid": centroid_scores,
        "edge": edge_scores,
        "contrast": contrast_scores,
    }


def apply_sam_foreground(img_bgr, classname, debug=False):
    """SAMを使用した背景マスキング（スコアリングによる最適マスク選択）

    If debug=True, the function returns a tuple (img_fg, debug_record) where debug_record contains
    the chosen mask index, scores, and per-candidate metrics. Otherwise returns only img_fg.
    """
    h, w = img_bgr.shape[:2]

    # 簡単なbbox推定（中央70%）
    scale = 0.70
    box_w = int(w * scale)
    box_h = int(h * scale)
    x1 = (w - box_w) // 2
    y1 = (h - box_h) // 2
    x2 = x1 + box_w
    y2 = y1 + box_h
    bbox = np.array([x1, y1, x2, y2], dtype=np.float32)

    # If SAM is not available, skip and return original (with debug record if requested)
    if sam_predictor is None:
        print("Warning: SAM predictor not initialized; skipping SAM foreground extraction.")
        if debug:
            debug_record = {"chosen_idx": None, "chosen_score": None, "note": "sam_missing"}
            return img_bgr.astype(np.float32), debug_record
        return img_bgr.astype(np.float32)

    # RGB変換
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    sam_predictor.set_image(img_rgb)

    # SAM推論（複数マスク候補を返す）
    masks, scores, _ = sam_predictor.predict(
        box=bbox[None, :],
        point_coords=None,
        point_labels=None,
        multimask_output=True,
    )

    # compute metrics for each mask and its inverted counterpart
    candidates = []  # list of dicts
    metrics_list = []
    for idx, mask in enumerate(masks):
        mask_bool = mask.astype(bool)
        metrics = _compute_mask_metrics(img_bgr, mask_bool, bbox)
        metrics_list.append(metrics)

    # normalize sub-scores
    norms = _normalize_scores(metrics_list, scores)

    # combine scores and evaluate inverted masks as well
    combined = []
    for idx, metrics in enumerate(metrics_list):
        comp = {
            "idx": idx,
            "mask": masks[idx].astype(bool),
            "sam_score": float(norms["sam"][idx]),
            "area_score": float(norms["area"][idx]),
            "centroid_score": float(norms["centroid"][idx]),
            "edge_score": float(norms["edge"][idx]),
            "contrast_score": float(norms["contrast"][idx]),
        }
        weights = SAM_CONFIG["weights"]
        comp_score = (
            weights["sam"] * comp["sam_score"] +
            weights["area"] * comp["area_score"] +
            weights["centroid"] * comp["centroid_score"] +
            weights["edge"] * comp["edge_score"] +
            weights["contrast"] * comp["contrast_score"]
        )
        comp["combined_score"] = float(comp_score)
        candidates.append(comp)

        # inverted mask metrics
        inv_mask = ~masks[idx].astype(bool)
        inv_metrics = _compute_mask_metrics(img_bgr, inv_mask, bbox)
        inv_norms = _normalize_scores([inv_metrics], [scores[idx]])
        inv_comp = {
            "idx": idx,
            "mask": inv_mask,
            "sam_score": float(inv_norms["sam"][0]),
            "area_score": float(inv_norms["area"][0]),
            "centroid_score": float(inv_norms["centroid"][0]),
            "edge_score": float(inv_norms["edge"][0]),
            "contrast_score": float(inv_norms["contrast"][0]),
        }
        inv_comp_score = (
            weights["sam"] * inv_comp["sam_score"] +
            weights["area"] * inv_comp["area_score"] +
            weights["centroid"] * inv_comp["centroid_score"] +
            weights["edge"] * inv_comp["edge_score"] +
            weights["contrast"] * inv_comp["contrast_score"]
        )
        inv_comp["combined_score"] = float(inv_comp_score)
        candidates.append(inv_comp)

    # choose best
    candidates_sorted = sorted(candidates, key=lambda x: x["combined_score"], reverse=True)

    if len(candidates_sorted) == 0:
        if debug:
            return img_bgr.astype(np.float32), None
        return img_bgr.astype(np.float32)

    best = candidates_sorted[0]
    second = candidates_sorted[1] if len(candidates_sorted) > 1 else {"combined_score": 0.0}

    chosen_mask = best["mask"]
    chosen_score = best["combined_score"]
    other_score = second["combined_score"]

    # decision threshold
    if chosen_score < SAM_CONFIG["min_confidence"] or (chosen_score - other_score) < SAM_CONFIG["score_margin"]:
        # fallback: no masking
        print(f"  [Info] No confident SAM mask selected (score={chosen_score:.3f}, delta={chosen_score-other_score:.3f}). Using original image.")
        if debug:
            debug_record = {
                "h": int(h), "w": int(w), "bbox": bbox.tolist(),
                "chosen_score": chosen_score,
                "chosen_idx": None,
                "chosen_is_inverted": False,
                "candidates": [ {k: v for k, v in c.items() if k != "mask"} for c in candidates_sorted ]
            }
            return img_bgr.astype(np.float32), debug_record
        return img_bgr.astype(np.float32)

    # apply mask
    img_fg = (img_bgr * chosen_mask[..., None]).astype(np.float32)

    # optional: save debug info for inspection
    debug_record = None
    if SAM_CONFIG.get("debug_output_dir"):
        os.makedirs(SAM_CONFIG["debug_output_dir"], exist_ok=True)
        debug_record = {
            "h": int(h), "w": int(w), "bbox": bbox.tolist(),
            "chosen_score": chosen_score,
            "chosen_idx": int(best["idx"]),
            "chosen_is_inverted": bool(~masks[best["idx"]].astype(bool).any() and best["mask"].sum()==0),
            "candidates": [
                {k: v for k, v in c.items() if k != "mask"} for c in candidates_sorted
            ]
        }
        # write small JSON file (timestamp)
        ts = datetime.now().strftime('%Y%m%d_%H%M%S')
        debug_path = os.path.join(SAM_CONFIG["debug_output_dir"], f"sam_debug_{ts}.json")
        with open(debug_path, 'w') as f:
            json.dump(debug_record, f, indent=2)

    if debug:
        return img_fg, debug_record
    return img_fg

# ========================================
# データセット前処理
# ========================================

def preprocess_dataset_batch(tf_dataset, classname, size, preprocessing_fn=None, is_train=False):
    """データセットに対して前処理を適用"""
    result_images = []
    
    for batch in tf_dataset:
        batch_np = batch.numpy()
        for img in batch_np:
            # BGR に変換
            img_bgr = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
            
            # 前処理パイプラインを適用
            if preprocessing_fn is not None:
                img_bgr = preprocessing_fn(img_bgr, classname, is_train)
            
            # リサイズ
            img_bgr = cv2.resize(img_bgr, (size, size))
            
            # RGB に戻して正規化
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            img_rgb = img_rgb.astype(np.float32) / 255.0
            
            result_images.append(img_rgb)
    
    return np.array(result_images)

# ========================================
# 特徴抽出
# ========================================

def extract_features_numpy(images, feature_model):
    """ResNetから特徴を抽出"""
    feats = []
    batch_size = 16
    for i in range(0, len(images), batch_size):
        batch = images[i:i+batch_size]
        feat = feature_model(batch, training=False).numpy()
        feats.append(tf.reduce_mean(feat, axis=(1, 2)).numpy())
    return np.concatenate(feats, axis=0)

# ========================================
# AUC計算
# ========================================

def compute_auc(classname, layer_index, feat_train, feat_test_normal, feat_test_anomaly, 
                output_dir):
    """LOFベースのAUC計算"""
    lof = LocalOutlierFactor(n_neighbors=3, novelty=True, contamination=0.1)
    
    reduce_step = 10
    target_num = 20
    
    current_feats = feat_train.copy()
    best_auc = 0.0
    
    while len(current_feats) > target_num:
        current_feats = reduce_one_by_one(current_feats, num_to_remove=reduce_step)
        lof.fit(current_feats)
        
        scores_normal = -lof.decision_function(feat_test_normal)
        scores_anomaly = -lof.decision_function(feat_test_anomaly)
        
        y_true = np.concatenate([np.ones(len(scores_anomaly)), np.zeros(len(scores_normal))])
        y_score = np.concatenate([scores_anomaly, scores_normal])
        
        auc, _, _ = compute_and_log_metrics(y_true, y_score, len(current_feats), 0, "")
        best_auc = max(best_auc, auc)
        
        if len(current_feats) <= target_num:
            break
    
    return best_auc

# ========================================
# 前処理パイプライン
# ========================================

PREPROCESSING_PIPELINES = OrderedDict([
    ("baseline", None),  # 何もしない
    ("normalize", lambda img, cls, is_train: normalize_image(img.astype(np.float32) / 255.0) * 255),
    ("clahe", lambda img, cls, is_train: apply_clahe(img)),
    ("augment", lambda img, cls, is_train: (augment_data(img.astype(np.float32) / 255.0) * 255 if is_train else img)),
    ("sam", lambda img, cls, is_train: apply_sam_foreground(img, cls)),
])

# ========================================
# 実験実行
# ========================================

def run_preprocessing_experiment(classname, layer_index, pipeline_name, pipeline_fn):
    """単一のパイプラインを試験"""
    print(f"\n{'='*60}")
    print(f"Experiment: {classname} / Layer {layer_index} / Pipeline: {pipeline_name}")
    print(f"{'='*60}")
    
    size = 224
    output_dir = os.path.join(OUTPUT_BASE_DIR, pipeline_name)
    os.makedirs(output_dir, exist_ok=True)
    
    try:
        # ResNet50ビルド
        base_model = ResNet50(weights="imagenet", include_top=False)
        target_layer_output = base_model.layers[layer_index].output
        feature_model = Model(inputs=base_model.input, outputs=target_layer_output)
        
        # データロード
        train_ds = load_train_data(classname, size)
        test_normal_ds = load_seijou_data(classname, size)
        test_anomaly_ds = load_ijou_data(classname, size)
        
        # 前処理を適用
        if pipeline_fn is not None:
            print(f"Applying preprocessing: {pipeline_name}")
            train_imgs = preprocess_dataset_batch(train_ds, classname, size, pipeline_fn, is_train=True)
            normal_imgs = preprocess_dataset_batch(test_normal_ds, classname, size, pipeline_fn, is_train=False)
            anomaly_imgs = preprocess_dataset_batch(test_anomaly_ds, classname, size, pipeline_fn, is_train=False)
        else:
            print("No preprocessing (baseline)")
            train_imgs = preprocess_dataset_batch(train_ds, classname, size, None)
            normal_imgs = preprocess_dataset_batch(test_normal_ds, classname, size, None)
            anomaly_imgs = preprocess_dataset_batch(test_anomaly_ds, classname, size, None)
        
        # 特徴抽出
        feat_train = extract_features_numpy(train_imgs, feature_model)
        feat_test_normal = extract_features_numpy(normal_imgs, feature_model)
        feat_test_anomaly = extract_features_numpy(anomaly_imgs, feature_model)
        
        # AUC計算
        auc = compute_auc(classname, layer_index, feat_train, feat_test_normal, 
                         feat_test_anomaly, output_dir)
        
        print(f"✅ AUC: {auc:.4f}")
        K.clear_session()
        
        return auc
    
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        K.clear_session()
        return None

def run_combined_experiment(classname, layer_index, pipelines_to_combine):
    """複数のパイプラインを組み合わせて試験"""
    print(f"\n{'='*60}")
    print(f"Combined Experiment: {classname} / Layer {layer_index}")
    print(f"Pipelines: {' + '.join(pipelines_to_combine)}")
    print(f"{'='*60}")
    
    size = 224
    output_dir = os.path.join(OUTPUT_BASE_DIR, "_".join(pipelines_to_combine))
    os.makedirs(output_dir, exist_ok=True)
    
    try:
        # ResNet50ビルド
        base_model = ResNet50(weights="imagenet", include_top=False)
        target_layer_output = base_model.layers[layer_index].output
        feature_model = Model(inputs=base_model.input, outputs=target_layer_output)
        
        # データロード
        train_ds = load_train_data(classname, size)
        test_normal_ds = load_seijou_data(classname, size)
        test_anomaly_ds = load_ijou_data(classname, size)
        
        # 複数のパイプラインを順序立てて適用
        def combined_pipeline(img, cls, is_train):
            for pipeline_name in pipelines_to_combine:
                if pipeline_name == "baseline":
                    continue
                pipeline_fn = PREPROCESSING_PIPELINES[pipeline_name]
                img = pipeline_fn(img, cls, is_train)
            return img
        
        print(f"Applying combined preprocessing...")
        train_imgs = preprocess_dataset_batch(train_ds, classname, size, combined_pipeline, is_train=True)
        normal_imgs = preprocess_dataset_batch(test_normal_ds, classname, size, combined_pipeline, is_train=False)
        anomaly_imgs = preprocess_dataset_batch(test_anomaly_ds, classname, size, combined_pipeline, is_train=False)
        
        # 特徴抽出
        feat_train = extract_features_numpy(train_imgs, feature_model)
        feat_test_normal = extract_features_numpy(normal_imgs, feature_model)
        feat_test_anomaly = extract_features_numpy(anomaly_imgs, feature_model)
        
        # AUC計算
        auc = compute_auc(classname, layer_index, feat_train, feat_test_normal,
                         feat_test_anomaly, output_dir)
        
        print(f"✅ AUC: {auc:.4f}")
        K.clear_session()
        
        return auc
    
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        K.clear_session()
        return None

# ========================================
# Slack通知
# ========================================

def send_to_slack(results_dict):
    """AUC比較結果をSlackに送信"""
    try:
        message = "🔬 *前処理実験結果*\n\n"
        
        for exp_name, results in results_dict.items():
            message += f"*{exp_name}*\n"
            for classname, auc in sorted(results.items()):
                if auc is not None:
                    message += f"  • {classname}: AUC = {auc:.4f}\n"
                else:
                    message += f"  • {classname}: ❌ Failed\n"
            message += "\n"
        
        payload = {"text": message}
        response = requests.post(SLACK_WEBHOOK_URL, json=payload, timeout=10)
        
        if response.status_code == 200:
            print("✅ Slack に結果を送信しました")
        else:
            print(f"⚠️  Slack送信エラー: {response.status_code}")
    
    except Exception as e:
        print(f"❌ Slack送信失敗: {str(e)}")

# ========================================
# Main
# ========================================

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--classes", nargs="+", default=["candle", "capsules"])
    parser.add_argument("--layer", type=int, default=50)
    parser.add_argument("--phase", choices=["individual", "combined", "all"], default="individual")
    
    args = parser.parse_args()
    
    results = OrderedDict()
    
    if args.phase in ["individual", "all"]:
        print("\n" + "="*60)
        print("PHASE 1: Individual Pipeline Testing")
        print("="*60)
        
        for pipeline_name in PREPROCESSING_PIPELINES.keys():
            results[pipeline_name] = {}
            for classname in args.classes:
                auc = run_preprocessing_experiment(classname, args.layer, pipeline_name, 
                                                  PREPROCESSING_PIPELINES[pipeline_name])
                results[pipeline_name][classname] = auc
    
    if args.phase in ["combined", "all"]:
        print("\n" + "="*60)
        print("PHASE 2: Combined Pipeline Testing")
        print("="*60)
        
        # 段階的な組み合わせ
        combined_configs = [
            ["normalize", "clahe"],
            ["normalize", "clahe", "augment"],
            ["normalize", "clahe", "sam"],
            ["normalize", "clahe", "augment", "sam"],
        ]
        
        for config in combined_configs:
            config_name = "+".join(config)
            results[config_name] = {}
            for classname in args.classes:
                auc = run_combined_experiment(classname, args.layer, config)
                results[config_name][classname] = auc
    
    # 結果保存
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    result_file = os.path.join(OUTPUT_BASE_DIR, f"results_{timestamp}.json")
    with open(result_file, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n✅ 結果を保存: {result_file}")
    
    # Slack通知
    send_to_slack(results)
