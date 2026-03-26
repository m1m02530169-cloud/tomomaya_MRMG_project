#pipeline.py
import os
import numpy as np
import time
import tensorflow as tf
# TensorFlowがGPUを使うよう明示
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        tf.config.experimental.set_memory_growth(gpus[0], True)
    except RuntimeError as e:
        print(e)


from sklearn.neighbors import LocalOutlierFactor

from data_load import load_train_data, load_seijou_data, load_ijou_data
from UniNet import get_uninet_model, train_contrastive_model, extract_features
from MRMG import compute_auc, reduce_by_gravity_and_distance_batch
from utils import slack_message

CATEGORY_LAYER_MAP = {
    "visa": 152,
    "candle": 4,
    "capsules": 71,
    "cashew": 63,
    "chewinggum": 23,
    "fryum": 40,
    "macaroni1": 14,
    "macaroni2": 30,
    "pcb1": 40,
    "pcb2": 66,
    "pcb3": 44,
    "pcb4": 4,
    "pipe_fryum": 63
}

def run_mrmg_uninet_pipeline(classname, size=224, min_feats=20, reduce_step=10, epochs=30,
                             output_dir="./results", webhook_url="", model_path=None):
    slack_message(webhook_url, f"開始: {classname}")

    # データロード
    train_ds = load_train_data(classname, size)
    test_normal_ds = load_seijou_data(classname, size)
    test_anomaly_ds = load_ijou_data(classname, size)

    train_np = np.concatenate([x for x in train_ds], axis=0)
    test_normal_np = np.concatenate([x for x in test_normal_ds], axis=0)
    test_anomaly_np = np.concatenate([x for x in test_anomaly_ds], axis=0)

    #モデル読込
    if model_path is None:
        layer_index = CATEGORY_LAYER_MAP.get(classname, 152)
        model_path = f"./models/{classname}/{classname}_model_layer{layer_index}.keras"
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
    model = tf.keras.models.load_model(model_path)

    # 特徴抽出
    feat_train = extract_features(model, train_np)
    feat_test_normal = extract_features(model, test_normal_np)
    feat_test_anomaly = extract_features(model, test_anomaly_np)

    current_feats = feat_train.copy()
    lof = LocalOutlierFactor(n_neighbors=3, novelty=True, contamination=0.1)

    results = []

    while len(current_feats) > min_feats:
        #print(f"現在の特徴量数: {len(current_feats)}")
        for _ in range(reduce_step):
            if len(current_feats) <= min_feats:
                break
            current_feats = reduce_by_gravity_and_distance_batch(current_feats, num_to_remove=1)

        #current_feats = reduce_one_by_one(current_feats, num_to_remove=reduce_step) #10点ずつプロットを削除
        lof.fit(current_feats)
        start = time.time()
        scores_normal = -lof.decision_function(feat_test_normal)
        scores_anomaly = -lof.decision_function(feat_test_anomaly)
        end = time.time()

        y_true = np.concatenate([np.ones(len(scores_anomaly)), np.zeros(len(scores_normal))])
        y_score = np.concatenate([scores_anomaly, scores_normal])
        auc = compute_auc(y_true, y_score,
                          output_csv=os.path.join(output_dir, f"{classname}_lof_scores_{len(current_feats)}.csv"))
        time_per_image = (end - start) / len(y_score)

        results.append((len(current_feats), auc, time_per_image))

        if len(current_feats) <= min_feats:
            break
        print(f"AUC: {auc:.4f} at {len(current_feats)} features, time/image: {time_per_image:.4f} sec")

    best = max(results, key=lambda x: x[1])
    slack_message(webhook_url, f"{classname} 最良結果 プロット数: {best[0]}, AUC: {best[1]:.4f}, 1枚あたり推論時間: {best[2]:.6f}秒")
    print(f"{classname} AUC: {best[1]:.4f}")
    return best[1]
