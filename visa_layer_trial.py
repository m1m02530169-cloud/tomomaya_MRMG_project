import argparse
import os
import numpy as np
import time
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


def extract_features_resnet(dataset, layer_index):
    """ResNet50の特定層から特徴量を抽出"""
    base_model = ResNet50(weights="imagenet", include_top=False)
    target_layer = base_model.layers[layer_index].output
    model = Model(inputs=base_model.input, outputs=target_layer)

    feats = []
    for batch in dataset:
        feat = model(batch, training=False).numpy()
        feats.append(tf.reduce_mean(feat, axis=(1, 2)).numpy())  # 平均プーリングで次元圧縮
    K.clear_session()
    return np.concatenate(feats, axis=0)


def run_trial(classname, layer_index, output_dir, save_model = None):
    size = 224
    train_ds = load_train_data(classname, size)
    test_normal_ds = load_seijou_data(classname, size)
    test_anomaly_ds = load_ijou_data(classname, size)

    feat_train = extract_features_resnet(train_ds, layer_index)
    feat_test_normal = extract_features_resnet(test_normal_ds, layer_index)
    feat_test_anomaly = extract_features_resnet(test_anomaly_ds, layer_index)

    lof = LocalOutlierFactor(n_neighbors=3, novelty=True, contamination=0.1)

    reduce_step = 10
    target_num = 20
    csv_log_path = os.path.join(output_dir, f"{classname}_layer{layer_index}_scores.csv")
    if os.path.exists(csv_log_path):
        os.remove(csv_log_path)

    current_feats = feat_train.copy()
    results = []

    while len(current_feats) > target_num:
        current_feats = reduce_one_by_one(current_feats, num_to_remove=reduce_step)
        lof.fit(current_feats)

        start_time = time.time()
        scores_normal = -lof.decision_function(feat_test_normal)
        scores_anomaly = -lof.decision_function(feat_test_anomaly)
        end_time = time.time()

        y_true = np.concatenate([np.ones(len(scores_anomaly)), np.zeros(len(scores_normal))])
        y_score = np.concatenate([scores_anomaly, scores_normal])
        auc, acc_norm, acc_anom = compute_and_log_metrics(
            y_true, y_score, len(current_feats), end_time - start_time, csv_log_path
        )
        results.append((len(current_feats), auc))

        if len(current_feats) <= target_num:
            break

    best_auc = max(results, key=lambda x: x[1])[1]
    # ✅ モデル保存
    if save_model is not None:
        os.makedirs(os.path.dirname(save_model), exist_ok=True)
        model.save(save_model)
        print(f"💾 Model saved to: {save_model}")
    
    K.clear_session()
    return best_auc


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--classname', required=True)
    parser.add_argument('--layer_index', type=int, required=True)
    parser.add_argument('--output_dir', default='./results')
    parser.add_argument('--save_model', default=None)
    args = parser.parse_args()
    # 保存パスを組み立てる（指定がなければ自動で）
    if args.save_model is None:
        model_dir = os.path.join("models", args.classname)
        os.makedirs(model_dir, exist_ok=True)
        save_model = os.path.join(model_dir, f"{args.classname}_model_layer{args.layer_index}.keras")
    else:
        save_model = args.save_model
    
    auc = run_trial(args.classname, args.layer_index, args.output_dir, save_model)
    print(f"AUC: {auc}")
