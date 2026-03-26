# -*- coding: utf-8 -*-
import os, json, requests, traceback, gc
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import img_to_array, load_img
from tensorflow.keras.applications.resnet import ResNet50
from sklearn.neighbors import LocalOutlierFactor
from sklearn import metrics

# 設定
batch_size = 8
webhook_url = "https://hooks.slack.com/services/..."  # 必要なら差し替え

def slack_message(text):
    try:
        requests.post(url=webhook_url, data=json.dumps({"text": text}), timeout=(5,5))
    except:
        pass

# データ読み込み（tf.data.Dataset を返す）
def load_images_dataset(base_dir, class_name, subset, size=224):
    # base_dir/ class_name / subset / pict (ユーザーのディレクトリ構成に合わせる)
    path = os.path.join(base_dir, class_name, subset, "pict")
    imgs = []
    for entry in os.listdir(path):
        p = os.path.join(path, entry)
        if os.path.isfile(p):
            imgs.append(p)
        elif os.path.isdir(p):
            for f in os.listdir(p):
                pf = os.path.join(p, f)
                if os.path.isfile(pf):
                    imgs.append(pf)
    def gen():
        for p in imgs:
            im = img_to_array(load_img(p, target_size=(size, size))).astype('float32') / 255.0
            yield im
    ds = tf.data.Dataset.from_generator(gen, output_types=tf.float32, output_shapes=(size, size, 3))
    ds = ds.batch(batch_size)
    return ds, len(imgs)

# ResNet50 をベースに中間出力モデル作成（layer_idx は base_model.layers のインデックス）
def get_intermediate_model(base_model, layer_idx):
    # 出力を flatten するのではなく、後で reshape するためにそのまま出力を取る
    return Model(inputs=base_model.input, outputs=base_model.layers[layer_idx].output)

# 特徴を抽出して 2D 配列に整形
def extract_features(interm_model, dataset, n_items):
    feats = interm_model.predict(dataset, verbose=0)
    feats = feats.reshape((n_items, -1))
    return feats

# LOF 学習（novelty=True を忘れずに）
def train_lof(X_train_feats, n_neighbors=3, contamination=0.1):
    clf = LocalOutlierFactor(n_neighbors=n_neighbors, novelty=True, contamination=contamination)
    clf.fit(X_train_feats)
    return clf

# ROC/AUC 計算（0 = normal, 1 = anomaly）
def compute_auc(seijou_scores, ijou_scores):
    y_true = np.concatenate([np.zeros(len(seijou_scores)), np.ones(len(ijou_scores))])
    y_score = np.concatenate([seijou_scores, ijou_scores])
    fpr, tpr, _ = metrics.roc_curve(y_true, y_score)
    auc = metrics.auc(fpr, tpr)
    return auc, fpr, tpr

# === 実行部（例） ===
if __name__ == "__main__":
    base_dir = "/home/tomomaya/visa/visa_dataset"  # ルート
    classname = "pcb1_trim"   # 例
    size = 224
    contamination = 0.1
    n_neighbors = 3

    slack_message(f"Start {classname}")
    # データロード（train: normal / test normal / test anomaly）
    train_ds, n_train = load_images_dataset(base_dir, classname, "train/normal", size=size)  # 既存の構成に合わせて変更可
    seijou_ds, n_seijou = load_images_dataset(base_dir, classname, "test/normal", size=size)
    ijou_ds, n_ijou = load_images_dataset(base_dir, classname, "test/anomaly", size=size)

    # ベースモデル（include_top=False にして中間出力を安定取得）
    base_model = ResNet50(weights='imagenet', include_top=False, input_shape=(size,size,3))
    base_model.trainable = False

    # 層一覧を確認してからインデックスを決める（ログ用）
    for i,layer in enumerate(base_model.layers[:30]):
        print(i, layer.name)  # 必要に応じてコメントアウト

    # 目的の層インデックス範囲（例: 0..176 のうち存在する分だけ）
    max_layer = min(177, len(base_model.layers))
    results = []
    for layer_idx in range(max_layer):
        print("==== layer", layer_idx, base_model.layers[layer_idx].name)
        interm_model = get_intermediate_model(base_model, layer_idx)

        # 特徴抽出（train）
        X_train_feats = extract_features(interm_model, train_ds, n_train)
        clf = train_lof(X_train_feats, n_neighbors=n_neighbors, contamination=contamination)

        # 正常テスト
        seijou_feats = extract_features(interm_model, seijou_ds, n_seijou)
        seijou_scores = -clf.decision_function(seijou_feats)  # 高いほど異常

        # 異常テスト
        ijou_feats = extract_features(interm_model, ijou_ds, n_ijou)
        ijou_scores = -clf.decision_function(ijou_feats)

        auc, fpr, tpr = compute_auc(seijou_scores, ijou_scores)
        print(f"Layer {layer_idx} AUC: {auc:.4f}")
        results.append((layer_idx, base_model.layers[layer_idx].name, auc))

        # メモリ開放
        del interm_model, clf, X_train_feats, seijou_feats, ijou_feats, seijou_scores, ijou_scores
        gc.collect()

    # 結果を保存
    with open(f"resnet_layer_auc_{classname}.json", "w") as f:
        json.dump(results, f, indent=2)

    slack_message("Finished " + classname)
