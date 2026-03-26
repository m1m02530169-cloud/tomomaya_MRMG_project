import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras import layers, models
from sklearn.neighbors import LocalOutlierFactor
from sklearn import metrics
import json
import requests
import csv
import time
import tensorflow.keras.backend as K

K.clear_session()
# GPU設定
gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
  try:
    for gpu in gpus:
      tf.config.experimental.set_memory_growth(gpu, True)
  except RuntimeError as e:
    print(e)

# Slack通知
def slack_message(webhook_url, text):
    if webhook_url == "":
        return
    try:
        requests.post(url=webhook_url,
                      data=json.dumps({"text": text}),
                      timeout=(10.0, 10.0))
    except requests.exceptions.RequestException:
        pass

# DataLoader群（省略、元コードのまま）
# ===================== DataLoader =====================
def load_train_data(class_name, size, batch_size=32):
    path = f"/home/tomomaya/visa/visa_dataset/{class_name}/train/normal/pict"
    train = []
    for rows in os.listdir(path):
        row_path = os.path.join(path, rows)
        if os.path.isfile(row_path):
            img = img_to_array(load_img(row_path, target_size=(size, size)))
            train.append(img)
        elif os.path.isdir(row_path):
            for row in os.listdir(row_path):
                image_path = os.path.join(row_path, row)
                if os.path.isfile(image_path):
                    img = img_to_array(load_img(image_path, target_size=(size, size)))
                    train.append(img)
    train = np.asarray(train).astype('float32')

    return tf.data.Dataset.from_generator(
        lambda: iter(train),
        output_signature=tf.TensorSpec(shape=(size, size, 3), dtype=tf.float32)
    ).batch(batch_size)



def load_seijou_data(class_name, size, batch_size=32):
    path = f"/home/tomomaya/visa/visa_dataset/{class_name}/test/normal/pict"
    seijou = []
    for row in os.listdir(path):
        row_path = os.path.join(path, row)
        if os.path.isfile(row_path):
            img = img_to_array(load_img(row_path, target_size=(size, size)))
            seijou.append(img)
        elif os.path.isdir(row_path):
            for row_img in os.listdir(row_path):
                image_path = os.path.join(row_path, row_img)
                if os.path.isfile(image_path):
                    img = img_to_array(load_img(image_path, target_size=(size, size)))
                    seijou.append(img)
    seijou = np.asarray(seijou).astype('float32')

    return tf.data.Dataset.from_generator(
        lambda: iter(seijou),
        output_signature=tf.TensorSpec(shape=(size, size, 3), dtype=tf.float32)
    ).batch(batch_size)


def load_ijou_data(class_name, size, batch_size=32):
    path = f"/home/tomomaya/visa/visa_dataset/{class_name}/test/anomaly/pict"
    ijou = []
    for rows in os.listdir(path):
        row_path = os.path.join(path, rows)
        if os.path.isfile(row_path) and rows != "good":
            img = img_to_array(load_img(row_path, target_size=(size, size)))
            ijou.append(img)
        elif os.path.isdir(row_path):
            for row_img in os.listdir(row_path):
                image_path = os.path.join(row_path, row_img)
                if os.path.isfile(image_path):
                    img = img_to_array(load_img(image_path, target_size=(size, size)))
                    ijou.append(img)
    ijou = np.asarray(ijou).astype('float32')

    return tf.data.Dataset.from_generator(
        lambda: iter(ijou),
        output_signature=tf.TensorSpec(shape=(size, size, 3), dtype=tf.float32)
    ).batch(batch_size)

# UniNetモデル定義（layer_index引数追加対応）
def get_uninet_model(input_shape=(224, 224, 3), projection_dim=128, layer_index=152):
    base_model = tf.keras.applications.ResNet50(include_top=False, weights='imagenet', input_shape=input_shape)
    if layer_index >= len(base_model.layers):
        raise ValueError(f"layer_index={layer_index} は ResNet50の最大層 {len(base_model.layers)-1} を超えています。")
    selected_layer = base_model.layers[layer_index].output
    x = layers.GlobalAveragePooling2D()(selected_layer)
    x = layers.Dense(512, activation='relu')(x)
    x = layers.Dense(projection_dim)(x)
    model = tf.keras.Model(inputs=base_model.input, outputs=x)
    return model

# コントラスト学習・特徴抽出など（元コードのまま）

# 省略： contrastive_loss, augment_image_strong, train_contrastive_model, extract_features, compute_auc, calc_gravity, reduce_by_gravity_and_distance_batch
# ===================== UniNetモデル定義（層選択対応） =====================
def get_uninet_model(input_shape=(224, 224, 3), projection_dim=128, layer_index=152):
    base_model = tf.keras.applications.ResNet50(
        include_top=False, weights='imagenet', input_shape=input_shape)

    if layer_index >= len(base_model.layers):
        raise ValueError(f"layer_index={layer_index} は ResNet50 の最大層 {len(base_model.layers)-1} を超えています。")

    selected_layer = base_model.layers[layer_index].output
    x = layers.GlobalAveragePooling2D()(selected_layer)
    x = layers.Dense(512, activation='relu')(x)
    x = layers.Dense(projection_dim)(x)
    model = tf.keras.Model(inputs=base_model.input, outputs=x)
    return model


# ===================== コントラスト学習 =====================
def contrastive_loss(z_i, z_j, temperature=0.5):
    z_i = tf.math.l2_normalize(z_i, axis=1)
    z_j = tf.math.l2_normalize(z_j, axis=1)
    similarities = tf.matmul(z_i, tf.transpose(z_j)) / temperature
    labels = tf.range(tf.shape(z_i)[0])
    return tf.reduce_mean(tf.keras.losses.sparse_categorical_crossentropy(labels, similarities, from_logits=True))

# 改善提案コード
def augment_image_strong(image, size=224):
    # SimCLRで推奨される一連の強力な拡張
    image = tf.image.resize(image, [int(size*1.1), int(size*1.1)]) # 一旦少し大きくする
    image = tf.image.random_crop(image, size=[size, size, 3])
    image = tf.image.random_flip_left_right(image)

    # 50%の確率で色調を大きく変更
    if tf.random.uniform(()) > 0.5:
        image = tf.image.random_brightness(image, max_delta=0.8)
        image = tf.image.random_contrast(image, lower=0.2, upper=1.8)
        image = tf.image.random_saturation(image, lower=0.2, upper=1.8)
        image = tf.image.random_hue(image, max_delta=0.2)
    
    # 20%の確率でグレースケール化
    if tf.random.uniform(()) > 0.8:
        image = tf.image.rgb_to_grayscale(image)
        image = tf.tile(image, [1, 1, 3])

    # TensorFlow Addonsがインストールされていれば、ガウシアンブラーも非常に効果的
    # import tensorflow_addons as tfa
    # if tf.random.uniform(()) > 0.5:
    #     image = tfa.image.gaussian_filter2d(image, filter_shape=(3, 3))
        
    return image

# ===================== コントラスト学習（改善案） =====================
def train_contrastive_model(model, images_np, epochs=1, batch_size=32):
    optimizer = tf.keras.optimizers.Adam()

    def gen():
        for img in images_np:
            yield img

    dataset = tf.data.Dataset.from_generator(
        gen,
        output_signature=tf.TensorSpec(shape=(224, 224, 3), dtype=tf.float32)
    ).shuffle(buffer_size=len(images_np)).batch(batch_size)

    for epoch in range(epochs):
        for batch in dataset:
            view1 = tf.stack([augment_image_strong(img) for img in batch])
            view2 = tf.stack([augment_image_strong(img) for img in batch])

            with tf.GradientTape() as tape:
                z_i = model(view1, training=True)
                z_j = model(view2, training=True)
                loss = contrastive_loss(z_i, z_j)

            grads = tape.gradient(loss, model.trainable_weights)
            optimizer.apply_gradients(zip(grads, model.trainable_weights))

# ===================== 特徴抽出 =====================
# ===================== 特徴抽出（改善案） =====================
def extract_features(model, dataset):
    all_features = []
    for batch in dataset:
        if len(batch.shape) == 3:  # 単一画像の場合
            batch = tf.expand_dims(batch, axis=0)
        features = model(batch, training=False)
        all_features.append(features.numpy())
    
    return np.concatenate(all_features, axis=0)



# ===================== AUC計算とCSV出力 =====================
def compute_auc(y_true, y_score, output_csv=None):
    fpr, tpr, _ = metrics.roc_curve(y_true, y_score)
    auc = metrics.auc(fpr, tpr)
    if output_csv:
        with open(output_csv, mode='w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(["Index", "Label", "Score"])
            for i, (label, score) in enumerate(zip(y_true, y_score)):
                writer.writerow([i, label, score])
    return auc

# ===================== 重心計算 =====================
def calc_gravity(vectors):
    return np.mean(vectors, axis=0)

# ===================== 重心＋最短距離に基づく削減（改善案） =====================
def reduce_by_gravity_and_distance_batch(features, num_to_remove=10):
    if len(features) <= num_to_remove:
        return features

    from sklearn.neighbors import NearestNeighbors
    
    current = features.copy()
    gravity = calc_gravity(current)
    
    neigh = NearestNeighbors(n_neighbors=2)
    neigh.fit(current)
    dists, indices = neigh.kneighbors(current)
    
    # 各点の最短ペアとその距離
    closest_pairs = [(i, indices[i][1], dists[i][1]) for i in range(len(current))]
    
    # 距離が小さい順にソート
    closest_pairs.sort(key=lambda x: x[2])
    
    # 削除候補ペアを決定 (num_to_remove * 2 個のインデックス)
    candidates_to_check = set()
    for i, j, _ in closest_pairs[:num_to_remove * 2]: # 多めに候補を出す
        candidates_to_check.add(i)
        candidates_to_check.add(j)

    # 削除するインデックスを決定 (num_to_remove 個)
    indices_to_delete = []
    checked_pairs = set()

    for i, j, _ in closest_pairs:
        if len(indices_to_delete) >= num_to_remove:
            break
        
        pair = tuple(sorted((i, j)))
        if i not in indices_to_delete and j not in indices_to_delete and pair not in checked_pairs:
            # 重心に近い方を削除リストへ
            d1 = np.linalg.norm(current[i] - gravity)
            d2 = np.linalg.norm(current[j] - gravity)
            del_idx = i if d1 < d2 else j
            indices_to_delete.append(del_idx)
            checked_pairs.add(pair)

    return np.delete(current, indices_to_delete, axis=0)


# run_mrmg_with_uninet の修正版
def run_mrmg_with_uninet(classname, load_train_data, load_seijou_data, load_ijou_data,
                         webhook_url, output_dir, layer_index):

    slack_message(webhook_url, f"開始: {classname} layer {layer_index}")

    size = 224
    train = load_train_data(classname, size, batch_size=32)
    test_normal = load_seijou_data(classname, size, batch_size=32)
    test_anomaly = load_ijou_data(classname, size, batch_size=32)

    #train_np = np.concatenate([x for x in train], axis=0)
    train_np = list(train.unbatch().as_numpy_iterator())

    test_normal_np = np.concatenate([x for x in test_normal], axis=0)
    test_anomaly_np = np.concatenate([x for x in test_anomaly], axis=0)

    model = get_uninet_model(layer_index=layer_index)

    train_contrastive_model(model, train_np, epochs=1, batch_size=32)

    feat_train = extract_features(model, train)

    feat_test_normal = extract_features(model, test_normal_np)
    feat_test_anomaly = extract_features(model, test_anomaly_np)

    current_feats = feat_train.copy()

    lof = LocalOutlierFactor(n_neighbors=3, novelty=True, contamination=0.1)

    reduce_step = 10
    target_num = 20

    results = []

    while len(current_feats) > target_num:
        for _ in range(reduce_step):
            if len(current_feats) <= target_num:
                break
            current_feats = reduce_by_gravity_and_distance_batch(current_feats, num_to_remove=1)

        lof.fit(current_feats)

        eval_start = time.time()
        scores_normal = -lof.decision_function(feat_test_normal)
        scores_anomaly = -lof.decision_function(feat_test_anomaly)
        eval_end = time.time()

        y_true = np.concatenate([np.ones(len(scores_anomaly)), np.zeros(len(scores_normal))])
        y_scores = np.concatenate([scores_anomaly, scores_normal])

        auc = compute_auc(y_true, y_scores,
                          output_csv=os.path.join(output_dir, f"{classname}_layer{layer_index}_lof_scores_{len(current_feats)}.csv"))

        total_eval_samples = len(scores_normal) + len(scores_anomaly)
        time_per_image = (eval_end - eval_start) / total_eval_samples

        results.append((len(current_feats), auc, time_per_image))

        if len(current_feats) <= target_num:
            break

    best = max(results, key=lambda x: x[1])
    slack_message(webhook_url, f"{classname} layer {layer_index} 最良結果 プロット数: {best[0]}, AUC: {best[1]:.4f}, 1枚推論時間: {best[2]:.6f}秒")
    return best[1]

# 実行部分：全層ループ実装
#categories = ["candle", "capsules", "cashew", "chewinggum", "fryum", "macaroni1", "macaroni2", "pcb1", "pcb2", "pcb3", "pcb4", "pipe_fryum"]
categories = ["candle"]

webhook_url = "https://hooks.slack.com/services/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"
output_dir = "./results"
os.makedirs(output_dir, exist_ok=True)

for cls in categories:
    best_auc = -1
    best_layer = -1

    for layer_index in range(177):
        try:
            K.clear_session()  # メモリ解放
            model = get_uninet_model(layer_index=layer_index)
            auc = run_mrmg_with_uninet(
                classname=cls,
                load_train_data=load_train_data,
                load_seijou_data=load_seijou_data,
                load_ijou_data=load_ijou_data,
                webhook_url="",  # 各layerでのSlack通知はOFF（負荷軽減のため）
                output_dir=output_dir,
                layer_index=layer_index
            )
            print(f"{cls} layer {layer_index} AUC: {auc:.4f}")

            if auc > best_auc:
                best_auc = auc
                best_layer = layer_index

        except Exception as e:
            print(f"Error at {cls} layer {layer_index}: {e}")
            continue

    # カテゴリごとに最良層をSlack通知
    slack_message(webhook_url, f"{cls} 最良層: layer {best_layer}, AUC: {best_auc:.4f}")
    print(f"{cls} best layer: {best_layer}, best AUC: {best_auc:.4f}")
