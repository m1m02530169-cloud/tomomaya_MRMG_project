#UniNet.py
import os
import numpy as np
import tensorflow as tf
import tensorflow_addons as tfa
from tensorflow.keras import layers, models
# TensorFlowがGPUを使うよう明示
# gpus = tf.config.list_physical_devices('GPU')
# if gpus:
#     try:
#         tf.config.experimental.set_memory_growth(gpus[0], True)
#     except RuntimeError as e:
#         print(e)

# ===================== UniNetモデル定義（層選択対応） =====================
def get_uninet_model(input_shape=(224, 224, 3), projection_dim=128, layer_index=152):
    base_model = tf.keras.applications.ResNet50(
        include_top=True, weights='imagenet', input_shape=input_shape)

    if layer_index >= len(base_model.layers):
        raise ValueError(f"layer_index={layer_index} は ResNet50 の最大層 {len(base_model.layers)-1} を超えています。")

    selected_layer = base_model.layers[layer_index].output
    
    # ★ここから修正
    # 出力が2D特徴マップ（次元数が4）の場合のみプーリングを適用
    if len(selected_layer.shape) == 4:
        x = layers.GlobalAveragePooling2D()(selected_layer)
    # それ以外（1Dベクトル）の場合はそのまま利用
    else:
        x = selected_layer
    # ★ここまで修正
    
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

# #===================== VisA対応のデータ拡張 model1 =====================
# def augment_image_strong(image, size=224):
#     image = tf.image.convert_image_dtype(image, tf.float32)

#     # 少し大きくしてクロップ（視野変化）
#     image = tf.image.resize(image, [int(size * 1.1), int(size * 1.1)])
#     image = tf.image.random_crop(image, size=[size, size, 3])

#     # 左右反転（PCBなど対称形状に対応）
#     image = tf.image.random_flip_left_right(image)

#     # 色変化（明るさ・コントラスト）
#     image = tf.image.random_brightness(image, max_delta=0.3)
#     image = tf.image.random_contrast(image, lower=0.8, upper=1.2)

#     # グレースケール化（まれに）
#     if tf.random.uniform(()) < 0.2:
#         image = tf.image.rgb_to_grayscale(image)
#         image = tf.tile(image, [1, 1, 3])

#     # # ガウシアンブラー（TensorFlow Addons 利用可）
#     # try:
#     #     if tf.random.uniform(()) < 0.3:
#     #         image = tfa.image.gaussian_filter2d(image, filter_shape=(3, 3), sigma=0.8)
#     # except ImportError:
#     #     pass  # tfaがない場合はスキップ

#     # ノイズ付加（軽微なセンサノイズ）
#     noise = tf.random.normal(shape=tf.shape(image), mean=0.0, stddev=0.01)
#     image = tf.clip_by_value(image + noise, 0.0, 1.0)

#     return image

# # ===================== データ拡張 (グレースケール＆エッジ抽出特化版) model6=====================
# def augment_grayscale_edge_only(image, size=224):
#     """
#     グレースケール変換とエッジ強調のみを行う、シンプルなデータ拡張。
#     他のランダムな拡張をすべて排除する。
#     """
#     # 1. 画像の型をfloat32に変換
#     image = tf.image.convert_image_dtype(image, tf.float32)
    
#     # 2. モデルの入力サイズにリサイズ
#     # ランダムクロップなどを削除したため、ここでサイズを固定する
#     image = tf.image.resize(image, [size, size])

#     # 3. グレースケールに変換
#     gray_image = tf.image.rgb_to_grayscale(image)

#     # 4. エッジ検出のためのラプラシアンカーネルを定義
#     # カーネルの形状: [height, width, in_channels, out_channels]
#     kernel = tf.constant([
#         [[-1, -1, -1]],
#         [[-1,  8, -1]],
#         [[-1, -1, -1]]
#     ], dtype=tf.float32)
#     kernel = tf.reshape(kernel, [3, 3, 1, 1])

#     # 5. 畳み込みを適用してエッジを抽出
#     gray_image_4d = tf.expand_dims(gray_image, axis=0)
#     edges = tf.nn.conv2d(gray_image_4d, kernel, strides=[1, 1, 1, 1], padding='SAME')
#     edges = tf.squeeze(edges, axis=0)

#     # 6. 元のグレースケール画像にエッジを加算して強調
#     strength = 0.5 # 強調の度合い
#     enhanced_image = gray_image + (edges * strength)
    
#     # 7. 値を[0, 1]の範囲にクリッピング
#     enhanced_image = tf.clip_by_value(enhanced_image, 0.0, 1.0)
    
#     # 8. モデルの入力に合わせて3チャンネルに複製
#     final_image = tf.tile(enhanced_image, [1, 1, 3])

#     return final_image

# ===================== VisA対応のデータ拡張 model5(グレースケール＆エッジ強調) =====================
# def augment_image_edge_focused(image, size=224):
#     """
#     グレースケール化とエッジ強調を確率的に適用するデータ拡張。
#     モデルが色ではなく形状やテクスチャに注目するように促す。
#     """
#     image = tf.image.convert_image_dtype(image, tf.float32)

#     # --- 1. 共通の幾何学的変換 ---
#     # 位置不変性を学習するための基本的な変換は維持する
#     image = tf.image.resize(image, [int(size * 1.25), int(size * 1.25)])
#     image = tf.image.random_crop(image, size=[size, size, 3])
#     image = tf.image.random_flip_left_right(image)

#     # --- 2. 拡張の種類をランダムに選択 ---
#     # 50%の確率でグレースケール＆エッジ強調を適用
#     if tf.random.uniform(()) < 0.5:
#         # --- PATH A: グレースケール＆エッジ強調 ---
        
#         # a. グレースケールに変換
#         gray_image = tf.image.rgb_to_grayscale(image)

#         # b. エッジ検出のためのラプラシアンカーネルを定義
#         # カーネルの形状: [height, width, in_channels, out_channels]
#         kernel = tf.constant([
#             [[-1, -1, -1]],
#             [[-1,  8, -1]],
#             [[-1, -1, -1]]
#         ], dtype=tf.float32)
#         kernel = tf.reshape(kernel, [3, 3, 1, 1]) # (3,3,入力ch,出力ch)

#         # c. 畳み込みを適用してエッジを抽出
#         # conv2dの入力は4Dテンソルである必要があるため、次元を追加
#         gray_image_4d = tf.expand_dims(gray_image, axis=0)
#         edges = tf.nn.conv2d(gray_image_4d, kernel, strides=[1, 1, 1, 1], padding='SAME')
#         edges = tf.squeeze(edges, axis=0) # 元の3Dテンソルに戻す

#         # d. 元のグレースケール画像にエッジを加算して強調
#         # (ラプラシアンフィルタの符号によっては減算)
#         strength = 0.5 # 強調の度合い
#         enhanced_image = gray_image + (edges * strength)
        
#         # e. 値を[0, 1]の範囲にクリッピング
#         enhanced_image = tf.clip_by_value(enhanced_image, 0.0, 1.0)
        
#         # f. モデルの入力に合わせて3チャンネルに複製
#         final_image = tf.tile(enhanced_image, [1, 1, 3])

#     else:
#         # --- PATH B: 通常の色変換 ---
#         final_image = tf.image.random_brightness(image, max_delta=0.1)
#         final_image = tf.image.random_contrast(final_image, lower=0.8, upper=1.3)
#         final_image = tf.clip_by_value(final_image, 0.0, 1.0)

#     return final_image

# #===================== VisA対応のデータ拡張 model4(位置変動特化) =====================
# def augment_image_strong(image, size=224):
#     """
#     基本的な変換に絞った、よりシンプルなデータ拡張。
#     """
#     image = tf.image.convert_image_dtype(image, tf.float32)

#     # 1. 基本的な幾何学的変換
#     # ランダムクロップは、位置の不変性を学習する上で非常に重要です。
#     #image = tf.image.resize(image, [int(size * 1.1), int(size * 1.1)])
#     image = tf.image.resize(image, [int(size * 1.25), int(size * 1.25)]) # 1.1倍から1.25倍へ変更
#     image = tf.image.random_crop(image, size=[size, size, 3])

#     # 左右反転も多くの物体で有効です。
#     image = tf.image.random_flip_left_right(image)

#     # 2. 基本的な色変換
#     # 明るさの変化を少し穏やかにします。
#     image = tf.image.random_brightness(image, max_delta=0.1) # 0.3から0.1へ変更

#     # コントラストはそのまま、または少し穏やかにしても良い
#     image = tf.image.random_contrast(image, lower=0.8, upper=1.3)
    
#     # 3. 削除した変換
#     # - グレースケール化: 色が重要な特徴である場合に情報を失いすぎる可能性があるため削除。
#     # - ノイズ付加: 効果が比較的小さいため、シンプル化のために削除。

#     return image

# # ===================== VisA対応のデータ拡張 model3(シンプル版) =====================
# def augment_image_strong(image, size=224):
#     """
#     基本的な変換に絞った、よりシンプルなデータ拡張。
#     """
#     image = tf.image.convert_image_dtype(image, tf.float32)

#     # 1. 基本的な幾何学的変換
#     # ランダムクロップは、位置の不変性を学習する上で非常に重要です。
#     image = tf.image.resize(image, [int(size * 1.1), int(size * 1.1)])
#     image = tf.image.random_crop(image, size=[size, size, 3])

#     # 左右反転も多くの物体で有効です。
#     image = tf.image.random_flip_left_right(image)

#     # 2. 基本的な色変換
#     # 明るさの変化を少し穏やかにします。
#     image = tf.image.random_brightness(image, max_delta=0.1) # 0.3から0.1へ変更

#     # コントラストはそのまま、または少し穏やかにしても良い
#     image = tf.image.random_contrast(image, lower=0.8, upper=1.2)
    
#     # 3. 削除した変換
#     # - グレースケール化: 色が重要な特徴である場合に情報を失いすぎる可能性があるため削除。
#     # - ノイズ付加: 効果が比較的小さいため、シンプル化のために削除。

#     return image


# #データ拡張 model2
# def augment_image_strong(image, size=224):
#     image = tf.image.convert_image_dtype(image, tf.float32)

#     # 少しランダムに回転 (-10度〜+10度)
#     angle = tf.random.uniform([], minval=-10, maxval=10) * (3.14159265 / 180.0)
#     image = tfa.image.rotate(image, angles=angle)

#     # 少し大きめにリサイズしてランダムクロップ
#     resize_scale = tf.random.uniform([], 1.05, 1.15)
#     new_size = tf.cast(resize_scale * size, tf.int32)
#     image = tf.image.resize(image, [new_size, new_size])
#     image = tf.image.random_crop(image, size=[size, size, 3])

#     # 左右反転（対象カテゴリに応じて確率変化も可）
#     image = tf.image.random_flip_left_right(image)

#     # 明るさ・コントラストの変化
#     image = tf.image.random_brightness(image, max_delta=0.2)
#     image = tf.image.random_contrast(image, lower=0.8, upper=1.2)

#     # まれにグレースケール化
#     if tf.random.uniform([]) < 0.1:
#         image = tf.image.rgb_to_grayscale(image)
#         image = tf.tile(image, [1, 1, 3])

#     # 軽いガウシアンノイズを付加
#     noise = tf.random.normal(shape=tf.shape(image), mean=0.0, stddev=0.01)
#     image = tf.clip_by_value(image + noise, 0.0, 1.0)

#     return image

# # ===================== VisA対応のデータ拡張 model7 =====================
# def augment_image_visa(image, size=224):
#     image = tf.image.convert_image_dtype(image, tf.float32)
#     if tf.math.reduce_any(tf.math.is_nan(image)):
#         tf.print("NaN after convert_image_dtype")

#     # 幾何学的変換
#     angle = tf.random.uniform([], -15, 15) * (np.pi / 180)
#     image = tfa.image.rotate(image, angle)
#     if tf.math.reduce_any(tf.math.is_nan(image)):
#         tf.print("NaN after rotate")

#     scale = tf.random.uniform([], 1.0, 1.3)
#     new_size = tf.cast(scale * size, tf.int32)
#     image = tf.image.resize(image, [new_size, new_size])
#     image = tf.image.random_crop(image, [size, size, 3])
#     image = tf.image.random_flip_left_right(image)
#     if tf.math.reduce_any(tf.math.is_nan(image)):
#         tf.print("NaN after geometric transforms")

#     # 色・照明変動
#     image = tf.image.random_brightness(image, 0.2)
#     image = tf.image.random_contrast(image, 0.8, 1.3)
#     image = tf.image.random_hue(image, 0.05)
#     image = tf.image.random_saturation(image, 0.8, 1.2)
#     image = tf.image.adjust_gamma(image, gamma=tf.random.uniform([], 0.8, 1.2))
#     if tf.math.reduce_any(tf.math.is_nan(image)):
#         tf.print("NaN after color transforms")

#     # まれにグレースケール＋エッジ強調
#     if tf.random.uniform([]) < 0.2:
#         gray = tf.image.rgb_to_grayscale(image)
#         kernel = tf.constant([
#             [[-1], [-1], [-1]],
#             [[-1], [8], [-1]],
#             [[-1], [-1], [-1]]
#         ], dtype=tf.float32)
#         kernel = tf.reshape(kernel, [3, 3, 1, 1])
#         gray4d = tf.expand_dims(gray, 0)
#         edges = tf.nn.conv2d(gray4d, kernel, [1,1,1,1], 'SAME')
#         edges = tf.squeeze(edges, 0)
#         image = gray + 0.5 * edges
#         image = tf.clip_by_value(image, 0, 1)
#         image = tf.tile(image, [1, 1, 3])
#         if tf.math.reduce_any(tf.math.is_nan(image)):
#             tf.print("NaN after edge enhancement")

#     # まれにCutout
#     if tf.random.uniform([]) < 0.3:
#         cutout_size = tf.random.uniform([], int(size*0.1), int(size*0.3), dtype=tf.int32)
#         max_offset = tf.maximum(1, size - cutout_size)
#         offset_x = tf.random.uniform([], 0, size-cutout_size, dtype=tf.int32)
#         offset_y = tf.random.uniform([], 0, size-cutout_size, dtype=tf.int32)
#         mask = tf.ones([cutout_size, cutout_size, 3], dtype=image.dtype)
#         paddings = [[offset_y, size-cutout_size-offset_y], [offset_x, size-cutout_size-offset_x], [0,0]]
#         mask = tf.pad(mask, paddings, constant_values=0)
#         image = image * (1 - mask)
#         if tf.math.reduce_any(tf.math.is_nan(image)):
#             tf.print("NaN after cutout")

#     # 軽いノイズ
#     noise = tf.random.normal(tf.shape(image), 0, 0.01)
#     image = tf.clip_by_value(image + noise, 0, 1)
#     if tf.math.reduce_any(tf.math.is_nan(image)):
#         tf.print("NaN after noise")

#     # 最終的なNaN除去（暫定対策）
#     image = tf.where(tf.math.is_nan(image), tf.zeros_like(image), image)

#     return image

# # ===================== データ拡張 (グレースケール抽出特化版) model8=====================
# def augment_grayscale_only(image, size=224):
#     """
#     グレースケール変換のみを行う、シンプルなデータ拡張。
#     他のランダムな拡張をすべて排除する。
#     """
#     # 1. 画像の型をfloat32に変換
#     image = tf.image.convert_image_dtype(image, tf.float32)
    
#     # 2. モデルの入力サイズにリサイズ
#     # ランダムクロップなどを削除したため、ここでサイズを固定する
#     image = tf.image.resize(image, [size, size])

#     # 3. グレースケールに変換
#     gray_image = tf.image.rgb_to_grayscale(image)

#     # 4. モデルに合わせて3チャンネルに変換
#     rgb_image = tf.image.grayscale_to_rgb(gray_image)

#     return rgb_image

# ===================== データ拡張 (エッジ抽出特化版) model9=====================
def augment_edge_on_rgb(image, size=224):
    """
    RGB画像の各チャンネルに直接エッジ強調を行うデータ拡張。
    グレースケール変換は行わない。
    """
    # 1. 画像の型をfloat32に変換し、リサイズ
    image = tf.image.convert_image_dtype(image, tf.float32)
    image = tf.image.resize(image, [size, size])
    
    # 2. 2Dのラプラシアンカーネルを定義
    kernel_2d = tf.constant([
        [-1, -1, -1],
        [-1,  8, -1],
        [-1, -1, -1]
    ], dtype=tf.float32)

    # 3. カーネルをDepthwise畳み込み用に拡張
    # [height, width, in_channels, channel_multiplier] の形状にする
    # in_channels=3 (R,G,B), channel_multiplier=1 (各チャンネルが1つの出力を生成)
    kernel = tf.expand_dims(tf.expand_dims(kernel_2d, axis=-1), axis=-1) # Shape: [3, 3, 1, 1]
    kernel = tf.tile(kernel, [1, 1, 3, 1]) # Shape: [3, 3, 3, 1]

    # 4. Depthwise畳み込みを適用して各チャンネルのエッジを抽出
    # expand_dimsはバッチ次元を追加するために必要
    image_4d = tf.expand_dims(image, axis=0)
    edges = tf.nn.depthwise_conv2d(
        image_4d, 
        kernel, 
        strides=[1, 1, 1, 1], 
        padding='SAME'
    )
    edges = tf.squeeze(edges, axis=0) # バッチ次元を削除

    # 5. 元のカラー画像にエッジを加算して強調
    strength = 0.5 # 強調の度合い
    enhanced_image = image + (edges * strength)
    
    # 6. 値を[0, 1]の範囲にクリッピング
    enhanced_image = tf.clip_by_value(enhanced_image, 0.0, 1.0)
    
    return enhanced_image

# ===================== コントラスト学習（改善案） =====================
def train_contrastive_model(model, images_np, epochs=1, batch_size=32):
    optimizer = tf.keras.optimizers.Adam()

    dataset = tf.data.Dataset.from_tensor_slices(images_np)
    dataset = dataset.shuffle(buffer_size=len(images_np)).batch(batch_size)

    for epoch in range(epochs):
        for batch in dataset:
            # 2つの強化ビューを生成
            view1 = tf.stack([augment_edge_on_rgb(img) for img in batch])
            view2 = tf.stack([augment_edge_on_rgb(img) for img in batch])

            with tf.GradientTape() as tape:
                z_i = model(view1, training=True)
                z_j = model(view2, training=True)
                loss = contrastive_loss(z_i, z_j)

            grads = tape.gradient(loss, model.trainable_weights)
            optimizer.apply_gradients(zip(grads, model.trainable_weights))

# ===================== 特徴抽出（改善案） =====================
# def extract_features(model, dataset):
#     all_features = []
#     for batch in dataset:
#         if len(batch.shape) == 3:  # (224, 224, 3)
#             batch = tf.expand_dims(batch, axis=0)  # → (1, 224, 224, 3)
#         features = model.predict_on_batch(batch)
#         all_features.append(features)
    
#     if not all_features:
#         return np.array([])
        
#     return np.concatenate(all_features, axis=0)
def extract_features(model, dataset):
    all_features = model.predict(dataset, verbose=0)
    # NaNチェック
    if np.isnan(all_features).any():
        print("警告: 特徴量にNaNが含まれています")
        # どのサンプルか特定したい場合は下記も有効
        nan_idx = np.unique(np.argwhere(np.isnan(all_features))[:,0])
        print(f"NaNを含むサンプルindex: {nan_idx}")
    return all_features