import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from sklearn import metrics
import matplotlib.pyplot as plt
from datetime import datetime

# ============================================================
# Utility
# ============================================================

def safe_listdir(path):
    """ディレクトリ内のファイル・フォルダを安全にリスト化"""
    try:
        return os.listdir(path)
    except Exception as e:
        print(f"Warning: cannot list directory {path}: {e}")
        return []

# ============================================================
# データローダー
# ============================================================

def load_ijou_data(class_name, size):
    """
    異常データ（test/anomaly/pict）を読み込み
    サブフォルダ・直下画像どちらも対応
    """
    base = f"/home/tomomaya/visa/visa_dataset/{class_name}/test/anomaly/pict"
    if not os.path.exists(base):
        print(f"Warning: path not found: {base}")
        return tf.data.Dataset.from_tensor_slices(np.empty((0, size, size, 3))).batch(1)

    imgs = []
    for entry in safe_listdir(base):
        entry_path = os.path.join(base, entry)
        if entry == "good":
            continue
        # サブフォルダ構造対応
        if os.path.isdir(entry_path):
            for imgname in safe_listdir(entry_path):
                img_path = os.path.join(entry_path, imgname)
                try:
                    img = img_to_array(load_img(img_path, target_size=(size, size)))
                    imgs.append(img)
                except Exception as e:
                    print(f"Failed to load image {img_path}: {e}")
        # ファイルが直置きされている場合
        elif os.path.isfile(entry_path) and entry.lower().endswith((".jpg", ".png", ".jpeg")):
            try:
                img = img_to_array(load_img(entry_path, target_size=(size, size)))
                imgs.append(img)
            except Exception as e:
                print(f"Failed to load image {entry_path}: {e}")

    arr = np.asarray(imgs, dtype=np.float32) if imgs else np.empty((0, size, size, 3))
    return tf.data.Dataset.from_tensor_slices(arr).batch(1)

# ============================================================
# AUC計算
# ============================================================

def auc_calc(seijou, ijou, num, name):
    """
    ROC曲線とAUCを計算し、描画
    """
    y_scores = np.hstack((seijou, ijou))
    y_true = np.hstack((np.zeros(len(seijou)), np.ones(len(ijou))))
    # 🔽 追加: positiveが存在しない場合の安全処理
    if len(y_scores) == 0 or np.sum(y_true) == 0:
        print(f"Warning: No positive samples for {name}, skip AUC.")
        return 0.0

    fpr, tpr, _ = metrics.roc_curve(y_true, y_scores)
    auc = metrics.auc(fpr, tpr)

    plt.clf()
    plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
    plt.legend()
    plt.grid(True)
    plt.title(name)
    plt.xlabel("FPR")
    plt.ylabel("TPR")
    plt.savefig(f"./roc_{name}_layer{num}.png")
    return auc

# ============================================================
# メイン処理例
# ============================================================

def main():
    class_name = "candle"
    size = 256
    print(f"Class={class_name}")

    # 正常・異常データ読み込み
    seijou_data = tf.random.normal([20, size, size, 3])  # ダミーデータ
    ijou_data = load_ijou_data(class_name, size)

    # ダミー出力（AUC計算例）
    seijou_scores = np.random.rand(20)
    ijou_scores = np.random.rand(10)

    for layer in range(3):
        print(f"Class={class_name}, Layer={layer}")
        auc = auc_calc(seijou_scores, ijou_scores, layer, f"{class_name}_L{layer}")
        print(f"AUC(L{layer}) = {auc:.4f}")

    print(f"Completed at {datetime.now()}")

# ============================================================
# 実行
# ============================================================

if __name__ == "__main__":
    main()
