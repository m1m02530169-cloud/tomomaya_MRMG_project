#MRMG_visa

#reduce_plotclass.py
#!pip install scikit-learn
import os
#os.environ["CUDA_VISIBLE_DEVICES"] = ""  # GPU無効化（必ず他のimportより前に書く）

import sys
import time
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import backend as K
K.clear_session()

# GPUデバイスのリストを取得
gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError as e:
        print(e)

from tensorflow.keras.models import load_model
sys.path.append('..')
from keras.applications.imagenet_utils import decode_predictions
import keras
from keras import Model
from keras.applications.resnet import ResNet50
from keras.applications.efficientnet import EfficientNetB0
from keras.applications.efficientnet import EfficientNetB1
from keras.applications.mobilenet import MobileNet
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import MinMaxScaler
from sklearn.neighbors import NearestNeighbors
import pickle
import json
from tensorflow.keras.preprocessing.image import array_to_img, img_to_array, load_img
from sklearn.model_selection import train_test_split
import requests

# Slack通知設定
webhook_url = "https://hooks.slack.com/services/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"

import traceback
from sklearn import metrics
from PIL import ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True

batch_size = 32
MAX_TIME = 99999
MAX_AUC = 0

import gc

# クラス名 → 層番号のマッピング
LAYER_MAP = {
    "candle":     139,
    "capsules":     9,
    "cashew":       1,
    "chewinggum": 168,
    "fryum":      148,
    "macaroni1":   59,
    "macaroni2":  173,
    "pcb1":        97,
    "pcb2":        17,
    "pcb3":        85,
    "pcb4":       143,
    "pipe_fryum": 175,
}


def slack_message(text):
    try:
        requests.post(
            url=webhook_url,
            data=json.dumps({"text": text}),
            timeout=(10.0, 10.0)
        )
    except requests.exceptions.ConnectTimeout:
        print("Slack送信タイムアウト")
        return
    except Exception as e:
        print(f"Slack送信エラー: {e}")
        return


###メイン制御処理###
try:

    # 学習済み重みとネットワークの読み込み
    model = ResNet50(
        weights='imagenet',
        include_top=True,
        input_shape=None
    )

    model.compile(
        loss='categorical_crossentropy',
        optimizer='SGD',
        metrics=['accuracy']
    )

    def load_train_data(class_name, size):
        # 正常データ取得
        path = "/home/tomomaya/visa/visa_dataset/" + str(class_name) + "/train/normal/pict"
        train = []
        data = os.listdir(path)

        for rows in data:
            row_path = os.path.join(path, rows)

            if os.path.isfile(row_path):
                img = img_to_array(load_img(row_path, target_size=(size, size)))
                train.append(img)
            elif os.path.isdir(row_path):
                fds = os.listdir(row_path)
                for row in fds:
                    image_path = os.path.join(row_path, row)
                    if os.path.isfile(image_path):
                        img = img_to_array(load_img(image_path, target_size=(size, size)))
                        train.append(img)

        train = np.asarray(train).astype('float32')
        train = tf.data.Dataset.from_tensor_slices(train).batch(batch_size)
        return train

    def load_seijou_data(class_name, size):
        # 正常テストデータ取得
        path = "/home/tomomaya/visa/visa_dataset/" + str(class_name) + "/test/normal/pict"
        seijou = []
        data = os.listdir(path)

        for row in data:
            row_path = os.path.join(path, row)

            if os.path.isfile(row_path):
                img = img_to_array(load_img(row_path, target_size=(size, size)))
                seijou.append(img)
            elif os.path.isdir(row_path):
                fds = os.listdir(row_path)
                for row_img in fds:
                    image_path = os.path.join(row_path, row_img)
                    if os.path.isfile(image_path):
                        img = img_to_array(load_img(image_path, target_size=(size, size)))
                        seijou.append(img)

        seijou = np.asarray(seijou).astype('float32')
        seijou = tf.data.Dataset.from_tensor_slices(seijou).batch(batch_size)
        return seijou

    def load_ijou_data(class_name, size):
        # 異常テストデータ取得
        path = "/home/tomomaya/visa/visa_dataset/" + str(class_name) + "/test/anomaly/pict"
        ijou = []
        data = os.listdir(path)

        for rows in data:
            row_path = os.path.join(path, rows)

            if os.path.isfile(row_path) and rows != "good":
                img = img_to_array(load_img(row_path, target_size=(size, size)))
                ijou.append(img)
            elif os.path.isdir(row_path):
                fds = os.listdir(row_path)
                for row_img in fds:
                    image_path = os.path.join(row_path, row_img)
                    if os.path.isfile(image_path):
                        img = img_to_array(load_img(image_path, target_size=(size, size)))
                        ijou.append(img)

        ijou = np.asarray(ijou).astype('float32')
        ijou = tf.data.Dataset.from_tensor_slices(ijou).batch(batch_size)
        return ijou

    def auc_calc(seijou_label, ijou_label, num, path, name):
        # AUC計算
        y_true = np.ones(len(seijou_label) + len(ijou_label))
        y_true[:len(seijou_label)] = -1
        fpr, tpr, thresholds = metrics.roc_curve(y_true, np.hstack((seijou_label, ijou_label)))
        auc = metrics.auc(fpr, tpr)
        plt.clf()
        plt.plot(fpr, tpr, label=name + '(AUC = %.3f)' % (auc))
        plt.legend()
        plt.title(name + '(ROC)')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.grid(True)
        plt.savefig(path + "/" + name + str(num) + ".png")
        return auc

    def model_modify(model, layer):
        # AIモデルの出力を中間層に変えて返す
        print(model.layers[layer].name)
        model = Model(inputs=model.input, outputs=model.layers[layer].output)
        return model

    def daiki_check(model):
        neighbor = 3
        contamination_l = [0.1]
        size = 224
        dname = "ResNet50"

        mv_list = ["candle", "capsules", "cashew", "chewinggum", "fryum",
                   "macaroni1", "macaroni2", "pcb1", "pcb2", "pcb3", "pcb4", "pipe_fryum"]

        for contamination in contamination_l:
            for classname in mv_list:

                # カテゴリごとにMAX_AUC・MAX_TIMEをリセット
                category_max_auc = 0
                category_max_time = 99999

                layer = LAYER_MAP.get(classname)
                if layer is None:
                    slack_message(f"{classname} のlayerが未定義です。スキップします。")
                    continue

                model1 = model_modify(model, layer - 1)

                # ── 次元数の取得・表示 ──────────────────────────
                output_shape = model1.output_shape          # 例: (None, 7, 7, 2048)
                dim = 1
                for s in output_shape[1:]:                  # バッチ次元(None)を除いて積算
                    dim *= s
                print(f"[{classname}] 出力形状: {output_shape}  →  特徴ベクトル次元数: {dim}")
                # ────────────────────────────────────────────────

                path = './' + 'Reduce_LOG/' + str(classname) + '/'
                if not os.path.exists(path):
                    os.makedirs(path, exist_ok=True)

                slack_message(classname)
                slack_message("クラスで削減していくよ!")

                c_train = load_train_data(classname, size)
                seijou = load_seijou_data(classname, size)
                ijou = load_ijou_data(classname, size)

                clf, C_train = get_train(model1, c_train, neighbor, contamination)
                gravity = calc_gravity(C_train)

                with open(path + "all_" + classname + str(contamination) + '.csv', 'w') as log:
                    log.write("plot,seijou,ijou,auc,time,\n")
                    category_max_auc, category_max_time = reduce_plot(
                        model1, clf, C_train, layer, neighbor, contamination,
                        seijou, ijou, gravity, log, classname, dname
                    )

                # ── カテゴリ終了時のサマリー出力 ─────────────────
                summary = (
                    f"\n{'='*50}\n"
                    f"[{classname}] カテゴリ削減終了\n"
                    f"  使用層        : {layer - 1}層 ({model1.layers[-1].name})\n"
                    f"  出力形状      : {output_shape}\n"
                    f"  特徴ベクトル次元数: {dim}\n"
                    f"  最高AUC       : {category_max_auc:.3f}\n"
                    f"  その際の平均処理時間: {category_max_time*1000:.1f} ms\n"
                    f"{'='*50}\n"
                )
                print(summary)
                slack_message(summary)
                # ────────────────────────────────────────────────

    def calc_gravity(train):
        # プロット点の重心を計算
        gravity = np.zeros(len(train[0]), dtype=float)
        g_sum = 0
        for d in range(len(train[0])):
            for i in range(len(train)):
                g_sum += train[i, d]
            gravity[d] = g_sum / len(train)
            g_sum = 0
        return gravity

    def reduce_plot(model, clf, train, layer, neigh, cont, seijou, ijou, gravity, log, classname, dname):
        # 最短距離削減でプロット点を削減する
        # 戻り値: (カテゴリ内最高AUC, その際の平均処理時間)

        global MAX_AUC
        global MAX_TIME

        # カテゴリごとの最高AUC・処理時間を管理
        category_max_auc = 0
        category_max_time = 99999

        fix_offset = clf.offset_
        print("fix_offset:" + str(fix_offset))

        result1, result2 = clf.kneighbors(n_neighbors=clf.n_neighbors, return_distance=True)
        total_num = len(train)
        target_num = 20
        _min = result1[0, 0]
        _idx = 0
        count = 0
        seijou_l = []
        ijou_l = []

        flag = 0
        for n in range(total_num - target_num):
            for i in range(len(train)):
                if _min > result1[i, 0]:
                    _min = result1[i, 0]
                    _i = i
                    if np.linalg.norm(gravity - train[i], ord=2) > np.linalg.norm(gravity - train[result2[i, 0]], ord=2):
                        _idx = result2[_i, 0]
                    else:
                        _idx = i

            if flag == 0:
                print("削減前検証完了")
                log.write(str(len(train)) + ",")

                acc, cnt_s, seijou_l, time_seijou = get_score(model, clf, seijou)
                log.write(str(int(acc / cnt_s * 100)) + ",")

                acc, cnt_i, ijou_l, time_ijou = get_score(model, clf, ijou)
                log.write(str(100 - int(acc / cnt_i * 100)) + ",")

                path2 = './' + dname + 'Reduce_LOG/layer_' + str(layer) + '/' + str(neigh) + '_neigh/AUC/' + str(cont)
                if not os.path.exists(path2):
                    os.makedirs(path2, exist_ok=True)

                auc = auc_calc(seijou_l, ijou_l, len(train), path2, classname)
                log.write(str(round(auc, 3)) + ",")

                elapsed_time = (time_seijou + time_ijou) / (cnt_s + cnt_i)
                log.write("{:.3f},\n".format(elapsed_time))

                # カテゴリ内最高AUCの更新
                if auc > category_max_auc:
                    category_max_auc = auc
                    category_max_time = elapsed_time

                flag = 1

            train = np.delete(train, _idx, 0)
            clf.fit(train)
            clf.offset_ = fix_offset
            count = count + 1

            if count == 10:
                clf.offset_ = fix_offset

                path = './' + dname + 'Reduce_LOG/layer_' + str(layer) + '/' + str(neigh) + '_neigh/Pickle/' + str(cont)
                if not os.path.exists(path):
                    os.makedirs(path, exist_ok=True)

                path2 = './' + dname + 'Reduce_LOG/layer_' + str(layer) + '/' + str(neigh) + '_neigh/AUC/' + str(cont)
                if not os.path.exists(path2):
                    os.makedirs(path2, exist_ok=True)

                with open(path + '/' + classname + '_LOF_Plot_' + str(len(train)), mode='wb') as f:
                    pickle.dump(clf, f)

                log.write(str(len(train)) + ",")

                acc, cnt_s, seijou_l, time_seijou = get_score(model, clf, seijou)
                log.write(str(int(acc / cnt_s * 100)) + ",")

                acc, cnt_i, ijou_l, time_ijou = get_score(model, clf, ijou)
                log.write(str(100 - int(acc / cnt_i * 100)) + ",")

                auc = auc_calc(seijou_l, ijou_l, len(train), path2, classname)
                log.write(str(round(auc, 3)) + ",")

                elapsed_time = (time_seijou + time_ijou) / (cnt_s + cnt_i)
                log.write("{:.3f},\n".format(elapsed_time))

                # カテゴリ内・全体の最高AUCを更新
                if auc > category_max_auc:
                    category_max_auc = auc
                    category_max_time = elapsed_time

                if auc > MAX_AUC:
                    MAX_AUC = auc
                    MAX_TIME = elapsed_time

                del seijou_l
                del ijou_l
                gc.collect()
                seijou_l = []
                ijou_l = []
                count = 0

            result1, result2 = clf.kneighbors(n_neighbors=clf.n_neighbors, return_distance=True)
            _min = np.max(result1)
            _i = 0
            _idx = 0

        return category_max_auc, category_max_time  # ← カテゴリごとの結果を返す

    def get_train(model, X_train, neigh, cont):
        # LOFの学習
        train = model.predict(X_train)
        train = train.reshape((len(train), -1))
        print("Fitting...")
        clf = LocalOutlierFactor(n_neighbors=neigh, novelty=True, contamination=cont)
        clf.fit(train)
        return clf, train

    def get_score(model, clf, X_test):
        # LOFの推論・時間計測
        start_time = time.perf_counter()
        test_normal = model.predict(X_test)
        test_normal = test_normal.reshape((len(test_normal), -1))
        print("Prediction...")
        label = -clf.decision_function(test_normal)
        prediction = clf.predict(test_normal)
        cnt = 0
        acc = 0
        for i in prediction:
            if i == 1:
                acc += 1
            cnt += 1
        print("Acc : " + str(acc) + " / " + str(cnt) + " (" + str(int(acc / cnt * 100)) + "%)")
        end_time = time.perf_counter()
        elapsed_time = end_time - start_time
        return acc, cnt, label, elapsed_time

    # 実制御部分
    slack_message("プロット削減(最短距離削減)を行います")

    daiki_check(model)

    slack_message("プログラム終了!お疲れ様!")
    slack_message(f"MAX_AUC: {MAX_AUC}")
    slack_message(f"time: {MAX_TIME}")

except:
    error_msg = "エラーが発生しました。:" + traceback.format_exc()
    slack_message(error_msg)
    print(error_msg)
