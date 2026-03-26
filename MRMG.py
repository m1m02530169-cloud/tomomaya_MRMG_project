#MRMG.py
# MRMGの各種ユーティリティ関数群
# 特徴削減、AUC計算、CSV出力など

# TensorFlowがGPUを使うよう明示
import os
import numpy as np
from sklearn import metrics
import csv
import tensorflow as tf
# TensorFlowがGPUを使うよう明示
# gpus = tf.config.list_physical_devices('GPU')
# if gpus:
#     try:
#         tf.config.experimental.set_memory_growth(gpus[0], True)
#     except RuntimeError as e:
#         print(e)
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

# ===================== AUC計算とCSV出力（修正版） =====================
def compute_and_log_metrics(
    y_true, 
    y_score, 
    plot_count, 
    processing_time, 
    output_csv=None
):
    """
    AUC、正常・異常正解率、処理時間を計算し、CSVに記録する関数。
    """
    # y_true は 異常が1, 正常が0 と仮定
    
    # AUCの計算
    fpr, tpr, _ = metrics.roc_curve(y_true, y_score)
    auc = metrics.auc(fpr, tpr)

    # 予測ラベルの生成（スコアの中央値を閾値とする単純な例）
    # LOFのdecision_functionは0が境界なので、0を閾値とするのがより適切
    threshold = 0 
    pred_labels = (y_score > threshold).astype(int)

    # 正常・異常のインデックスを取得
    normal_indices = np.where(y_true == 0)[0]
    anomaly_indices = np.where(y_true == 1)[0]
    
    # 正常正解率 (True Negative Rate)
    # 正常(y_true=0)と予測(pred_labels=0)したものの割合
    correct_normal = np.sum(pred_labels[normal_indices] == y_true[normal_indices])
    accuracy_normal = correct_normal / len(normal_indices) if len(normal_indices) > 0 else 0

    # 異常正解率 (True Positive Rate)
    # 異常(y_true=1)と予測(pred_labels=1)したものの割合
    correct_anomaly = np.sum(pred_labels[anomaly_indices] == y_true[anomaly_indices])
    accuracy_anomaly = correct_anomaly / len(anomaly_indices) if len(anomaly_indices) > 0 else 0

    # CSVファイルへの書き込み
    if output_csv:
        # ファイルが存在しない場合はヘッダーを書き込む
        write_header = not os.path.exists(output_csv)
        
        with open(output_csv, mode='a', newline='') as f:
            writer = csv.writer(f)
            if write_header:
                writer.writerow([
                    "PlotCount", 
                    "AccuracyNormal(%)", 
                    "AccuracyAnomaly(%)", 
                    "AUC", 
                    "ProcessingTime(s)"
                ])
            writer.writerow([
                plot_count,
                f"{accuracy_normal * 100:.2f}",
                f"{accuracy_anomaly * 100:.2f}",
                f"{auc:.4f}",
                f"{processing_time:.6f}"
            ])
            
    return auc, accuracy_normal, accuracy_anomaly

# ===================== 重心計算 =====================
def calc_gravity(vectors):
    return np.mean(vectors, axis=0)

# ===================== 重心＋最短距離に基づく削減（改善案） =====================
#複数点をまとめて削減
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

# ===================== 1点ずつ削減する古い手法（reduce_plotclass.pyのロジックを再現） =====================
def reduce_one_by_one(features, num_to_remove=1):
    """
    1点を削除するたびに最近傍を再計算する、以前の手法を再現した関数。
    計算コストが非常に高い点に注意。
    """
    from sklearn.neighbors import NearestNeighbors
    
    current_feats = features.copy()
    
    # 指定された回数だけ、1点ずつの削除処理を繰り返す
    for _ in range(num_to_remove):
        if len(current_feats) <= 2: # 最低2点は必要
            break

        # --- 1点削除のたびに、毎回ここから処理が始まる ---
        # 1. 最近傍探索の準備（毎回やり直すため非効率）
        neigh = NearestNeighbors(n_neighbors=2)
        neigh.fit(current_feats)
        dists, indices = neigh.kneighbors(current_feats)
        
        # 2. 全点の中で、最も距離が近いペアを探す
        # dists[:, 1] には各点の「最も近い他の点との距離」が入っている
        min_dist_idx = np.argmin(dists[:, 1]) # 最短距離を持つ点のインデックス
        
        point_i_idx = min_dist_idx
        point_j_idx = indices[min_dist_idx][1] # その相方のインデックス

        # 3. 重心を計算する
        gravity = calc_gravity(current_feats)

        # 4. ペアのうち、重心に近い方を判断して削除する
        dist_i_to_gravity = np.linalg.norm(current_feats[point_i_idx] - gravity)
        dist_j_to_gravity = np.linalg.norm(current_feats[point_j_idx] - gravity)

        if dist_i_to_gravity < dist_j_to_gravity:
            idx_to_delete = point_i_idx
        else:
            idx_to_delete = point_j_idx
        
        # 5. 該当する1点を削除する
        current_feats = np.delete(current_feats, idx_to_delete, axis=0)

    return current_feats