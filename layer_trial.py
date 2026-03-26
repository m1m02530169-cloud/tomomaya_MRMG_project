import argparse
import os
import time
import numpy as np
from sklearn.neighbors import LocalOutlierFactor
import tensorflow as tf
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
    
from data_load import load_train_data, load_seijou_data, load_ijou_data
from UniNet import get_uninet_model, train_contrastive_model, extract_features
from MRMG import compute_auc, reduce_by_gravity_and_distance_batch, reduce_one_by_one, compute_and_log_metrics


def run_trial(classname, layer_index, output_dir, save_model = None):
    size = 224
    train_ds = load_train_data(classname, size)
    test_normal_ds = load_seijou_data(classname, size)
    test_anomaly_ds = load_ijou_data(classname, size)

    train_np = list(train_ds.unbatch().as_numpy_iterator())
    test_normal_np = np.concatenate([x for x in test_normal_ds], axis=0)
    test_anomaly_np = np.concatenate([x for x in test_anomaly_ds], axis=0)

    model = get_uninet_model(layer_index=layer_index)

    train_contrastive_model(model, train_np, epochs=1, batch_size=32)

    feat_train = extract_features(model, train_ds)
    feat_test_normal = extract_features(model, test_normal_np)
    feat_test_anomaly = extract_features(model, test_anomaly_np)

    current_feats = feat_train.copy()

    #lof = LocalOutlierFactor(n_neighbors=3, novelty=True, contamination=0.1) 
    #変更後 (例: 15%を異常と想定):
    lof = LocalOutlierFactor(n_neighbors=3, novelty=True, contamination=0.15)
    
    reduce_step = 10
    target_num = 20
    results = []
    
    # 削減ステップごとの結果を記録するCSVファイルパスを先に定義
    csv_log_path = os.path.join(output_dir, f"{classname}_layer{layer_index}_scores.csv")
    # 以前のログファイルがあれば削除
    if os.path.exists(csv_log_path):
        os.remove(csv_log_path)

    while len(current_feats) > target_num:
        # for _ in range(reduce_step):
        #     if len(current_feats) <= target_num:
        #         break
        #     current_feats = reduce_by_gravity_and_distance_batch(current_feats, num_to_remove=1)
            
        current_feats = reduce_one_by_one(current_feats, num_to_remove=reduce_step) #10点ずつプロットを削除
        
        lof.fit(current_feats)
        
        start_time = time.time() # 時間計測開始
        scores_normal = -lof.decision_function(feat_test_normal) #正常データでテスト
        scores_anomaly = -lof.decision_function(feat_test_anomaly) #異常データでテスト
        end_time = time.time() # 時間計測終了
        
        y_true = np.concatenate([np.ones(len(scores_anomaly)), np.zeros(len(scores_normal))])
        y_score = np.concatenate([scores_anomaly, scores_normal])
        processing_time = end_time - start_time 
        
        #auc = compute_auc(y_true, y_score, output_csv=os.path.join(output_dir, f"{classname}_layer{layer_index}_scores.csv"))
        auc, acc_norm, acc_anom = compute_and_log_metrics(
            y_true=y_true,
            y_score=y_score,
            plot_count=len(current_feats),
            processing_time=processing_time,
            output_csv=csv_log_path # ログファイルパスを指定
        )
        results.append((len(current_feats), auc))

        if len(current_feats) <= target_num:
            break

    best = max(results, key=lambda x: x[1])
    # ✅ モデル保存
    if save_model:
        os.makedirs(os.path.dirname(save_model), exist_ok=True)
        model.save(save_model)
        print(f"💾 Model saved to: {save_model}")
        
    K.clear_session()
    return best[1]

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
    