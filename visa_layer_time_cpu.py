import os
import time
import json
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from sklearn.neighbors import LocalOutlierFactor

# data_load.py から画像リスト取得に必要な情報を想定
from data_load import load_seijou_data

# CPU強制設定
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

def measure_total_inference_with_correct_paths():
    size = (224, 224)
    categories = [
        "candle", "capsules", "cashew", "chewinggum", "fryum", "macaroni1", 
        "macaroni2", "pcb1", "pcb2", "pcb3", "pcb4", "pipe_fryum"
    ]
    
    summary_path = "./results/final_summary.json"
    if not os.path.exists(summary_path):
        print(f"エラー: {summary_path} が見つかりません。")
        return

    with open(summary_path, "r") as f:
        best_configs = json.load(f)

    perf_dir = "./performance_results_with_load"
    os.makedirs(perf_dir, exist_ok=True)
    results_list = []

    for cls in categories:
        if cls not in best_configs: continue
        layer_idx = best_configs[cls]["best_layer"]
        model_path = f"models/{cls}/{cls}_layer{layer_idx}.keras"
        
        if not os.path.exists(model_path):
            print(f"Skip: {cls} モデルが見つかりません。")
            continue

        # モデルと判定器のロード
        model = load_model(model_path)
        # LOFのセットアップ (比較対象となる正常特徴量の数は20個と仮定)
        lof = LocalOutlierFactor(n_neighbors=3, novelty=True)
        lof.fit(np.random.rand(20, model.output_shape[-1]))

        try:
            # データセットのロード (batch_size=32を想定)
            test_ds = load_seijou_data(cls, 224)
            print(f"Measuring [{cls}] (Layer {layer_idx})...")
        except Exception as e:
            print(f"Skip: {cls} データの読み込みに失敗しました: {e}")
            continue

        latencies = []
        
        # --- 計測ループ ---
        # Datasetからバッチを取り出す
        for batch in test_ds.take(2): # 1バッチ32枚なら2バッチ分あれば十分
            # ウォームアップ（最初の1枚は計測から除外）
            if not latencies:
                warmup_img = batch[0:1]
                _ = model(warmup_img, training=False)
            
            # バッチ内の画像を1枚ずつループで計測
            num_samples = batch.shape[0]
            for i in range(num_samples):
                img_single = batch[i:i+1] # Shape: (1, 224, 224, 3)
                
                start = time.perf_counter()
                
                # 1. 特徴抽出
                feat = model(img_single, training=False)
                pooled_feat = tf.reduce_mean(feat, axis=(1, 2)).numpy()
                
                # 2. LOF判定 (異常スコア算出)
                _ = -lof.decision_function(pooled_feat)
                
                end = time.perf_counter()
                latencies.append(end - start)
                
                # 合計20枚測ったらそのクラスは終了
                if len(latencies) >= 20:
                    break
            
            if len(latencies) >= 20:
                break

        if latencies:
            avg_t = np.mean(latencies)
            std_t = np.std(latencies)
            results_list.append({
                "Category": cls, 
                "Layer": layer_idx, 
                "Avg_Time": avg_t, 
                "Std_Time": std_t
            })
            print(f"   -> Result: {avg_t:.6f} sec/img")

    # CSV出力
    df_all = pd.DataFrame(results_list)
    df_all.to_csv(f"{perf_dir}/total_performance_summary_with_load.csv", index=False)

    # グラフ生成
    if not df_all.empty:
        plt.figure(figsize=(12, 6))
        plt.bar(df_all["Category"], df_all["Avg_Time"], yerr=df_all["Std_Time"], capsize=5, color='orange')
        plt.ylabel("Inference Time (sec/image)")
        plt.title("Total CPU Inference Time (Load + Model + LOF)")
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(f"{perf_dir}/performance_comparison.png")
        print(f"\n✅ 全クラス完了。グラフを {perf_dir}/performance_comparison.png に保存しました。")

if __name__ == "__main__":
    measure_total_inference_with_correct_paths()