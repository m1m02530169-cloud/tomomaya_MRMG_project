# visa_layer_main.py (処理時間計測対応版)
# ResNet50の全177レイヤーを対象に、特徴抽出→LOF→AUC計測を実施し、最もAUCが高かったレイヤーとその処理時間を記録します。  
import os
import subprocess
import json
import requests
import time
from tensorflow.keras import backend as K

def slack_message(webhook_url, text):
    try:
        requests.post(webhook_url, json={"text": text})
    except Exception as e:
        print("Slack送信失敗:", e)

if __name__ == "__main__":
    # 対象カテゴリ
    #categories = ["capsules"] # 他のクラスを測る場合は categories = ["candle", "capsules", ...]
    categories = ["candle", "capsules", "cashew", "chewinggum", "fryum", "macaroni1", "macaroni2", "pcb1", "pcb2", "pcb3", "pcb4", "pipe_fryum"]
    
    webhook_url = "https://hooks.slack.com/services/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"
    output_dir = "./results"
    os.makedirs(output_dir, exist_ok=True)

    all_results = {}

    for cls in categories:
        best_auc = -1
        best_layer = -1
        time_at_best = -1

        slack_message(webhook_url, f"🕒 計測開始: {cls} (全177レイヤー探索)")
        print(f"=== Category: {cls} ===")

        for layer_index in range(177):
            K.clear_session()
            print(f"--- Running Layer {layer_index} ---")

            # 実行コマンド
            cmd = [
                "python", 
                "visa_layer_trial_2.py",
                "--classname", cls,
                "--layer_index", str(layer_index),
                "--output_dir", output_dir
            ]

            env = os.environ.copy()
            env["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"

            # プロセス全体の時間を計測
            start_time = time.perf_counter()
            result = subprocess.run(cmd, capture_output=True, text=True, env=env)
            end_time = time.perf_counter()

            if result.returncode != 0:
                print(f"Error at layer {layer_index}:", result.stderr)
                continue

            # 出力からAUCとテスト枚数を取得
            lines = result.stdout.strip().splitlines()
            auc = None
            test_count = 0
            for line in reversed(lines):
                if "AUC:" in line:
                    auc = float(line.split("AUC:")[1].strip())
                # visa_layer_trial_2.py がテスト枚数を出力していると仮定（なければデフォルト値を使用）
                if "Test images:" in line:
                    test_count = int(line.split("Test images:")[1].strip())

            if auc is None:
                continue

            # 1枚あたりの処理時間算出 (ミリ秒単位)
            # サブプロセス全体の時間から算出するため、ロード時間等も含まれます
            total_process_time = end_time - start_time
            # テスト枚数が不明な場合は、標準的な枚数（例: 100枚）で割るか、プロセス全体の秒数を記録
            avg_time_per_img = (total_process_time / test_count) * 1000 if test_count > 0 else total_process_time * 1000

            if auc > best_auc:
                best_auc = auc
                best_layer = layer_index
                time_at_best = avg_time_per_img

        # カテゴリごとの最良結果を保存
        all_results[cls] = {
            "best_layer": best_layer, 
            "best_auc": float(f"{best_auc:.4f}"),
            "avg_time_ms": float(f"{time_at_best:.2f}")
        }
        
        msg = f"✅ {cls} 完了\nBest Layer: {best_layer}\nAUC: {best_auc:.4f}\nTime: {time_at_best:.2f} ms/img"
        slack_message(webhook_url, msg)

    # 全結果を保存
    summary_file = os.path.join(output_dir, "final_summary.json")
    with open(summary_file, "w") as f:
        json.dump(all_results, f, indent=4)

    slack_message(webhook_url, f"🚀 全探索完了！\n結果ファイル: {summary_file}")
    print("全工程完了")