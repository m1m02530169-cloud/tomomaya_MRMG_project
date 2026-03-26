# layer_main.py　実行部分
import os
import subprocess
import requests
import json
from tensorflow.keras import backend as K

from utils import slack_message


# === メインの実行部分 ===
if __name__ == '__main__':
    # モデルの作成・訓練を何度も繰り返すループの最後に
    K.clear_session()
    categories = ["candle", "capsules", "cashew", "chewinggum", "fryum", "macaroni1", "macaroni2", "pcb1", "pcb2", "pcb3", "pcb4", "pipe_fryum"]
    #categories = ["capsules", "macaroni2"] #位置変動特化
    #categories = ["pcb3", "pcb4", "pipe_fryum"]
    #categories = ["macaroni1", "macaroni2", "pcb1", "pcb2", "pcb3", "pcb4", "pipe_fryum"]
    
    webhook_url = "https://hooks.slack.com/services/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"
    

    output_dir = "./results"
    os.makedirs(output_dir, exist_ok=True)

    # 全体の結果を保存する辞書
    all_results = {}

    for cls in categories:
        best_auc_for_category = -1
        best_layer_for_category = -1
        
        slack_message(webhook_url, cls)
        
        # ResNet50には177個の層がある
        for layer_index in range(176):
            print(f"--- Running: Category={cls}, Layer={layer_index} ---")
            
            # ★子スクリプトをコマンドとして実行
            command = [
                "python", 
                "layer_trial.py",
                "--classname", cls,
                "--layer_index", str(layer_index),
                "--output_dir", output_dir
            ]
            
            # サブプロセスを実行し、標準出力を取得
            env = os.environ.copy()
            env["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"

            result = subprocess.run(command, capture_output=True, text=True, env=env)

            

            # エラーチェック
            if result.returncode != 0 or "Error" in result.stdout:
                print(f"Error occurred in subprocess for layer {layer_index}.")
                print(result.stderr)
                print(result.stdout)
                continue

            # ★結果のパース
            try:
                output_line = result.stdout.strip().splitlines()[-1]
                if "AUC:" in output_line:
                    auc_str = output_line.split("AUC:")[1].strip()
                    auc = float(auc_str)
                else:
                    raise ValueError("AUC line not found.")
                print(f"Result: Category={cls}, Layer={layer_index}, AUC={auc:.4f}")

                if auc > best_auc_for_category:
                    best_auc_for_category = auc
                    best_layer_for_category = layer_index
            
            except (IndexError, ValueError) as e:
                print(f"Could not parse AUC from output for layer {layer_index}: {e}")
                print("Output was:\n", result.stdout)
                continue

        # カテゴリごとの最良結果を保存・通知
        all_results[cls] = {"best_layer": best_layer_for_category, "best_auc": best_auc_for_category}
        
        summary_message = f"🎉 Category '{cls}' Best Result | Layer: {best_layer_for_category}, AUC: {best_auc_for_category:.4f}"
        print(summary_message)
        slack_message(webhook_url, summary_message)

    # 全カテゴリの探索完了後、最終結果をファイルに保存
    with open(os.path.join(output_dir, 'final_summary.json'), 'w') as f:
        json.dump(all_results, f, indent=4)
        
    final_message = "🚀 All categories have been processed! Check final_summary.json for results."
    print(final_message)
    slack_message(webhook_url, final_message)