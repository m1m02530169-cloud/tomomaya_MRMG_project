#visa_layer_main.py
# 各クラスごとに全レイヤーを試行し、最良のAUCを記録するスクリプト

import os
import subprocess
import json
import requests
from tensorflow.keras import backend as K

# Slack送信用
def slack_message(webhook_url, text):
    try:
        requests.post(webhook_url, json={"text": text})
    except Exception as e:
        print("Slack送信失敗:", e)

if __name__ == "__main__":
    #categories = ["candle", "capsules", "cashew", "chewinggum", "fryum", "macaroni1", "macaroni2", "pcb1", "pcb2", "pcb3", "pcb4", "pipe_fryum"]
    categories = ["capsules"]
    
    webhook_url = "https://hooks.slack.com/services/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"  # ←適宜変更
    output_dir = "./results"
    os.makedirs(output_dir, exist_ok=True)

    all_results = {}

    for cls in categories:
        best_auc = -1
        best_layer = -1

        slack_message(webhook_url, f"開始: {cls}")
        print(f"=== Category: {cls} ===")

        for layer_index in range(177):
            K.clear_session()  # GPUメモリリーク防止
            print(f"--- Running Layer {layer_index} ---")

            cmd = [
                "python", 
                "visa_layer_trial_2.py",
                "--classname", cls,
                "--layer_index", str(layer_index),
                "--output_dir", output_dir
            ]

            env = os.environ.copy()
            env["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"

            result = subprocess.run(cmd, capture_output=True, text=True, env=env)

            if result.returncode != 0:
                print(f"Error at layer {layer_index}:", result.stderr)
                continue

            lines = result.stdout.strip().splitlines()
            auc = None
            for line in reversed(lines):
                if "AUC:" in line:
                    auc = float(line.split("AUC:")[1].strip())
                    break

            if auc is None:
                print(f"[!] AUCが取得できません (Layer {layer_index})")
                continue

            if auc > best_auc:
                best_auc = auc
                best_layer = layer_index

        all_results[cls] = {"best_layer": best_layer, "best_auc": best_auc}
        slack_message(webhook_url, f"✅ {cls} | Best Layer={best_layer}, AUC={best_auc:.4f}")

    with open(os.path.join(output_dir, "final_summary.json"), "w") as f:
        json.dump(all_results, f, indent=4)

    slack_message(webhook_url, "🚀 全クラスの探索完了！結果は final_summary.json を確認。")
    print("完了")
