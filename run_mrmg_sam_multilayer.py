#run_mrmg_sam_multilayer.py
#!/usr/bin/env python3
"""
SAM前処理を使用したMRMGの複数レイヤー実験スクリプト
各クラスと複数のレイヤーに対して、AUCを計算して比較する
"""

import os
import sys
import argparse
import json
import csv
import numpy as np
import time
from datetime import datetime
import concurrent.futures
from pathlib import Path
import requests

# TensorFlow/Keras
import tensorflow as tf
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.models import Model
from tensorflow.keras import backend as K

# Scikit-learn
from sklearn.neighbors import LocalOutlierFactor

# Import from local modules
from visa_layer_trial_sam import run_trial

# ==================== Configuration ====================
CLASS_NAMES = [
    "candle", "capsules", "cashew",
    "chewinggum", "fryum", "macaroni1", "macaroni2",
    "pcb1", "pcb2", "pcb3", "pcb4", "pipe_fryum", 
]

# ResNet50 は約177層のレイヤーを持つ
# 複数レイヤーでの実験を効率的に行うために、主要なレイヤーを選定
LAYER_RANGES = {
    "early": list(range(10, 40, 5)),      # Early layers: 10, 15, 20, ..., 35
    "middle": list(range(45, 95, 5)),     # Middle layers: 45, 50, ..., 90
    "late": list(range(100, 160, 5)),     # Late layers: 100, 105, ..., 155
    "all": list(range(0, 177, 1))        # All: 0, 1, 2, ..., 170
}

DEFAULT_LAYERS = "all"  # デフォルトは全レイヤー（1ステップ間隔）
DEFAULT_WEBHOOK_URL = "https://hooks.slack.com/services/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"

# ==================== Result Management ====================
class ExperimentManager:
    def __init__(self, output_base_dir="./results_sam", webhook_url=None):
        self.output_base_dir = output_base_dir
        self.webhook_url = webhook_url
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.experiment_dir = os.path.join(output_base_dir, f"experiment_{self.timestamp}")
        os.makedirs(self.experiment_dir, exist_ok=True)
        
        self.results = {}
        self.summary_file = os.path.join(self.experiment_dir, "summary.json")
        self.csv_file = os.path.join(self.experiment_dir, "results.csv")
        
    def log_result(self, classname, layer_index, auc):
        """実験結果を記録"""
        if classname not in self.results:
            self.results[classname] = {}
        self.results[classname][layer_index] = auc
        
    def save_summary(self):
        """JSON形式でサマリーを保存"""
        with open(self.summary_file, 'w') as f:
            json.dump(self.results, f, indent=2)
        print(f"✅ Summary saved: {self.summary_file}")
        
    def save_csv(self):
        """CSV形式で結果を保存"""
        with open(self.csv_file, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(["ClassName", "LayerIndex", "AUC"])
            
            for classname in sorted(self.results.keys()):
                for layer_index in sorted(self.results[classname].keys()):
                    auc = self.results[classname][layer_index]
                    writer.writerow([classname, layer_index, auc])
        print(f"✅ CSV saved: {self.csv_file}")
        
    def print_best_layers(self):
        """各クラスの最適層を表示"""
        print("\n" + "="*60)
        print("BEST LAYERS FOR EACH CLASS (SAM + MRMG)")
        print("="*60)
        
        best_results = []
        for classname in sorted(self.results.keys()):
            layers = self.results[classname]
            best_layer = max(layers.items(), key=lambda x: x[1])
            best_results.append((classname, best_layer[0], best_layer[1]))
            print(f"{classname:15s} -> Layer {best_layer[0]:3d}: AUC = {best_layer[1]:.4f}")
        
        # Overall best
        all_results = []
        for classname, layers in self.results.items():
            for layer, auc in layers.items():
                all_results.append((classname, layer, auc))
        
        if all_results:
            best = max(all_results, key=lambda x: x[2])
            print(f"\n🏆 OVERALL BEST: {best[0]} at Layer {best[1]} with AUC = {best[2]:.4f}")
        print("="*60 + "\n")
        
        # Slackに送信
        if self.webhook_url:
            self.send_to_slack(best_results, best if all_results else None)
    
    def send_to_slack(self, best_results, overall_best):
        """Slackにクラスごとの最高AUCとLayerを送信"""
        try:
            # メッセージの構築
            message_text = "🎯 *MRMG + SAM 実験結果*\n\n"
            message_text += "*クラスごとの最高AUC:*\n"
            
            for classname, best_layer, best_auc in sorted(best_results):
                message_text += f"• {classname}: Layer {best_layer} → AUC = {best_auc:.4f}\n"
            
            if overall_best:
                message_text += f"\n🏆 *全体最高*: {overall_best[0]} at Layer {overall_best[1]} → AUC = {overall_best[2]:.4f}"
            
            # Slack Webhook にPOST
            payload = {
                "text": message_text
            }
            
            response = requests.post(
                self.webhook_url,
                json=payload,
                timeout=10
            )
            
            if response.status_code == 200:
                print("✅ Slack に結果を送信しました")
            else:
                print(f"⚠️  Slack送信エラー: {response.status_code}")
        
        except Exception as e:
            print(f"❌ Slack送信失敗: {str(e)}")
        
        if all_results:
            best = max(all_results, key=lambda x: x[2])
            print(f"\n🏆 OVERALL BEST: {best[0]} at Layer {best[1]} with AUC = {best[2]:.4f}")
        print("="*60 + "\n")

# ==================== Experiment Runner ====================
def run_single_experiment(classname, layer_index, output_dir, save_model=False):
    """単一のクラス・レイヤー組み合わせで実験を実行"""
    try:
        print(f"\n[Running] {classname:15s} Layer {layer_index:3d}")
        
        # SAM + 特徴抽出 + LOF のパイプライン
        model_path = None
        if save_model:
            model_dir = os.path.join("models_sam", classname)
            os.makedirs(model_dir, exist_ok=True)
            model_path = os.path.join(model_dir, f"{classname}_layer{layer_index}.keras")
        
        auc = run_trial(classname, layer_index, output_dir, save_model=model_path)
        print(f"[Success] {classname:15s} Layer {layer_index:3d}: AUC = {auc:.4f}")
        
        return (classname, layer_index, auc, True, None)
    
    except Exception as e:
        print(f"[ERROR] {classname:15s} Layer {layer_index:3d}: {str(e)}")
        return (classname, layer_index, 0.0, False, str(e))

# ==================== Main ====================
def main():
    parser = argparse.ArgumentParser(
        description="Run MRMG with SAM preprocessing on multiple layers"
    )
    parser.add_argument(
        "--classes", 
        nargs="+", 
        default=CLASS_NAMES,
        help="Classes to run (default: all VisA classes)"
    )
    parser.add_argument(
        "--layers",
        choices=list(LAYER_RANGES.keys()),
        default=DEFAULT_LAYERS,
        help=f"Layer selection: {list(LAYER_RANGES.keys())}"
    )
    parser.add_argument(
        "--custom-layers",
        nargs="+",
        type=int,
        default=None,
        help="Custom layer indices (overrides --layers)"
    )
    parser.add_argument(
        "--output-dir",
        default="./results_sam",
        help="Output directory for results"
    )
    parser.add_argument(
        "--save-models",
        action="store_true",
        help="Save trained feature extraction models"
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=1,
        help="Number of parallel workers (1 for sequential)"
    )
    parser.add_argument(
        "--webhook-url",
        type=str,
        default=DEFAULT_WEBHOOK_URL,
        help="Slack webhook URL for sending results"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what will be run without executing"
    )
    
    args = parser.parse_args()
    
    # レイヤーの決定
    if args.custom_layers:
        layers = args.custom_layers
    else:
        layers = LAYER_RANGES[args.layers]
    
    classes = args.classes
    
    print("\n" + "="*60)
    print("MRMG + SAM Multi-Layer Experiment")
    print("="*60)
    print(f"Classes: {len(classes)} -> {', '.join(classes[:3])}...")
    print(f"Layers: {len(layers)} -> {layers[:5]}...")
    print(f"Output: {args.output_dir}")
    print(f"Max Workers: {args.max_workers}")
    print("="*60 + "\n")
    
    # 実験タスクリスト
    tasks = []
    for classname in classes:
        for layer_index in layers:
            tasks.append((classname, layer_index))
    
    print(f"📋 Total tasks: {len(tasks)}\n")
    
    if args.dry_run:
        print("[DRY RUN] Would run the following tasks:")
        for i, (classname, layer_index) in enumerate(tasks[:10], 1):
            print(f"  {i}. {classname:15s} Layer {layer_index:3d}")
        if len(tasks) > 10:
            print(f"  ... and {len(tasks) - 10} more tasks")
        return
    
    # 実験管理
    manager = ExperimentManager(args.output_dir, webhook_url=args.webhook_url)
    
    # 実験実行
    start_time = time.time()
    
    if args.max_workers == 1:
        # Sequential execution
        for i, (classname, layer_index) in enumerate(tasks, 1):
            print(f"\n[{i}/{len(tasks)}]", end="")
            result = run_single_experiment(classname, layer_index, manager.experiment_dir, args.save_models)
            if result[3]:  # success flag
                manager.log_result(result[0], result[1], result[2])
    else:
        # Parallel execution
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_workers) as executor:
            futures = {
                executor.submit(run_single_experiment, classname, layer_index, 
                               manager.experiment_dir, args.save_models): (classname, layer_index)
                for classname, layer_index in tasks
            }
            
            completed = 0
            for future in concurrent.futures.as_completed(futures):
                classname, layer_index = futures[future]
                try:
                    result = future.result()
                    if result[3]:  # success flag
                        manager.log_result(result[0], result[1], result[2])
                    completed += 1
                    print(f"\n[{completed}/{len(tasks)}] Completed: {classname} Layer {layer_index}")
                except Exception as e:
                    print(f"[ERROR] {classname} Layer {layer_index}: {str(e)}")
    
    elapsed = time.time() - start_time
    
    # 結果保存
    manager.save_summary()
    manager.save_csv()
    manager.print_best_layers()
    
    print(f"\n⏱️  Total time: {elapsed/3600:.2f} hours ({elapsed/60:.1f} minutes)")
    print(f"📁 Results saved to: {manager.experiment_dir}\n")

if __name__ == "__main__":
    main()
