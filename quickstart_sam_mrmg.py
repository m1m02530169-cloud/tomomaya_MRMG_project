#!/usr/bin/env python3
"""
🚀 SAM + MRMG クイックスタート

このスクリプトはSAM前処理を使用したMRMGの複数レイヤー実験を
最小限の設定で開始できるテンプレートです。

使用例：
  python quickstart_sam_mrmg.py
"""

import os
import subprocess
import sys
from pathlib import Path

def check_environment():
    """環境確認"""
    print("\n" + "="*60)
    print("🔍 Checking environment...")
    print("="*60)
    
    checks = {
        "SAM weights": "/home/tomomaya/kazuk/uninet+MRMG/sam_vit_b_01ec64.pth",
        "SAM dataset": "/home/tomomaya/visa/visa_dataset_sam",
        "MRMG module": "./MRMG.py",
        "Data loader": "./data_load.py",
    }
    
    all_ok = True
    for name, path in checks.items():
        exists = os.path.exists(path)
        status = "✅" if exists else "❌"
        print(f"  {status} {name}: {path}")
        if not exists and "SAM dataset" not in name:
            all_ok = False
    
    if not all_ok:
        print("\n❌ Some required files are missing!")
        return False
    
    return True

def ask_configuration():
    """ユーザーに設定を質問"""
    print("\n" + "="*60)
    print("⚙️  Configuration")
    print("="*60)
    
    # レイヤー選択
    print("\nSelect layer range:")
    print("  1) Early (10-35)")
    print("  2) Middle (45-90)")
    print("  3) Late (100-155)")
    print("  4) All (step=10)")
    print("  5) Custom")
    
    choice = input("\nEnter choice (1-5) [default: 4]: ").strip() or "4"
    
    layer_map = {
        "1": "early",
        "2": "middle",
        "3": "late",
        "4": "all",
        "5": "custom"
    }
    
    layers = layer_map.get(choice, "all")
    
    if layers == "custom":
        custom = input("Enter layer indices (space-separated, e.g., '10 20 30'): ").strip()
        custom_layers = custom.split()
    else:
        custom_layers = None
    
    # ワーカー数
    print(f"\nNumber of parallel workers:")
    print("  1) Sequential (1 worker)")
    print("  2) Dual (2 workers)")
    print("  4) Quad (4 workers)")
    
    worker_choice = input("\nEnter choice (1/2/4) [default: 1]: ").strip() or "1"
    max_workers = int(worker_choice)
    
    # クラス選択
    print(f"\nClasses to run:")
    print("  1) All classes (12)")
    print("  2) Subset (PCB only)")
    print("  3) Single class")
    
    class_choice = input("\nEnter choice (1-3) [default: 1]: ").strip() or "1"
    
    classes = None
    if class_choice == "2":
        classes = ["pcb1", "pcb2", "pcb3", "pcb4"]
    elif class_choice == "3":
        classes = [input("Enter class name (e.g., 'candle'): ").strip()]
    
    # モデル保存
    save_models = input("\nSave trained models? (y/n) [default: n]: ").strip().lower() == "y"
    
    return {
        "layers": layers,
        "custom_layers": custom_layers,
        "max_workers": max_workers,
        "classes": classes,
        "save_models": save_models
    }

def build_command(config):
    """設定からコマンドを構築"""
    cmd = ["python", "run_mrmg_sam_multilayer.py"]
    
    if config["custom_layers"]:
        cmd.extend(["--custom-layers"] + config["custom_layers"])
    else:
        cmd.extend(["--layers", config["layers"]])
    
    if config["classes"]:
        cmd.extend(["--classes"] + config["classes"])
    
    cmd.extend(["--max-workers", str(config["max_workers"])])
    
    if config["save_models"]:
        cmd.append("--save-models")
    
    return cmd

def run_experiment(cmd):
    """実験を実行"""
    print("\n" + "="*60)
    print("🚀 Running experiment...")
    print("="*60)
    print(f"\nCommand: {' '.join(cmd)}\n")
    
    try:
        result = subprocess.run(cmd, check=True)
        return result.returncode == 0
    except subprocess.CalledProcessError as e:
        print(f"\n❌ Error: {e}")
        return False

def analyze_results():
    """結果を分析"""
    print("\n" + "="*60)
    print("📊 Analyzing results...")
    print("="*60)
    
    # 最新の結果ディレクトリを探す
    results_dir = "./results_sam"
    if not os.path.exists(results_dir):
        print("❌ Results directory not found")
        return
    
    exp_dirs = [d for d in os.listdir(results_dir) 
               if d.startswith("experiment_")]
    
    if not exp_dirs:
        print("❌ No experiment results found")
        return
    
    latest = sorted(exp_dirs)[-1]
    exp_path = os.path.join(results_dir, latest)
    
    cmd = ["python", "analyze_sam_results.py", exp_path, "--plots", "--csv"]
    
    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as e:
        print(f"❌ Analysis failed: {e}")

def main():
    print("\n")
    print("  ╔════════════════════════════════════════╗")
    print("  ║  🎯 SAM + MRMG Multi-Layer Framework   ║")
    print("  ║      Quick Start Guide                 ║")
    print("  ╚════════════════════════════════════════╝")
    print("")
    
    # 環境確認
    if not check_environment():
        print("\n⚠️  Fix the issues above and try again.")
        sys.exit(1)
    
    # 設定取得
    config = ask_configuration()
    
    # コマンド構築
    cmd = build_command(config)
    
    # 実行確認
    print("\n" + "="*60)
    print("📋 Summary")
    print("="*60)
    print(f"  Layers: {config['layers'] if not config['custom_layers'] else f\"Custom: {config['custom_layers']}\"}")
    print(f"  Classes: {config['classes'] if config['classes'] else 'All (12 classes)'}")
    print(f"  Workers: {config['max_workers']}")
    print(f"  Save Models: {'Yes' if config['save_models'] else 'No'}")
    
    proceed = input("\n\nProceed with these settings? (y/n) [default: y]: ").strip().lower() != "n"
    
    if not proceed:
        print("\n✌️  Cancelled.\n")
        return
    
    # 実験実行
    if run_experiment(cmd):
        # 結果分析
        analyze = input("\nAnalyze results? (y/n) [default: y]: ").strip().lower() != "n"
        if analyze:
            analyze_results()
        
        print("\n" + "="*60)
        print("✨ COMPLETED SUCCESSFULLY!")
        print("="*60)
        print("\n📁 Check './results_sam/' for detailed results\n")
    else:
        print("\n❌ Experiment failed\n")
        sys.exit(1)

if __name__ == "__main__":
    main()
