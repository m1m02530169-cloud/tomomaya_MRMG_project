#!/usr/bin/env python3
"""
SAM + MRMG 実験のワークフロー管理スクリプト
1. SAM データセット生成（必要な場合）
2. 複数レイヤーでの MRMG 実験
3. 結果分析・可視化
"""

import os
import sys
import argparse
import subprocess
import json
from pathlib import Path
from datetime import datetime

class WorkflowManager:
    def __init__(self, work_dir: str = "./"):
        self.work_dir = work_dir
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
    def check_sam_dataset(self, dataset_path: str = "/home/tomomaya/visa/visa_dataset_sam") -> bool:
        """SAM データセットが存在するか確認"""
        if not os.path.isdir(dataset_path):
            print(f"❌ SAM dataset not found: {dataset_path}")
            return False
        
        # クラスフォルダ数を確認
        classes = [d for d in os.listdir(dataset_path) if os.path.isdir(os.path.join(dataset_path, d))]
        if len(classes) < 8:  # 最低限のクラス数
            print(f"⚠️  Only {len(classes)} classes found in SAM dataset")
            return False
        
        print(f"✅ SAM dataset found with {len(classes)} classes")
        return True
    
    def generate_sam_dataset(self, script_path: str = "./generate_sam_dataset.py"):
        """SAM データセットを生成"""
        print("\n" + "="*60)
        print("STEP 1: Generating SAM Dataset")
        print("="*60)
        
        if not os.path.exists(script_path):
            print(f"❌ Script not found: {script_path}")
            return False
        
        try:
            result = subprocess.run(
                ["python", script_path],
                cwd=self.work_dir,
                capture_output=False,
                timeout=7200  # 2 hours timeout
            )
            
            if result.returncode != 0:
                print(f"❌ SAM dataset generation failed with code {result.returncode}")
                return False
            
            print("✅ SAM dataset generation completed")
            return True
        
        except subprocess.TimeoutExpired:
            print("❌ SAM dataset generation timeout")
            return False
        except Exception as e:
            print(f"❌ Error: {e}")
            return False
    
    def run_experiments(self, 
                       script_path: str = "./run_mrmg_sam_multilayer.py",
                       classes: list = None,
                       layers: str = "all",
                       max_workers: int = 1,
                       save_models: bool = False) -> bool:
        """複数レイヤー実験を実行"""
        print("\n" + "="*60)
        print("STEP 2: Running Multi-Layer MRMG Experiments with SAM")
        print("="*60)
        
        if not os.path.exists(script_path):
            print(f"❌ Script not found: {script_path}")
            return False
        
        cmd = ["python", script_path]
        
        if classes:
            cmd.extend(["--classes"] + classes)
        
        cmd.extend(["--layers", layers])
        cmd.extend(["--max-workers", str(max_workers)])
        
        if save_models:
            cmd.append("--save-models")
        
        try:
            result = subprocess.run(
                cmd,
                cwd=self.work_dir,
                capture_output=False,
                timeout=None  # No timeout for long experiments
            )
            
            if result.returncode != 0:
                print(f"❌ Experiments failed with code {result.returncode}")
                return False
            
            print("✅ Experiments completed")
            return True
        
        except Exception as e:
            print(f"❌ Error: {e}")
            return False
    
    def analyze_results(self,
                       results_dir: str = "./results_sam",
                       script_path: str = "./analyze_sam_results.py",
                       plots: bool = True,
                       csv: bool = True) -> bool:
        """結果を分析・可視化"""
        print("\n" + "="*60)
        print("STEP 3: Analyzing Results")
        print("="*60)
        
        if not os.path.exists(script_path):
            print(f"❌ Script not found: {script_path}")
            return False
        
        # 最新の結果ディレクトリを探す
        if not os.path.exists(results_dir):
            print(f"❌ Results directory not found: {results_dir}")
            return False
        
        # 最新の experiment_YYYYMMDD_HHMMSS ディレクトリを探す
        exp_dirs = [d for d in os.listdir(results_dir) 
                   if d.startswith("experiment_") and os.path.isdir(os.path.join(results_dir, d))]
        
        if not exp_dirs:
            print(f"❌ No experiment directories found in {results_dir}")
            return False
        
        latest_exp = sorted(exp_dirs)[-1]
        exp_path = os.path.join(results_dir, latest_exp)
        
        cmd = ["python", script_path, exp_path]
        
        if plots:
            cmd.append("--plots")
        
        if csv:
            cmd.append("--csv")
        
        try:
            result = subprocess.run(
                cmd,
                cwd=self.work_dir,
                capture_output=False,
                timeout=300  # 5 minutes
            )
            
            if result.returncode != 0:
                print(f"❌ Analysis failed with code {result.returncode}")
                return False
            
            print(f"\n✅ Analysis completed")
            print(f"📁 Results saved to: {exp_path}")
            return True
        
        except Exception as e:
            print(f"❌ Error: {e}")
            return False
    
    def run_full_pipeline(self,
                         generate_sam: bool = True,
                         classes: list = None,
                         layers: str = "all",
                         max_workers: int = 1,
                         save_models: bool = False):
        """フルパイプラインを実行"""
        print("\n" + "="*70)
        print("🚀 SAM + MRMG FULL PIPELINE")
        print("="*70)
        
        # Step 0: SAM データセット確認
        sam_dataset_exists = self.check_sam_dataset()
        
        if not sam_dataset_exists and generate_sam:
            print("\nGenerating SAM dataset...")
            if not self.generate_sam_dataset():
                print("❌ Failed to generate SAM dataset")
                return False
        elif not sam_dataset_exists:
            print("❌ SAM dataset not found and generation disabled")
            return False
        
        # Step 1: 実験実行
        if not self.run_experiments(
            classes=classes,
            layers=layers,
            max_workers=max_workers,
            save_models=save_models
        ):
            print("❌ Experiments failed")
            return False
        
        # Step 2: 分析
        if not self.analyze_results(plots=True, csv=True):
            print("❌ Analysis failed")
            return False
        
        print("\n" + "="*70)
        print("✨ PIPELINE COMPLETED SUCCESSFULLY")
        print("="*70 + "\n")
        return True

# ==================== Main ====================
def main():
    parser = argparse.ArgumentParser(
        description="Full workflow: SAM dataset → MRMG experiments → Results analysis"
    )
    
    parser.add_argument(
        "--skip-sam-gen",
        action="store_true",
        help="Skip SAM dataset generation (assume it exists)"
    )
    parser.add_argument(
        "--classes",
        nargs="+",
        default=None,
        help="Classes to run (default: all VisA classes)"
    )
    parser.add_argument(
        "--layers",
        choices=["early", "middle", "late", "all"],
        default="all",
        help="Layer selection"
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=1,
        help="Number of parallel workers"
    )
    parser.add_argument(
        "--save-models",
        action="store_true",
        help="Save trained feature extraction models"
    )
    parser.add_argument(
        "--work-dir",
        default="/home/tomomaya/kazuk/uninet+MRMG",
        help="Working directory"
    )
    parser.add_argument(
        "--step",
        choices=["all", "gen", "run", "analyze"],
        default="all",
        help="Which step to run"
    )
    
    args = parser.parse_args()
    
    manager = WorkflowManager(args.work_dir)
    
    if args.step in ["gen", "all"]:
        if args.skip_sam_gen:
            print("⏭️  Skipping SAM dataset generation")
        else:
            if not manager.generate_sam_dataset():
                print("❌ SAM generation failed")
                return
    
    if args.step in ["run", "all"]:
        if not manager.run_experiments(
            classes=args.classes,
            layers=args.layers,
            max_workers=args.max_workers,
            save_models=args.save_models
        ):
            print("❌ Experiments failed")
            return
    
    if args.step in ["analyze", "all"]:
        if not manager.analyze_results():
            print("❌ Analysis failed")
            return
    
    print("\n✨ WORKFLOW COMPLETED\n")

if __name__ == "__main__":
    main()
