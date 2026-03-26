#!/usr/bin/env python3
"""
SAM + MRMG 実験結果の分析・可視化ツール
複数レイヤー実験の結果を比較し、最適な層を特定する
"""

import os
import json
import csv
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Tuple
import argparse

class ResultAnalyzer:
    def __init__(self, results_dir: str):
        self.results_dir = results_dir
        self.summary_file = os.path.join(results_dir, "summary.json")
        self.csv_file = os.path.join(results_dir, "results.csv")
        
        self.results = {}
        self.load_results()
        
    def load_results(self):
        """結果ファイルを読み込む"""
        if os.path.exists(self.summary_file):
            with open(self.summary_file, 'r') as f:
                self.results = json.load(f)
            print(f"✅ Loaded {len(self.results)} classes from {self.summary_file}")
        else:
            raise FileNotFoundError(f"Summary file not found: {self.summary_file}")
    
    def get_best_layers(self) -> Dict[str, Tuple[int, float]]:
        """各クラスの最適層とAUCを取得"""
        best = {}
        for classname, layers in self.results.items():
            if not layers:
                continue
            layer_idx, auc = max(layers.items(), key=lambda x: x[1])
            best[classname] = (int(layer_idx), float(auc))
        return best
    
    def get_overall_best(self) -> Tuple[str, int, float]:
        """全体で最良の結果を取得"""
        best = None
        best_auc = -1
        
        for classname, layers in self.results.items():
            for layer_idx, auc in layers.items():
                if auc > best_auc:
                    best_auc = auc
                    best = (classname, int(layer_idx), float(auc))
        
        return best if best else (None, None, None)
    
    def get_layer_statistics(self) -> Dict[int, List[float]]:
        """各レイヤーのAUC統計量を計算（複数クラス間での比較）"""
        layer_stats = {}
        
        for classname, layers in self.results.items():
            for layer_idx, auc in layers.items():
                layer_idx = int(layer_idx)
                if layer_idx not in layer_stats:
                    layer_stats[layer_idx] = []
                layer_stats[layer_idx].append(float(auc))
        
        return {
            layer: {
                'mean': np.mean(aucs),
                'std': np.std(aucs),
                'min': np.min(aucs),
                'max': np.max(aucs),
                'count': len(aucs)
            }
            for layer, aucs in layer_stats.items()
        }
    
    def print_summary(self):
        """サマリーを表示"""
        print("\n" + "="*70)
        print("RESULTS SUMMARY: SAM + MRMG Multi-Layer Experiment")
        print("="*70)
        
        # 各クラスの最適層
        print("\n📊 BEST LAYER FOR EACH CLASS:")
        print("-" * 70)
        print(f"{'Class':<20} {'Best Layer':<15} {'AUC':<15}")
        print("-" * 70)
        
        best_layers = self.get_best_layers()
        for classname in sorted(best_layers.keys()):
            layer, auc = best_layers[classname]
            print(f"{classname:<20} {layer:<15} {auc:.4f}")
        
        # 全体ベスト
        overall_best = self.get_overall_best()
        print("\n" + "-" * 70)
        print(f"🏆 OVERALL BEST: {overall_best[0]} at Layer {overall_best[1]} → AUC = {overall_best[2]:.4f}")
        print("="*70 + "\n")
    
    def plot_layer_comparison(self, output_file: str = "layer_comparison.png"):
        """各クラスのレイヤー別AUCプロット"""
        fig, axes = plt.subplots(3, 4, figsize=(20, 12))
        axes = axes.flatten()
        
        for idx, (classname, layers) in enumerate(sorted(self.results.items())):
            if idx >= len(axes):
                break
            
            ax = axes[idx]
            layer_indices = sorted([int(l) for l in layers.keys()])
            aucs = [layers[str(l)] for l in layer_indices]
            
            ax.plot(layer_indices, aucs, 'o-', linewidth=2, markersize=6)
            ax.set_title(f"{classname}\n(Best: Layer {layer_indices[np.argmax(aucs)]} → AUC={max(aucs):.4f})", 
                        fontsize=10, fontweight='bold')
            ax.set_xlabel("Layer Index")
            ax.set_ylabel("AUC")
            ax.grid(True, alpha=0.3)
            ax.set_ylim([0, 1.0])
        
        # 余った軸を非表示
        for idx in range(len(self.results), len(axes)):
            axes[idx].set_visible(False)
        
        plt.tight_layout()
        plt.savefig(output_file, dpi=150, bbox_inches='tight')
        print(f"✅ Plot saved: {output_file}")
        plt.close()
    
    def plot_layer_heatmap(self, output_file: str = "layer_heatmap.png"):
        """クラス × レイヤーのヒートマップ"""
        # データ準備
        classes = sorted(self.results.keys())
        all_layers = set()
        for layers in self.results.values():
            all_layers.update(int(l) for l in layers.keys())
        all_layers = sorted(all_layers)
        
        # Matrix を作成
        matrix = np.zeros((len(classes), len(all_layers)))
        for i, classname in enumerate(classes):
            for j, layer in enumerate(all_layers):
                layer_str = str(layer)
                if layer_str in self.results[classname]:
                    matrix[i, j] = self.results[classname][layer_str]
                else:
                    matrix[i, j] = np.nan
        
        # Heatmap
        fig, ax = plt.subplots(figsize=(20, 10))
        im = ax.imshow(matrix, cmap='RdYlGn', vmin=0, vmax=1, aspect='auto')
        
        ax.set_xticks(np.arange(len(all_layers)))
        ax.set_yticks(np.arange(len(classes)))
        ax.set_xticklabels(all_layers, rotation=45, ha='right')
        ax.set_yticklabels(classes)
        
        ax.set_xlabel("Layer Index", fontsize=12, fontweight='bold')
        ax.set_ylabel("Class", fontsize=12, fontweight='bold')
        ax.set_title("SAM + MRMG: AUC Heatmap (Class vs Layer)", fontsize=14, fontweight='bold')
        
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label("AUC", fontsize=11, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(output_file, dpi=150, bbox_inches='tight')
        print(f"✅ Heatmap saved: {output_file}")
        plt.close()
    
    def plot_layer_statistics(self, output_file: str = "layer_statistics.png"):
        """各レイヤーの統計量（平均AUC ± 標準偏差）"""
        stats = self.get_layer_statistics()
        
        layers = sorted(stats.keys())
        means = [stats[l]['mean'] for l in layers]
        stds = [stats[l]['std'] for l in layers]
        
        fig, ax = plt.subplots(figsize=(14, 6))
        ax.errorbar(layers, means, yerr=stds, fmt='o-', capsize=5, capthick=2, 
                   linewidth=2, markersize=6, label='Mean ± Std')
        ax.fill_between(layers, 
                        np.array(means) - np.array(stds), 
                        np.array(means) + np.array(stds),
                        alpha=0.2)
        
        ax.set_xlabel("Layer Index", fontsize=12, fontweight='bold')
        ax.set_ylabel("AUC", fontsize=12, fontweight='bold')
        ax.set_title("Mean AUC Across Classes by Layer (SAM + MRMG)", 
                    fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.set_ylim([0, 1.0])
        ax.legend(fontsize=11)
        
        plt.tight_layout()
        plt.savefig(output_file, dpi=150, bbox_inches='tight')
        print(f"✅ Statistics plot saved: {output_file}")
        plt.close()
    
    def export_csv(self, output_file: str = "detailed_results.csv"):
        """詳細結果をCSVでエクスポート"""
        with open(output_file, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(["Class", "Layer", "AUC"])
            
            for classname in sorted(self.results.keys()):
                for layer_str in sorted(self.results[classname].keys(), 
                                       key=lambda x: int(x)):
                    layer = int(layer_str)
                    auc = self.results[classname][layer_str]
                    writer.writerow([classname, layer, auc])
        
        print(f"✅ CSV exported: {output_file}")
    
    def get_recommendations(self) -> str:
        """推奨値を生成"""
        recs = []
        recs.append("📋 RECOMMENDATIONS:\n")
        
        best_layers = self.get_best_layers()
        
        # Overall best
        overall = self.get_overall_best()
        recs.append(f"1. BEST MODEL: {overall[0]} at Layer {overall[1]} (AUC={overall[2]:.4f})\n")
        
        # Per-class recommendations
        recs.append("2. PER-CLASS OPTIMAL LAYERS:\n")
        for classname in sorted(best_layers.keys()):
            layer, auc = best_layers[classname]
            recs.append(f"   - {classname}: Layer {layer} (AUC={auc:.4f})\n")
        
        # Layer statistics
        stats = self.get_layer_statistics()
        best_overall_layer = max(stats.items(), key=lambda x: x[1]['mean'])
        recs.append(f"\n3. MOST CONSISTENT LAYER (by mean AUC): Layer {best_overall_layer[0]} ")
        recs.append(f"(mean={best_overall_layer[1]['mean']:.4f}, std={best_overall_layer[1]['std']:.4f})\n")
        
        return "".join(recs)

# ==================== Main ====================
def main():
    parser = argparse.ArgumentParser(
        description="Analyze and visualize MRMG + SAM multi-layer experiment results"
    )
    parser.add_argument(
        "results_dir",
        help="Directory containing experiment results (must have summary.json)"
    )
    parser.add_argument(
        "--plots",
        action="store_true",
        help="Generate visualization plots"
    )
    parser.add_argument(
        "--csv",
        action="store_true",
        help="Export detailed results to CSV"
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Output directory for plots and CSVs (default: same as results_dir)"
    )
    
    args = parser.parse_args()
    
    if not os.path.isdir(args.results_dir):
        print(f"❌ Results directory not found: {args.results_dir}")
        return
    
    output_dir = args.output_dir or args.results_dir
    os.makedirs(output_dir, exist_ok=True)
    
    # 分析開始
    analyzer = ResultAnalyzer(args.results_dir)
    
    # サマリー表示
    analyzer.print_summary()
    
    # 推奨値
    print(analyzer.get_recommendations())
    
    # プロット生成
    if args.plots:
        print("\n🎨 Generating plots...")
        analyzer.plot_layer_comparison(os.path.join(output_dir, "layer_comparison.png"))
        analyzer.plot_layer_heatmap(os.path.join(output_dir, "layer_heatmap.png"))
        analyzer.plot_layer_statistics(os.path.join(output_dir, "layer_statistics.png"))
    
    # CSV エクスポート
    if args.csv:
        analyzer.export_csv(os.path.join(output_dir, "detailed_results.csv"))

if __name__ == "__main__":
    main()
