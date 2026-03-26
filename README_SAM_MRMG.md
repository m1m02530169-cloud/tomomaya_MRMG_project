# SAM + MRMG 複数レイヤー実験システム

## 概要

このシステムは、Segment Anything Model (SAM) でマスク処理した画像を使用して、MRMG（LOFと重心最短距離削減手法の組み合わせ）モデルの複数レイヤーでのAUCを比較し、最適な層を特定するものです。

## 主な特徴

- **SAM前処理**: Segment Anything Modelで前景抽出を行い、ノイズを削減
- **複数レイヤー対応**: ResNet50の0〜176層から複数のレイヤーを自動で試験
- **並列処理**: CPUやGPUを活用した効率的な実験実行
- **自動分析**: 実験結果の自動集約、可視化、推奨値の生成

## ファイル構成

```
kazuk/uninet+MRMG/
├── generate_sam_dataset.py          # SAMデータセット生成スクリプト
├── visa_layer_trial_sam.py          # SAM統合版のMRMG実装
├── run_mrmg_sam_multilayer.py       # 複数レイヤー実験管理スクリプト
├── analyze_sam_results.py           # 結果分析・可視化ツール
├── workflow_sam_mrmg.py             # フルパイプライン管理スクリプト
├── MRMG.py                          # MRMG コアアルゴリズム
├── data_load.py                     # データロード関数
├── sam_vit_b_01ec64.pth             # SAM重みファイル
└── results_sam/                     # 実験結果の出力ディレクトリ
    └── experiment_YYYYMMDD_HHMMSS/
        ├── summary.json             # 全クラス・全レイヤーの結果
        ├── results.csv              # CSV形式の結果
        └── [クラス名]_layer[N]_scores.csv  # レイヤー別スコア
```

## 使用方法

### 1. SAMデータセットの確認/生成

既にSAM処理済みデータ（`/home/tomomaya/visa/visa_dataset_sam`）が存在します。

必要に応じて再生成する場合：
```bash
python generate_sam_dataset.py
```

### 2. 複数レイヤー実験の実行

#### 基本的な実行（全レイヤー、全クラス）
```bash
python run_mrmg_sam_multilayer.py
```

#### レイヤー範囲を指定
```bash
# Early layers (10-35)
python run_mrmg_sam_multilayer.py --layers early

# Middle layers (45-90)
python run_mrmg_sam_multilayer.py --layers middle

# Late layers (100-155)
python run_mrmg_sam_multilayer.py --layers late

# Custom layers
python run_mrmg_sam_multilayer.py --custom-layers 10 20 30 40 50 60 70 80 90 100
```

#### 特定クラスのみ実行
```bash
python run_mrmg_sam_multilayer.py --classes pcb1 pcb2 candle capsules
```

#### 並列処理の有効化
```bash
# 4並列で実行（GPUメモリに注意）
python run_mrmg_sam_multilayer.py --max-workers 4
```

#### モデルを保存する場合
```bash
python run_mrmg_sam_multilayer.py --save-models
```

#### Dry runで確認（実行せずにチェック）
```bash
python run_mrmg_sam_multilayer.py --dry-run
```

### 3. 結果の分析

実験完了後、自動的に分析が実行されます。

手動で分析を実行する場合：
```bash
# 最新の実験結果を分析
python analyze_sam_results.py ./results_sam/experiment_YYYYMMDD_HHMMSS --plots --csv
```

### 4. フルパイプラインの実行

1つのコマンドで全手順を実行：
```bash
# 全ステップを実行
python workflow_sam_mrmg.py

# SAM生成をスキップ
python workflow_sam_mrmg.py --skip-sam-gen

# 特定クラスのみ、Early layersで実行
python workflow_sam_mrmg.py --skip-sam-gen --classes pcb1 pcb2 candle --layers early

# マルチワーカーで実行
python workflow_sam_mrmg.py --skip-sam-gen --max-workers 4
```

## 出力結果

### summary.json
```json
{
  "pcb1": {
    "10": 0.85,
    "20": 0.87,
    "30": 0.89,
    ...
  },
  "pcb2": {
    ...
  }
}
```

### 可視化出力
- `layer_comparison.png`: クラス別のレイヤー別AUCプロット
- `layer_heatmap.png`: クラス×レイヤーのAUCヒートマップ
- `layer_statistics.png`: 各レイヤーの平均AUC（複数クラス間統計）

### 推奨値の例
```
1. BEST MODEL: pcb1 at Layer 80 (AUC=0.9234)
2. PER-CLASS OPTIMAL LAYERS:
   - pcb1: Layer 80 (AUC=0.9234)
   - pcb2: Layer 75 (AUC=0.9105)
   - candle: Layer 90 (AUC=0.8756)
   ...
3. MOST CONSISTENT LAYER: Layer 85 (mean=0.8945, std=0.0123)
```

## ResNet50のレイヤー情報

ResNet50は以下の構成：
- **Layer 0-8**: Input + Conv層
- **Layer 10-50**: Early residual blocks（低レベル特徴）
- **Layer 60-100**: Middle residual blocks（中レベル特徴）
- **Layer 110-170**: Deep residual blocks（高レベル特徴）
- **Layer 176**: Global Average Pooling

## パフォーマンス最適化

### GPU使用
- デフォルトでGPUが自動的に使用されます
- CUDAメモリ不足の場合は `--max-workers 1` に設定

### 計算時間の目安
- 1クラス × 1レイヤー: 3-5分
- 12クラス × 全レイヤー（17層）: 約10時間
- 12クラス × Early/Middle/Late（~30層）: 約15-20時間

### メモリ要件
- 最小: 8GB GPU メモリ
- 推奨: 16GB+ GPU メモリ

## トラブルシューティング

### CUDAメモリ不足エラー
```bash
# 並列数を減らす
python run_mrmg_sam_multilayer.py --max-workers 1
```

### SAMデータセットが見つからない
```bash
# データセットを生成
python generate_sam_dataset.py
```

### 途中で実験が停止した場合
```bash
# 既存の結果から分析を実行（実験は実行しない）
python workflow_sam_mrmg.py --step analyze
```

## 実装の詳細

### SAM統合版MRMG (`visa_layer_trial_sam.py`)
- 各画像をSAMでマスク処理して前景抽出
- ResNet50の指定レイヤーで特徴抽出
- LOFで異常スコアを計算
- 重心最短距離削減手法で特徴量を段階的に削減
- 各削減ステップでAUCを計算

### 複数レイヤー実験管理 (`run_mrmg_sam_multilayer.py`)
- クラス×レイヤーの全組み合わせを自動実行
- 並列処理に対応
- 進捗表示とエラーハンドリング
- JSON/CSV形式で結果を保存

### 結果分析 (`analyze_sam_results.py`)
- 各クラスの最適層を特定
- 複数クラス間でのレイヤー統計を計算
- 可視化グラフを生成
- 推奨値を提示

## 今後の拡張予定

- [ ] SAMのプロンプト最適化（クラス別bbox調整）
- [ ] 複数のSAM プロンプト戦略の比較
- [ ] ハイパーパラメータ自動最適化
- [ ] CPU-only 実行オプション
- [ ] リモート実行（スケーラビリティ）

## 参考文献

- Segment Anything Model: https://github.com/facebookresearch/segment-anything
- MRMG の詳細: 本プロジェクトの関連論文参照
