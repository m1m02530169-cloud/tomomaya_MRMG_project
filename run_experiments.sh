#!/bin/bash
# SAM + MRMG マルチレイヤー実験実行スクリプト
# 使用方法: bash run_experiments.sh [層の範囲] [クラス数] [ワーカー数]

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# デフォルト値
LAYERS="${1:-all}"
MAX_WORKERS="${2:-1}"
SAVE_MODELS="${3:-false}"

echo "=========================================="
echo "🚀 SAM + MRMG Multi-Layer Experiments"
echo "=========================================="
echo ""
echo "📊 Configuration:"
echo "  Layers: $LAYERS"
echo "  Max Workers: $MAX_WORKERS"
echo "  Save Models: $SAVE_MODELS"
echo ""

# SAM データセット確認
if [ ! -d "/home/tomomaya/visa/visa_dataset_sam" ]; then
    echo "⚠️  SAM dataset not found. Generating..."
    python generate_sam_dataset.py
    echo ""
fi

# 実験実行
echo "▶️  Starting experiments..."
echo ""

if [ "$SAVE_MODELS" = "true" ]; then
    python run_mrmg_sam_multilayer.py \
        --layers "$LAYERS" \
        --max-workers "$MAX_WORKERS" \
        --save-models
else
    python run_mrmg_sam_multilayer.py \
        --layers "$LAYERS" \
        --max-workers "$MAX_WORKERS"
fi

echo ""
echo "✅ Experiments completed"
echo ""

# 結果の分析
echo "▶️  Analyzing results..."
echo ""

python workflow_sam_mrmg.py --step analyze --skip-sam-gen

echo ""
echo "=========================================="
echo "✨ All done!"
echo "=========================================="
