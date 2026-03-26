#!/bin/bash
# 前処理実験の段階的実行スクリプト

set -e  # エラーで中断

cd /home/tomomaya/kazuk/uninet+MRMG

echo "=========================================="
echo "PHASE 1: Individual Pipeline Testing"
echo "=========================================="

python preprocessing_experiments.py \
  --classes candle capsules cashew chewinggum \
  --layer 50 \
  --phase individual

echo ""
echo "=========================================="
echo "PHASE 2: Combined Pipeline Testing"
echo "=========================================="

python preprocessing_experiments.py \
  --classes candle capsules cashew chewinggum \
  --layer 50 \
  --phase combined

echo ""
echo "=========================================="
echo "✅ All preprocessing experiments completed"
echo "=========================================="
