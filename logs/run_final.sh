#!/bin/bash
# Final training queue on the full multi-source dataset (source-balanced sampling).
cd "/d/Oral Cancer ML Model"
# wait until the architecture screening (last run: effnetv2_s) has released the GPU
until grep -qE "^=== |Traceback" logs/screen_orig224_effnetv2_s.log 2>/dev/null; do sleep 20; done
until [ -f data/processed/dataset_ablation_brief.csv ]; do sleep 20; done
sleep 10
TRAIN=".venv/Scripts/python.exe -I src/train.py --balance source_label --epochs 15"
run() {  # run <log-name> <args...>
  local name=$1; shift
  echo "[$(date +%H:%M)] start $name"
  $TRAIN "$@" > logs/train_$name.log 2>&1
  grep -E "^=== |Traceback|Error" logs/train_$name.log | tail -3
}
run convnext_tiny_full224  --arch convnext_tiny --img-size 224 --tag full224
run convnext_tiny_brief224 --arch convnext_tiny --img-size 224 --tag brief224 --dataset dataset_ablation_brief.csv
run resnet50_full224       --arch resnet50 --img-size 224 --tag full224 --epochs 10
run effnetv2_s_full224     --arch effnetv2_s --img-size 224 --tag full224 --epochs 10
run convnext_tiny_full224e10 --arch convnext_tiny --img-size 224 --tag full224e10 --epochs 10
run convnext_tiny_full384  --arch convnext_tiny --img-size 384 --batch-size 16 --tag full384 --epochs 10
echo "[$(date +%H:%M)] queue done"
