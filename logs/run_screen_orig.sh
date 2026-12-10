#!/bin/bash
cd "/d/Oral Cancer ML Model"
for a in effnet_b0 convnext_tiny resnet50 swin_tiny effnetv2_s; do
  .venv/Scripts/python.exe -I src/train.py --arch $a --epochs 20 --tag orig224 --dataset dataset_orig.csv > logs/screen_orig224_$a.log 2>&1
  grep "===" logs/screen_orig224_$a.log
done
