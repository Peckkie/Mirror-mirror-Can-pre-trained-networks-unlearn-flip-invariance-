#!/usr/bin/env bash
# ResNet-152V2 Original: ImageNet -> ultrasound. One run, no fixed seed.     usage: resnet152v2_original.sh [gpu]
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
GPU=${1:-0}
OUT=$SAVE_DIR/ResNet152v2/original
ARGS=(--network_name ResNet152v2 --init original --lr 2e-5 --gpu "$GPU")

stage2 "$OUT/R1" "${ARGS[@]}" --R 1 --epochs "${E_R1:-200}" --batchsize 32
stage2 "$OUT/R2" "${ARGS[@]}" --R 2 --epochs "${E_R2:-200}" --batchsize 16 --unfreeze conv3-conv5 --checkpoint "$OUT/R1/model.h5"
