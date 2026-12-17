#!/usr/bin/env bash
# ResNet-152V2, stage 1: flip-invariance unlearning on mini-ImageNet pairs.
# usage: resnet152v2_unlearning_stage.sh [gpu] [blocks]     blocks: conv3-conv5 (default) | conv3 | conv1-conv3
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
GPU=${1:-0}; BLOCKS=${2:-conv3-conv5}
OUT=$SAVE_DIR/ResNet152v2/unlearning_stage
ARGS=(--network_name ResNet152v2 --task flip --gpu "$GPU")

stage1 "$OUT/R1" "${ARGS[@]}" --R 1 --epochs "${E_R1:-200}" --lr 2e-5 --batchsize 32
stage1 "$OUT/R2_$BLOCKS" "${ARGS[@]}" --R 2 --epochs "${E_R2:-200}" --lr 1e-5 --batchsize 16 --unfreeze "$BLOCKS" --checkpoint "$OUT/R1/model.h5"
