#!/usr/bin/env bash
# ResNet-152V2 Unlearned: ImageNet -> flip unlearning -> ultrasound. One run, no fixed seed.
# Run resnet152v2_unlearning_stage.sh first.
# usage: resnet152v2_unlearned.sh [gpu] [blocks of stage 1, default conv3-conv5]
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
GPU=${1:-0}; BLOCKS=${2:-conv3-conv5}
OUT=$SAVE_DIR/ResNet152v2/unlearned_$BLOCKS
ARGS=(--network_name ResNet152v2 --init unlearned --lr 2e-5 --batchsize 16 --gpu "$GPU")

stage2 "$OUT/R1" "${ARGS[@]}" --R 1 --epochs "${E_R1:-200}" --checkpoint "$SAVE_DIR/ResNet152v2/unlearning_stage/R2_$BLOCKS/model.h5"
stage2 "$OUT/R2" "${ARGS[@]}" --R 2 --epochs "${E_R2:-200}" --unfreeze conv3-conv5 --checkpoint "$OUT/R1/model.h5"
