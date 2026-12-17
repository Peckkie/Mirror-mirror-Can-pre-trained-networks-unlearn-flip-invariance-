#!/usr/bin/env bash
# ViT-L/32, stage 1: flip-invariance unlearning on mini-ImageNet pairs, all layers trained.
# usage: vitl32_unlearning_stage.sh [gpu]
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
GPU=${1:-0}
stage1 "$SAVE_DIR/ViTL32/unlearning_stage/R1" --network_name ViTL32 --task flip --R 1 --epochs "${E_R1:-200}" --lr 1e-5 \
    --batchsize 32 --gpu "$GPU"
