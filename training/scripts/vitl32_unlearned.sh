#!/usr/bin/env bash
# ViT-L/32 Unlearned: ImageNet -> flip unlearning -> ultrasound, all layers trained. One run, no fixed seed.
# Run vitl32_unlearning_stage.sh first.     usage: vitl32_unlearned.sh [gpu]
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
GPU=${1:-0}
stage2 "$SAVE_DIR/ViTL32/unlearned/R1" --network_name ViTL32 --init unlearned --R 1 --epochs "${E_R1:-200}" --lr 2e-5 \
    --batchsize 32 --save_every 50 --gpu "$GPU" --checkpoint "$SAVE_DIR/ViTL32/unlearning_stage/R1/model.h5"
