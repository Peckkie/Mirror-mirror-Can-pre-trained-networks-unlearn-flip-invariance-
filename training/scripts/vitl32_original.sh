#!/usr/bin/env bash
# ViT-L/32 Original: ImageNet -> ultrasound, all layers trained. One run, no fixed seed.     usage: vitl32_original.sh [gpu]
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
GPU=${1:-0}
stage2 "$SAVE_DIR/ViTL32/original/R1" --network_name ViTL32 --init original --R 1 --epochs "${E_R1:-200}" --lr 2e-5 \
    --batchsize 8 --save_every 50 --gpu "$GPU"
