#!/usr/bin/env bash
# EfficientNet-B5, stage 1: flip-invariance unlearning on mini-ImageNet pairs.
# usage: effnetb5_unlearning_stage.sh [gpu] [blocks]
#   blocks: B4-B7 (default, the configuration of the paper) | B4 | B1-B4 | B5a-B7 (block comparison)
# R2 epochs = what the models used downstream had been trained for. B4-B7: the checkpoint "epoch 50", saved after 51.
# Batch 16 needs about 24 GB of GPU memory.
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
GPU=${1:-0}; BLOCKS=${2:-B4-B7}
case $BLOCKS in B4-B7) N=51 ;; B4) N=141 ;; B1-B4) N=108 ;; B5a-B7) N=200 ;; *) echo "unknown blocks: $BLOCKS" >&2; exit 1 ;; esac
OUT=$SAVE_DIR/EffNetB5/unlearning_stage
ARGS=(--network_name EffNetB5 --task flip --batchsize 16 --gpu "$GPU")

stage1 "$OUT/R1" "${ARGS[@]}" --R 1 --epochs "${E_R1:-200}" --lr 1e-5
stage1 "$OUT/R2_$BLOCKS" "${ARGS[@]}" --R 2 --epochs "${E_R2:-$N}" --lr 1e-6 --unfreeze "$BLOCKS" --checkpoint "$OUT/R1/model.h5"
