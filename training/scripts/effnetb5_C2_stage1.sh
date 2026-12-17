#!/usr/bin/env bash
# Control C2, stage 1: same pairs, labels, network and blocks as the unlearning stage, but the task is
# "same image or different image" and nothing is flipped.     usage: effnetb5_C2_stage1.sh [gpu]
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
GPU=${1:-0}
OUT=$SAVE_DIR/EffNetB5/C2_stage1
ARGS=(--network_name EffNetB5 --task sameimg --batchsize 16 --save_every 20 --gpu "$GPU")

stage1 "$OUT/R1" "${ARGS[@]}" --R 1 --epochs "${E_R1:-200}" --lr 1e-5
stage1 "$OUT/R2_B4-B7" "${ARGS[@]}" --R 2 --epochs "${E_R2:-50}" --lr 1e-6 --unfreeze B4-B7 --checkpoint "$OUT/R1/model.h5"
