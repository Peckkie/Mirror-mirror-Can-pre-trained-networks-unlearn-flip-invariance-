#!/usr/bin/env bash
# Control C2, non-flip auxiliary task: ImageNet -> same/different image -> ultrasound. Run effnetb5_C2_stage1.sh first.
# usage: effnetb5_C2_nonflip.sh <seed> [gpu]     (paper: seeds 1 2 3)
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
SEED=${1:?usage: effnetb5_C2_nonflip.sh <seed> [gpu]}; GPU=${2:-0}
OUT=$SAVE_DIR/EffNetB5/C2_nonflip/seed$SEED
ARGS=(--network_name EffNetB5 --init unlearned --seed "$SEED" --batchsize 8 --gpu "$GPU")

stage2 "$OUT/R1" "${ARGS[@]}" --R 1 --epochs "${E_R1:-200}" --lr 2e-5 --checkpoint "$SAVE_DIR/EffNetB5/C2_stage1/R2_B4-B7/model.h5"
stage2 "$OUT/R2" "${ARGS[@]}" --R 2 --epochs "${E_R2:-200}" --lr 1e-5 --unfreeze B5a-B7 --checkpoint "$OUT/R1/model.h5"
