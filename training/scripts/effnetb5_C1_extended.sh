#!/usr/bin/env bash
# Control C1, extended fine-tuning: the Original with 600 epochs in R2 in place of 200, no unlearning stage.
# usage: effnetb5_C1_extended.sh <seed> [gpu]     (paper: seeds 1 2 3)
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
SEED=${1:?usage: effnetb5_C1_extended.sh <seed> [gpu]}; GPU=${2:-0}
OUT=$SAVE_DIR/EffNetB5/C1_extended/seed$SEED
ARGS=(--network_name EffNetB5 --init original --seed "$SEED" --batchsize 8 --gpu "$GPU")

stage2 "$OUT/R1" "${ARGS[@]}" --R 1 --epochs "${E_R1:-200}" --lr 2e-5
stage2 "$OUT/R2" "${ARGS[@]}" --R 2 --epochs "${E_R2:-600}" --lr 1e-5 --unfreeze B5a-B7 --checkpoint "$OUT/R1/model.h5"
