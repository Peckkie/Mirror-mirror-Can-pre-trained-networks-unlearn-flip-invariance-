#!/usr/bin/env bash
# EfficientNet-B5 Unlearned: ImageNet -> flip unlearning -> ultrasound. Run effnetb5_unlearning_stage.sh first.
# usage: effnetb5_unlearned.sh <seed> [gpu] [blocks of stage 1, default B4-B7]     (paper: seeds 1 2 3)
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
SEED=${1:?usage: effnetb5_unlearned.sh <seed> [gpu] [blocks]}; GPU=${2:-0}; BLOCKS=${3:-B4-B7}
OUT=$SAVE_DIR/EffNetB5/unlearned_$BLOCKS/seed$SEED
ARGS=(--network_name EffNetB5 --init unlearned --seed "$SEED" --batchsize 8 --gpu "$GPU")

stage2 "$OUT/R1" "${ARGS[@]}" --R 1 --epochs "${E_R1:-200}" --lr 2e-5 --checkpoint "$SAVE_DIR/EffNetB5/unlearning_stage/R2_$BLOCKS/model.h5"
stage2 "$OUT/R2" "${ARGS[@]}" --R 2 --epochs "${E_R2:-200}" --lr 1e-5 --unfreeze B5a-B7 --checkpoint "$OUT/R1/model.h5"
