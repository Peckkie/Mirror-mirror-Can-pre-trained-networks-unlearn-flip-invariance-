#!/usr/bin/env bash
# Loaded by every run script: reads config.sh, and defines the two helpers below.
# EXTRA_ARGS is added at the end of every training command, e.g. EXTRA_ARGS="--batchsize 4" for a smaller GPU.
# E_R1 and E_R2 change the number of epochs, e.g. E_R1=1 E_R2=1 for a quick test.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
CONFIG=${CONFIG:-config.sh}
[[ -f $CONFIG ]] || { echo "Copy config.example.sh to config.sh and set the paths." >&2; exit 1; }
# shellcheck disable=SC1090
source "$CONFIG"

# stage1 OUT_DIR options... : train_unlearning.py. A finished model is not trained again.
stage1() {
    local out=$1; shift
    [[ -f $out/model.h5 ]] && { echo "Already trained: $out/model.h5"; return; }
    "$PYTHON" train_unlearning.py --pairs_csv "$PAIRS_CSV" --image_dir "$MINI_IMAGENET_DIR" --out_dir "$out" "$@" ${EXTRA_ARGS:-}
}

# stage2 OUT_DIR options... : train_downstream.py. A finished model is not trained again.
stage2() {
    local out=$1; shift
    [[ -f $out/model.h5 ]] && { echo "Already trained: $out/model.h5"; return; }
    "$PYTHON" train_downstream.py --train_csv "$USAI_TRAIN_CSV" --val_csv "$USAI_VAL_CSV" --out_dir "$out" "$@" ${EXTRA_ARGS:-}
}
