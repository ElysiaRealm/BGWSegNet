#!/usr/bin/env bash
set -e
CONFIG="mmsegmentation/configs/segnext/segnext_ega_decoder_t_phenobench.py"
PYTHON="python"
WORKDIR_BASE="work_dirs"
$PYTHON mmsegmentation/tools/train.py "$CONFIG" --work-dir "$WORKDIR_BASE/segnext_ega_decoder_t_phenobench_w02" --cfg-options BOUNDARY_LOSS_WEIGHT=0.2
$PYTHON mmsegmentation/tools/train.py "$CONFIG" --work-dir "$WORKDIR_BASE/segnext_ega_decoder_t_phenobench_w03" --cfg-options BOUNDARY_LOSS_WEIGHT=0.3
$PYTHON mmsegmentation/tools/train.py "$CONFIG" --work-dir "$WORKDIR_BASE/segnext_ega_decoder_t_phenobench_w05" --cfg-options BOUNDARY_LOSS_WEIGHT=0.5
