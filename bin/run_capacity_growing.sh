#!/bin/bash

export CUDA_VISIBLE_DEVICES=0
export XLA_PYTHON_CLIENT_PREALLOCATE='false'  # prevent jax from needlessly allocating 75% of GPU memory

TARGET=beetle
SIZE=40
PAD=4

HIDDEN_SIZES="4 8 12"
UPDTE_PROBS="0.5 0.7 0.9"
UPDATE_WIDTHS="64 96 160"


for UP in $UPDTE_PROBS; do
  for HS in $HIDDEN_SIZES; do
    for UW in $UPDATE_WIDTHS; do
      for i in {1..4}; do

      uv run python -m scripts.train_nca \
        --dataset_name "emojis" \
        --targets $TARGET \
        --target_size $SIZE \
        --pad_width $PAD \
        --growing \
        --hidden_state $HS \
        --perception_type "sobel-with-laplace" \
        --morphogen_type "none" \
        --init_type "central" \
        --update_width $UW \
        --update_prob $UP \
        --update_depth 1 \
        --dev_steps 24 48 \
        --batch_size 8 \
        --training_iters 50_000 \
        --learning_rate 0.0001 \
        --val_freq 1000 \
        --save_folder "data/logs/capacity-growing/${TARGET}-up${UP}-uw-${UW}-hs-${HS}/nca/$(date +'%Y-%m-%d_%H:%M:%S')"

      uv run python -m scripts.train_nca \
        --dataset_name "emojis" \
        --targets $TARGET \
        --target_size $SIZE \
        --pad_width $PAD \
        --growing \
        --hidden_state $HS \
        --perception_type "laplace-same-cardinal" \
        --morphogen_type "none" \
        --init_type "central" \
        --update_width $UW \
        --update_prob $UP \
        --update_depth 1 \
        --dev_steps 24 48 \
        --batch_size 8 \
        --training_iters 50_000 \
        --learning_rate 0.0001 \
        --val_freq 1000 \
        --save_folder "data/logs/capacity-growing/${TARGET}-up${UP}-uw-${UW}-hs-${HS}/iso-nca-boundary-sim-break/$(date +'%Y-%m-%d_%H:%M:%S')"

      uv run python -m scripts.train_nca \
        --dataset_name "emojis" \
        --targets $TARGET \
        --target_size $SIZE \
        --pad_width $PAD \
        --growing \
        --hidden_state $HS \
        --perception_type "laplace-same-inout" \
        --morphogen_type "directional" \
        --init_type "central" \
        --update_width $UW \
        --update_prob $UP \
        --update_depth 1 \
        --dev_steps 24 48 \
        --batch_size 8 \
        --training_iters 50_000 \
        --learning_rate 0.0001 \
        --val_freq 1000 \
        --save_folder "data/logs/capacity-growing/${TARGET}-up${UP}-uw-${UW}-hs-${HS}/mnca-directional/$(date +'%Y-%m-%d_%H:%M:%S')"

     done
    done
  done
done
