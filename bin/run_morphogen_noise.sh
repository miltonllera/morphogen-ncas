#!/bin/bash

export CUDA_VISIBLE_DEVICES=0
export XLA_PYTHON_CLIENT_PREALLOCATE='false'  # prevent jax from needlessly allocating 75% of GPU memory

TARGET=beetle
SIZE=20
PAD=10

NOISES="0.05 0.1 0.25 0.5 1.0"
MODES="step static"

#------------------- 1. Self-Organized mNCA vs. No-SO mNCA under Morphogen Noise -------------------
for MODE in $MODES; do
  for NOISE in $NOISES; do
    # Self-organizing mNCA (local interactions via Laplace perception)
    for i in {1..5}; do
      uv run python -m scripts.train_nca \
        --dataset_name "emojis" \
        --targets $TARGET \
        --target_size $SIZE \
        --pad_width $PAD \
        --perception_type "laplace-same-inout" \
        --morphogen_type "directional" \
        --morphogen_params '{"angle_list": [0, 90]}' \
        --morphogen_noise $NOISE \
        --morphogen_noise_mode $MODE \
        --init_type "empty" \
        --hidden_state 12 \
        --update_prob 0.5 \
        --update_width 128 \
        --update_depth 1 \
        --dev_steps 20 40 \
        --batch_size 8 \
        --training_iters 20_000 \
        --learning_rate 0.0001 \
        --val_freq 100 \
        --save_folder "data/logs/morphogen-noise/${MODE}/${TARGET}-noise-${NOISE}/unreliable-iso-mnca-directional/$(date +'%Y-%m-%d_%H:%M:%S')"
    done

    # No-local-interactions mNCA (perception_type = none)
    for i in {1..5}; do
      uv run python -m scripts.train_nca \
        --dataset_name "emojis" \
        --targets $TARGET \
        --target_size $SIZE \
        --pad_width $PAD \
        --perception_type "none" \
        --morphogen_type "directional" \
        --morphogen_params '{"angle_list": [0, 90]}' \
        --morphogen_noise $NOISE \
        --morphogen_noise_mode $MODE \
        --init_type "empty" \
        --hidden_state 12 \
        --update_width 128 \
        --update_prob 0.5 \
        --update_depth 1 \
        --dev_steps 20 40 \
        --batch_size 8 \
        --training_iters 20_000 \
        --learning_rate 0.0001 \
        --val_freq 100 \
        --save_folder "data/logs/morphogen-noise/${MODE}/${TARGET}-noise-${NOISE}/unreliable-no-so-mnca-directional/$(date +'%Y-%m-%d_%H:%M:%S')"
    done
  done
done

##------------------- 2. SIREN Control under Morphogen Noise (one-step, no SO) ----------------------
#for NOISE in $NOISES; do
#  for i in {1..5}; do
#    uv run python -m scripts.train_siren \
#      --dataset_name "emojis" \
#      --targets $TARGET \
#      --target_size $SIZE \
#      --pad_width $PAD \
#      --morphogen_type "directional" \
#      --morphogen_params '{"angle_list": [0, 90]}' \
#      --morphogen_noise $NOISE \
#      --siren_width 64 \
#      --siren_depth 3 \
#      --sine_gain 30.0 \
#      --batch_size 8 \
#      --training_iters 20_000 \
#      --learning_rate 0.0001 \
#      --val_freq 100 \
#      --save_folder "data/logs/morphogen-noise/siren/${TARGET}-noise-${NOISE}/siren-directional/$(date +'%Y-%m-%d_%H:%M:%S')"
#  done
#done
