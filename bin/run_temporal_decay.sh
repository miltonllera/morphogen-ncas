#!/bin/bash

export CUDA_VISIBLE_DEVICES=0
export XLA_PYTHON_CLIENT_PREALLOCATE='false'  # prevent jax from needlessly allocating 75% of GPU memory

TARGET=beetle
SIZE=20
PAD=10

T_MINS="1 5 10 20"
TAUS="2 4 8"

for T_MIN in $T_MINS; do
  for TAU in $TAUS; do

    for i in {1..5}; do
      uv run python -m scripts.train_nca \
        --dataset_name "emojis" \
        --targets $TARGET \
        --target_size $SIZE \
        --pad_width $PAD \
        --perception_type "laplace-same-inout" \
        --morphogen_type "directional" \
        --init_type "empty" \
        --hidden_state 12 \
        --update_width 128 \
        --update_depth 1 \
        --dev_steps 20 40 \
        --decay_t_min $T_MIN \
        --decay_tau $TAU \
        --batch_size 8 \
        --training_iters 20_000 \
        --learning_rate 0.0001 \
        --val_freq 100 \
        --save_folder "data/logs/temporal-decay/${TARGET}-tmin-${T_MIN}-tau-${TAU}/iso-mnca-directional-wrapped/$(date +'%Y-%m-%d_%H:%M:%S')"
    done

    # Directional morphogens, no spatial perception
    for i in {1..5}; do
    uv run python -m scripts.train_nca \
      --dataset_name "emojis" \
      --targets $TARGET \
      --target_size $SIZE \
      --pad_width $PAD \
      --hidden_state 12 \
      --perception_type "none" \
      --morphogen_type "directional" \
      --init_type "empty" \
      --update_width 128 \
      --update_prob 1.0 \
      --update_depth 1 \
      --dev_steps 20 40 \
      --batch_size 8 \
      --training_iters 20_000 \
      --learning_rate 0.0001 \
      --val_freq 100 \
      --save_folder "data/logs/temporal-decay/${TARGET}-tmin-${T_MIN}-tau-${TAU}/no-so-mnca-directional/$(date +'%Y-%m-%d_%H:%M:%S')"
    done


  done
done
