#!/bin/bash

export CUDA_VISIBLE_DEVICES=0
export XLA_PYTHON_CLIENT_PREALLOCATE='false'  # prevent jax from needlessly allocating 75% of GPU memory

TARGET=beetle
SIZE=20
PAD=10


#------------------------- Top-Down Control 1: NCA without Perception -------------------------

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
  --save_folder "data/logs/${TARGET}-half-size-opt-path/no-so-mnca-directional/$(date +'%Y-%m-%d_%H:%M:%S')"
done

# Mixed morphogens, no spatial perception
for i in {1..5}; do
uv run python -m scripts.train_nca \
  --dataset_name "emojis" \
  --targets $TARGET \
  --target_size $SIZE \
  --pad_width $PAD \
  --hidden_state 6 \
  --perception_type "none" \
  --morphogen_type "mixed" \
  --init_type "empty" \
  --update_width 128 \
  --update_prob 1.0 \
  --update_depth 1 \
  --dev_steps 20 40 \
  --batch_size 8 \
  --training_iters 20_000 \
  --learning_rate 0.0001 \
  --val_freq 100 \
  --save_folder "data/logs/${TARGET}-half-size-opt-path/no-so-mnca-mixed/$(date +'%Y-%m-%d_%H:%M:%S')"
done


#---------------------------- Top-Down Control 2: SIREN Representation ------------------------

# Directional morphogens (2D coordinates)
for i in {1..5}; do
uv run python -m scripts.train_siren \
  --dataset_name "emojis" \
  --targets $TARGET \
  --target_size $SIZE \
  --pad_width $PAD \
  --morphogen_type "directional" \
  --siren_width 64 \
  --siren_depth 3 \
  --sine_gain 30.0 \
  --batch_size 8 \
  --training_iters 20_000 \
  --learning_rate 0.0001 \
  --val_freq 100 \
  --save_folder "data/logs/${TARGET}-half-size-opt-path/siren-directional/$(date +'%Y-%m-%d_%H:%M:%S')"
done

# Mixed morphogens
for i in {1..5}; do
uv run python -m scripts.train_siren \
  --dataset_name "emojis" \
  --targets $TARGET \
  --target_size $SIZE \
  --pad_width $PAD \
  --morphogen_type "mixed" \
  --siren_width 64 \
  --siren_depth 3 \
  --sine_gain 30.0 \
  --batch_size 8 \
  --training_iters 20_000 \
  --learning_rate 0.0001 \
  --val_freq 100 \
  --save_folder "data/logs/${TARGET}-half-size-opt-path/siren-mixed/$(date +'%Y-%m-%d_%H:%M:%S')"
done
