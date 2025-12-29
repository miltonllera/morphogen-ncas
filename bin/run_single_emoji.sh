#!/bin/bash

# export CUDA_VISIBLE_DEVICES=1
export XLA_PYTHON_CLIENT_PREALLOCATE='false'  # prevent jax from needlessly allocating 75% of GPU memory

TARGET=beetle
SIZE=20
PAD=10


for i in {1..5}; do
uv run python -m scripts.train_nca \
  --dataset_name "emojis" \
  --targets $TARGET \
  --target_size $SIZE \
  --pad_width $PAD \
  --hidden_state 16 \
  --perception_type "sobel-with-laplace" \
  --morphogen_type "none" \
  --init_type empty \
  --update_width 128 \
  --update_depth 1 \
  --dev_steps 20 40 \
  --batch_size 8 \
  --training_iters 20_000 \
  --learning_rate 0.0001 \
  --val_freq 100 \
  --save_folder "data/logs/${TARGET}-half-size-opt-path/nca/$(date +'%Y-%m-%d_%H:%M')"
done


for i in {1..5}; do
uv run python -m scripts.train_nca \
  --dataset_name "emojis" \
  --targets $TARGET \
  --target_size $SIZE \
  --pad_width $PAD \
  --perception_type "laplace-same-inout" \
  --init_type "empty" \
  --morphogen_type "none" \
  --hidden_state 16 \
  --update_width 128 \
  --update_depth 1 \
  --dev_steps 20 40 \
  --batch_size 8 \
  --training_iters 20_000 \
  --learning_rate 0.0001 \
  --val_freq 100 \
  --save_folder "data/logs/${TARGET}-half-size-opt-path/iso-nca-boundary-symm-break-in-out/$(date +'%Y-%m-%d_%H:%M')"
done


for i in {1..5}; do
uv run python -m scripts.train_nca \
  --dataset_name "emojis" \
  --targets $TARGET \
  --target_size $SIZE \
  --pad_width $PAD \
  --perception_type "laplace-same-cardinal" \
  --init_type "empty" \
  --morphogen_type "none" \
  --hidden_state 16 \
  --update_width 128 \
  --update_depth 1 \
  --dev_steps 20 40 \
  --batch_size 8 \
  --training_iters 20_000 \
  --learning_rate 0.0001 \
  --val_freq 100 \
  --save_folder "data/logs/${TARGET}-half-size-opt-path/iso-nca-boundary-symm-break-cardinal/$(date +'%Y-%m-%d_%H:%M')"
done


for i in {1..5}; do
uv run python -m scripts.train_nca \
  --dataset_name "emojis" \
  --targets $TARGET \
  --target_size $SIZE \
  --pad_width $PAD \
  --perception_type "laplace-same-inout" \
  --morphogen_type "directional" \
  --init_type empty \
  --hidden_state 12 \
  --update_width 128 \
  --update_depth 1 \
  --dev_steps 20 40 \
  --batch_size 8 \
  --training_iters 20_000 \
  --learning_rate 0.0001 \
  --val_freq 100 \
  --save_folder "data/logs/${TARGET}-half-size-opt-path/iso-mnca-directional/$(date +'%Y-%m-%d_%H:%M')"
done


for i in {1..5}; do
uv run python -m scripts.train_nca \
  --dataset_name "emojis" \
  --targets $TARGET \
  --target_size $SIZE \
  --pad_width $PAD \
  --perception_type "laplace-wrapped" \
  --morphogen_type "directional" \
  --init_type empty \
  --hidden_state 12 \
  --update_width 128 \
  --update_depth 1 \
  --dev_steps 20 40 \
  --batch_size 8 \
  --training_iters 20_000 \
  --learning_rate 0.0001 \
  --val_freq 100 \
  --save_folder "data/logs/${TARGET}-half-size-opt-path/iso-mnca-directional-wrapped/$(date +'%Y-%m-%d_%H:%M')"
done


for i in {1..5}; do
uv run python -m scripts.train_nca \
  --dataset_name "emojis" \
  --targets $TARGET \
  --target_size $SIZE \
  --pad_width $PAD \
  --perception_type "laplace-wrapped" \
  --morphogen_type "mixed" \
  --init_type empty \
  --hidden_state 6 \
  --update_width 128 \
  --update_depth 1 \
  --dev_steps 20 40 \
  --batch_size 8 \
  --training_iters 20_000 \
  --learning_rate 0.0001 \
  --val_freq 100 \
  --save_folder "data/logs/${TARGET}-half-size-opt-path/iso-mnca-mixed-wrapped/$(date +'%Y-%m-%d_%H:%M')"
done
