#!/bin/bash

export CUDA_VISIBLE_DEVICES=2
export XLA_PYTHON_CLIENT_PREALLOCATE='false'  # prevent jax from needlessly allocating 75% of GPU memory

TARGET=butterfly
SIZE=20
PAD=10

for DS in $(seq $((SIZE + PAD)) $((2 * SIZE + 2 * PAD))); do
uv run python -m scripts.train_nca \
  --dataset_name "emojis" \
  --targets $TARGET \
  --target_size $SIZE \
  --pad_width $PAD \
  --perception_type "laplace-same-inout" \
  --init_type empty \
  --morphogen_type "none" \
  --hidden_state 16 \
  --update_width 128 \
  --update_depth 1 \
  --dev_steps $DS \
  --batch_size 8 \
  --training_iters 20_000 \
  --learning_rate 0.0001 \
  --val_freq 100 \
  --save_folder "data/logs/symm-break-var-dev-steps/${TARGET}-${SIZE}-${PAD}-${DS}/iso-nca/$(date +'%Y-%m-%d_%H:%M')"
done
