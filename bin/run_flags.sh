#!/bin/bash

export CUDA_VISIBLE_DEVICES=0


# for i in {1..5}; do
# uv run python -m scripts.train_pmnca \
#   --dataset_name "flags" \
#   --latent_size 16 \
#   --siren_width 32 \
#   --siren_depth 2 \
#   --hidden_state 8 \
#   --update_width 64 \
#   --update_depth 1 \
#   --dev_steps 10 15 \
#   --batch_size 2 \
#   --training_iters 20_000 \
#   --learning_rate 0.00005 \
#   --save_folder "data/logs/flags/pmca/$(date +'%Y-%m-%d_%H:%M')"
# done

for i in {1..5}; do
uv run python -m scripts.train_pmnca \
  --dataset_name "flags" \
  --latent_size 16 \
  --siren_width 32 \
  --siren_depth 2 \
  --hidden_state 8 \
  --update_width 64 \
  --update_depth 1 \
  --dev_steps 5 10 \
  --batch_size 2 \
  --training_iters 20_000 \
  --learning_rate 0.0001 \
  --save_folder "data/logs/flags/pmca/$(date +'%Y-%m-%d_%H:%M')"
done

# # SIREN match
# for i in {1..5}; do
# uv run python -m scripts.train_siren \
#   --dataset_name "flags" \
#   --latent_size 16 \
#   --siren_width 32 \
#   --siren_depth 3 \
#   --batch_size 2 \
#   --training_iters 20_000 \
#   --learning_rate 0.0001 \
#   --save_folder "data/logs/flags/siren-match/$(date +'%Y-%m-%d_%H:%M')"
# done


# SIREN match
for i in {1..5}; do
uv run python -m scripts.train_siren \
  --dataset_name "flags" \
  --latent_size 16 \
  --siren_width 54 \
  --siren_depth 2 \
  --batch_size 2 \
  --training_iters 20_000 \
  --learning_rate 0.0001 \
  --save_folder "data/logs/flags/siren-match_params/$(date +'%Y-%m-%d_%H:%M')"
done
