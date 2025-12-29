#!/bin/bash

export CUDA_VISIBLE_DEVICES=0
export XLA_PYTHON_CLIENT_PREALLOCATE='false'  # prevent jax from needlessly allocating 75% of GPU memory

DATASET_PATH=data/datasets/blossom_gen
MORPHOGEN=asterisk
SIZE=40
PAD=4
BASE_SEEDS=${BASE_SEEDS:-5}
CTRL_SEEDS=${CTRL_SEEDS:-5}
ITERS=${ITERS:-40_000}

run_target_generalisation() {
  local TARGET=$1
  local BASE_K=$2
  local PHASE_LIST=$3
  local ARM_LIST=$4

  echo "=================================================================="
  echo "Running Generalisation Experiments for ${TARGET} (k=${BASE_K})"
  echo "=================================================================="

  #--------------------------------- Training baseline models ---------------------------------
  for i in $(seq 1 $BASE_SEEDS); do
    uv run python -m scripts.train_nca \
      --dataset_name "emojis" \
      --dataset_path $DATASET_PATH \
      --targets=$TARGET \
      --target_size $SIZE \
      --pad_width $PAD \
      --growing \
      --perception_type "laplace-same-cardinal" \
      --morphogen_type ${MORPHOGEN} \
      --morphogen_params "{"\""k"\"": ${BASE_K}, "\""phase"\"": 0.0, "\""alpha"\"": 0.8, "\""sharpness"\"": 4, "\""blur"\"": 0}" \
      --init_type "central" \
      --hidden_state 15 \
      --update_width 128 \
      --update_depth 1 \
      --dev_steps 24 48 \
      --batch_size 8 \
      --training_iters $ITERS \
      --learning_rate 0.0001 \
      --val_freq 1000 \
      --save_folder "data/logs/generalisation/${TARGET}_baseline/growing-iso-mnca/$(date +'%Y-%m-%d_%H:%M:%S')_s${i}"
  done

  #--------------------------------- Training rotation controls ---------------------------------
  for A in $PHASE_LIST; do
    for i in $(seq 1 $CTRL_SEEDS); do
      echo "Training rotation control for ${TARGET} at phase=${A} (seed ${i})"
      uv run python -m scripts.train_nca \
        --dataset_name "emojis" \
        --dataset_path $DATASET_PATH \
        --targets $TARGET \
        --target_size $SIZE \
        --pad_width $PAD \
        --growing \
        --perception_type "laplace-same-cardinal" \
        --morphogen_type ${MORPHOGEN} \
        --morphogen_params "{"\""k"\"": ${BASE_K}, "\""phase"\"": ${A}, "\""alpha"\"": 0.8, "\""sharpness"\"": 4, "\""blur"\"": 0}" \
        --init_type "central" \
        --hidden_state 15 \
        --update_width 128 \
        --update_depth 1 \
        --dev_steps 24 48 \
        --batch_size 8 \
        --training_iters $ITERS \
        --learning_rate 0.0001 \
        --val_freq 1000 \
        --save_folder "data/logs/generalisation/${TARGET}_rotation/angle-${A}/growing-iso-mnca-same-cardinal/$(date +'%Y-%m-%d_%H:%M:%S')_s${i}"
    done
  done

  #------------------------------------ Training arm controls -----------------------------------
  for K in $ARM_LIST; do
    for i in $(seq 1 $CTRL_SEEDS); do
      echo "Training arm control for ${TARGET} at k=${K} (seed ${i})"
      uv run python -m scripts.train_nca \
        --dataset_name "emojis" \
        --dataset_path $DATASET_PATH \
        --targets $TARGET \
        --target_size $SIZE \
        --pad_width $PAD \
        --growing \
        --perception_type "laplace-same-cardinal" \
        --morphogen_type ${MORPHOGEN} \
        --morphogen_params "{"\""k"\"": ${K}, "\""phase"\"": 0.0, "\""alpha"\"": 0.8, "\""sharpness"\"": 4, "\""blur"\"": 0}" \
        --init_type "central" \
        --hidden_state 15 \
        --update_width 128 \
        --update_depth 1 \
        --dev_steps 24 48 \
        --batch_size 8 \
        --training_iters $ITERS \
        --learning_rate 0.0001 \
        --val_freq 1000 \
        --save_folder "data/logs/generalisation/${TARGET}_petals/axes-${K}/growing-iso-mnca-same-cardinal/$(date +'%Y-%m-%d_%H:%M:%S')_s${i}"
    done
  done
}

# 1. Run blossom_5 (k=5, rotation controls: -32..32 step 8 excluding 0, arm controls: 2 3 4 6 7 8)
run_target_generalisation "blossom_5" 5 "-32 -24 -16 -8 8 16 24 32" "2 3 4 6 7 8"

# 2. Run blossom_6 (k=6, rotation controls: -24..24 step 6 excluding 0, arm controls: 2 3 4 5 7 8)
run_target_generalisation "blossom_6" 6 "-24 -18 -12 -6 6 12 18 24" "2 3 4 5 7 8"
