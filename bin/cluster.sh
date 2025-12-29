#!/bin/bash

#SBATCH --partition=main
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --time=24:00:00
#SBATCH --output=logs/training-%j.log
#SBATCH --mail-type=END
#SBATCH --mail-user=slack

set -euo pipefail
./bin/run_morphogen_noise.sh
