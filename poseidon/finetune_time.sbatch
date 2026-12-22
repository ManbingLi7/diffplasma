#!/bin/bash
#SBATCH --job-name=poseidon-gsdiff
#SBATCH --partition=shared-gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --array=0-5
#SBATCH --output=logs/%x-%A_%a.out

# Six runs: {pretrained, scratch} x {32, 128, 512} training trajectories, for one seed.
# More seeds:  sbatch --export=ALL,SEED=1 poseidon/finetune_time.sbatch
MODES=(pretrained pretrained pretrained scratch scratch scratch)
NTRAIN=(32 128 512 32 128 512)
MODE=${MODES[$SLURM_ARRAY_TASK_ID]}
N=${NTRAIN[$SLURM_ARRAY_TASK_ID]}
SEED=${SEED:-0}

source ~/diffplasma/poseidon/env.sh
nvidia-smi --query-gpu=name,memory.total --format=csv
python poseidon/finetune_time.py --data data/gsdiff128.h5 --model models/Poseidon-T \
    --mode "$MODE" --n-train "$N" --steps 5000 --seed "$SEED" --out "runs_time/${MODE}_${N}_s${SEED}"
