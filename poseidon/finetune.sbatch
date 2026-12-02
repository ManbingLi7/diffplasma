#!/bin/bash
#SBATCH --job-name=poseidon-gs
#SBATCH --partition=shared-gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --array=0-5
#SBATCH --output=logs/%x-%A_%a.out

# Six runs: {pretrained, scratch} x {32, 128, 512} training samples.
MODES=(pretrained pretrained pretrained scratch scratch scratch)
NTRAIN=(32 128 512 32 128 512)
MODE=${MODES[$SLURM_ARRAY_TASK_ID]}
N=${NTRAIN[$SLURM_ARRAY_TASK_ID]}

source ~/miniforge3/bin/activate poseidon
cd ~/diffplasma
nvidia-smi --query-gpu=name,memory.total --format=csv
python poseidon/finetune.py --data data/gs128.h5 --model models/Poseidon-T \
    --mode "$MODE" --n-train "$N" --steps 5000 --out "runs/${MODE}_${N}"
