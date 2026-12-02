#!/bin/bash
#SBATCH --job-name=gs-data
#SBATCH --partition=shared-cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out

# Generates data/gs128.h5 (1024 train, 128 val, 256 test, 256 unseen-physics samples).
# Takes a few minutes on CPU.
source ~/miniforge3/bin/activate poseidon
cd ~/diffplasma
mkdir -p data
python poseidon/make_data.py --out data/gs128.h5 --n-train 1024 --n-val 128 --n-test 256 --n-ood 256
