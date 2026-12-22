#!/bin/bash
#SBATCH --job-name=gsdiff-data
#SBATCH --partition=shared-cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out

# Generates data/gsdiff128.h5: 512 train, 64 val, 128 test, 128 + 128 unseen-physics
# trajectories of 9 snapshots each (about 2.3 GB). Roughly 1 s per trajectory on 8 cores.
source ~/diffplasma/poseidon/env.sh
mkdir -p data
python poseidon/make_data_time.py --out data/gsdiff128.h5
