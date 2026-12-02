# Fine-tuning Poseidon on Grad–Shafranov equilibria

**Question:** does a pretrained PDE foundation model (Poseidon) learn a fusion equilibrium problem from fewer samples than the same network trained from scratch? And how much worse does each get on *unseen physics*, meaning equilibria with an edge current that never appears in training?

**Task:** toroidal current density j_φ(R, Z) → poloidal flux ψ(R, Z) on a 128 × 128 grid. It has the same shape as Poseidon's own Poisson–Gauss benchmark.

| Split | Samples | What it is |
|---|---|---|
| train | 1024 (use 32, 128 or 512 of them) | random profiles (β, α, γ, I_p) |
| val / test | 128 / 256 | same distribution as train |
| ood | 256 | the same kind of profiles **plus an edge-localised current** (10–20 % of I_p) |

The pipeline was tested end to end on CPU with a small untrained network: data generation, training, evaluation and plots. What was **not** tested: downloading the real Poseidon weights and running on a GPU. Those are steps 3 and 6 below.

---

## Step by step on Baobab

### 1. Log in and get the code

```bash
ssh lima@login1.baobab.hpc.unige.ch
git clone https://github.com/ManbingLi7/diffplasma.git ~/diffplasma      # or scp the zip
git clone https://github.com/camlab-ethz/poseidon.git ~/poseidon
cd ~/diffplasma && mkdir -p logs data models runs
```

### 2. Create the Python environment (once)

```bash
# Miniforge in your home directory (skip if you already have conda)
curl -L -O https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
bash Miniforge3-Linux-x86_64.sh -b -p ~/miniforge3
source ~/miniforge3/bin/activate

conda create -y -n poseidon python=3.11
conda activate poseidon
pip install torch "transformers==4.49.0" accelerate h5py matplotlib huggingface_hub
pip install -e ~/poseidon --no-deps     # Poseidon's code without its old version pins
pip install -e ~/diffplasma             # JAX solver used to generate the data
```

Tested here with torch 2.15 and transformers 4.49. Poseidon's own pins (torch 2.0.1, transformers 4.29.2) are not needed.

### 3. Download Poseidon-T on the login node

Compute nodes often have no internet, so download first:

```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download('camlab-ethz/Poseidon-T', local_dir='models/Poseidon-T')"
ls models/Poseidon-T        # expect config.json and the weight file
```

### 4. Check the partition names

```bash
sinfo -s | grep -E "gpu|cpu"
```

The job scripts use `shared-cpu` and `shared-gpu`. If Baobab's names differ, edit the `#SBATCH --partition` line in `poseidon/make_data.sbatch` and `poseidon/finetune.sbatch`.

### 5. Generate the data (CPU job, a few minutes)

```bash
sbatch poseidon/make_data.sbatch
squeue -u $USER                 # wait until it disappears
tail logs/gs-data-*.out         # should end with "wrote data/gs128.h5"
```

### 6. Quick GPU test (about 2 minutes) before the full runs

```bash
srun --partition=shared-gpu --gpus=1 --time=00:15:00 --mem=16G --pty bash
source ~/miniforge3/bin/activate poseidon && cd ~/diffplasma
python poseidon/finetune.py --data data/gs128.h5 --model models/Poseidon-T \
    --mode pretrained --n-train 32 --steps 200 --eval-every 50 --out runs/test
exit
```

It should print `device=cuda`, a parameter count of about 20 M, and a validation error that goes down.

### 7. Run the six experiments (GPU array job)

```bash
sbatch poseidon/finetune.sbatch          # {pretrained, scratch} x {32, 128, 512} samples
squeue -u $USER
tail -f logs/poseidon-gs-*_0.out         # follow one run
```

### 8. Summarise

```bash
python poseidon/summarize.py --runs runs --out runs/summary.png
```

This prints a table of test and unseen-physics errors and saves a plot of error vs number of training samples. Each run also saves `runs/<name>/examples.png`, showing a median sample with input, true ψ, predicted ψ and error.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `CUDA driver version is insufficient` | Install a torch build for an older CUDA: `pip install torch --index-url https://download.pytorch.org/whl/cu121` |
| Download fails on a compute node | Do step 3 on the login node |
| `CUDA out of memory` | Add `--batch 8` |
| Job stays pending | Try another GPU partition from `sinfo`, or lower `--time` |
| `ModuleNotFoundError: scOT` | Re-run `pip install -e ~/poseidon --no-deps` inside the `poseidon` environment |

## What to look for

1. **Sample efficiency:** at 32–128 samples the pretrained model should beat scratch. That is Poseidon's main claim, now tested on fusion physics.
2. **Unseen physics:** compare the dashed (edge current) and solid (test) curves. How much does the error grow, and does pretraining reduce that gap?
3. **Next step:** add uncertainty (ensembles over seeds, then conformal calibration) and check whether its coverage stays honest on the unseen-physics split.
