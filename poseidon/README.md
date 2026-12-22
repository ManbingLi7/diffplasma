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

### 1. Copy the project to Baobab and log in

```bash
# on your Mac
rsync -av --exclude '__pycache__' diffplasma lima@login1.baobab.hpc.unige.ch:~/
ssh lima@login1.baobab.hpc.unige.ch
```

### 2. One-time setup (login node, about 10–15 minutes)

```bash
bash ~/diffplasma/poseidon/setup_baobab.sh
```

It installs Miniforge if conda is missing, creates the `poseidon` environment (Python 3.11), clones CAMLab's code into `~/camlab-poseidon`, installs the packages and downloads Poseidon-T into `~/diffplasma/models/`. Steps already done are skipped, so it is safe to re-run. It ends with `setup ok`.

### 3. In every new terminal

```bash
source ~/diffplasma/poseidon/env.sh
```

This activates the environment and moves into the project. The Slurm scripts do it themselves.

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
source ~/diffplasma/poseidon/env.sh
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

## Stage A: time-dependent task in (R, Z, t)

**Question:** the equilibrium task above is one linear solve. Does pretraining help more on a nonlinear, time-dependent problem, which is what Poseidon was pretrained on?

**Task:** resistive diffusion of the poloidal flux, ∂ψ/∂t = (η/μ0)[Δ*ψ + μ0 R j_ni], starting from a Grad–Shafranov equilibrium. The resistivity is Spitzer-like and follows the evolving flux surfaces, so the cold edge diffuses 6–30× faster than the core and the problem is nonlinear. The solver is `diffplasma/diffusion.py` (second order in time, tested in `tests/test_diffusion.py`).

The network sees two channels, [ψ, log η], at time t_i plus a lead time, and predicts both at t_j. Training uses all pairs i ≤ j of each 9-snapshot trajectory.

| Split | Trajectories | What it is |
|---|---|---|
| train | 512 (use 32, 128 or 512 of them) | random profile (β, α, γ, I_p) and random resistivity (core value, edge/core ratio, exponent) |
| val / test | 64 / 128 | same distribution as train |
| ood_ic | 128 | unseen **initial state**: an edge current (10–20 % of I_p), same dynamics. Visible in the input. |
| ood_drive | 128 | unseen **physics**: a non-inductive current drive (15–35 % of I_p). Absent from training and invisible in the input, so no model can predict it. It is there to test whether an uncertainty estimate notices. |

Run it after steps 1–4 above:

```bash
sbatch poseidon/make_data_time.sbatch        # CPU, writes data/gsdiff128.h5 (about 2.3 GB)
sbatch poseidon/finetune_time.sbatch         # GPU array: {pretrained, scratch} x {32, 128, 512}, seed 0
sbatch --export=ALL,SEED=1 poseidon/finetune_time.sbatch     # one more seed (repeat for 2, 3, ...)
python poseidon/summarize_time.py --runs runs_time --out runs_time/summary.png
```

Do the quick GPU test of step 6 first, with `finetune_time.py` and `--data data/gsdiff128.h5`.

Each run reports, per split, the relative L1 error of ψ at the final time for (i) one direct call t_0 → t_end, (ii) an 8-step autoregressive rollout, and (iii) persistence (ψ unchanged), which sets the scale: the flux changes by order 100 % over a trajectory.

Tested on CPU end to end with a small untrained network (data generation, training, evaluation, summary). **Not** tested: the real Poseidon weights with two channels, and GPU run time.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `CUDA driver version is insufficient` | Install a torch build for an older CUDA: `pip install torch --index-url https://download.pytorch.org/whl/cu121` |
| Download fails on a compute node | Do step 3 on the login node |
| `CUDA out of memory` | Add `--batch 8` |
| Job stays pending | Try another GPU partition from `sinfo`, or lower `--time` |
| `ModuleNotFoundError: scOT` | Re-run `bash ~/diffplasma/poseidon/setup_baobab.sh` |

## What to look for

1. **Sample efficiency:** at 32–128 samples the pretrained model should beat scratch. That is Poseidon's main claim, now tested on fusion physics.
2. **Unseen physics:** compare the dashed (edge current) and solid (test) curves. How much does the error grow, and does pretraining reduce that gap?
3. **Next step:** add uncertainty (ensembles over seeds, then conformal calibration) and check whether its coverage stays honest on the unseen-physics split.
