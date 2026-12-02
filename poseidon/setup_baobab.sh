#!/bin/bash
# One-time setup on Baobab (or any Linux cluster). Safe to re-run: finished steps are skipped.
#   bash ~/diffplasma/poseidon/setup_baobab.sh
# Run it on the LOGIN node: it needs internet (conda, pip, GitHub, Hugging Face).
set -eo pipefail

CONDA_DIR=${CONDA_DIR:-$HOME/miniforge3}
CAMLAB_DIR=${CAMLAB_DIR:-$HOME/camlab-poseidon}
DIFFPLASMA_DIR=${DIFFPLASMA_DIR:-$HOME/diffplasma}
ENV_NAME=poseidon

# 1. conda (Miniforge in your home directory)
if [ ! -x "$CONDA_DIR/bin/conda" ]; then
  echo ">> installing Miniforge into $CONDA_DIR"
  curl -L -o /tmp/miniforge-$USER.sh \
    https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
  bash /tmp/miniforge-$USER.sh -b -p "$CONDA_DIR"
else
  echo ">> conda found in $CONDA_DIR"
fi
source "$CONDA_DIR/bin/activate"

# 2. Python environment
if conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  echo ">> environment '$ENV_NAME' exists"
else
  echo ">> creating environment '$ENV_NAME'"
  conda create -y -n "$ENV_NAME" python=3.11
fi
conda activate "$ENV_NAME"

# 3. CAMLab's Poseidon code
if [ ! -d "$CAMLAB_DIR" ]; then
  echo ">> cloning Poseidon into $CAMLAB_DIR"
  git clone https://github.com/camlab-ethz/poseidon.git "$CAMLAB_DIR"
else
  echo ">> Poseidon code found in $CAMLAB_DIR"
fi

# 4. Python packages (versions tested with this project)
pip install torch "transformers==4.49.0" accelerate h5py matplotlib huggingface_hub
pip install -e "$CAMLAB_DIR" --no-deps
pip install -e "$DIFFPLASMA_DIR"

# 5. folders and Poseidon-T weights
cd "$DIFFPLASMA_DIR"
mkdir -p logs data models runs
if [ ! -f models/Poseidon-T/config.json ]; then
  echo ">> downloading Poseidon-T"
  python -c "from huggingface_hub import snapshot_download; snapshot_download('camlab-ethz/Poseidon-T', local_dir='models/Poseidon-T')"
else
  echo ">> Poseidon-T weights found"
fi

python -c "import torch, jax, scOT; print('setup ok | torch', torch.__version__, '| jax', jax.__version__)"
echo ">> done. In every new terminal or job:  source ~/diffplasma/poseidon/env.sh"
