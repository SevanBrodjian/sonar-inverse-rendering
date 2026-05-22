#!/usr/bin/env bash
# =============================================================================
# setup_env.sh – create a self-contained Python virtual environment for
#                sonar-inverse-rendering and install all dependencies.
#
# Usage:
#   bash setup_env.sh [--cpu]
#
#   --cpu   Force a CPU-only PyTorch installation (default: auto-detect CUDA).
#
# After running this script, activate the environment with:
#   source .venv/bin/activate
# =============================================================================

set -euo pipefail

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
VENV_DIR=".venv"
PYTHON_MIN_MINOR=11          # require Python 3.11+
TORCH_CUDA_INDEX="https://download.pytorch.org/whl/cu128"   # CUDA 12.8 wheels
TORCH_CPU_INDEX="https://download.pytorch.org/whl/cpu"

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
info()  { printf '\033[0;32m[setup]\033[0m %s\n' "$*"; }
warn()  { printf '\033[0;33m[setup]\033[0m %s\n' "$*"; }
fatal() { printf '\033[0;31m[setup]\033[0m ERROR: %s\n' "$*" >&2; exit 1; }

# ---------------------------------------------------------------------------
# 0. Parse flags
# ---------------------------------------------------------------------------
FORCE_CPU=0
for arg in "$@"; do
  case "$arg" in
    --cpu) FORCE_CPU=1 ;;
    *) fatal "Unknown argument: $arg" ;;
  esac
done

# ---------------------------------------------------------------------------
# 1. Locate Python 3.11+
# ---------------------------------------------------------------------------
find_python() {
  for candidate in python3.11 python3.12 python3.13 python3; do
    if command -v "$candidate" &>/dev/null; then
      local ver
      ver=$("$candidate" -c "import sys; print(sys.version_info.minor)" 2>/dev/null)
      local major
      major=$("$candidate" -c "import sys; print(sys.version_info.major)" 2>/dev/null)
      if [ "$major" -eq 3 ] && [ "$ver" -ge "$PYTHON_MIN_MINOR" ]; then
        echo "$candidate"
        return 0
      fi
    fi
  done
  return 1
}

PYTHON=$(find_python) || fatal \
  "Python 3.${PYTHON_MIN_MINOR}+ not found. Install it and re-run this script."

PYTHON_VERSION=$("$PYTHON" -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}')")
info "Using Python ${PYTHON_VERSION} at $(command -v "$PYTHON")"

# ---------------------------------------------------------------------------
# 2. Create (or reuse) the virtual environment
# ---------------------------------------------------------------------------
if [ -d "$VENV_DIR" ]; then
  warn "Virtual environment '${VENV_DIR}' already exists – reusing it."
  warn "Delete it and re-run to start fresh: rm -rf ${VENV_DIR}"
else
  info "Creating virtual environment in '${VENV_DIR}' …"
  "$PYTHON" -m venv "$VENV_DIR"
fi

# Point all subsequent commands at the new venv
VENV_PIP="$VENV_DIR/bin/pip"
VENV_PYTHON="$VENV_DIR/bin/python"

# Always upgrade pip & wheel first
info "Upgrading pip/wheel/setuptools …"
"$VENV_PIP" install --quiet --upgrade pip wheel setuptools

# ---------------------------------------------------------------------------
# 3. Install PyTorch (CUDA or CPU)
# ---------------------------------------------------------------------------
detect_cuda() {
  # Returns 0 (true) if an NVIDIA GPU with a working CUDA stack is present.
  #
  # nvidia-smi --query-gpu=… can exit non-zero (e.g. code 18) when there is an
  # NVML kernel/userspace version mismatch even though the GPU and CUDA toolkit
  # are fully functional.  We therefore check three independent signals and
  # accept any one of them.
  #
  # 1. nvidia-smi structured query (most authoritative, fails on NVML mismatch)
  if command -v nvidia-smi &>/dev/null && \
     nvidia-smi --query-gpu=name --format=csv,noheader &>/dev/null; then
    return 0
  fi
  # 2. CUDA compiler (nvcc) – present when the CUDA toolkit is installed
  if command -v nvcc &>/dev/null; then
    return 0
  fi
  # 3. GPU device node – created by the kernel module, survives NVML mismatches
  if ls /dev/nvidia[0-9]* &>/dev/null 2>&1; then
    return 0
  fi
  return 1
}

if [ "$FORCE_CPU" -eq 1 ]; then
  USE_CUDA=0
  info "CPU-only mode requested via --cpu flag."
elif detect_cuda; then
  USE_CUDA=1
  CUDA_VER=$(nvidia-smi | awk '/CUDA Version:/{print $NF}' 2>/dev/null || echo "unknown")
  info "NVIDIA GPU detected (driver reports CUDA ${CUDA_VER}). Installing CUDA-enabled PyTorch."
else
  USE_CUDA=1
  warn "nvidia-smi not found or returned no GPUs — defaulting to CUDA wheels anyway."
  warn "If you truly have no GPU, re-run with:  bash setup_env.sh --cpu"
fi

if [ "$USE_CUDA" -eq 1 ]; then
  info "Installing torch / torchvision / torchaudio (CUDA 12.8 wheels) …"
  "$VENV_PIP" install --progress-bar on \
    torch torchvision torchaudio \
    --index-url "$TORCH_CUDA_INDEX"
else
  info "Installing torch / torchvision / torchaudio (CPU wheels) …"
  "$VENV_PIP" install --progress-bar on \
    torch torchvision torchaudio \
    --index-url "$TORCH_CPU_INDEX"
fi

# ---------------------------------------------------------------------------
# 4. Install sonar-rendering package + all other dependencies
#    -e / editable mode so changes to sonar_rendering/ are reflected immediately
# ---------------------------------------------------------------------------
info "Installing sonar-rendering package in editable mode (with notebook extras) …"
"$VENV_PIP" install --quiet -e ".[notebooks]"

# ---------------------------------------------------------------------------
# 5. Extend PYTHONPATH inside the venv so that the helper scripts in scripts/
#    are importable as top-level modules (dset_helpers, rigid_rotation_*).
# ---------------------------------------------------------------------------
SCRIPTS_ABS="$(cd "$(dirname "$0")/scripts" && pwd)"

ACTIVATE="$VENV_DIR/bin/activate"
if ! grep -q "sonar-inverse-rendering pythonpath" "$ACTIVATE" 2>/dev/null; then
  info "Appending scripts/ to PYTHONPATH in ${ACTIVATE} …"
  cat >> "$ACTIVATE" <<EOF

# -- sonar-inverse-rendering pythonpath extension (added by setup_env.sh) --
export PYTHONPATH="${SCRIPTS_ABS}\${PYTHONPATH:+:\$PYTHONPATH}"
EOF
fi

# ---------------------------------------------------------------------------
# 6. Smoke-test
# ---------------------------------------------------------------------------
info "Running smoke tests …"
"$VENV_PYTHON" - <<'PYEOF'
import sonar_rendering
from sonar_rendering import Scene, build_renderer, PolarSeafloor
import torch
print(f"  sonar_rendering OK")
print(f"  torch {torch.__version__}  |  CUDA available: {torch.cuda.is_available()}")
PYEOF

"$VENV_PYTHON" -c "from BathCNN import SonarHeightDataset, UNet, load_model; print('  BathCNN OK')"
"$VENV_PYTHON" -c "import PIL, scipy, matplotlib, numpy, tqdm; print('  Supporting deps OK')"

# ---------------------------------------------------------------------------
# 7. Done
# ---------------------------------------------------------------------------
cat <<EOF

$(printf '\033[0;32m')=============================================================
  Environment ready!
$(printf '\033[0m')
  Activate with:
    source ${VENV_DIR}/bin/activate

  Quick-start:
    # Run the differentiable rendering demo
    jupyter lab demo/animate_sphere_fitting.ipynb

    # Run the dataset-fitting demo
    jupyter lab demo/fit_seafloor_from_dataset.ipynb

    # Run the evaluation script (from project root)
    python scripts/evaluation.py --data-root ./datasets/test_raw

    # Train the CNN baseline
    bash BathCNN/train.sh ./datasets

  Notes:
    • The sonar_rendering package is installed in editable mode,
      so edits to sonar_rendering/ take effect without reinstalling.
    • Blender visualisation helpers (sonar_rendering.visualization)
      require a separate Blender installation and are not installed
      by this script (see README).
$(printf '\033[0;32m')=============================================================
$(printf '\033[0m')
EOF
