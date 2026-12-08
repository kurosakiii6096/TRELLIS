#!/usr/bin/env bash
# Source from a launcher; preserve the caller's GPU selection.
studio_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
if ! declare -F conda >/dev/null; then
    if command -v conda >/dev/null; then
        source "$(conda info --base)/etc/profile.d/conda.sh"
    else
        source "${STUDIO_CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
    fi
fi
conda activate "${STUDIO_CONDA_ENV:-trellis}"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$studio_root:$studio_root/TRELLIS${PYTHONPATH:+:$PYTHONPATH}"
export TORCH_HOME="${TORCH_HOME:-$studio_root/torch-cache}"
export U2NET_HOME="${U2NET_HOME:-$studio_root/models/rembg}"
export CUDA_HOME="$CONDA_PREFIX"
export PATH="$CUDA_HOME/bin:$PATH"
export CC=x86_64-conda-linux-gnu-gcc
export CXX=x86_64-conda-linux-gnu-g++
export CUDAHOSTCXX=x86_64-conda-linux-gnu-g++
export TORCH_CUDA_ARCH_LIST=8.9
export MAX_JOBS=4
export OMP_NUM_THREADS=4
export NVCC_PREPEND_FLAGS='-I/usr/include -I/usr/include/x86_64-linux-gnu'
export CXXFLAGS='-I/usr/include -I/usr/include/x86_64-linux-gnu'
export CFLAGS='-I/usr/include -I/usr/include/x86_64-linux-gnu'
export ATTN_BACKEND=xformers
export SPCONV_ALGO=native
