#!/usr/bin/env bash
set -euo pipefail

source /home/yixin/miniconda3/etc/profile.d/conda.sh
conda activate trellis

export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=/cold_disk/data/zyx_data/3DV/TRELLIS:${PYTHONPATH:-}
export TORCH_HOME=/cold_disk/data/zyx_data/3DV/torch-cache
export CUDA_HOME="$CONDA_PREFIX"
export PATH="$CUDA_HOME/bin:$PATH"
export TORCH_CUDA_ARCH_LIST=8.9
export CC=x86_64-conda-linux-gnu-gcc
export CXX=x86_64-conda-linux-gnu-g++
export CUDAHOSTCXX=x86_64-conda-linux-gnu-g++
export NVCC_PREPEND_FLAGS='-I/usr/include -I/usr/include/x86_64-linux-gnu'
export CXXFLAGS='-I/usr/include -I/usr/include/x86_64-linux-gnu'
export CFLAGS='-I/usr/include -I/usr/include/x86_64-linux-gnu'
export SPCONV_ALGO=native
export ATTN_BACKEND=xformers

cd /cold_disk/data/zyx_data/3DV/TRELLIS
mkdir -p /cold_disk/data/zyx_data/3DV/results/official-example/logs
run_log=/cold_disk/data/zyx_data/3DV/results/official-example/logs/run-$(date -u +%Y%m%dT%H%M%SZ).log
python -u /cold_disk/data/zyx_data/3DV/results/official-example/run_official_example.py 2>&1 | tee "$run_log"
