#!/usr/bin/env bash
set -eo pipefail
studio_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$studio_dir/env.sh"
cd "$studio_dir/.."
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-1}
exec python -m uvicorn trellis_studio.server:app --host "${STUDIO_HOST:-0.0.0.0}" --port "${STUDIO_PORT:-1796}" --log-level info
