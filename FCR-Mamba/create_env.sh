#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
backend=${1:-cu121}

case "$backend" in
    -h|--help)
        printf '%s\n' 'Usage: [ENV_NAME=NAME] bash create_env.sh [cu121|cpu]'
        exit 0
        ;;
    cu121) env_name=${ENV_NAME:-fcr-mamba} ;;
    cpu) env_name=${ENV_NAME:-fcr-mamba-cpu} ;;
    *)
        printf 'Unknown backend %s. Choose cu121 or cpu.\n' "$backend" >&2
        exit 2
        ;;
esac

if (( $# > 1 )); then
    printf '%s\n' 'Pass at most one backend argument.' >&2
    exit 2
fi

if ! command -v conda >/dev/null; then
    printf '%s\n' 'Conda is required to create the environment.' >&2
    exit 1
fi

if [[ "$backend" == cu121 && "$(uname -s)-$(uname -m)" != Linux-x86_64 ]]; then
    printf '%s\n' 'The pinned CUDA wheels support Linux x86-64. Use the cpu backend for smoke tests.' >&2
    exit 2
fi

if conda run --name "$env_name" python --version >/dev/null 2>&1; then
    conda run --name "$env_name" python -c 'import sys; sys.exit(0 if sys.version_info[:2] == (3, 11) else "This environment needs Python 3.11.")'
else
    conda create --yes --name "$env_name" --override-channels --channel conda-forge python=3.11.14 pip
fi

python_cmd=(conda run --no-capture-output --name "$env_name" python)
torch_index="https://download.pytorch.org/whl/$backend"
torch_package=torch==2.5.1
if [[ "$(uname -s)" == Darwin ]]; then
    torch_index=https://pypi.org/simple
else
    torch_package+="+$backend"
fi
"${python_cmd[@]}" -m pip install "$torch_package" --index-url "$torch_index"
"${python_cmd[@]}" -m pip install -r "$script_dir/requirements.txt"

if [[ "$backend" == cu121 ]]; then
    wheel_tag='cu12torch2.5cxx11abiFALSE-cp311-cp311-linux_x86_64.whl'
    conv_url="https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.6.0/causal_conv1d-1.6.0+$wheel_tag"
    mamba_url="https://github.com/state-spaces/mamba/releases/download/v2.3.0/mamba_ssm-2.3.0+$wheel_tag"
    "${python_cmd[@]}" -m pip install einops==0.8.1 transformers==4.57.3 \
        "$conv_url#sha256=ef7d8f19da68673e9a0ef474df9b10a51e7f0554f6589a25edcc2886da875eb9" \
        "$mamba_url#sha256=b99d13a2c013723b649c77c1abd4bb4b63afdad222e1ed98205ded6de2531ae6"
    "${python_cmd[@]}" -c 'from mamba_ssm.ops.selective_scan_interface import selective_scan_fn'
fi

"${python_cmd[@]}" -m pip check
printf 'Run conda activate %s to use the environment.\n' "$env_name"
