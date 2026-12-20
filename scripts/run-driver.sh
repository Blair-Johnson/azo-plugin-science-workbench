#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# Scrub host Python/Conda/virtualenv environment variables so the private driver
# environment runs cleanly regardless of the caller's shell or parent process.
unset PYTHONHOME PYTHONSTARTUP PYTHONUSERBASE VIRTUAL_ENV CONDA_PREFIX CONDA_DEFAULT_ENV CONDA_SHLVL PYTHONPATH

export PYTHONPATH="${ROOT_DIR}:${ROOT_DIR}/src"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1

PIXI_PYTHON="${ROOT_DIR}/.pixi/envs/default/bin/python"
if [[ -x "${PIXI_PYTHON}" ]]; then
    exec "${PIXI_PYTHON}" -u -m driver.ipc_driver "$@"
fi

if command -v pixi >/dev/null 2>&1; then
    exec pixi run --manifest-path "${ROOT_DIR}/pixi.toml" driver "$@"
fi

exec python3 -u -m driver.ipc_driver "$@"
