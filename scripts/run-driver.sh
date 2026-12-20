#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

# Scrub host Python/Conda/virtualenv/Pixi environment variables so the private driver
# environment runs cleanly regardless of the caller's shell or parent process.
unset PYTHONHOME PYTHONSTARTUP PYTHONUSERBASE VIRTUAL_ENV CONDA_PREFIX CONDA_DEFAULT_ENV CONDA_SHLVL PYTHONPATH
unset LD_LIBRARY_PATH DYLD_LIBRARY_PATH
for var in $(compgen -v PIXI_ 2>/dev/null || true); do
    if [[ "${var}" =~ ^PIXI_[A-Za-z0-9_]*$ ]]; then
        unset "${var}"
    fi
done

export PYTHONNOUSERSITE=1
export PYTHONPATH="${ROOT_DIR}:${ROOT_DIR}/src"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1

LOCAL_ENV="${ROOT_DIR}/.pixi/envs/default"
PIXI_PYTHON="${LOCAL_ENV}/bin/python"
if [[ -x "${PIXI_PYTHON}" ]]; then
    export CONDA_PREFIX="${LOCAL_ENV}"
    export PATH="${LOCAL_ENV}/bin:${PATH:-}"
    exec "${PIXI_PYTHON}" -u -m driver.ipc_driver "$@"
fi

if command -v pixi >/dev/null 2>&1; then
    # Materialize the private env with all Pixi output sent to stderr so stdout
    # remains strictly NDJSON JSON-RPC 2.0.
    pixi install --manifest-path "${ROOT_DIR}/pixi.toml" >&2
    if [[ -x "${PIXI_PYTHON}" ]]; then
        export CONDA_PREFIX="${LOCAL_ENV}"
        export PATH="${LOCAL_ENV}/bin:${PATH:-}"
        exec "${PIXI_PYTHON}" -u -m driver.ipc_driver "$@"
    fi
    exec pixi run --quiet --manifest-path "${ROOT_DIR}/pixi.toml" driver "$@"
fi

exec python3 -u -m driver.ipc_driver "$@"
