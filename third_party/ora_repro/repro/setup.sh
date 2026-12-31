#!/usr/bin/env bash
# Linux CPU reference. Run from a fresh shell, before sourcing env.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
export UV_CACHE_DIR="${UV_CACHE_DIR:-/tmp/ora-direct-cache}"
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-/tmp/ora-direct-python}"
venv=${ORA_VENV:-/tmp/ora-ref}
if [[ ! -x "$venv/bin/python" ]]; then
    uv venv --no-project --python 3.12.13 "$venv"
fi
uv pip install --python "$venv/bin/python" --index https://download.pytorch.org/whl/cpu \
    --index-strategy unsafe-best-match -r repro/requirements.txt
git submodule update --init ora/external/abc-rigor
mkdir -p .cache/mesa .cache/sim-assets
if [[ ! -e .cache/mesa/usr/lib/x86_64-linux-gnu/libOSMesa.so.8 ]] && ! ldconfig -p | grep libOSMesa.so.8; then
    (cd .cache/mesa; apt-get download libosmesa6; dpkg-deb -x libosmesa6*.deb .)
fi
"$venv/bin/python" -m repro.download --endpoint "${HF_ENDPOINT:-https://huggingface.co}"
source repro/env.sh
if [[ -f .cache/sim-assets/i2rt_yam.tar.gz && -f .cache/sim-assets/task_water_bottles.tar.gz ]]; then
    python ora/external/abc-rigor/prepare.py --sim-source "$PWD/.cache/sim-assets" \
        --sim-package i2rt_yam task_water_bottles
else
    python ora/external/abc-rigor/prepare.py --sim-package i2rt_yam task_water_bottles
fi
python -m ora.sim.abc.assets --task put_plastic_bottles_in_bin --check
