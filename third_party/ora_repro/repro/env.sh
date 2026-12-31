# Source from the repository root.
export PYTHONPATH="$PWD:$PWD/ora/external/abc-rigor:$PWD/serving/sglang"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
export LD_LIBRARY_PATH="$PWD/.cache/mesa/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=10 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=10
export YAMCTL_BUILD="$PWD/.cache/yamctl"
export PATH="${ORA_VENV:-/tmp/ora-ref}/bin:$PATH"
export ABC_SIM_CACHE_DIR="$PWD/.cache/abc" ABC_MJB_CACHE="$PWD/.cache/abc-scenes"
export MESA_SHADER_CACHE_DIR="$PWD/.cache/mesa-shader"
