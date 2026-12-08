# Source on a GPU (aarch64) node. Everything lives in assert-kth project space, nothing in /home.
E=/nobackup/proj/disk/assert-kth/personal/andre/wsm-env
export WSM_ROOT=/nobackup/proj/disk/assert-kth/personal/andre/weight-space-micromachines
export PATH=$E/bin-$(uname -m):$PATH
export HF_HOME=/nobackup/proj/disk/assert-kth/personal/andre/cache/huggingface
export UV_PYTHON_INSTALL_DIR=$E/python-$(uname -m)
# uv's download cache goes to node-local scratch (keeps the project file count down)
export UV_CACHE_DIR=/scratch/local/uv-${SLURM_JOB_ID:-$USER} UV_LINK_MODE=copy
export TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
# torch would size its CPU pool from the node (288 cores), not the job allocation
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
if [ -x $E/venv-$(uname -m)/bin/python ]; then source $E/venv-$(uname -m)/bin/activate; fi
