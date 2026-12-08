#!/bin/bash
#SBATCH -A ehpc-aif-2026pg01-1268-gpu
#SBATCH -p gpu
#SBATCH --gpus 1
#SBATCH -c 16
#SBATCH -t 00:45:00
#SBATCH -J wsm-env
#SBATCH -o /nobackup/proj/disk/assert-kth/personal/andre/wsm-env/logs/%x-%j.out
set -ex
source /nobackup/proj/disk/assert-kth/personal/andre/wsm-env/env.sh
uname -m; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
uv python install 3.12
uv venv --clear --python 3.12 $E/venv-$(uname -m)
source $E/venv-$(uname -m)/bin/activate
uv pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu129
uv pip install transformers==4.56.2 tokenizers==0.22.2 safetensors accelerate numpy==2.2.6 "triton==3.4.0" scikit-learn matplotlib pytest
cd $WSM_ROOT && uv pip install --no-deps -e .
python - <<'PY'
import torch, transformers, triton, platform
print("python", platform.python_version(), platform.machine())
print("torch", torch.__version__, "cuda", torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))
print("transformers", transformers.__version__, "triton", triton.__version__)
a=torch.randn(1024,1024,device='cuda',dtype=torch.bfloat16); print("bf16 matmul ok", (a@a).float().abs().mean().item())
from huggingface_hub import snapshot_download
for m in ["Qwen/Qwen3-0.6B-Base","Qwen/Qwen3-1.7B-Base"]: print(snapshot_download(m))
PY
pip list 2>/dev/null | head -0; uv pip freeze > $E/freeze-$(uname -m).txt
rm -rf $UV_CACHE_DIR
