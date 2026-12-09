#!/bin/bash
# env of run_seed.sh (pyT arm, code_py tree); usage: bash checks/seeds3/pyT/env.sh DIR CMD... (runs CMD in DIR)
CODE=${S3_CODE:-/nobackup/proj/disk/assert-kth/personal/andre/weight-space-micromachines/checks/seeds3/code_py}
REL=/nobackup/proj/disk/assert-kth/personal/andre/weight-space-micromachines
B=$REL/runs/seeds3
source $CODE/rl/gsm_grpo/env_local.sh
export TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True FLEX_SMALL=${FLEX_SMALL:-1}
export WSM_ROOT=$CODE WSM_REPO_ROOT=$CODE WSM_VETO=${WSM_VETO:-$REL/runs/veto_qwen3.pt}
export WSM_INTEG_DIR=$CODE/bbh_generic/integrate/code WSM_BBH_GENERIC=$CODE/bbh_generic RLENVS=$CODE/rl/library/mixed \
  RLW_DIR=$CODE/rl/wiring IFDIR=$CODE/ifeval/heldout IF_HOST=Qwen/Qwen3-0.6B WSM_RESUME_DIR=$B/resume
export PYTHONPATH=$B/pylib${PYTHONPATH:+:$PYTHONPATH} NLTK_DATA=$B/nltk_data
cd $1; shift
"$@"
