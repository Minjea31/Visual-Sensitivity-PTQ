cd "$(dirname "${BASH_SOURCE[0]}")" || return 1
export PYTHONPATH="$PWD/compat:$HOME/TinyLLaVA-PruneQuant/scripts:$HOME/TinyLLaVA-PruneQuant/data/.cache/int4-study-python:$HOME/Replicate-PTQ"
export py="${VSP_PYTHON:-$HOME/anaconda3/envs/LLAVA/bin/python}" OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
