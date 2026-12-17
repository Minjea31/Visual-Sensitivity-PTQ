#!/bin/bash
# Resume GPU work after the CUDA driver is available.
set -euo pipefail
cd "$(dirname "$0")"
source ./env.sh
"$py" -c 'import torch; assert torch.cuda.is_available(),"CUDA is unavailable"'
resume_group() {
 local dataset=$1
 shift
 local todo=()
 for method in "$@"; do
 if [[ ! -s "results/${dataset}_${method}.npz" || ! -s ".cache/${dataset}_${method}.pt" ]]; then todo+=("$method"); fi
 done
 if ((${#todo[@]})); then "$py" -Bu run.py "$dataset" "${todo[@]}"; fi
 "$py" -Bu analyze.py "$dataset" "$@"
}
resume_group pope fp16 rtn8 rtn4 rtn3
test -s .cache/vqa.pt || "$py" -Bu vision.py vqa
resume_group vqa fp16 rtn8 rtn4 rtn3
resume_group pilot fp16 rtn4 {gptq4,pooled4,paired4,shuffle4}_{41,73,97}
bash finalize.sh
