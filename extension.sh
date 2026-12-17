#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
source ./env.sh
todo=()
for method in {gptq4,paired4}_{41,73,97}; do
  if [[ ! -s "results/extension_${method}.npz" ]]; then todo+=("$method"); fi
done
if (("${#todo[@]}")); then "$py" -Bu run.py extension "${todo[@]}"; fi
"$py" extension.py
