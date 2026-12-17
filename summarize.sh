#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
source ./env.sh
"$py" -Bu analyze.py pope fp16 rtn8 rtn4 rtn3
"$py" -Bu analyze.py vqa fp16 rtn8 rtn4 rtn3
"$py" -Bu analyze.py pilot fp16 rtn4 {gptq4,pooled4,paired4,shuffle4}_{41,73,97}
bash finalize.sh
