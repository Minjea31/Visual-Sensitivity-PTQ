#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
source ./env.sh
mkdir -p .cache results
if [ "${1:-all}" = all ]; then
 for f in v2_Complementary_Pairs_Val_mscoco.zip v2_Annotations_Val_mscoco.zip v2_Questions_Val_mscoco.zip; do
 test -s .cache/$f || curl -fsSL --retry 2 "https://s3.amazonaws.com/cvmlp/vqa/mscoco/vqa/$f" -o .cache/$f
 done
 "$py" -Bu pairs.py
 "$py" -Bu vision.py pope
 "$py" -Bu run.py pope fp16 rtn8 rtn4 rtn3
fi
"$py" -Bu vision.py vqa >.cache/vis_vqa.log 2>&1
"$py" -Bu run.py vqa fp16 rtn4 rtn3 rtn8 >.cache/vqa.log 2>&1
"$py" -Bu run.py pilot fp16 rtn4 {gptq4,pooled4,paired4,shuffle4}_{41,73,97} >.cache/pilot.log 2>&1
