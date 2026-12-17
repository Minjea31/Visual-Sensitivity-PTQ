#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
source ./env.sh
for name in cpupope32 cpuvqa12; do
 "$py" analyze.py "$name" fp16 rtn4 rtn3
done
"$py" audit.py --partial
"$py" transfer.py
"$py" breakdown.py
"$py" offset.py
"$py" budget.py
"$py" report.py
"$py" verify_report.py
