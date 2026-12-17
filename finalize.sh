#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
source ./env.sh
for step in audit breakdown offset budget compare report verify_report figures; do
  "$py" "$step.py"
done
