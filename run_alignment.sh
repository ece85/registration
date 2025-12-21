#!/usr/bin/env bash

# example call: ./run_alignment.sh DSC04306.tif DSC04308.tif DSC04308_reg.tiff


set -euo pipefail

if [ "$#" -lt 2 ] || [ "$#" -gt 3 ]; then
  echo "Usage: $0 reference.avif moving.avif [output.tiff]"
  exit 1
fi

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${PROJECT_DIR}/.venv"

# shellcheck disable=SC1090
source "${VENV_DIR}/bin/activate"

REF="$1"
MOV="$2"
OUT="${3:-aligned.tiff}"

python "${PROJECT_DIR}/align_avif.py" "$REF" "$MOV" "$OUT" --bits 12  --save-hist