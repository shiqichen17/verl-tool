#!/usr/bin/env bash
set -euo pipefail

ENV_PREFIX="${1:-/volume/qshi/verl/.conda/envs/verl-toolathlon}"

conda env create --prefix "${ENV_PREFIX}" -f /volume/qshi/verl/examples/toolathlon_gym/environment.yml || \
conda env update --prefix "${ENV_PREFIX}" -f /volume/qshi/verl/examples/toolathlon_gym/environment.yml --prune

echo "Created or updated env at ${ENV_PREFIX}"
echo "Activate with: conda activate ${ENV_PREFIX}"
