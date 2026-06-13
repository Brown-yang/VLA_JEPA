#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${repo_root}"

default_ckpt="${repo_root}/checkpoints/libero_goal_ft_from_cotrain_a100/checkpoints/steps_10000_pytorch_model.pt"
export CKPT_PATH="${CKPT_PATH:-${default_ckpt}}"
export TASK_SUITES="${TASK_SUITES:-libero_goal}"
export BASE_PORT="${BASE_PORT:-15083}"
export CUDA_DEVICE="${CUDA_DEVICE:-0}"
export NUM_TRIALS_PER_TASK="${NUM_TRIALS_PER_TASK:-50}"
export WITH_STATE="${WITH_STATE:-true}"
timestamp="$(date +"%Y%m%d_%H%M%S")"
export RESULT_FOLDER_NAME="${RESULT_FOLDER_NAME:-libero_goal_ft_from_cotrain_a100_steps_10000_${timestamp}}"

if [ ! -f "${CKPT_PATH}" ]; then
  echo "Missing checkpoint: ${CKPT_PATH}" >&2
  exit 1
fi

echo "Evaluating checkpoint: ${CKPT_PATH}"
echo "Task suites: ${TASK_SUITES}"
echo "CUDA device: ${CUDA_DEVICE}"
echo "Base port: ${BASE_PORT}"
echo "Trials per task: ${NUM_TRIALS_PER_TASK}"
echo "With state: ${WITH_STATE}"
echo "Result folder: results/${TASK_SUITES}/${RESULT_FOLDER_NAME}"

bash examples/LIBERO/eval_libero.sh
