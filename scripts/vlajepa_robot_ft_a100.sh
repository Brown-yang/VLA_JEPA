#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

DATASET_DIR="/data/datasets/jepa_data/libero_goal_no_noops_1.0.0_lerobot"

if [ ! -f "${DATASET_DIR}/meta/modality.json" ]; then
  cp examples/LIBERO/modality.json "${DATASET_DIR}/meta/modality.json"
fi

export WANDB_MODE=disabled
export TOKENIZERS_PARALLELISM=false
export TMPDIR=/tmp
export FFMPEG_THREADS=1
export OMP_NUM_THREADS=1
export NCCL_IB_DISABLE=1
export NCCL_BLOCKING_WAIT=1
export NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_TIMEOUT=1000

accelerate launch \
  --config_file ./starVLA/config/deepseeds/deepspeed_zero2.yaml \
  --num_processes 1 \
  ./starVLA/training/train_starvla.py \
  --config_yaml ./scripts/config/vlajepa_robot_ft.yaml \
  --framework.qwenvl.base_vlm=/data/models/Qwen3-VL-2B-Instruct \
  --framework.vj2_model.base_encoder=/data/models/vjepa2-vitl-fpc64-256 \
  --datasets.vla_data.data_root_dir=/data/datasets/jepa_data \
  --datasets.vla_data.data_mix=libero_goal \
  --datasets.vla_data.per_device_batch_size=4 \
  --run_id=libero_goal_ft_a100
