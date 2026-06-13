#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

DATA_ROOT="/data/datasets/jepa_data"
DATASET_DIR="${DATA_ROOT}/libero_goal_no_noops_1.0.0_lerobot"

QWEN_MODEL="/data/models/Qwen3-VL-2B-Instruct"
VJEPA_MODEL="/data/models/vjepa2-vitl-fpc64-256"

FIRST_STAGE_CKPT="/data/VLA-JEPA/VLA-JEPA-main/checkpoints/libero_goal_ssv2_cotrain_a100/checkpoints/steps_20000_pytorch_model.pt"

if [ ! -d "${DATASET_DIR}" ]; then
  echo "Missing LIBERO dataset: ${DATASET_DIR}" >&2
  exit 1
fi

if [ ! -f "${DATASET_DIR}/meta/modality.json" ]; then
  cp examples/LIBERO/modality.json "${DATASET_DIR}/meta/modality.json"
fi

if [ ! -d "${QWEN_MODEL}" ]; then
  echo "Missing Qwen model: ${QWEN_MODEL}" >&2
  exit 1
fi

if [ ! -d "${VJEPA_MODEL}" ]; then
  echo "Missing V-JEPA2 model: ${VJEPA_MODEL}" >&2
  exit 1
fi

if [ ! -f "${FIRST_STAGE_CKPT}" ]; then
  echo "Missing first-stage checkpoint: ${FIRST_STAGE_CKPT}" >&2
  exit 1
fi

export WANDB_MODE=disabled
export TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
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
  --framework.qwenvl.base_vlm="${QWEN_MODEL}" \
  --framework.vj2_model.base_encoder="${VJEPA_MODEL}" \
  --datasets.vla_data.data_root_dir="${DATA_ROOT}" \
  --datasets.vla_data.data_mix=libero_goal \
  --datasets.vla_data.with_state=true \
  --datasets.vla_data.per_device_batch_size=4 \
  --trainer.pretrained_checkpoint="${FIRST_STAGE_CKPT}" \
  --run_id=libero_goal_ft_from_cotrain_a100
