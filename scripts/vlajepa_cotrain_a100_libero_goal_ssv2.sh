#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

DATA_ROOT="/data/datasets/jepa_data"
LIBERO_DATASET_DIR="${DATA_ROOT}/libero_goal_no_noops_1.0.0_lerobot"
SSV2_ROOT="${DATA_ROOT}/morpheushoc/something-something-v2"
SSV2_ARCHIVE_DIR="${SSV2_ROOT}/videos"
SSV2_VIDEO_DIR="${SSV2_ARCHIVE_DIR}/20bn-something-something-v2"
SSV2_TEXT_FILE="${SSV2_ROOT}/test-answers.csv"

QWEN_MODEL="/data/models/Qwen3-VL-2B-Instruct"
VJEPA_MODEL="/data/models/vjepa2-vitl-fpc64-256"

if [ ! -d "${LIBERO_DATASET_DIR}" ]; then
  echo "Missing LIBERO dataset: ${LIBERO_DATASET_DIR}" >&2
  exit 1
fi

if [ ! -f "${LIBERO_DATASET_DIR}/meta/modality.json" ]; then
  cp examples/LIBERO/modality.json "${LIBERO_DATASET_DIR}/meta/modality.json"
fi

if [ ! -f "${SSV2_TEXT_FILE}" ]; then
  echo "Missing SSV2 text file: ${SSV2_TEXT_FILE}" >&2
  exit 1
fi

if [ ! -d "${SSV2_VIDEO_DIR}" ] || ! find "${SSV2_VIDEO_DIR}" -maxdepth 1 -name "*.webm" -print -quit | grep -q .; then
  echo "Extracting SSV2 video archives into ${SSV2_ARCHIVE_DIR}"
  cat "${SSV2_ARCHIVE_DIR}"/20bn-something-something-v2-* | tar -xz -C "${SSV2_ARCHIVE_DIR}"
fi

if [ ! -d "${QWEN_MODEL}" ]; then
  echo "Missing Qwen model: ${QWEN_MODEL}" >&2
  exit 1
fi

if [ ! -d "${VJEPA_MODEL}" ]; then
  echo "Missing V-JEPA2 model: ${VJEPA_MODEL}" >&2
  exit 1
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
  ./starVLA/training/train_vlajepa_cotrain.py \
  --config_yaml ./scripts/config/vlajepa_cotrain.yaml \
  --framework.qwenvl.base_vlm="${QWEN_MODEL}" \
  --framework.vj2_model.base_encoder="${VJEPA_MODEL}" \
  --datasets.vla_data.data_root_dir="${DATA_ROOT}" \
  --datasets.vla_data.data_mix=libero_goal \
  --datasets.vla_data.with_state=true \
  --datasets.vla_data.per_device_batch_size=4 \
  --datasets.video_data.video_dir="${SSV2_VIDEO_DIR}" \
  --datasets.video_data.text_file="${SSV2_TEXT_FILE}" \
  --datasets.video_data.per_device_batch_size=4 \
  --run_id=libero_goal_ssv2_cotrain_a100
