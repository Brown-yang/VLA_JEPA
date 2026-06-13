#!/usr/bin/env bash
set -euo pipefail

export PYTHONDONTWRITEBYTECODE=1
export LIBERO_HOME=/data/third_party/LIBERO
export LIBERO_CONFIG_PATH=/data/VLA-JEPA/VLA-JEPA-main/examples/LIBERO/libero_config
export LIBERO_SIM_SITE_PACKAGES=/opt/miniconda/envs/evo-rl/lib/python3.10/site-packages
export sim_python=/opt/miniconda/envs/VLA_JEPA/bin/python
export VLA_SITE_PACKAGES=/opt/miniconda/envs/VLA_JEPA/lib/python3.10/site-packages

repo_root=$(pwd)
base_pythonpath="${repo_root}:${LIBERO_HOME}:${PYTHONPATH:-}"
server_pythonpath="${base_pythonpath}"
eval_pythonpath="${repo_root}:${LIBERO_HOME}:${VLA_SITE_PACKAGES}:${LIBERO_SIM_SITE_PACKAGES}:${PYTHONPATH:-}"

your_ckpt=${CKPT_PATH:-/data/VLA-JEPA/VLA-JEPA-main/checkpoints/libero_goal_ft_a100/final_model/pytorch_model.pt}
folder_name=$(echo "$your_ckpt" | awk -F'/' '{print $(NF-2)"_"$(NF-1)"_"$NF}')
folder_name=${RESULT_FOLDER_NAME:-${folder_name}}

IFS=',' read -r -a items <<< "${TASK_SUITES:-libero_goal}"
host="127.0.0.1"
base_port=${BASE_PORT:-15083}
unnorm_key="franka"
cuda_device=${CUDA_DEVICE:-0}
num_trials_per_task=${NUM_TRIALS_PER_TASK:-50}
with_state=${WITH_STATE:-true}

mkdir -p logs results

# Run suites sequentially on one GPU. Override TASK_SUITES with a comma-separated
# list if you want to evaluate multiple benchmark suites on the same checkpoint.
for task_suite_name in "${items[@]}"
do
    port=$((base_port))
    LOG_DIR="logs/$(date +"%Y%m%d_%H%M%S")_${task_suite_name}"
    mkdir -p "${LOG_DIR}"

    PYTHONPATH="${server_pythonpath}" "${sim_python}" ./deployment/model_server/server_policy.py \
        --ckpt_path "${your_ckpt}" \
        --port "${port}" \
        --use_bf16 \
        --cuda "${cuda_device}" > "${LOG_DIR}/server.log" 2>&1 &
    server_pid=$!

    cleanup() {
        kill "${server_pid}" 2>/dev/null || true
        wait "${server_pid}" 2>/dev/null || true
    }
    trap cleanup EXIT

    for _ in $(seq 1 300); do
        if grep -q "server listening on 0.0.0.0:${port}" "${LOG_DIR}/server.log"; then
            break
        fi
        if ! kill -0 "${server_pid}" 2>/dev/null; then
            echo "Policy server exited before becoming ready. See ${LOG_DIR}/server.log" >&2
            exit 1
        fi
        sleep 1
    done

    video_out_path="results/${task_suite_name}/${folder_name}"
    mkdir -p "${video_out_path}"

    # export DEBUG=true

    PYTHONPATH="${eval_pythonpath}" "${sim_python}" ./examples/LIBERO/eval_libero.py \
        --args.pretrained-path "${your_ckpt}" \
        --args.host "$host" \
        --args.port "${port}" \
        --args.task-suite-name "$task_suite_name" \
        --args.num-trials-per-task "$num_trials_per_task" \
        --args.video-out-path "$video_out_path" \
        --args.with_state "$with_state" > "${video_out_path}/eval.log" 2>&1

    cleanup
    trap - EXIT
done
