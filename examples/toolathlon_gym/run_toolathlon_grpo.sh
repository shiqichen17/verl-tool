#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 1 ]; then
    echo "Usage: $0 <task-dir> [task-dir ...]"
    echo "Example: $0 wc-customer-retention-email"
    exit 1
fi

NUM_TASKS="$#"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"

export TOOLATHLON_GYM_ROOT="${TOOLATHLON_GYM_ROOT:-/volume/qshi/toolathlon_gym}"
export LOCAL_SERVERS_PATH="${LOCAL_SERVERS_PATH:-${TOOLATHLON_GYM_ROOT}/local_servers}"
export PYTHON_BIN="${PYTHON_BIN:-$(command -v python3)}"
export PYTHONPATH="${TOOLATHLON_GYM_ROOT}:${PYTHONPATH:-}"

if [ -z "${MODEL_PATH:-}" ]; then
    echo "MODEL_PATH is required, e.g. MODEL_PATH=Qwen/Qwen2.5-3B-Instruct"
    exit 1
fi

if [ ! -d "${TOOLATHLON_GYM_ROOT}" ]; then
    echo "TOOLATHLON_GYM_ROOT does not exist: ${TOOLATHLON_GYM_ROOT}"
    exit 1
fi

N_GPUS="${N_GPUS:-}"
if [ -z "${N_GPUS}" ]; then
    if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
        N_GPUS="$(awk -F',' '{print NF}' <<< "${CUDA_VISIBLE_DEVICES}")"
    else
        N_GPUS=1
    fi
fi

ROLLOUT_NAME="${ROLLOUT_NAME:-sglang}"
ROLLOUT_TP_SIZE="${ROLLOUT_TP_SIZE:-1}"
ROLLOUT_N="${ROLLOUT_N:-4}"
MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-4096}"
MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-2048}"
DEFAULT_BATCH_SIZE="${NUM_TASKS}"
if [ "${DEFAULT_BATCH_SIZE}" -lt 1 ]; then
    DEFAULT_BATCH_SIZE=1
fi

TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-${DEFAULT_BATCH_SIZE}}"
PPO_MINI_BATCH_SIZE="${PPO_MINI_BATCH_SIZE:-${TRAIN_BATCH_SIZE}}"
PPO_MICRO_BATCH_SIZE="${PPO_MICRO_BATCH_SIZE:-1}"
LOGPROB_MICRO_BATCH_SIZE="${LOGPROB_MICRO_BATCH_SIZE:-1}"
MAX_ASSISTANT_TURNS="${MAX_ASSISTANT_TURNS:-24}"
MAX_USER_TURNS="${MAX_USER_TURNS:-24}"
TOTAL_EPOCHS="${TOTAL_EPOCHS:-1}"
SAVE_FREQ="${SAVE_FREQ:-20}"
TEST_FREQ="${TEST_FREQ:-20}"
LR="${LR:-1e-6}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.55}"
EXPERIMENT_PREFIX="${EXPERIMENT_PREFIX:-toolathlon_grpo}"
AGENT_SHORT_NAME="${AGENT_SHORT_NAME:-verl_tool_agent}"
ATTN_IMPLEMENTATION="${ATTN_IMPLEMENTATION:-sdpa}"

if [ "${TRAIN_BATCH_SIZE}" -gt "${NUM_TASKS}" ]; then
    echo "TRAIN_BATCH_SIZE (${TRAIN_BATCH_SIZE}) is larger than task count (${NUM_TASKS}); capping to ${NUM_TASKS}."
    TRAIN_BATCH_SIZE="${NUM_TASKS}"
fi

if [ "${PPO_MINI_BATCH_SIZE}" -gt "${TRAIN_BATCH_SIZE}" ]; then
    echo "PPO_MINI_BATCH_SIZE (${PPO_MINI_BATCH_SIZE}) is larger than TRAIN_BATCH_SIZE (${TRAIN_BATCH_SIZE}); capping to ${TRAIN_BATCH_SIZE}."
    PPO_MINI_BATCH_SIZE="${TRAIN_BATCH_SIZE}"
fi

TASK_TAG="$(printf '%s\n' "$@" | tr '/-' '_' | paste -sd '__' -)"
RUN_ROOT="${RUN_ROOT:-${PROJECT_DIR}/examples/toolathlon_gym/generated/${TASK_TAG}}"
TASK_ARGS=()
for task_dir in "$@"; do
    TASK_ARGS+=(--task-dir "${task_dir}")
done

mkdir -p "${RUN_ROOT}"

echo "Preparing Toolathlon-GYM assets into ${RUN_ROOT}"
"${PYTHON_BIN}" "${PROJECT_DIR}/examples/toolathlon_gym/prepare_toolathlon_gym.py" \
    --output-dir "${RUN_ROOT}" \
    --agent-short-name "${AGENT_SHORT_NAME}" \
    "${TASK_ARGS[@]}"

DATASET_PATH="${RUN_ROOT}/dataset.jsonl"
TOOL_CONFIG_PATH="${RUN_ROOT}/tool_config.json"
INTERACTION_CONFIG_PATH="${RUN_ROOT}/interaction_config.json"

if [ "${ROLLOUT_NAME}" = "vllm" ]; then
    export VLLM_USE_V1=1
fi

TIMESTAMP="$(date -u +%Y%m%d_%H%M%S)"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-${EXPERIMENT_PREFIX}_${TASK_TAG}_${TIMESTAMP}}"

echo "Starting GRPO training"
exec "${PYTHON_BIN}" -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    data.train_files="${DATASET_PATH}" \
    data.val_files="${DATASET_PATH}" \
    data.return_raw_chat=True \
    data.train_batch_size="${TRAIN_BATCH_SIZE}" \
    data.max_prompt_length="${MAX_PROMPT_LENGTH}" \
    data.max_response_length="${MAX_RESPONSE_LENGTH}" \
    data.filter_overlong_prompts=True \
    data.truncation=error \
    actor_rollout_ref.model.path="${MODEL_PATH}" \
    +actor_rollout_ref.model.override_config.attn_implementation="${ATTN_IMPLEMENTATION}" \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.optim.lr="${LR}" \
    actor_rollout_ref.actor.ppo_mini_batch_size="${PPO_MINI_BATCH_SIZE}" \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu="${PPO_MICRO_BATCH_SIZE}" \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu="${PPO_MAX_TOKEN_LEN_PER_GPU:-16384}" \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.name="${ROLLOUT_NAME}" \
    actor_rollout_ref.rollout.mode=async \
    actor_rollout_ref.rollout.tensor_model_parallel_size="${ROLLOUT_TP_SIZE}" \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu="${LOGPROB_MICRO_BATCH_SIZE}" \
    actor_rollout_ref.rollout.gpu_memory_utilization="${GPU_MEMORY_UTILIZATION}" \
    actor_rollout_ref.rollout.n="${ROLLOUT_N}" \
    actor_rollout_ref.rollout.enforce_eager="${ROLLOUT_ENFORCE_EAGER:-true}" \
    actor_rollout_ref.rollout.free_cache_engine="${ROLLOUT_FREE_CACHE_ENGINE:-true}" \
    actor_rollout_ref.rollout.multi_turn.enable=True \
    actor_rollout_ref.rollout.multi_turn.format=hermes \
    actor_rollout_ref.rollout.multi_turn.max_assistant_turns="${MAX_ASSISTANT_TURNS}" \
    actor_rollout_ref.rollout.multi_turn.max_user_turns="${MAX_USER_TURNS}" \
    actor_rollout_ref.rollout.multi_turn.tool_config_path="${TOOL_CONFIG_PATH}" \
    actor_rollout_ref.rollout.multi_turn.interaction_config_path="${INTERACTION_CONFIG_PATH}" \
    actor_rollout_ref.rollout.agent.default_agent_loop=tool_agent \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu="${LOGPROB_MICRO_BATCH_SIZE}" \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    +actor_rollout_ref.ref.model.override_config.attn_implementation="${ATTN_IMPLEMENTATION}" \
    algorithm.use_kl_in_reward=False \
    trainer.critic_warmup=0 \
    trainer.logger="${TRAINER_LOGGER:-[\"console\"]}" \
    trainer.project_name="${PROJECT_NAME:-toolathlon_gym}" \
    trainer.experiment_name="${EXPERIMENT_NAME}" \
    trainer.val_before_train=False \
    trainer.n_gpus_per_node="${N_GPUS}" \
    trainer.nnodes="${NNODES:-1}" \
    trainer.save_freq="${SAVE_FREQ}" \
    trainer.test_freq="${TEST_FREQ}" \
    trainer.total_epochs="${TOTAL_EPOCHS}"
