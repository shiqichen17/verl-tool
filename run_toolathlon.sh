#!/usr/bin/env bash
set -euo pipefail
set -x

##############################################################################
# Toolathlon GRPO Training Script
#
# Usage:
#   # Single task:
#   bash run_toolathlon.sh find-alita-paper
#
#   # Multiple tasks:
#   bash run_toolathlon.sh cooking-guidance arrange-workspace detect-revised-terms
#
#   # With overrides:
#   CUDA_VISIBLE_DEVICES=0,1 N_GPUS=2 MODEL_PATH=Qwen/Qwen2.5-3B-Instruct \
#     bash run_toolathlon.sh cooking-guidance
#
# Tasks with only local MCP servers (no external API keys needed):
#   arrange-workspace cooking-guidance courses-ta-hws detect-revised-terms
#   dietary-health excel-data-transformation excel-market-research
#   interview-report ppt-analysis privacy-desensitization
#   reimbursement-form-filler university-course-selection
##############################################################################

if [ "$#" -lt 1 ]; then
    echo "Usage: $0 <task-name> [task-name ...]"
    echo "Example: $0 cooking-guidance"
    echo "Example: $0 arrange-workspace detect-revised-terms"
    exit 1
fi

NUM_TASKS="$#"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ── Paths ──────────────────────────────────────────────────────────────────
TOOLATHLON_ROOT="${TOOLATHLON_ROOT:-/volume/qshi/Toolathlon}"
ENV_PREFIX="${ENV_PREFIX:-/volume/qshi/.conda/envs/verl-tool}"
MODEL_PATH="${MODEL_PATH:-/volume/qshi/models/Qwen/Qwen2.5-1.5B-Instruct}"
NODE_MCP_VENDOR_DIR="${NODE_MCP_VENDOR_DIR:-/volume/qshi/node-mcp-vendor}"
PYTHON_BIN="${ENV_PREFIX}/bin/python3"

export TOOLATHLON_GYM_ROOT="${TOOLATHLON_ROOT}"
export LOCAL_SERVERS_PATH="${TOOLATHLON_ROOT}/local_servers"
export ENV_PREFIX
export NODE_MCP_VENDOR_DIR
export PYTHON_BIN
export PYTHONPATH="${TOOLATHLON_ROOT}:${SCRIPT_DIR}:${PYTHONPATH:-}"
export PATH="${ENV_PREFIX}/bin:${PATH}"

# Ensure node/npx are on PATH for MCP servers in non-interactive shells.
NODE_BIN_CANDIDATES=(
    "${NODE_BIN_DIR:-}"
    "${NVM_BIN:-}"
    "${HOME}/.nvm/versions/node/v22.16.0/bin"
    "/volume/qshi/Openclaw-Arena/node-v24.14.1-linux-x64/bin"
)
for node_bin in "${NODE_BIN_CANDIDATES[@]}"; do
    if [ -n "${node_bin}" ] && [ -x "${node_bin}/npx" ]; then
        export PATH="${node_bin}:${PATH}"
        export NODE_BIN_DIR="${node_bin}"
        break
    fi
done

# Fix libstdc++ for conda env (sqlite3 / icu dependency)
CONDA_LIBSTDCPP="${ENV_PREFIX}/lib/libstdc++.so.6.0.34"
if [ -f "${CONDA_LIBSTDCPP}" ]; then
    export LD_PRELOAD="${CONDA_LIBSTDCPP}${LD_PRELOAD:+:${LD_PRELOAD}}"
fi

# ── GPU ────────────────────────────────────────────────────────────────────
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export VLLM_USE_V1=1
N_GPUS="${N_GPUS:-1}"

# ── Training hyperparams ──────────────────────────────────────────────────
ROLLOUT_N="${ROLLOUT_N:-4}"
MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-4096}"
MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-2048}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-${NUM_TASKS}}"
if [ "${TRAIN_BATCH_SIZE}" -lt 1 ]; then TRAIN_BATCH_SIZE=1; fi
PPO_MINI_BATCH_SIZE="${PPO_MINI_BATCH_SIZE:-${TRAIN_BATCH_SIZE}}"
PPO_MICRO_BATCH_SIZE="${PPO_MICRO_BATCH_SIZE:-1}"
LOGPROB_MICRO_BATCH_SIZE="${LOGPROB_MICRO_BATCH_SIZE:-1}"
MAX_ASSISTANT_TURNS="${MAX_ASSISTANT_TURNS:-24}"
MAX_USER_TURNS="${MAX_USER_TURNS:-24}"
TOTAL_EPOCHS="${TOTAL_EPOCHS:-1}"
SAVE_FREQ="${SAVE_FREQ:--1}"
TEST_FREQ="${TEST_FREQ:-1}"
LR="${LR:-1e-6}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.4}"
ATTN_IMPLEMENTATION="${ATTN_IMPLEMENTATION:-flash_attention_2}"

# Cap batch sizes
if [ "${TRAIN_BATCH_SIZE}" -gt "${NUM_TASKS}" ]; then
    TRAIN_BATCH_SIZE="${NUM_TASKS}"
fi
if [ "${PPO_MINI_BATCH_SIZE}" -gt "${TRAIN_BATCH_SIZE}" ]; then
    PPO_MINI_BATCH_SIZE="${TRAIN_BATCH_SIZE}"
fi

# ── Prepare assets ─────────────────────────────────────────────────────────
TASK_TAG="$(printf '%s\n' "$@" | tr '/-' '_' | paste -sd '__' -)"
RUN_ROOT="${RUN_ROOT:-${SCRIPT_DIR}/toolathlon_runs/${TASK_TAG}}"

TASK_ARGS=()
for task_dir in "$@"; do
    TASK_ARGS+=(--task-dir "finalpool/${task_dir}")
done

mkdir -p "${RUN_ROOT}"
echo ">>> Preparing Toolathlon assets into ${RUN_ROOT}"

"${PYTHON_BIN}" "${SCRIPT_DIR}/examples/toolathlon_gym/prepare_toolathlon_gym.py" \
    --output-dir "${RUN_ROOT}" \
    --agent-short-name "verl_tool_agent" \
    "${TASK_ARGS[@]}"

DATASET_PATH="${RUN_ROOT}/dataset.jsonl"
TOOL_CONFIG_PATH="${RUN_ROOT}/tool_config.json"
INTERACTION_CONFIG_PATH="${RUN_ROOT}/interaction_config.json"

# Verify generated files
for f in "${DATASET_PATH}" "${TOOL_CONFIG_PATH}" "${INTERACTION_CONFIG_PATH}"; do
    if [ ! -s "$f" ]; then
        echo "ERROR: Expected file not found or empty: $f"
        exit 1
    fi
done
echo ">>> Assets ready. Dataset: $(wc -l < "${DATASET_PATH}") rows"

# ── Launch GRPO training ──────────────────────────────────────────────────
TIMESTAMP="$(date -u +%Y%m%d_%H%M%S)"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-toolathlon_${TASK_TAG}_${TIMESTAMP}}"

echo ">>> Starting GRPO training: ${EXPERIMENT_NAME}"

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
    actor_rollout_ref.model.lora_rank="${LORA_RANK:-0}" \
    actor_rollout_ref.model.lora_alpha="${LORA_ALPHA:-32}" \
    actor_rollout_ref.actor.optim.lr="${LR}" \
    actor_rollout_ref.actor.ppo_mini_batch_size="${PPO_MINI_BATCH_SIZE}" \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu="${PPO_MICRO_BATCH_SIZE}" \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu="${PPO_MAX_TOKEN_LEN_PER_GPU:-16384}" \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef="${KL_LOSS_COEF:-0.001}" \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.mode=async \
    actor_rollout_ref.rollout.tensor_model_parallel_size="${TENSOR_PARALLEL_SIZE:-1}" \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu="${LOGPROB_MICRO_BATCH_SIZE}" \
    actor_rollout_ref.rollout.gpu_memory_utilization="${GPU_MEMORY_UTILIZATION}" \
    actor_rollout_ref.rollout.n="${ROLLOUT_N}" \
    actor_rollout_ref.rollout.load_format=safetensors \
    actor_rollout_ref.rollout.enforce_eager=true \
    actor_rollout_ref.rollout.free_cache_engine=true \
    actor_rollout_ref.rollout.layered_summon=True \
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
    trainer.logger="${LOGGER:-[\"console\"]}" \
    trainer.project_name="${PROJECT_NAME:-toolathlon_grpo}" \
    trainer.experiment_name="${EXPERIMENT_NAME}" \
    trainer.val_before_train=False \
    trainer.n_gpus_per_node="${N_GPUS}" \
    trainer.nnodes=1 \
    trainer.save_freq="${SAVE_FREQ}" \
    trainer.test_freq="${TEST_FREQ}" \
    trainer.total_epochs="${TOTAL_EPOCHS}"
