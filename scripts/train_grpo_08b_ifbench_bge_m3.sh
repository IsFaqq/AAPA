#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
VERL_ROOT="${AAPA_VERL_ROOT:-${PROJECT_ROOT}/verl}"
REWARD_FN_PATH="${VERL_ROOT}/verl/utils/reward_score/__init__.py"

project_path() {
    case "$1" in
        /*) printf '%s\n' "$1" ;;
        *) printf '%s\n' "${PROJECT_ROOT}/$1" ;;
    esac
}

DATA_DIR="${AAPA_DATA_DIR:-${PROJECT_ROOT}/sampledata}"
DATA_DIR="$(project_path "${DATA_DIR}")"
IFBENCH_FILE="${AAPA_IFBENCH_FILE:-${DATA_DIR}/ifbench_verl_data_allpass.parquet}"
IFBENCH_FILE="$(project_path "${IFBENCH_FILE}")"
IFBENCH_VAL_FILE="${AAPA_IFBENCH_VAL_FILE:-${DATA_DIR}/test.parquet}"
IFBENCH_VAL_FILE="$(project_path "${IFBENCH_VAL_FILE}")"

for required_file in "${IFBENCH_FILE}" "${IFBENCH_VAL_FILE}"; do
    if [[ ! -f "${required_file}" ]]; then
        echo "Missing parquet file: ${required_file}" >&2
        echo "Download the released data from Hugging Face, or set AAPA_IFBENCH_FILE/AAPA_IFBENCH_VAL_FILE." >&2
        exit 1
    fi
done

MODEL_PATH="${AAPA_MODEL_PATH:-Qwen/Qwen3-0.6B}"
PROJECT_NAME="${AAPA_PROJECT_NAME:-aapa_ifbench_bge_m3}"
EXPERIMENT_NAME="${AAPA_EXPERIMENT_NAME:-aapa_08b_ifbench_bge_m3_1epoch}"
TRAINER_LOGGER="${AAPA_TRAINER_LOGGER:-['console','wandb']}"
NGPUS="${AAPA_NGPUS:-2}"
BGE_IP="${AAPA_BGE_IP:-127.0.0.1}"
BGE_PORT="${AAPA_BGE_PORT:-30000}"

if [[ "${TRAINER_LOGGER}" == *wandb* && -z "${WANDB_API_KEY:-}" ]]; then
    echo "WANDB_API_KEY is not set. Set it before launching this script." >&2
    exit 1
fi

export WANDB_PROJECT="${WANDB_PROJECT:-${PROJECT_NAME}}"
export WANDB_NAME="${WANDB_NAME:-${EXPERIMENT_NAME}}"
export RAY_ENABLE_UV_RUN_RUNTIME_ENV="${RAY_ENABLE_UV_RUN_RUNTIME_ENV:-0}"

cd "${VERL_ROOT}"

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    data.train_files="['${IFBENCH_FILE}']" \
    data.val_files="${IFBENCH_VAL_FILE}" \
    data.train_batch_size=16 \
    data.train_max_samples=-1 \
    data.val_max_samples=512 \
    data.max_prompt_length=2048 \
    data.max_response_length=1024 \
    data.filter_overlong_prompts_workers=4 \
    data.filter_overlong_prompts=True \
    data.truncation=error \
    actor_rollout_ref.model.path="${MODEL_PATH}" \
    actor_rollout_ref.model.trust_remote_code=True \
    +actor_rollout_ref.model.override_config.attn_implementation=sdpa \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.model.use_remove_padding=False \
    actor_rollout_ref.actor.ppo_mini_batch_size=8 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    +actor_rollout_ref.actor.use_adv_loss=True \
    +actor_rollout_ref.actor.adv_loss_coef=0.001 \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.max_model_len=3072 \
    actor_rollout_ref.rollout.max_num_batched_tokens=6144 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.temperature=1.2 \
    actor_rollout_ref.rollout.top_k=0 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.25 \
    actor_rollout_ref.rollout.n=1 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    algorithm.use_kl_in_reward=False \
    reward.reward_manager.name=batch \
    reward.custom_reward_function.path="${REWARD_FN_PATH}" \
    reward.custom_reward_function.name=aligning_batch_adv_compute_score \
    ++reward.custom_reward_function.reward_kwargs.sim_cal_method=bge \
    ++reward.custom_reward_function.reward_kwargs.adv_model_name=BGE-M3 \
    "++reward.custom_reward_function.reward_kwargs.adv_ip=['${BGE_IP}']" \
    ++reward.custom_reward_function.reward_kwargs.adv_port="${BGE_PORT}" \
    trainer.critic_warmup=0 \
    trainer.val_before_train=False \
    trainer.logger="${TRAINER_LOGGER}" \
    trainer.project_name="${PROJECT_NAME}" \
    trainer.experiment_name="${EXPERIMENT_NAME}" \
    trainer.n_gpus_per_node="${NGPUS}" \
    trainer.nnodes=1 \
    +trainer.seed=1234 \
    trainer.save_freq=100 \
    trainer.test_freq=100 \
    trainer.total_training_steps=null \
    trainer.total_epochs=1 \
    +data.apply_chat_template_kwargs.enable_thinking=False \
    "$@"
