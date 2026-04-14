# Toolathlon-GYM Agent Loop

This integration wires a Toolathlon-GYM task into `verl.experimental.agent_loop` with:

- Toolathlon task prompts converted into `RLHFDataset` rows
- Toolathlon preprocess/evaluation wrapped as a `verl` interaction
- Toolathlon MCP server yaml configs converted into a `fastmcp` client json config
- Local compatibility tools for `claim_done`, `python_execute`, and overlong outputs

Current scope:

- Works well for single-task runs, or small task batches whose MCP configs do not depend on per-task `${task_dir}` values.
- Full mixed training across all 503 tasks is not solved here, because `AgentLoopManager` initializes MCP clients once per rollout worker, while Toolathlon-GYM needs some servers and sandboxes to be task-specific.

## Recommended environment

Use one merged Python 3.12 environment for both `verl` and `toolathlon_gym`. Separate `Toolathlon` and `verl` environments are not enough for training, because rollout workers, preprocess, and evaluation all run inside the same Python environment.

The baseline setup in this repo is:

```bash
bash examples/toolathlon_gym/create_compatible_env.sh
conda activate /volume/qshi/verl/.conda/envs/verl-toolathlon
```

## Prepare assets

```bash
python examples/toolathlon_gym/prepare_toolathlon_gym.py \
  --task-dir wc-customer-retention-email \
  --output-dir /volume/qshi/verl/examples/toolathlon_gym/generated/wc_customer_retention
```

That writes:

- `dataset.jsonl`
- `tool_config.json`
- `interaction_config.json`
- `mcp_server.json`

The prepare script also rewrites Toolathlon-GYM preprocess/eval commands to execute the task `main.py` files directly. This avoids Python module import failures for task names that contain `-`.

## One-command training

For a single task, the shortest path is:

```bash
MODEL_PATH=Qwen/Qwen2.5-3B-Instruct \
bash examples/toolathlon_gym/run_toolathlon_grpo.sh wc-customer-retention-email
```

Useful overrides:

```bash
MODEL_PATH=Qwen/Qwen2.5-3B-Instruct \
CUDA_VISIBLE_DEVICES=0,1 \
N_GPUS=2 \
TRAIN_BATCH_SIZE=16 \
PPO_MINI_BATCH_SIZE=16 \
PPO_MICRO_BATCH_SIZE=2 \
ROLLOUT_N=2 \
TOTAL_EPOCHS=3 \
bash examples/toolathlon_gym/run_toolathlon_grpo.sh wc-customer-retention-email
```

## Training overrides

Use the generated paths in your PPO/GRPO config overrides. The important pieces are:

```bash
data.train_files=/abs/path/dataset.jsonl
data.val_files=/abs/path/dataset.jsonl
actor_rollout_ref.rollout.agent.default_agent_loop=tool_agent
actor_rollout_ref.rollout.multi_turn.tool_config_path=/abs/path/tool_config.json
actor_rollout_ref.rollout.multi_turn.interaction_config_path=/abs/path/interaction_config.json
data.need_tools_kwargs=true
```

You also need async rollout enabled.

## Environment

`toolathlon_gym` pins Python `3.12.11`; `verl` supports `>=3.10`. The compatible baseline in this repo is a dedicated Python 3.12 environment plus editable installs for both repos.

See:

- [environment.yml](/volume/qshi/verl/examples/toolathlon_gym/environment.yml)
- [create_compatible_env.sh](/volume/qshi/verl/examples/toolathlon_gym/create_compatible_env.sh)
