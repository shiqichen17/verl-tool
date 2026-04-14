import argparse
import contextlib
import json
import os
import shlex
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
import yaml


def ensure_toolathlon_gym_importable() -> Path:
    root = Path(os.environ.get("TOOLATHLON_GYM_ROOT", "/volume/qshi/toolathlon_gym")).resolve()
    if not root.exists():
        raise FileNotFoundError(
            f"Toolathlon-GYM root not found: {root}. Set TOOLATHLON_GYM_ROOT to the repo path."
        )
    root_str = str(root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    return root


@contextlib.contextmanager
def toolathlon_gym_cwd():
    root = ensure_toolathlon_gym_importable()
    previous_cwd = Path.cwd()
    os.chdir(root)
    try:
        yield root
    finally:
        os.chdir(previous_cwd)


def resolve_placeholder(value, *, local_servers_path: str, workspace_root: str, task_dir: str):
    if isinstance(value, str):
        return (
            value.replace("${local_servers_paths}", local_servers_path)
            .replace("${agent_workspace}", workspace_root)
            .replace("${task_dir}", task_dir)
        )
    if isinstance(value, list):
        return [
            resolve_placeholder(
                item,
                local_servers_path=local_servers_path,
                workspace_root=workspace_root,
                task_dir=task_dir,
            )
            for item in value
        ]
    if isinstance(value, dict):
        return {
            key: resolve_placeholder(
                item,
                local_servers_path=local_servers_path,
                workspace_root=workspace_root,
                task_dir=task_dir,
            )
            for key, item in value.items()
        }
    return value


def load_toolathlon_server_yaml(server_name: str) -> dict:
    repo_root = ensure_toolathlon_gym_importable()
    config_path = repo_root / "configs" / "mcp_servers" / f"{server_name}.yaml"
    with config_path.open(encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not data:
        raise ValueError(f"Empty MCP config: {config_path}")
    return data


def _node_bin_path(command_name: str) -> str | None:
    for node_bin_dir in _candidate_node_bin_dirs():
        candidate = Path(node_bin_dir) / command_name
        if candidate.exists():
            return str(candidate)
    return shutil.which(command_name)


def _resolve_local_npx_package(package_name: str) -> tuple[str, list[str]] | None:
    vendor_dir = os.environ.get("NODE_MCP_VENDOR_DIR")
    if not vendor_dir:
        return None

    package_dir = Path(vendor_dir) / "node_modules" / package_name
    package_json = package_dir / "package.json"
    if not package_json.exists():
        return None

    node_path = _node_bin_path("node")
    if not node_path:
        return None

    package_data = json.loads(package_json.read_text(encoding="utf-8"))
    bin_field = package_data.get("bin")
    if isinstance(bin_field, str):
        script_rel = bin_field
    elif isinstance(bin_field, dict) and bin_field:
        script_rel = next(iter(bin_field.values()))
    else:
        return None

    script_path = package_dir / script_rel
    if not script_path.exists():
        return None
    return node_path, [str(script_path.resolve())]


def _rewrite_npx_command(command: str, args: list[str]) -> tuple[str, list[str]]:
    if Path(command).name != "npx":
        return command, args

    filtered_args = list(args)
    while filtered_args and filtered_args[0] in {"-y", "--yes"}:
        filtered_args.pop(0)
    if not filtered_args:
        return command, args

    package_name = filtered_args[0]
    local_command = _resolve_local_npx_package(package_name)
    if not local_command:
        return command, args

    node_path, prefix_args = local_command
    return node_path, prefix_args + filtered_args[1:]


def _candidate_node_bin_dirs() -> list[str]:
    candidates = [
        os.environ.get("NODE_BIN_DIR"),
        os.environ.get("NVM_BIN"),
        str(Path.home() / ".nvm" / "versions" / "node" / "v22.16.0" / "bin"),
        "/volume/qshi/Openclaw-Arena/node-v24.14.1-linux-x64/bin",
    ]
    valid: list[str] = []
    seen: set[str] = set()
    for candidate in candidates:
        if not candidate or candidate in seen:
            continue
        if (Path(candidate) / "npx").exists():
            valid.append(candidate)
            seen.add(candidate)
    return valid


def _build_server_path_env(existing_path: str | None = None) -> str:
    path_parts: list[str] = []
    seen: set[str] = set()

    def add_path(value: str | None) -> None:
        if not value:
            return
        for part in value.split(":"):
            part = part.strip()
            if not part or part in seen:
                continue
            seen.add(part)
            path_parts.append(part)

    env_prefix = os.environ.get("ENV_PREFIX") or "/volume/qshi/.conda/envs/verl-tool"
    conda_bin = str((Path(env_prefix) / "bin").resolve())

    add_path(conda_bin)
    for node_bin in _candidate_node_bin_dirs():
        add_path(node_bin)
    add_path(existing_path)
    add_path(os.environ.get("PATH"))
    return ":".join(path_parts) or "/usr/local/bin:/usr/bin:/bin"


def build_mcp_server_config(*, server_names: list[str], workspace_root: str, task_dir: str) -> dict:
    repo_root = ensure_toolathlon_gym_importable()
    local_servers_path = os.environ.get("LOCAL_SERVERS_PATH", str((repo_root / "local_servers").resolve()))
    config = {"mcpServers": {}}
    for server_name in sorted(set(server_names)):
        server_cfg = load_toolathlon_server_yaml(server_name)
        params = server_cfg.get("params", {})
        raw_command = resolve_placeholder(
            params.get("command", ""),
            local_servers_path=local_servers_path,
            workspace_root=workspace_root,
            task_dir=task_dir,
        )
        raw_args = resolve_placeholder(
            params.get("args", []),
            local_servers_path=local_servers_path,
            workspace_root=workspace_root,
            task_dir=task_dir,
        )
        rewritten_command, rewritten_args = _rewrite_npx_command(raw_command, raw_args)
        path_env = _build_server_path_env(params.get("env", {}).get("PATH"))
        # Resolve to absolute path so Ray workers can find the binary
        resolved_command = shutil.which(rewritten_command, path=path_env) or rewritten_command
        entry = {
            "command": resolved_command,
            "args": rewritten_args,
        }
        env = resolve_placeholder(
            params.get("env", {}),
            local_servers_path=local_servers_path,
            workspace_root=workspace_root,
            task_dir=task_dir,
        )
        if not env:
            env = {}
        # Inject a PATH that also includes non-login-shell Node installs.
        env["PATH"] = _build_server_path_env(env.get("PATH"))
        entry["env"] = env
        cwd = params.get("cwd")
        if cwd:
            entry["cwd"] = resolve_placeholder(
                cwd,
                local_servers_path=local_servers_path,
                workspace_root=workspace_root,
                task_dir=task_dir,
            )
        config["mcpServers"][server_cfg.get("name", server_name)] = entry
    return config


def write_json_file(path: str | Path, data) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def build_python_script_command(task_source_dir: Path, script_subdir: str, *, cn_mode: bool) -> str | None:
    script_name = "main_cn.py" if cn_mode else "main.py"
    script_path = task_source_dir / script_subdir / script_name
    if cn_mode and not script_path.exists():
        script_path = task_source_dir / script_subdir / "main.py"
    if not script_path.exists():
        return None
    python_bin = os.environ.get("PYTHON_BIN", "python3")
    return f"{shlex.quote(python_bin)} {shlex.quote(str(script_path.resolve()))}"


def normalize_task_config_commands(task_config, *, task_source_dir: Path, cn_mode: bool) -> None:
    task_config.initialization.process_command = build_python_script_command(
        task_source_dir, "preprocess", cn_mode=cn_mode
    )
    task_config.evaluation.evaluation_command = build_python_script_command(task_source_dir, "evaluation", cn_mode=cn_mode)
    init_workspace_dir = task_source_dir / ("initial_workspace_cn" if cn_mode else "initial_workspace")
    if cn_mode and not init_workspace_dir.exists():
        init_workspace_dir = task_source_dir / "initial_workspace"
    if init_workspace_dir.exists():
        task_config.initialization.workspace = str(init_workspace_dir.resolve())

    groundtruth_dir = task_source_dir / ("groundtruth_workspace_cn" if cn_mode else "groundtruth_workspace")
    if cn_mode and not groundtruth_dir.exists():
        groundtruth_dir = task_source_dir / "groundtruth_workspace"
    if groundtruth_dir.exists():
        task_config.evaluation.groundtruth_workspace = str(groundtruth_dir.resolve())


def _task_dir_placeholder_required(server_name: str) -> bool:
    cfg = load_toolathlon_server_yaml(server_name)
    raw = json.dumps(cfg, ensure_ascii=False)
    return "${task_dir}" in raw


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Toolathlon-GYM assets for verl agent-loop training.")
    parser.add_argument("--task-dir", action="append", required=True, help="Task dir under tasks/finalpool.")
    parser.add_argument("--output-dir", required=True, help="Directory to write dataset/config assets.")
    parser.add_argument("--agent-short-name", default="verl_tool_agent")
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--cn-mode", action="store_true")
    args = parser.parse_args()

    with toolathlon_gym_cwd():
        from utils.data_structures.task_config import TaskConfig

        output_dir = Path(args.output_dir).resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        run_root = (output_dir / "runs").resolve()
        shared_workspace_root = run_root / args.agent_short_name
        shared_workspace_root.mkdir(parents=True, exist_ok=True)

        task_configs = []
        needed_servers: set[str] = set()
        source_dirs: set[str] = set()
        task_source_dirs: dict[str, str] = {}
        for task_dir in args.task_dir:
            task_source_dir = (Path(ensure_toolathlon_gym_importable()) / "tasks" / "finalpool" / task_dir).resolve()
            task_config = TaskConfig.build(
                task_dir=task_dir,
                agent_short_name=args.agent_short_name,
                global_task_config={
                    "dump_path": str(run_root),
                    "max_steps_under_single_turn_mode": args.max_steps,
                },
                single_turn_mode=True,
                cn_mode=args.cn_mode,
            )
            normalize_task_config_commands(task_config, task_source_dir=task_source_dir, cn_mode=args.cn_mode)
            task_configs.append(task_config)
            needed_servers.update(task_config.needed_mcp_servers)
            source_dirs.add(str(task_source_dir))
            task_source_dirs[task_config.id] = str(task_source_dir)

        placeholder_servers = [server for server in needed_servers if _task_dir_placeholder_required(server)]
        if placeholder_servers and len(source_dirs) > 1:
            raise ValueError(
                "Selected tasks require task-specific MCP configs, but multiple task dirs were provided. "
                f"Servers with `${{task_dir}}` placeholders: {sorted(placeholder_servers)}"
            )

        task_source_dir = next(iter(source_dirs))
        mcp_server_config = build_mcp_server_config(
            server_names=sorted(needed_servers),
            workspace_root=str(shared_workspace_root),
            task_dir=task_source_dir,
        )
        mcp_server_path = output_dir / "mcp_server.json"
        write_json_file(mcp_server_path, mcp_server_config)

        per_task_mcp_paths: dict[str, str] = {}
        mcp_server_dir = output_dir / "mcp_servers"
        for task_config in task_configs:
            task_mcp_path = mcp_server_dir / f"{task_config.id}.json"
            task_mcp_config = build_mcp_server_config(
                server_names=sorted(task_config.needed_mcp_servers),
                workspace_root=str(task_config.agent_workspace),
                task_dir=task_source_dirs[task_config.id],
            )
            write_json_file(task_mcp_path, task_mcp_config)
            per_task_mcp_paths[task_config.id] = str(task_mcp_path)

        tool_config = {
            "tools": [
                {
                    "class_name": "verl.tools.mcp_base_tool.MCPBaseTool",
                    "config": {"type": "mcp", "rate_limit": 10.0, "timeout": 120},
                    "mcp": {
                        "mcp_servers_config_path": str(mcp_server_path),
                        "tool_selected_list": None,
                    },
                },
                {"class_name": "verl.experimental.toolathlon_gym.tools.ClaimDoneTool", "config": {"type": "native"}},
                {"class_name": "verl.experimental.toolathlon_gym.tools.PythonExecuteTool", "config": {"type": "native"}},
                {
                    "class_name": "verl.experimental.toolathlon_gym.tools.SaveOverlongOutputTool",
                    "config": {"type": "native"},
                },
                {
                    "class_name": "verl.experimental.toolathlon_gym.tools.ViewOverlongOutputTool",
                    "config": {"type": "native"},
                },
                {"class_name": "verl.experimental.toolathlon_gym.tools.ManageContextTool", "config": {"type": "native"}},
                {"class_name": "verl.experimental.toolathlon_gym.tools.HistoryTool", "config": {"type": "native"}},
            ]
        }
        tool_config_path = output_dir / "tool_config.json"
        write_json_file(tool_config_path, tool_config)

        interaction_config = {
            "interaction": [
                {
                    "name": "toolathlon_gym",
                    "class_name": "verl.experimental.toolathlon_gym.interaction.ToolathlonGymInteraction",
                    "config": {},
                }
            ]
        }
        interaction_config_path = output_dir / "interaction_config.json"
        write_json_file(interaction_config_path, interaction_config)

        dataset_path = output_dir / "dataset.jsonl"
        with dataset_path.open("w", encoding="utf-8") as f:
            for index, task_config in enumerate(task_configs):
                system_prompt = task_config.system_prompts.agent or (
                    f"You are a helpful assistant. Your workspace is {task_config.agent_workspace}."
                )
                prompt = [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": task_config.task_str},
                ]
                workspace = task_config.agent_workspace
                row = {
                    "prompt": prompt,
                    "data_source": "toolathlon_gym",
                    "agent_name": "tool_agent",
                    "reward_model": {"style": "rule", "ground_truth": "1.0"},
                    "extra_info": {
                        "index": index,
                        "need_tools_kwargs": True,
                        "tools_kwargs": {
                            "claim_done": {"workspace": workspace},
                            "python_execute": {"workspace": workspace},
                            "save_overlong_output": {"workspace": workspace},
                            "view_overlong_output": {"workspace": workspace},
                        "__mcp__": {
                            "mcp_servers_config_path": per_task_mcp_paths[task_config.id],
                        },
                        },
                        "interaction_kwargs": {
                            "name": "toolathlon_gym",
                            "task_config": task_config.to_dict(),
                        },
                    },
                }
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

        print(f"Prepared Toolathlon-GYM assets in: {output_dir}")
        print(f"Dataset: {dataset_path}")
        print(f"Tool config: {tool_config_path}")
        print(f"Interaction config: {interaction_config_path}")
        print(f"MCP config: {mcp_server_path}")


if __name__ == "__main__":
    main()
