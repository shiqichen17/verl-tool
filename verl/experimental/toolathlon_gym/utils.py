import json
import os
import shutil
from pathlib import Path
from typing import Any

import yaml

from .imports import ensure_toolathlon_gym_importable


def resolve_toolathlon_placeholder(value: Any, *, local_servers_path: str, workspace_root: str, task_dir: str) -> Any:
    if isinstance(value, str):
        return (
            value.replace("${local_servers_paths}", local_servers_path)
            .replace("${agent_workspace}", workspace_root)
            .replace("${task_dir}", task_dir)
        )
    if isinstance(value, list):
        return [
            resolve_toolathlon_placeholder(
                item,
                local_servers_path=local_servers_path,
                workspace_root=workspace_root,
                task_dir=task_dir,
            )
            for item in value
        ]
    if isinstance(value, dict):
        return {
            key: resolve_toolathlon_placeholder(
                item,
                local_servers_path=local_servers_path,
                workspace_root=workspace_root,
                task_dir=task_dir,
            )
            for key, item in value.items()
        }
    return value


def load_toolathlon_server_yaml(server_name: str) -> dict[str, Any]:
    repo_root = ensure_toolathlon_gym_importable()
    config_path = repo_root / "configs" / "mcp_servers" / f"{server_name}.yaml"
    if not config_path.exists():
        raise FileNotFoundError(f"MCP server config not found for '{server_name}': {config_path}")
    with config_path.open(encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not data:
        raise ValueError(f"Empty MCP server config: {config_path}")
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


def build_mcp_server_config(
    *,
    server_names: list[str],
    workspace_root: str,
    task_dir: str,
    local_servers_path: str | None = None,
) -> dict[str, Any]:
    repo_root = ensure_toolathlon_gym_importable()
    local_servers_path = local_servers_path or os.environ.get(
        "LOCAL_SERVERS_PATH", str((repo_root / "local_servers").resolve())
    )
    config: dict[str, Any] = {"mcpServers": {}}
    for server_name in sorted(set(server_names)):
        server_cfg = load_toolathlon_server_yaml(server_name)
        params = server_cfg.get("params", {})
        raw_command = resolve_toolathlon_placeholder(
            params.get("command", ""),
            local_servers_path=local_servers_path,
            workspace_root=workspace_root,
            task_dir=task_dir,
        )
        raw_args = resolve_toolathlon_placeholder(
            params.get("args", []),
            local_servers_path=local_servers_path,
            workspace_root=workspace_root,
            task_dir=task_dir,
        )
        rewritten_command, rewritten_args = _rewrite_npx_command(raw_command, raw_args)
        path_env = _build_server_path_env(params.get("env", {}).get("PATH"))
        server_entry = {
            "command": shutil.which(
                rewritten_command,
                path=path_env,
            )
            or rewritten_command,
            "args": rewritten_args,
        }
        env = resolve_toolathlon_placeholder(
            params.get("env", {}),
            local_servers_path=local_servers_path,
            workspace_root=workspace_root,
            task_dir=task_dir,
        )
        if env:
            env["PATH"] = _build_server_path_env(env.get("PATH"))
            server_entry["env"] = env
        else:
            server_entry["env"] = {"PATH": path_env}
        cwd = params.get("cwd")
        if cwd:
            server_entry["cwd"] = resolve_toolathlon_placeholder(
                cwd,
                local_servers_path=local_servers_path,
                workspace_root=workspace_root,
                task_dir=task_dir,
            )
        config["mcpServers"][server_cfg.get("name", server_name)] = server_entry
    return config


def write_json_file(path: str | Path, data: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
