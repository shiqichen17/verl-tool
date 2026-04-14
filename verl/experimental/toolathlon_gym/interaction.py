import json
import os
import shlex
import shutil
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any, Optional
from uuid import uuid4

from verl.interactions.base import BaseInteraction

from .imports import ensure_toolathlon_gym_importable
from .tools import CLAIM_DONE_MARKER


class ToolathlonGymInteraction(BaseInteraction):
    def __init__(self, config: dict[str, Any]):
        super().__init__(config)
        self._instance_dict: dict[str, dict[str, Any]] = {}

    async def start_interaction(self, instance_id: Optional[str] = None, task_config: Optional[dict] = None, **kwargs) -> str:
        ensure_toolathlon_gym_importable()
        from utils.data_structures.task_config import TaskConfig

        if task_config is None:
            raise ValueError("task_config is required for ToolathlonGymInteraction")
        if instance_id is None:
            instance_id = str(uuid4())
        config = TaskConfig.from_dict(task_config)
        config.ensure_directories()
        workspace = Path(config.agent_workspace)
        if workspace.exists():
            shutil.rmtree(workspace)
        workspace.mkdir(parents=True, exist_ok=True)

        init_workspace = config.initialization.workspace
        if init_workspace and os.path.exists(init_workspace):
            self._copy_tree(Path(init_workspace), workspace)

        self._run_preprocess(config)
        self._instance_dict[instance_id] = {
            "task_config": config,
            "evaluations": 0,
            "last_eval": None,
        }
        return instance_id

    async def generate_response(
        self, instance_id: str, messages: list[dict[str, Any]], **kwargs
    ) -> tuple[bool, str, float, dict[str, Any]]:
        state = self._instance_dict[instance_id]
        task_config = state["task_config"]
        claimed_done = any(
            message.get("role") == "tool" and CLAIM_DONE_MARKER in self._message_text(message.get("content"))
            for message in messages
        )
        self._write_logs(task_config, messages, claimed_done=claimed_done)

        if not claimed_done:
            return (
                False,
                "Continue working. When every required artifact is ready, call `claim_done` exactly once.",
                0.0,
                {},
            )

        state["evaluations"] += 1
        eval_result = self._evaluate_task(task_config)
        state["last_eval"] = eval_result
        if eval_result.get("pass", False):
            return True, "Evaluation passed.", 1.0, {"evaluation": eval_result}

        details = eval_result.get("details") or eval_result.get("failure") or "unknown evaluation failure"
        response = f"Evaluation failed. Fix the workspace and try again.\nDetails: {details}"
        return False, response, 0.0, {"evaluation": eval_result}

    async def finalize_interaction(self, instance_id: str, **kwargs) -> None:
        self._instance_dict.pop(instance_id, None)

    @staticmethod
    def _copy_tree(src: Path, dst: Path) -> None:
        for entry in src.iterdir():
            target = dst / entry.name
            if entry.is_dir():
                shutil.copytree(entry, target, dirs_exist_ok=True)
            else:
                shutil.copy2(entry, target)

    @staticmethod
    def _run_preprocess(task_config: Any) -> None:
        command = task_config.initialization.process_command
        if not command:
            return
        launch_time = task_config.launch_time or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        launch_time = " ".join(launch_time.split()[:2])
        full_command = (
            f"{command} --agent_workspace {task_config.agent_workspace} --launch_time \"{launch_time}\""
        )
        result = subprocess.run(full_command, shell=True, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"Toolathlon preprocess failed: {result.stderr or result.stdout}")

    @staticmethod
    def _evaluate_task(task_config: Any) -> dict[str, Any]:
        eval_command = task_config.evaluation.evaluation_command
        if not eval_command:
            return {"pass": True, "details": "No evaluation command configured."}

        args = [
            "--res_log_file",
            str(task_config.log_file),
            "--agent_workspace",
            str(task_config.agent_workspace),
            "--groundtruth_workspace",
            str(task_config.evaluation.groundtruth_workspace),
            "--launch_time",
            str(task_config.launch_time),
        ]
        full_command = " ".join([eval_command, *[shlex.quote(arg) for arg in args]])
        result = subprocess.run(full_command, shell=True, capture_output=True, text=True)
        if result.returncode != 0:
            return {
                "pass": False,
                "failure": result.stdout or result.stderr or f"Evaluation command failed with code {result.returncode}",
            }
        return {"pass": True, "details": result.stdout.strip()}

    @staticmethod
    def _message_text(content: Any) -> str:
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            chunks: list[str] = []
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text":
                    chunks.append(item.get("text", ""))
            return "\n".join(chunks)
        return str(content)

    def _write_logs(self, task_config: Any, messages: list[dict[str, Any]], *, claimed_done: bool) -> None:
        Path(task_config.log_file).parent.mkdir(parents=True, exist_ok=True)
        status = "success" if claimed_done else "failed"
        record = {
            "config": task_config.to_dict(),
            "status": status,
            "start_time": datetime.now().isoformat(),
            "end_time": datetime.now().isoformat(),
        }
        with open(task_config.log_file, "w", encoding="utf-8") as f:
            json.dump(record, f, ensure_ascii=False, indent=2)

        traj_path = Path(task_config.log_file).parent / "traj.json"
        serializable_messages = []
        for message in messages:
            serializable_messages.append(
                {
                    "role": message.get("role", ""),
                    "content": message.get("content", ""),
                }
            )
        with traj_path.open("w", encoding="utf-8") as f:
            json.dump(
                {
                    "status": status,
                    "messages": serializable_messages,
                },
                f,
                ensure_ascii=False,
                indent=2,
            )
