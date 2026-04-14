import json
import os
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any

from transformers.utils import get_json_schema

from verl.tools.base_tool import BaseTool
from verl.tools.schemas import OpenAIFunctionToolSchema, ToolResponse

OVERLONG_DIR = ".overlong_tool_outputs"
CLAIM_DONE_MARKER = "__TOOLATHLON_CLAIM_DONE__"


def _tool_kwargs(agent_data: Any, tool_name: str) -> dict[str, Any]:
    if agent_data is None:
        return {}
    return (getattr(agent_data, "tools_kwargs", None) or {}).get(tool_name, {})


def _workspace_for(agent_data: Any, tool_name: str, default: str | None = None) -> Path:
    tool_kwargs = _tool_kwargs(agent_data, tool_name)
    workspace = tool_kwargs.get("workspace") or default or os.getcwd()
    path = Path(workspace).resolve()
    path.mkdir(parents=True, exist_ok=True)
    return path


def _openai_tool_schema_from(func: Any) -> OpenAIFunctionToolSchema:
    schema = get_json_schema(func)
    parameters = schema.setdefault("function", {}).setdefault("parameters", {"type": "object", "properties": {}})
    parameters.setdefault("required", [])
    return OpenAIFunctionToolSchema(**schema)


def _manual_tool_schema(
    *,
    name: str,
    description: str,
    properties: dict[str, dict[str, Any]] | None = None,
    required: list[str] | None = None,
) -> OpenAIFunctionToolSchema:
    return OpenAIFunctionToolSchema(
        type="function",
        function={
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties or {},
                "required": required or [],
            },
        },
    )


class ClaimDoneTool(BaseTool):
    def claim_done(self, summary: str = "") -> str:
        """Mark the Toolathlon task as fully completed.

        Args:
            summary: Short completion summary for the evaluator log.
        """
        return summary

    def get_openai_tool_schema(self) -> OpenAIFunctionToolSchema:
        return _manual_tool_schema(
            name="claim_done",
            description="Mark the Toolathlon task as fully completed.",
            properties={
                "summary": {
                    "type": "string",
                    "description": "Short completion summary for the evaluator log.",
                }
            },
        )

    async def execute(self, instance_id: str, parameters: dict[str, Any], **kwargs) -> tuple[ToolResponse, float, dict]:
        agent_data = kwargs.get("agent_data")
        if agent_data is not None:
            agent_data.extra_fields["claim_done"] = True
            agent_data.extra_fields["claim_done_summary"] = parameters.get("summary", "")
        summary = parameters.get("summary", "")
        text = CLAIM_DONE_MARKER if not summary else f"{CLAIM_DONE_MARKER}\n{summary}"
        return ToolResponse(text=text), 0.0, {}


class PythonExecuteTool(BaseTool):
    def python_execute(self, code: str, filename: str = "", timeout: int = 30) -> str:
        """Execute Python code inside the task workspace.

        Args:
            code: Python source code to run.
            filename: Optional script filename.
            timeout: Max execution time in seconds.
        """
        return code

    def get_openai_tool_schema(self) -> OpenAIFunctionToolSchema:
        return _openai_tool_schema_from(self.python_execute)

    async def execute(self, instance_id: str, parameters: dict[str, Any], **kwargs) -> tuple[ToolResponse, float, dict]:
        agent_data = kwargs.get("agent_data")
        workspace = _workspace_for(agent_data, self.name, self.config.get("workspace"))
        timeout = min(int(parameters.get("timeout", 30)), 120)
        filename = parameters.get("filename") or f"{uuid.uuid4().hex}.py"
        if not filename.endswith(".py"):
            filename = f"{filename}.py"
        script_dir = workspace / ".python_tmp"
        script_dir.mkdir(parents=True, exist_ok=True)
        script_path = script_dir / filename
        script_path.write_text(parameters["code"], encoding="utf-8")

        python_bin = self.config.get("python_bin") or os.environ.get("PYTHON_BIN") or "python"
        start = time.time()
        try:
            result = subprocess.run(
                [python_bin, str(script_path)],
                cwd=str(workspace),
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return ToolResponse(text=f"=== TIMEOUT ===\nExceeded {timeout}s limit."), 0.0, {}

        elapsed = time.time() - start
        parts: list[str] = []
        if result.stdout:
            parts.extend(["=== STDOUT ===", result.stdout.rstrip()])
        if result.stderr:
            parts.extend(["=== STDERR ===", result.stderr.rstrip()])
        parts.extend(
            [
                "=== INFO ===",
                f"Return code: {result.returncode}",
                f"Time: {elapsed:.2f}s / {timeout}s limit",
                f"Script: {script_path.relative_to(workspace)}",
            ]
        )
        return ToolResponse(text="\n".join(parts)), 0.0, {}


class SaveOverlongOutputTool(BaseTool):
    def save_overlong_output(self, content: str, label: str = "") -> str:
        """Save large text to disk and return a reference id.

        Args:
            content: Text to persist.
            label: Optional human-readable label.
        """
        return label

    def get_openai_tool_schema(self) -> OpenAIFunctionToolSchema:
        return _openai_tool_schema_from(self.save_overlong_output)

    async def execute(self, instance_id: str, parameters: dict[str, Any], **kwargs) -> tuple[ToolResponse, float, dict]:
        agent_data = kwargs.get("agent_data")
        workspace = _workspace_for(agent_data, self.name, self.config.get("workspace"))
        overlong_dir = workspace / OVERLONG_DIR
        overlong_dir.mkdir(parents=True, exist_ok=True)
        output_id = uuid.uuid4().hex[:8]
        path = overlong_dir / f"{output_id}.json"
        content = parameters["content"]
        path.write_text(
            json.dumps({"id": output_id, "label": parameters.get("label", ""), "content": content}, ensure_ascii=False),
            encoding="utf-8",
        )
        preview = content[:200] + ("..." if len(content) > 200 else "")
        return (
            ToolResponse(
                text=(
                    f"Saved {len(content)} chars as [{output_id}] label='{parameters.get('label', '')}'.\n"
                    f"Preview: {preview}\n"
                    "Use view_overlong_output to inspect it."
                )
            ),
            0.0,
            {},
        )


class ViewOverlongOutputTool(BaseTool):
    def view_overlong_output(self, id: str, page: int = 0) -> str:
        """Read a saved overlong output page.

        Args:
            id: Saved output identifier.
            page: Zero-based page index.
        """
        return id

    def get_openai_tool_schema(self) -> OpenAIFunctionToolSchema:
        return _openai_tool_schema_from(self.view_overlong_output)

    async def execute(self, instance_id: str, parameters: dict[str, Any], **kwargs) -> tuple[ToolResponse, float, dict]:
        agent_data = kwargs.get("agent_data")
        workspace = _workspace_for(agent_data, self.name, self.config.get("workspace"))
        path = workspace / OVERLONG_DIR / f"{parameters['id']}.json"
        if not path.exists():
            return ToolResponse(text=f"No saved output with id '{parameters['id']}'."), 0.0, {}
        data = json.loads(path.read_text(encoding="utf-8"))
        content = data["content"]
        page_size = int(self.config.get("page_size", 10000))
        start = max(0, int(parameters.get("page", 0))) * page_size
        chunk = content[start : start + page_size]
        total_pages = max(1, (len(content) + page_size - 1) // page_size)
        text = (
            f"[{data['id']}] label='{data.get('label', '')}' | page {int(parameters.get('page', 0)) + 1}/{total_pages}\n\n"
            f"{chunk}"
        )
        return ToolResponse(text=text), 0.0, {}


class ManageContextTool(BaseTool):
    def manage_context(self, action: str = "") -> str:
        """No-op compatibility stub for Toolathlon prompts."""
        return action

    def get_openai_tool_schema(self) -> OpenAIFunctionToolSchema:
        return _manual_tool_schema(
            name="manage_context",
            description="No-op compatibility stub for Toolathlon prompts.",
            properties={
                "action": {
                    "type": "string",
                    "description": "Optional context-management action hint.",
                }
            },
        )

    async def execute(self, instance_id: str, parameters: dict[str, Any], **kwargs) -> tuple[ToolResponse, float, dict]:
        return ToolResponse(text="OK"), 0.0, {}


class HistoryTool(BaseTool):
    def history(self, action: str = "") -> str:
        """No-op compatibility stub for Toolathlon prompts."""
        return action

    def get_openai_tool_schema(self) -> OpenAIFunctionToolSchema:
        return _manual_tool_schema(
            name="history",
            description="No-op compatibility stub for Toolathlon prompts.",
            properties={
                "action": {
                    "type": "string",
                    "description": "Optional history action hint.",
                }
            },
        )

    async def execute(self, instance_id: str, parameters: dict[str, Any], **kwargs) -> tuple[ToolResponse, float, dict]:
        return ToolResponse(text="OK"), 0.0, {}
