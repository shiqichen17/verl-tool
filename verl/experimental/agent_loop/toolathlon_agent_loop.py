# Copyright 2025 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import asyncio
import json
import logging
import os
import subprocess
import socket
import time
from typing import Any, Optional, Dict, List
from uuid import uuid4

import torch
from PIL import Image
from omegaconf import OmegaConf

from verl.experimental.agent_loop.agent_loop import (
    AgentLoopBase,
    AgentLoopOutput,
    register,
)
from verl.experimental.agent_loop.tool_agent_loop import ToolAgentLoop, AgentData, AgentState
from verl.experimental.agent_loop.tool_parser import FunctionCall, ToolParser
from verl.tools.schemas import ToolResponse, OpenAIFunctionToolSchema
from verl.utils.profiler import simple_timer
from verl.utils.rollout_trace import rollout_trace_op
from verl.workers.rollout.replica import TokenOutput

from fastmcp import Client
from fastmcp.client.transports import SSETransport

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))

class ToolathlonMCPTool:
    """A tool that connects to a Toolathlon MCP gateway via SSE."""
    def __init__(self, name: str, description: str, input_schema: dict, gateway_url: str):
        self.name = name
        self.description = description
        self.tool_schema = OpenAIFunctionToolSchema(
            name=name,
            description=description,
            parameters=input_schema
        )
        self.gateway_url = gateway_url
        # Note: In Toolathlon decoupled mode, the host talks to a single gateway
        # that aggregates all tools for that task.

    async def execute(self, tool_call: FunctionCall) -> tuple[ToolResponse, float, dict]:
        transport = SSETransport(url=self.gateway_url)
        async with Client(transport) as client:
            try:
                # parameters are passed as a JSON string in tool_call.arguments
                args = json.loads(tool_call.arguments)
                result = await client.call_tool_mcp(self.name, args)
                
                # Parse result content
                text_parts = [part.text for part in result.content if part.type == "text"]
                response_text = "\n".join(text_parts)
                
                return ToolResponse(text=response_text), 0.0, {}
            except Exception as e:
                logger.error(f"Error calling tool {self.name} via MCP: {e}")
                return ToolResponse(text=f"Error: {e}"), 0.0, {"error": str(e)}

@register("toolathlon_agent")
class ToolathlonAgentLoop(ToolAgentLoop):
    """
    Agent loop specifically for Toolathlon tasks.
    Manages container lifecycle per task and connects via MCP SSE.
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Toolathlon specific configs
        self.toolathlon_root = self.config.get("toolathlon_root", "/volume/qshi/Toolathlon")
        self.image_name = self.config.get("image_name", "lockon0927/toolathlon-task-image:1016beta")
        self.container_runtime = self.config.get("container_runtime", "docker")
        self.host_ip = self.config.get("host_ip", "127.0.0.1")
        
    def _get_free_port(self):
        with socket.socket(socket.socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(('', 0))
            return s.getsockname()[1]

    async def _run_command_in_container(self, container_name: str, cmd: str):
        full_cmd = [self.container_runtime, "exec", container_name, "bash", "-c", cmd]
        process = await asyncio.create_subprocess_exec(
            *full_cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE
        )
        stdout, stderr = await process.communicate()
        if process.returncode != 0:
            logger.error(f"Command failed in container {container_name}: {cmd}\nStderr: {stderr.decode()}")
            raise RuntimeError(f"Container command failed: {stderr.decode()}")
        return stdout.decode()

    @rollout_trace_op
    async def run(self, sampling_params: dict[str, Any], **kwargs) -> AgentLoopOutput:
        # 1. Extract task info
        # Expecting task_dir in extra_info or raw_prompt meta
        task_dir = kwargs.get("task_dir")
        if not task_dir:
            # Fallback to check dataset fields
            task_dir = kwargs.get("extra_info", {}).get("task_dir")
        
        if not task_dir:
            logger.error(f"task_dir not found in kwargs: {kwargs.keys()}")
            raise ValueError("task_dir is required for ToolathlonAgentLoop")

        # 2. Start Container
        timestamp = int(time.time() * 1000)
        safe_task_id = task_dir.replace("/", "-")
        container_name = f"verl-toolathlon-{safe_task_id}-{timestamp}-{uuid4().hex[:4]}"
        gateway_port = self._get_free_port()
        
        logger.info(f"Starting Toolathlon container {container_name} for task {task_dir} on port {gateway_port}")
        
        # Start container
        start_cmd = [
            self.container_runtime, "run", "-d",
            "--name", container_name,
            "--network", "host",
            "-v", f"{self.toolathlon_root}/configs:/workspace/configs",
            "-v", f"{self.toolathlon_root}/scripts:/workspace/scripts",
            "-v", f"{self.toolathlon_root}/utils:/workspace/utils",
            "-v", f"{self.toolathlon_root}/tasks:/workspace/tasks",
            "-w", "/workspace",
            self.image_name,
            "sleep", "3600"
        ]
        
        subprocess.run(start_cmd, check=True)
        
        try:
            # 3. Preprocess in container
            preprocess_cmd = (
                f"uv run python -m scripts.decoupled.container_preprocess "
                f"--task_dir {task_dir} "
                f"--bundle_file /workspace/task_bundle.json"
            )
            await self._run_command_in_container(container_name, preprocess_cmd)
            
            # 4. Start Gateway in container
            gateway_cmd = (
                f"nohup uv run python -m scripts.decoupled.container_tool_gateway "
                f"--bundle_file /workspace/task_bundle.json "
                f"--host 0.0.0.0 --port {gateway_port} > /workspace/gateway.log 2>&1 &"
            )
            await self._run_command_in_container(container_name, gateway_cmd)
            
            # Wait for gateway
            gateway_url = f"http://{self.host_ip}:{gateway_port}/sse"
            health_url = f"http://{self.host_ip}:{gateway_port}/health"
            
            success = False
            for _ in range(30):
                try:
                    import httpx
                    async with httpx.AsyncClient() as client:
                        resp = await client.get(health_url)
                        if resp.status_code == 200:
                            success = True
                            break
                except:
                    pass
                await asyncio.sleep(1)
            
            if not success:
                raise RuntimeError(f"Gateway failed to start on port {gateway_port}")

            # 5. Load tools from bundle
            # Copy bundle from container to host to read tool schemas
            bundle_host_path = f"/tmp/bundle-{container_name}.json"
            subprocess.run([self.container_runtime, "cp", f"{container_name}:/workspace/task_bundle.json", bundle_host_path], check=True)
            
            with open(bundle_host_path, 'r') as f:
                bundle = json.load(f)
            
            self.tools = {}
            self.tool_schemas = []
            for t_info in bundle.get("tools", []):
                name = t_info["name"]
                desc = t_info.get("description", "")
                schema = t_info.get("inputSchema", {})
                
                # We wrap all tools to point to the same gateway URL
                tool_obj = ToolathlonMCPTool(name, desc, schema, gateway_url)
                self.tools[name] = tool_obj
                self.tool_schemas.append(tool_obj.tool_schema.model_dump(exclude_unset=True))

            # 6. Run Standard ToolAgentLoop logic
            output = await super().run(sampling_params, **kwargs)
            
            # 7. Final Evaluation for Reward
            eval_cmd = "uv run python -m scripts.decoupled.container_eval --bundle_file /workspace/task_bundle.json"
            eval_out = await self._run_command_in_container(container_name, eval_cmd)
            
            # Parse reward from eval output
            # Toolathlon eval usually prints a JSON with 'score'
            try:
                # Look for the last line that might be JSON
                lines = eval_out.strip().split("\n")
                score = 0.0
                for line in reversed(lines):
                    if '"score":' in line:
                        data = json.loads(line)
                        score = float(data.get("score", 0.0))
                        break
                output.reward_score = score
            except Exception as e:
                logger.warning(f"Failed to parse reward score: {e}. Defaulting to 0.0")
                output.reward_score = 0.0
                
            return output

        finally:
            # 8. Cleanup
            logger.info(f"Cleaning up container {container_name}")
            subprocess.run([self.container_runtime, "stop", container_name], capture_output=True)
            subprocess.run([self.container_runtime, "rm", container_name], capture_output=True)
            if os.path.exists(bundle_host_path):
                os.remove(bundle_host_path)

    async def _call_tool(
        self, tool_call: FunctionCall, tools_kwargs: dict[str, Any], agent_data: AgentData
    ) -> tuple[ToolResponse, float, dict]:
        """Override to use ToolathlonMCPTool's execute."""
        tool_name = tool_call.name
        if tool_name not in self.tools:
            return ToolResponse(text=f"Error: Tool {tool_name} not found"), 0.0, {}
        
        tool = self.tools[tool_name]
        return await tool.execute(tool_call)
