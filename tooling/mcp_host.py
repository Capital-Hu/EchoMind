"""标准 MCP host：按 mcp.json 连接多个 server，用 tools/list 发现工具，用 tools/call 调用。

配置格式与 Claude Code 的 .mcp.json 相同（mcpServers → command / args / env），值里可以写
${VAR} 或 ${VAR:-默认值}。工具对外的名字是 mcp__<server>__<tool>，与 Claude Code 一致，
不同 server 的同名工具不会冲突。

host 不认识任何具体工具：哪个 Agent 能用哪个工具由 agents/permissions.py 决定，
超时与缓存由 tooling/tool_manager.py 决定。
"""
import asyncio
import json
import logging
import re
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

import mcp.types as types
from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.shared.exceptions import McpError

logger = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parent.parent

# 与 mcp_servers/common.py 约定的 _meta 键：host 通过它告诉 server 本次调用代表哪个用户。
IDENTITY_KEY = "echomind/identity"
_VARIABLE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")
_SERVER_NAME = re.compile(r"^[A-Za-z0-9-]{1,32}$")
_TOOL_NAME = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


class MCPError(RuntimeError):
    """调用没有拿到 server 的答复（断开、超时、协议错误），执行结果未知。"""


@dataclass(frozen=True)
class ServerConfig:
    name: str
    command: str
    args: tuple = ()
    env: Mapping[str, str] = field(default_factory=dict)
    cwd: Optional[str] = None      # 相对项目根目录；不写就是项目根目录


def load_config(path, variables: Mapping[str, str]) -> Dict[str, ServerConfig]:
    """读取 mcp.json。variables 是 ${VAR} 的取值来源（通常是环境变量加上 PYTHON 等内置变量）。"""
    def expand(value: str) -> str:
        def substitute(match):
            name, default = match.group(1), match.group(2)
            if variables.get(name):
                return variables[name]
            if default is not None:
                return default
            raise ValueError(f"{path}: 缺少变量 {name}")
        return _VARIABLE.sub(substitute, value)

    servers = {}
    for name, spec in json.loads(Path(path).read_text(encoding="utf-8"))["mcpServers"].items():
        if not _SERVER_NAME.match(name):
            raise ValueError(f"{path}: server 名只能包含字母、数字和连字符: {name}")
        servers[name] = ServerConfig(
            name, expand(spec["command"]), tuple(expand(arg) for arg in spec.get("args", [])),
            {key: expand(value) for key, value in spec.get("env", {}).items()}, spec.get("cwd"))
    return servers


@dataclass(frozen=True)
class HostTool:
    name: str             # mcp__<server>__<tool>，模型看到的名字
    server: str
    tool: str             # server 里的原始名字
    description: str
    input_schema: Dict[str, Any]
    read_only: bool       # annotations.readOnlyHint；没有声明时按有副作用处理

    def definition(self) -> Dict[str, Any]:
        return {"name": self.name, "description": self.description, "input_schema": self.input_schema}


class _Connection:
    """一个 server 的 stdio 连接。

    anyio 要求进入和退出 stdio_client 在同一个任务里，所以由一个独立任务持有整个连接，
    其他任务只通过 session 发请求。
    """

    def __init__(self, config: ServerConfig, log_dir: Path, startup_timeout: float):
        self.config, self.log_dir, self.startup_timeout = config, log_dir, startup_timeout
        self.tools: list[types.Tool] = []
        self.server_info: Optional[types.Implementation] = None
        self.protocol_version = ""
        self._session: Optional[ClientSession] = None
        self._task: Optional[asyncio.Task] = None
        self._ready: Optional[asyncio.Future] = None
        self._stop = asyncio.Event()
        self._closed = False

    @property
    def connected(self) -> bool:
        return self._session is not None and not self._closed and not self._task.done()

    async def start(self):
        self._ready = asyncio.get_running_loop().create_future()
        self._task = asyncio.create_task(self._owner())
        try:
            await asyncio.wait_for(asyncio.shield(self._ready), self.startup_timeout)
        except BaseException:
            await self.close()
            raise

    async def _owner(self):
        params = StdioServerParameters(command=self.config.command, args=list(self.config.args),
                                       env=dict(self.config.env), cwd=str(ROOT / (self.config.cwd or ".")))
        try:
            with (self.log_dir / f"mcp-{self.config.name}.log").open("a", encoding="utf-8") as errlog:
                async with stdio_client(params, errlog=errlog) as (read, write):
                    async with ClientSession(read, write) as session:
                        initialized = await session.initialize()
                        self.tools = await self._list_tools(session)
                        self.server_info, self.protocol_version = initialized.serverInfo, initialized.protocolVersion
                        self._session = session
                        self._ready.set_result(None)
                        await self._stop.wait()
        except BaseException as ex:
            if not self._ready.done():
                self._ready.set_exception(MCPError(f"MCP server {self.config.name} 启动失败: {type(ex).__name__}"))
            elif not isinstance(ex, asyncio.CancelledError):
                logger.exception("MCP server %s 连接结束", self.config.name)
        finally:
            self._session = None

    @staticmethod
    async def _list_tools(session: ClientSession) -> list[types.Tool]:
        tools, cursor = [], None
        while True:
            page = await session.list_tools(cursor=cursor)
            tools.extend(page.tools)
            if not page.nextCursor:
                return tools
            cursor = page.nextCursor

    async def call(self, tool: str, arguments: Dict[str, Any], meta: Dict[str, Any],
                   timeout: float) -> types.CallToolResult:
        if not self.connected:
            raise MCPError(f"MCP server {self.config.name} 未连接")
        try:
            return await self._session.call_tool(tool, arguments, read_timeout_seconds=timedelta(seconds=timeout),
                                                 meta=meta)
        except McpError as ex:
            # 超时等错误只影响这一次请求，连接仍可用；进程退出时 SDK 报告连接已关闭。
            if ex.error.code == types.CONNECTION_CLOSED:
                await self.close()
            raise MCPError(f"MCP 调用未完成，执行结果未确认: {ex.error.message}") from ex
        except Exception as ex:
            await self.close()
            raise MCPError(f"MCP 调用中断，执行结果未确认: {type(ex).__name__}") from ex

    async def ping(self) -> bool:
        if not self.connected:
            return False
        try:
            await asyncio.wait_for(self._session.send_ping(), 2)
            return True
        except Exception:
            await self.close()
            return False

    def status(self) -> Dict[str, Any]:
        return {"connected": self.connected, "command": [self.config.command, *self.config.args],
                "server_name": self.server_info.name if self.server_info else "",
                "server_version": self.server_info.version if self.server_info else "",
                "protocol_version": self.protocol_version, "tools": [tool.name for tool in self.tools]}

    async def close(self):
        if self._closed:
            return
        self._closed = True
        self._stop.set()
        if self._task is not None and self._task is not asyncio.current_task():
            if not self._ready.done():
                self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)


class MCPHost:
    def __init__(self, servers: Mapping[str, ServerConfig], *, log_dir=None, startup_timeout: float = 30):
        self.log_dir = Path(log_dir) if log_dir else ROOT / "logs"
        self._connections = {name: _Connection(config, self.log_dir, startup_timeout)
                             for name, config in servers.items()}
        self.tools: Dict[str, HostTool] = {}
        self.call_count = 0

    async def start(self):
        self.log_dir.mkdir(parents=True, exist_ok=True)
        try:
            await asyncio.gather(*(connection.start() for connection in self._connections.values()))
        except BaseException:
            await self.close()
            raise
        for server, connection in self._connections.items():
            for tool in connection.tools:
                name = f"mcp__{server}__{tool.name}"
                if not _TOOL_NAME.match(name):
                    logger.warning("跳过名字不符合模型工具规范的 MCP 工具: %s", name)
                    continue
                read_only = bool(tool.annotations and tool.annotations.readOnlyHint)
                self.tools[name] = HostTool(name, server, tool.name, tool.description or "", tool.inputSchema, read_only)
        logger.info("MCP 工具已发现: %s", ", ".join(self.tools) or "无")

    async def call(self, name: str, arguments: Dict[str, Any], *, identity: Dict[str, str],
                   timeout: float) -> types.CallToolResult:
        tool = self.tools[name]
        self.call_count += 1
        return await self._connections[tool.server].call(tool.tool, arguments, {IDENTITY_KEY: identity}, timeout)

    @property
    def connected(self) -> bool:
        return all(connection.connected for connection in self._connections.values())

    def status(self) -> Dict[str, Any]:
        return {"transport": "stdio", "connected": self.connected, "call_count": self.call_count,
                "servers": {name: connection.status() for name, connection in self._connections.items()}}

    async def check_status(self) -> Dict[str, Any]:
        await asyncio.gather(*(connection.ping() for connection in self._connections.values()))
        return self.status()

    async def close(self):
        await asyncio.gather(*(connection.close() for connection in self._connections.values()))
