"""测试用的 MCP server 配置：与 config/mcp.json 结构相同，只是换成测试的知识库和临时业务库。"""
import sys
from pathlib import Path

from tooling.mcp_host import MCPHost, ServerConfig
from tooling.tool_manager import ECHOMIND_TOOL_SETTINGS, ToolManager

IDENTITY = {"user_id": "u1001", "conv_id": "chat", "request_id": "r1"}


def python_server(name, module, env=None) -> ServerConfig:
    return ServerConfig(name, sys.executable, ("-m", module), env or {})


def business_server(directory: Path) -> ServerConfig:
    return python_server("business", "mcp_servers.business", {"BUSINESS_DB_PATH": str(directory / "business.sqlite3")})


def fixture_knowledge_server(directory: Path, **env) -> ServerConfig:
    return python_server("knowledge", "tests.fixture_knowledge_server", {"FIXTURE_LOG_DIR": str(directory), **env})


async def start_manager(directory: Path, *servers: ServerConfig, settings=ECHOMIND_TOOL_SETTINGS,
                        startup_timeout=10) -> ToolManager:
    manager = ToolManager(MCPHost({server.name: server for server in servers}, log_dir=directory,
                                  startup_timeout=startup_timeout), settings)
    await manager.start()
    return manager
