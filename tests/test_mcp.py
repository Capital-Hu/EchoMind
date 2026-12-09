"""MCP host：真实官方 SDK、stdio 子进程；不连接外部模型。知识 server 用测试替身，业务 server 用生产实现。"""
import asyncio
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

from agents.permissions import ECHOMIND_PERMISSIONS
from tests.servers import IDENTITY, business_server, fixture_knowledge_server, python_server, start_manager
from tooling.mcp_host import MCPError, MCPHost, ServerConfig, load_config
from tooling.tool_manager import ToolSettings

ROOT = Path(__file__).resolve().parent.parent
SEARCH = "mcp__knowledge__search"


class ConfigTests(unittest.TestCase):
    def write(self, config):
        temp = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
        json.dump(config, temp)
        temp.close()
        self.addCleanup(os.unlink, temp.name)
        return temp.name

    def test_variables_defaults_and_missing_values(self):
        path = self.write({"mcpServers": {"demo": {"command": "${PYTHON}", "args": ["-m", "${MODULE:-pkg.server}"],
                                                   "env": {"KEY": "${KEY}", "EMPTY": "${UNSET:-}"}}}})
        servers = load_config(path, {"PYTHON": "/bin/python", "KEY": "secret"})
        self.assertEqual(servers["demo"], ServerConfig("demo", "/bin/python", ("-m", "pkg.server"),
                                                       {"KEY": "secret", "EMPTY": ""}))
        with self.assertRaisesRegex(ValueError, "缺少变量 KEY"):
            load_config(path, {"PYTHON": "/bin/python"})

    def test_server_names_cannot_break_tool_name_prefix(self):
        path = self.write({"mcpServers": {"a__b": {"command": "x"}}})
        with self.assertRaisesRegex(ValueError, "server 名"):
            load_config(path, {})

    def test_project_config_declares_both_servers(self):
        servers = load_config(ROOT / "config" / "mcp.json", {"PYTHON": sys.executable, "ANTHROPIC_API_KEY": "k",
                                                              "ANTHROPIC_MODEL": "m"})
        self.assertEqual({name: server.args for name, server in servers.items()},
                         {"knowledge": ("-m", "mcp_servers.knowledge"), "business": ("-m", "mcp_servers.business")})
        self.assertEqual(servers["knowledge"].env["ANTHROPIC_API_KEY"], "k")
        self.assertNotIn("ANTHROPIC_API_KEY", servers["business"].env)


class HostTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.directory = Path(self.temp.name)
        self.manager = await start_manager(self.directory, fixture_knowledge_server(self.directory),
                                           business_server(self.directory))
        self.host = self.manager.host

    async def asyncTearDown(self):
        await self.manager.close()
        self.temp.cleanup()

    async def search(self, query="退款规则", **identity):
        return await self.manager.call(SEARCH, {"query": query}, {**IDENTITY, **identity}, use_cache=False)

    async def test_tools_are_discovered_with_server_prefix_and_annotations(self):
        self.assertEqual(set(self.manager.tools), {
            "mcp__knowledge__search", "mcp__knowledge__add_documents", "mcp__knowledge__stats",
            "mcp__business__customer_lookup", "mcp__business__order_list", "mcp__business__order_get",
            "mcp__business__product_get", "mcp__business__return_prepare", "mcp__business__return_submit",
            "mcp__business__return_status", "mcp__business__handoff_create", "mcp__business__handoff_status",
            "mcp__business__stats"})
        writes = {name for name, tool in self.manager.tools.items() if not tool.read_only}
        self.assertEqual(writes, {"mcp__knowledge__add_documents", "mcp__business__return_prepare",
                                  "mcp__business__return_submit", "mcp__business__handoff_create"})
        self.assertEqual(self.manager.tools["mcp__business__order_get"].input_schema["required"], ["order_id"])
        status = await self.host.check_status()
        self.assertTrue(status["connected"])
        self.assertEqual({name: server["server_name"] for name, server in status["servers"].items()},
                         {"knowledge": "echomind-knowledge", "business": "echomind-business"})

    async def test_admin_tools_are_not_given_to_any_agent(self):
        for role in ("concierge", "investigator", "researcher", "reviewer"):
            with self.subTest(role=role):
                allowed = {d["name"] for d in self.manager.definitions(lambda n: ECHOMIND_PERMISSIONS.allows(role, n))}
                self.assertFalse(allowed & {"mcp__knowledge__add_documents", "mcp__knowledge__stats",
                                            "mcp__business__stats"})

    async def test_identity_reaches_the_server_and_concurrent_calls_stay_separate(self):
        users = ["u1001", "u1002"] * 3
        results = await asyncio.gather(*[
            self.manager.call("mcp__business__customer_lookup", {}, {**IDENTITY, "user_id": user, "request_id": f"r{i}"})
            for i, user in enumerate(users)])
        self.assertEqual([r.data["customer"]["app_user_id"] for r in results], users)
        self.assertEqual(len({r.call_id for r in results}), len(users))

    async def test_identity_cannot_be_overridden_through_arguments(self):
        result = await self.manager.call("mcp__business__customer_lookup", {"user_id": "u1002"}, IDENTITY)
        self.assertEqual(result.data["customer"]["app_user_id"], "u1001")

    async def test_server_rejects_calls_without_identity(self):
        response = await self.host.call("mcp__business__order_list", {}, identity={}, timeout=5)
        self.assertTrue(response.isError)
        self.assertIn("调用身份", response.content[0].text)

    async def test_host_validates_params_before_sending(self):
        for params in ({"query": "x", "top_k": True}, {"query": "x", "top_k": 0}, {"query": " "}, {"top_k": 1}):
            with self.subTest(params=params):
                result = await self.manager.call(SEARCH, params, IDENTITY)
                self.assertEqual((result.success, result.status), (False, "rejected"))
        unknown = await self.manager.call("mcp__knowledge__missing", {}, IDENTITY)
        self.assertEqual(unknown.status, "rejected")
        self.assertEqual(self.host.call_count, 0)

    async def test_server_still_validates_when_host_validation_is_bypassed(self):
        response = await self.host.call("mcp__business__order_get", {"order_id": "bad id"}, identity=IDENTITY, timeout=5)
        self.assertTrue(response.isError)

    async def test_cache_returns_the_original_call_without_dispatching(self):
        first = await self.manager.call(SEARCH, {"query": "x"}, IDENTITY)
        calls = self.host.call_count
        second = await self.manager.call(SEARCH, {"query": "x"}, {**IDENTITY, "request_id": "r2"})
        other_user = await self.manager.call(SEARCH, {"query": "x"}, {**IDENTITY, "user_id": "u1002"})
        self.assertEqual(second.status, "cached")
        self.assertEqual((second.data, second.call_id), (first.data, first.call_id))
        self.assertEqual(other_user.status, "succeeded")
        self.assertEqual(self.host.call_count, calls + 1)

    async def test_write_tools_are_never_cached(self):
        args = {"reason": "用户要求人工", "summary": "需要核实"}
        with patch.dict(self.manager.settings, {"mcp__business__handoff_create": ToolSettings(cache_ttl=300)}):
            first = await self.manager.call("mcp__business__handoff_create", args, IDENTITY)
            again = await self.manager.call("mcp__business__handoff_create", args, IDENTITY)
        self.assertEqual((first.status, again.status), ("succeeded", "succeeded"))

    async def test_tool_errors_are_answers_and_do_not_open_the_breaker(self):
        for i in range(6):
            result = await self.manager.call("mcp__business__order_get", {"order_id": "ORD-NOT-MINE"},
                                             {**IDENTITY, "request_id": f"refuse-{i}"})
            self.assertEqual((result.success, result.status), (False, "error"))
            self.assertIn("未找到当前用户的该订单", result.error)
        failed = await self.search("__error__")
        self.assertEqual(failed.status, "error")
        self.assertEqual(failed.meta["echomind/search"]["retrievals"][0]["success"], False)
        stats = self.manager.get_stats()["mcp__business__order_get"]
        self.assertEqual((stats["total"], stats["errors"], stats["success_rate"], stats["circuit_state"]),
                         (6, 6, 1.0, "closed"))
        self.assertTrue((await self.search()).success)

    async def test_timeout_is_unknown_without_retry_and_connection_survives(self):
        with patch.dict(self.manager.settings, {SEARCH: ToolSettings(timeout=0.2)}):
            result = await self.search("__sleep__")
        self.assertEqual((result.success, result.status), (False, "unknown"))
        self.assertEqual(self.host.call_count, 1)
        self.assertTrue((await self.search()).success)
        self.assertTrue((await self.host.check_status())["connected"])

    async def test_process_exit_is_unknown_and_marks_server_disconnected(self):
        result = await self.search("__exit__")
        self.assertEqual(result.status, "unknown")
        status = await self.host.check_status()
        self.assertFalse(status["servers"]["knowledge"]["connected"])
        self.assertTrue(status["servers"]["business"]["connected"])
        self.assertEqual((await self.search()).status, "unknown")

    async def test_close_reaps_server_processes(self):
        pid = (await self.search("__pid__")).data["results"][0]["pid"]
        self.assertNotEqual(pid, os.getpid())
        await asyncio.create_task(self.manager.close())
        with self.assertRaises(ProcessLookupError):
            os.kill(pid, 0)

    async def test_child_only_sees_env_from_its_config(self):
        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "sentinel", "REDIS_PASSWORD": "sentinel", "REDIS_URL": "sentinel"}):
            manager = await start_manager(self.directory, fixture_knowledge_server(self.directory, ANTHROPIC_API_KEY="k"))
        try:
            seen = (await manager.call(SEARCH, {"query": "__env__"}, IDENTITY)).data["results"][0]
        finally:
            await manager.close()
        self.assertEqual({key: seen[key] for key in ("ANTHROPIC_API_KEY", "REDIS_PASSWORD", "REDIS_URL")},
                         {"ANTHROPIC_API_KEY": True, "REDIS_PASSWORD": False, "REDIS_URL": False})

    async def test_server_exiting_before_handshake_fails_startup(self):
        host = MCPHost({"broken": python_server("broken", "this_module_does_not_exist")},
                       log_dir=self.directory, startup_timeout=5)
        with self.assertRaises(MCPError):
            await host.start()
        self.assertFalse(host.connected)

    async def test_http_knowledge_management_goes_through_mcp(self):
        import api.main as api
        with patch.object(api, "_tool_manager", self.manager):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app), base_url="http://test") as client:
                added = await client.post("/knowledge/add", json={"documents": [{"title": "测试", "content": "测试文本"}]})
                self.assertEqual(added.json()["added_chunks"], 1)
                uploaded = await client.post("/knowledge/upload", files={"file": ("demo.txt", b"demo content", "text/plain")})
                self.assertEqual(uploaded.json()["total_chunks"], 2)
                stats = await client.get("/knowledge/stats")
                self.assertEqual(stats.json()["total_chunks"], 2)
                business = await client.get("/business/stats")
                self.assertEqual(business.json()["path"], str((self.directory / "business.sqlite3").resolve()))
                health = await client.get("/mcp/status")
                self.assertTrue(health.json()["connected"])
        self.assertEqual(self.host.call_count, 4)


if __name__ == "__main__":
    unittest.main()
