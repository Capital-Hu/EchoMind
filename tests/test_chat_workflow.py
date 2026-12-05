"""LangGraph 工作流的持久化与恢复边界。

Agent 运行时和问题记录都调用真实模型；故障通过包装真实调用注入（先失败/挂起，再放行到真实实现）。
记忆存储用内存替身（本地测试不启动 Redis/Chroma），它不参与模型调用。
"""
import asyncio
import sys
import tempfile
import unittest
from contextlib import AsyncExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from agents.chat_workflow import ChatWorkflow, WorkflowConflict, WorkflowExecutionError
from memory.conversation_memory import Message, MemoryContext, MsgRole
from memory.problem_record import ProblemRecordManager
from tests.live import RecordingClient, live_config, make_runtime, start_tools

RECORDER_PROMPT = "你是客服问题处理记录员"


class InMemoryChats:
    """按 (user, conv) 保存消息，save_exchange_once 与生产一样按 request_id 去重。"""

    def __init__(self, records):
        self.problem_records = records
        self.exchanges = {}
        self.get_context = AsyncMock(side_effect=self._context)
        self.save_exchange_once = AsyncMock(side_effect=self.save)
        self.update_profile = AsyncMock()

    async def _context(self, user, conv, query=""):
        messages = []
        for (u, c, _), (message, reply) in self.exchanges.items():
            if (u, c) == (user, conv):
                messages += [Message(MsgRole.USER, message), Message(MsgRole.ASSISTANT, reply)]
        return MemoryContext(messages, [], {}, "")

    async def save(self, user, conv, message, reply, request_id):
        key = (user, conv, request_id)
        if key in self.exchanges:
            return False
        self.exchanges[key] = (message, reply)
        return True


class WorkflowTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.config = live_config()
        self.temp = tempfile.TemporaryDirectory()
        self.directory = Path(self.temp.name)
        self.path = self.directory / "checkpoints.sqlite3"
        self.stack = AsyncExitStack()
        self.client = RecordingClient(self.config)
        self.stack.push_async_callback(self.client.close)
        manager = await start_tools(self.stack, self.directory, self.config)
        self.runtime = make_runtime(self.client, self.config, manager)
        self.real_run_turn = self.runtime.run_turn
        self.runtime.run_turn = AsyncMock(side_effect=self.real_run_turn)
        self.records = ProblemRecordManager(str(self.directory / "problems.sqlite3"), self.client, self.config["model"])
        self.memory = InMemoryChats(self.records)
        self.instances = []
        self.workflow = self.new_workflow()

    def new_workflow(self):
        workflow = ChatWorkflow(self.memory, self.runtime, path=self.path)
        self.instances.append(workflow)
        return workflow

    async def asyncTearDown(self):
        for workflow in self.instances:
            await workflow.close()
        await self.stack.aclose()
        self.temp.cleanup()

    async def turn(self, request_id="r1", message="你好，你们的退货政策是什么？", user="user", conv="chat"):
        return await self.workflow.handle_turn(message, user, conv, request_id)

    def recorder_calls(self):
        return [r for r in self.client.requests
                if RECORDER_PROMPT in str(r["kwargs"]["messages"][0]["content"])]

    async def test_completed_turn_is_cached_across_instances(self):
        result = await self.turn()
        self.assertEqual(result["workflow"]["node_path"], list(ChatWorkflow.NODES))
        self.assertTrue(result["success"])
        self.assertEqual(result["agent_runs"][0]["agent"], "concierge")
        await self.workflow.close()
        self.workflow = self.new_workflow()
        status = await self.workflow.status("user", "chat")
        self.assertEqual(status["phase"], "complete")
        self.assertEqual(status["checkpoint_id"], result["workflow"]["checkpoint_id"])
        calls = len(self.client.requests)
        again = await self.turn()
        self.assertTrue(again["workflow"]["cached"])
        self.assertEqual(again["response"], result["response"])
        self.assertEqual(len(self.client.requests), calls)
        self.runtime.run_turn.assert_awaited_once()
        self.assertEqual(len(self.memory.exchanges), 1)

    async def test_resume_after_agent_failure_skips_completed_nodes(self):
        self.runtime.run_turn.side_effect = RuntimeError("Agent 中断")
        with self.assertRaises(WorkflowExecutionError):
            await self.turn()
        status = await self.workflow.status("user", "chat")
        self.assertEqual(status["next"], ["run_agents"])
        self.assertTrue(status["resumable"])
        await self.workflow.close()
        self.workflow = self.new_workflow()
        self.runtime.run_turn.side_effect = self.real_run_turn
        result = await self.workflow.resume("user", "chat", "r1")
        self.assertTrue(result["workflow"]["resumed"])
        self.memory.get_context.assert_awaited_once()
        self.assertEqual(len(self.recorder_calls()), 1)
        self.assertEqual(self.runtime.run_turn.await_count, 2)
        self.assertEqual(result["workflow"]["node_path"], list(ChatWorkflow.NODES))

    async def test_write_succeeded_before_node_failed_does_not_duplicate_messages(self):
        async def fail_after_write(*args):
            await self.memory.save(*args)
            raise RuntimeError("写入后断开")
        self.memory.save_exchange_once.side_effect = fail_after_write
        with self.assertRaises(WorkflowExecutionError):
            await self.turn()
        self.assertEqual((await self.workflow.status("user", "chat"))["next"], ["save_exchange"])
        self.memory.save_exchange_once.side_effect = self.memory.save
        await self.workflow.close()
        self.workflow = self.new_workflow()
        result = await self.turn()
        self.assertTrue(result["workflow"]["resumed"])
        self.assertEqual(len(self.memory.exchanges), 1)
        self.runtime.run_turn.assert_awaited_once()

    async def test_problem_write_before_checkpoint_does_not_increment_twice(self):
        original = self.records.prepare

        async def fail_after_prepare(*args, **kwargs):
            await original(*args, **kwargs)
            raise RuntimeError("问题记录已写入，节点未返回")

        message = "我的账号一直登录失败，提示 401"
        with patch.object(self.records, "prepare", side_effect=fail_after_prepare):
            with self.assertRaises(WorkflowExecutionError):
                await self.turn(message=message)
        before = self.records.store.active("user", "chat")
        self.assertTrue(before, "真实记录员没有为登录问题建立记录")
        result = await self.turn(message=message)
        self.assertEqual(result["problem_record"]["turn_count"], before["turn_count"])
        self.assertEqual(len(self.recorder_calls()), 1)

    async def test_second_turn_sees_first_turn_as_real_dialogue_messages(self):
        await self.turn("r1", "我想了解一下订单 ORD-DEMO-1003 的情况")
        await self.turn("r2", "那它现在能退吗？")
        second = self.runtime.run_turn.await_args_list[1].kwargs
        self.assertEqual([row["role"] for row in second["history"]], ["user", "assistant"])
        self.assertIn("ORD-DEMO-1003", second["history"][0]["content"])
        concierge_requests = self.client.by_system_prefix("你是 EchoMind 客服前台")
        last = concierge_requests[-1]["kwargs"]["messages"]
        self.assertEqual(last[0], {"role": "user", "content": "我想了解一下订单 ORD-DEMO-1003 的情况"})
        self.assertEqual(last[1]["role"], "assistant")

    async def test_older_completed_request_is_cached_after_a_new_turn(self):
        first = await self.turn()
        await self.turn("r2", "谢谢")
        again = await self.turn()
        self.assertTrue(again["workflow"]["cached"])
        self.assertEqual(again["workflow"]["checkpoint_id"], first["workflow"]["checkpoint_id"])
        self.assertEqual(self.runtime.run_turn.await_count, 2)
        self.assertEqual((await self.workflow.status("user", "chat"))["request_id"], "r2")

    async def test_same_request_id_cannot_be_reused_for_other_text(self):
        await self.turn(message="你好")
        with self.assertRaises(WorkflowConflict):
            await self.turn(message="另一条内容")

    async def test_pending_request_blocks_new_message_but_not_other_users_or_chats(self):
        self.runtime.run_turn.side_effect = RuntimeError("中断")
        with self.assertRaises(WorkflowExecutionError):
            await self.turn(message="你好")
        with self.assertRaises(WorkflowConflict):
            await self.turn("r2", "新内容")
        with self.assertRaises(WorkflowConflict):
            await self.workflow.resume("user", "chat", "wrong")
        with self.assertRaises(WorkflowConflict):
            await self.workflow.resume("another", "chat")
        self.runtime.run_turn.side_effect = self.real_run_turn
        await self.turn(message="你好", user="another")
        self.assertTrue((await self.workflow.status("user", "chat"))["resumable"])
        await self.turn(message="你好")
        self.assertEqual(len(self.memory.exchanges), 2)

    async def test_cancelled_agent_node_can_be_resumed_from_disk(self):
        entered, release = asyncio.Event(), asyncio.Event()

        async def hanging(**kwargs):
            entered.set()
            await release.wait()

        self.runtime.run_turn.side_effect = hanging
        task = asyncio.create_task(self.turn(message="你好"))
        await asyncio.wait_for(entered.wait(), 120)
        self.assertEqual((await self.workflow.status("user", "chat"))["phase"], "running")
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        await self.workflow.close()
        self.workflow = self.new_workflow()
        self.assertEqual((await self.workflow.status("user", "chat"))["next"], ["run_agents"])
        self.runtime.run_turn.side_effect = self.real_run_turn
        result = await self.workflow.resume("user", "chat")
        self.assertTrue(result["success"])
        self.assertLessEqual(len(self.recorder_calls()), 1)

    async def test_abrupt_process_exit_preserves_the_last_completed_checkpoint(self):
        # 子进程用真实记录员完成前两个节点，然后在 Agent 节点直接退出，不关闭连接也不运行 finally。
        script = '''
import asyncio, os, sys
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0, ".")
from agents.chat_workflow import ChatWorkflow
from memory.problem_record import ProblemRecordManager
from tests.live import RecordingClient, live_config
from tests.test_chat_workflow import InMemoryChats
async def main():
    config = live_config()
    memory = InMemoryChats(ProblemRecordManager(sys.argv[2], RecordingClient(config), config["model"]))
    async def crash(**kwargs):
        os._exit(73)
    workflow = ChatWorkflow(memory, SimpleNamespace(run_turn=crash), path=Path(sys.argv[1]))
    await workflow.handle_turn("你好", "user", "chat", "r1")
asyncio.run(main())
'''
        process = await asyncio.create_subprocess_exec(
            sys.executable, "-c", script, str(self.path), str(self.records.store.path),
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        )
        _, error = await asyncio.wait_for(process.communicate(), 120)
        self.assertEqual(process.returncode, 73, error.decode())
        self.assertEqual((await self.workflow.status("user", "chat"))["next"], ["run_agents"])
        result = await self.workflow.resume("user", "chat", "r1")
        self.assertTrue(result["workflow"]["resumed"])
        self.memory.get_context.assert_not_awaited()
        self.assertEqual(self.recorder_calls(), [])
        self.runtime.run_turn.assert_awaited_once()

    async def test_same_conversation_is_serial_and_other_conversation_can_run(self):
        entered, release = asyncio.Event(), asyncio.Event()

        async def blocking(**kwargs):
            if kwargs["request_id"] == "r1":
                entered.set()
                await release.wait()
            return await self.real_run_turn(**kwargs)

        self.runtime.run_turn.side_effect = blocking
        first = asyncio.create_task(self.turn(message="你好"))
        await asyncio.wait_for(entered.wait(), 120)
        second = asyncio.create_task(self.turn("r2", "谢谢"))
        other = await asyncio.wait_for(self.turn("r3", "你好", conv="other"), 300)
        self.assertEqual(other["workflow"]["phase"], "complete")
        self.assertFalse(second.done())
        release.set()
        await asyncio.wait_for(asyncio.gather(first, second), 300)
        self.assertEqual((await self.workflow.status("user", "chat"))["request_id"], "r2")

    async def test_http_retry_without_conv_id_recovers_same_first_conversation(self):
        import httpx
        import api.main as api
        payload = {"user_id": "user", "message": "你好", "client_request_id": "r1"}
        with patch.object(api, "_workflow", self.workflow):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app), base_url="http://test",
                                         timeout=300) as client:
                self.runtime.run_turn.side_effect = RuntimeError("中断")
                failed = await client.post("/chat", json=payload)
                self.assertEqual(failed.status_code, 503)
                self.runtime.run_turn.side_effect = self.real_run_turn
                recovered = await client.post("/chat", json=payload)
                self.assertEqual(recovered.status_code, 200, recovered.text)
                data = recovered.json()
                self.assertTrue(data["workflow"]["resumed"])
                self.assertEqual(data["agent_runs"][0]["agent"], "concierge")
                cached = (await client.post("/chat", json=payload)).json()
                self.assertEqual(cached["conv_id"], data["conv_id"])
                self.assertTrue(cached["workflow"]["cached"])
                status = await client.get("/workflow/status", params={"user_id": "user", "conv_id": data["conv_id"]})
                self.assertEqual(status.json()["phase"], "complete")
                resumed = await client.post("/workflow/resume", json={"user_id": "user", "conv_id": data["conv_id"]})
                self.assertEqual(resumed.status_code, 200)
                invalid = await client.post("/workflow/resume", json={"user_id": "other", "conv_id": data["conv_id"]})
                self.assertEqual(invalid.status_code, 409)
        self.assertEqual(self.runtime.run_turn.await_count, 2)


if __name__ == "__main__":
    unittest.main()
