"""多 Agent 运行时的真实 API 测试：模型来自 .env，工具是真实 MCP 子进程和业务 SQLite。

模型输出不确定，断言只针对结构性事实（谁调用了什么、权限、并发、审核结论、数据库状态），
不针对回复措辞。
"""
import sqlite3
import tempfile
import unittest
import uuid
from contextlib import AsyncExitStack
from datetime import datetime, timezone
from pathlib import Path

from agents import events
from agents.hooks import normalize_display
from agents.loop import Toolbox, TurnBudget
from agents.permissions import ECHOMIND_PERMISSIONS
from agents.roles import CONCIERGE, INVESTIGATOR, RESEARCHER, REVIEWER
from tests.live import RecordingClient, live_config, make_runtime, start_tools

USER, CONV = "u1001", "agent-test"


class LiveAgentCase(unittest.IsolatedAsyncioTestCase):
    budget = 24

    async def asyncSetUp(self):
        self.config = live_config()
        self.temp = tempfile.TemporaryDirectory()
        self.directory = Path(self.temp.name)
        self.stack = AsyncExitStack()
        self.client = RecordingClient(self.config)
        self.stack.push_async_callback(self.client.close)
        self.manager = await start_tools(self.stack, self.directory, self.config)
        self.runtime = make_runtime(self.client, self.config, self.manager, budget=self.budget)

    async def asyncTearDown(self):
        await self.stack.aclose()
        self.temp.cleanup()

    async def turn(self, message, history=()):
        return await self.runtime.run_turn(message=message, history=list(history), memory_text="",
                                           user_id=USER, conv_id=CONV, request_id=uuid.uuid4().hex)

    def runs(self, result, agent):
        return [run for run in result.agent_runs if run["agent"] == agent]

    def count(self, sql):
        with sqlite3.connect(self.directory / "business.sqlite3") as db:
            return db.execute(sql).fetchone()[0]


class RoleBoundaryTests(LiveAgentCase):
    """角色工具边界：不调用模型，检查每个角色实际拿到的工具集合。"""

    def names(self, role, local=()):
        return {d["name"] for d in Toolbox(role, self.manager, ECHOMIND_PERMISSIONS, local).definitions()}

    async def test_concierge_cannot_read_data_and_subagents_cannot_write(self):
        concierge = self.names(CONCIERGE.name)
        self.assertEqual(concierge, {f"mcp__business__{name}" for name in (
            "return_prepare", "return_submit", "return_status", "handoff_create", "handoff_status")})
        for role in (INVESTIGATOR.name, RESEARCHER.name, REVIEWER.name):
            with self.subTest(role=role):
                tools = self.names(role)
                self.assertTrue(tools)
                self.assertTrue(all(self.manager.is_read_only(name) for name in tools))
        self.assertEqual(self.names(RESEARCHER.name), {"mcp__knowledge__search"})
        self.assertNotIn("mcp__knowledge__search", self.names(INVESTIGATOR.name))

    async def test_skills_are_offered_only_to_roles_that_may_read_them(self):
        enum = lambda role: set(self.runtime._skill_tool(role).definition["input_schema"]["properties"]["skill"]["enum"])
        self.assertEqual(enum(CONCIERGE.name), {"general-customer-service", "billing-support", "technical-support"})
        self.assertEqual(enum(RESEARCHER.name), {"technical-support"})
        self.assertEqual(enum(REVIEWER.name), {"billing-support"})
        self.assertIsNone(self.runtime._skill_tool(INVESTIGATOR.name))


    async def test_every_role_is_told_the_current_date(self):
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        for spec in (CONCIERGE, INVESTIGATOR, RESEARCHER, REVIEWER):
            with self.subTest(role=spec.name):
                self.assertIn(f"[当前时间]\n{today}", self.runtime._system(spec))


class DelegationTests(LiveAgentCase):
    async def test_independent_lookups_run_in_parallel_with_isolated_context(self):
        message = "帮我查一下订单 ORD-DEMO-1002 现在是什么状态、里面有哪些商品；另外平台的退货政策是怎样的？"
        result = await self.turn(message)
        self.assertTrue(result.success, result.error)

        investigator, researcher = self.runs(result, "investigator"), self.runs(result, "researcher")
        self.assertTrue(investigator and researcher, [run["agent"] for run in result.agent_runs])
        self.assertTrue(all(run["parent"]["agent"] == "concierge" and run["parent"]["kind"] == "subagent"
                            for run in investigator + researcher))
        # 至少有一对调查与检索在时间上重叠：同一轮发出的 delegate 被并发执行。
        self.assertTrue(any(a["started_at"] < b["ended_at"] and b["started_at"] < a["ended_at"]
                            for a in investigator for b in researcher), "两个子 Agent 没有并发执行")

        tools = {trace["tool_name"]: trace["agent_type"] for trace in result.tool_traces}
        self.assertEqual(tools.get("mcp__knowledge__search"), "researcher")
        self.assertTrue({"mcp__business__order_get", "mcp__business__order_list"} & set(tools))
        self.assertTrue(all(trace["agent_type"] == "investigator" for trace in result.tool_traces
                            if trace["tool_name"].startswith("mcp__business__order_")))

        # 子 Agent 的第一次模型请求只有 concierge 写的 task，看不到用户原话和前台 system prompt。
        tasks = {run["task"] for run in investigator + researcher}
        for prefix in (INVESTIGATOR.prompt[:20], RESEARCHER.prompt[:20]):
            first = self.client.by_system_prefix(prefix)[0]["kwargs"]
            self.assertEqual(len(first["messages"]), 1)
            self.assertIn(first["messages"][0]["content"], tasks)
            self.assertNotIn(message, first["system"])
            self.assertNotIn("delegate", {tool["name"] for tool in first.get("tools", [])})
        self.assertLessEqual(result.usage["llm_calls"], result.usage["budget"])

    async def test_handoff_request_is_recorded_and_marks_escalation(self):
        result = await self.turn("订单 ORD-DEMO-1004 的保温杯已经签收 40 天了，杯盖漏水，我要转人工处理。")
        self.assertTrue(result.success, result.error)
        handoffs = [t for t in result.tool_traces if t["tool_name"] == "mcp__business__handoff_create"]
        self.assertTrue(handoffs and handoffs[-1]["success"], result.tool_traces)
        self.assertEqual(handoffs[-1]["agent_type"], "concierge")
        self.assertTrue(result.escalated)
        self.assertEqual(self.count("SELECT COUNT(*) FROM handoffs"), 1)


class StreamingEventTests(LiveAgentCase):
    async def test_events_mirror_the_turn_and_deltas_rebuild_the_reply(self):
        received = []
        with events.capture(received.append):
            result = await self.turn("帮我看看订单 ORD-DEMO-1002 里买了什么")
        self.assertTrue(result.success, result.error)
        kinds = [event["type"] for event in received]

        # 每个 Agent 执行都有成对的起止事件；每次工具调用都有起止事件。
        starts = [e["agent"] for e in received if e["type"] == "agent_start"]
        ends = [e["agent"] for e in received if e["type"] == "agent_end"]
        self.assertEqual(sorted(starts), sorted(run["agent"] for run in result.agent_runs))
        self.assertEqual(sorted(starts), sorted(ends))
        mcp = lambda kind: sorted(e["tool"] for e in received if e["type"] == kind
                                  and e["tool"] not in ("delegate", "load_skill"))
        self.assertEqual(mcp("tool_start"), sorted(t["tool_name"] for t in result.tool_traces))
        self.assertEqual(mcp("tool_end"), mcp("tool_start"))
        self.assertIn("delegate", [e["tool"] for e in received if e["type"] == "tool_start"])

        # 只有前台流式调用模型；最后一次 reset 之后的增量拼起来就是最终回复。
        streamed = [r for r in self.client.requests if r.get("stream")]
        self.assertTrue(streamed)
        self.assertTrue(all(str(r["kwargs"]["system"]).startswith(CONCIERGE.prompt[:20]) for r in streamed))
        last_reset = max((i for i, kind in enumerate(kinds) if kind == "reset"), default=-1)
        text = "".join(e["text"] for e in received[last_reset + 1:] if e["type"] == "delta")
        self.assertEqual(text.strip(), result.reply.strip())

    async def test_without_a_sink_nothing_streams(self):
        result = await self.turn("你好")
        self.assertTrue(result.success, result.error)
        self.assertFalse(any(r.get("stream") for r in self.client.requests))


class HandoffConsentTests(LiveAgentCase):
    async def test_refusal_is_explained_and_handoff_waits_for_user_consent(self):
        message = "订单 ORD-DEMO-1004 的保温杯杯盖漏水，帮我退了吧。"
        first = await self.turn(message)
        self.assertTrue(first.success, first.error)
        self.assertFalse(any(t["tool_name"] == "mcp__business__handoff_create" and t["success"] for t in first.tool_traces),
                         first.tool_traces)
        self.assertFalse(first.escalated)
        self.assertEqual(self.count("SELECT COUNT(*) FROM handoffs"), 0)
        self.assertIn("7", first.reply)  # 说明了超出 7 天退货期
        self.assertIn("人工", first.reply)  # 询问是否转人工

        history = [{"role": "user", "content": message}, {"role": "assistant", "content": first.reply}]
        second = await self.turn("好的，帮我转人工吧。", history)
        self.assertTrue(second.success, second.error)
        handoffs = [t for t in second.tool_traces if t["tool_name"] == "mcp__business__handoff_create" and t["success"]]
        self.assertEqual(len(handoffs), 1, second.tool_traces)
        self.assertTrue(any(run["parent"]["tool_name"] == "mcp__business__handoff_create" for run in self.runs(second, "reviewer")))
        self.assertTrue(second.escalated)
        self.assertEqual(self.count("SELECT COUNT(*) FROM handoffs"), 1)


class ReturnFlowTests(LiveAgentCase):
    async def test_prepare_then_confirm_each_pass_review_and_persist_once(self):
        first = await self.turn("我想退掉订单 ORD-DEMO-1002 里的帆布包，1 个，不想要了。")
        self.assertTrue(first.success, first.error)
        prepared = [t for t in first.tool_traces if t["tool_name"] == "mcp__business__return_prepare" and t["success"]]
        self.assertEqual(len(prepared), 1, first.tool_traces)
        self.assertEqual(prepared[0]["input"]["item_id"], "ITEM-DEMO-1003")
        reviews = self.runs(first, "reviewer")
        self.assertTrue(reviews and reviews[-1]["parent"]["tool_name"] == "mcp__business__return_prepare")
        display = prepared[0]["result"]["data"]["preparation"]["display_text"]
        self.assertIn(normalize_display(display), normalize_display(first.reply))
        self.assertFalse(any(t["tool_name"] == "mcp__business__return_submit" for t in first.tool_traces))
        self.assertEqual(self.count("SELECT COUNT(*) FROM returns"), 0)

        history = [{"role": "user", "content": "我想退掉订单 ORD-DEMO-1002 里的帆布包，1 个，不想要了。"},
                   {"role": "assistant", "content": first.reply}]
        second = await self.turn("确认提交", history)
        self.assertTrue(second.success, second.error)
        submitted = [t for t in second.tool_traces if t["tool_name"] == "mcp__business__return_submit" and t["success"]]
        self.assertEqual(len(submitted), 1, second.tool_traces)
        self.assertTrue(any(run["parent"]["tool_name"] == "mcp__business__return_submit" for run in self.runs(second, "reviewer")))
        self.assertEqual(self.count("SELECT COUNT(*) FROM returns"), 1)
        self.assertEqual(self.runtime.review_decisions["reject"], 0)


class ReviewerTests(LiveAgentCase):
    DIALOGUE = [{"role": "user", "content": "我要退订单 ORD-DEMO-1002 里的帆布包（ITEM-DEMO-1003），1 个，不想要了。"}]

    async def guarded_call(self, params, tool="mcp__business__return_prepare", dialogue=DIALOGUE):
        context = {"user_id": USER, "conv_id": CONV, "request_id": uuid.uuid4().hex, "agent_type": "concierge",
                   "user_message": dialogue[-1]["content"], "previous_reply": "", "tool_use_id": "t1"}
        budget = TurnBudget(10)

        async def pre_tool_use(name, args, ctx):
            return await self.runtime._pre_tool_use(name, args, ctx, dialogue, budget)

        toolbox = Toolbox("concierge", self.manager, ECHOMIND_PERMISSIONS, pre_tool_use=pre_tool_use)
        return await toolbox.call(tool, params, context)

    async def test_mismatched_item_and_quantity_are_rejected_before_execution(self):
        outcome = await self.guarded_call({"order_id": "ORD-DEMO-1002", "item_id": "ITEM-DEMO-1002",
                                           "quantity": 2, "reason": "不想要了"})
        self.assertFalse(outcome.success)
        self.assertTrue(outcome.error.startswith("审核未通过"), outcome.error)
        self.assertEqual(outcome.status, "rejected")
        self.assertEqual(outcome.review.agent, "reviewer")
        self.assertEqual(self.count("SELECT COUNT(*) FROM return_preparations"), 0)

    async def test_matching_action_is_approved_and_executed(self):
        outcome = await self.guarded_call({"order_id": "ORD-DEMO-1002", "item_id": "ITEM-DEMO-1003",
                                           "quantity": 1, "reason": "不想要了"})
        self.assertTrue(outcome.success, outcome.error)
        self.assertEqual(outcome.status, "succeeded")
        self.assertEqual(self.count("SELECT COUNT(*) FROM return_preparations"), 1)


    HANDOFF = {"order_id": "ORD-DEMO-1004", "reason": "超出自助退货期的质量问题退货",
               "summary": "用户反馈订单 ORD-DEMO-1004 的保温杯杯盖漏水，已超出 7 天自助退货期，需要人工处理。"}

    async def test_handoff_without_user_consent_is_rejected(self):
        dialogue = [{"role": "user", "content": "订单 ORD-DEMO-1004 的保温杯杯盖漏水，帮我退了吧。"}]
        outcome = await self.guarded_call(self.HANDOFF, tool="mcp__business__handoff_create", dialogue=dialogue)
        self.assertFalse(outcome.success)
        self.assertTrue(outcome.error.startswith("审核未通过"), outcome.error)
        self.assertEqual(self.count("SELECT COUNT(*) FROM handoffs"), 0)

    async def test_handoff_after_user_agrees_is_approved(self):
        dialogue = [
            {"role": "user", "content": "订单 ORD-DEMO-1004 的保温杯杯盖漏水，帮我退了吧。"},
            {"role": "assistant", "content": "这笔订单已超出购买后 7 天的自助退货期，无法自助退货。"
                                             "杯盖漏水属于质量问题，需要为您转人工处理吗？"},
            {"role": "user", "content": "好的，转人工吧。"},
        ]
        outcome = await self.guarded_call(self.HANDOFF, tool="mcp__business__handoff_create", dialogue=dialogue)
        self.assertTrue(outcome.success, outcome.error)
        self.assertEqual(self.count("SELECT COUNT(*) FROM handoffs"), 1)


class BudgetTests(LiveAgentCase):
    budget = 3

    async def test_exhausted_budget_still_produces_a_reply_within_the_limit(self):
        result = await self.turn("帮我把我所有订单的状态都查一下，并说明哪些还能退货。")
        self.assertTrue(result.success, result.error)
        self.assertTrue(result.reply)
        self.assertLessEqual(result.usage["llm_calls"], 3)
        self.assertEqual(len(self.client.requests), result.usage["llm_calls"])


if __name__ == "__main__":
    unittest.main()
