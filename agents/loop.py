"""单个 Agent 的原生工具循环与工具箱。

一轮模型输出中的多个工具调用：只读调用（含 delegate）并发执行，写操作按出现顺序串行执行。
"""
import asyncio
import copy
import json
import logging
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Awaitable, Callable, Dict, List, Optional

from agents import events
from core.llm_utils import extract_text_content, get_max_tokens
from tooling.tool_manager import identity_of

logger = logging.getLogger(__name__)


class AgentLoopError(RuntimeError):
    def __init__(self, message, traces, usage):
        super().__init__(message)
        self.tool_traces = copy.deepcopy(traces)
        self.usage = usage


class BudgetExhausted(RuntimeError):
    pass


@dataclass
class Usage:
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0

    def add(self, other: "Usage") -> None:
        self.llm_calls += other.llm_calls
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens


class TurnBudget:
    """一次用户请求内所有 Agent 共享的模型调用预算。"""

    def __init__(self, limit: int):
        self.limit = limit
        self.used = 0

    @property
    def remaining(self) -> int:
        return self.limit - self.used

    def spend(self, reserve: int) -> None:
        if self.remaining <= reserve:
            raise BudgetExhausted("本轮模型调用预算已用尽")
        self.used += 1


@dataclass
class AgentRun:
    """一个 Agent 的一次完整执行；子 Agent 的执行挂在触发它的工具调用记录上。"""
    agent: str
    task: str
    output: str = ""
    success: bool = True
    error: str = ""
    tool_traces: List[Dict[str, Any]] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    started_at: float = 0.0
    ended_at: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ToolOutcome:
    success: bool
    data: Any = None
    error: str = ""
    status: str = "rejected"    # succeeded / error / rejected / unknown / cached，含义见 tooling/tool_manager.py
    source: str = "local"       # local：delegate、load_skill；mcp：MCP server 上的工具
    server: str = ""
    call_id: str = ""
    completed_at: str = ""
    meta: Dict[str, Any] = field(default_factory=dict)
    subagent: Optional[AgentRun] = None    # delegate 触发的子 Agent
    review: Optional[AgentRun] = None      # 执行前的 Reviewer 执行


@dataclass
class LocalTool:
    definition: Dict[str, Any]
    handler: Callable[[Dict[str, Any], Dict[str, Any]], Awaitable[ToolOutcome]]


# (tool_name, params, context) -> (是否放行, 拒绝理由, Reviewer 执行记录)
PreToolUse = Callable[[str, Dict[str, Any], Dict[str, Any]], Awaitable[tuple[bool, str, Optional[AgentRun]]]]


class Toolbox:
    """一个角色在一次执行中可用的全部工具：permissions 允许的 MCP 工具 + 本地工具（delegate / load_skill）。"""

    def __init__(self, role: str, tool_manager, permissions, local_tools=(),
                 pre_tool_use: Optional[PreToolUse] = None):
        self.role = role
        self.tool_manager = tool_manager
        self.permissions = permissions
        self.local = {tool.definition["name"]: tool for tool in local_tools}
        self.pre_tool_use = pre_tool_use
        self._mcp = {d["name"]: d for d in tool_manager.definitions(lambda name: permissions.allows(role, name))}

    def definitions(self) -> List[Dict[str, Any]]:
        return [copy.deepcopy(d) for d in self._mcp.values()] + [copy.deepcopy(t.definition) for t in self.local.values()]

    def names(self) -> set[str]:
        return set(self._mcp) | set(self.local)

    def is_write(self, name: str) -> bool:
        """没有声明只读的 MCP 工具都按有副作用处理，同一轮内串行执行。"""
        return name in self._mcp and not self.tool_manager.is_read_only(name)

    async def call(self, name: str, params: Dict[str, Any], context: Dict[str, Any]) -> ToolOutcome:
        if name in self.local:
            return await self.local[name].handler(params, context)
        review = None
        if self.pre_tool_use is not None:
            allowed, reason, review = await self.pre_tool_use(name, params, context)
            if not allowed:
                return ToolOutcome(False, error=reason, review=review)
        elif self.permissions.needs_review(name):
            return ToolOutcome(False, error="该操作需要审核，但当前没有配置审核")
        result = await self.tool_manager.call(name, params, identity_of(context))
        return ToolOutcome(
            success=result.success, data=result.data, error=result.error, status=result.status, source="mcp",
            server=result.server, call_id=result.call_id, completed_at=result.completed_at, meta=result.meta,
            review=review,
        )


def _content_blocks(content):
    """完整保留 thinking/signature 和 tool_use，供下一轮原样回传。"""
    blocks = []
    for block in content or []:
        if isinstance(block, dict):
            blocks.append(copy.deepcopy(block))
        elif hasattr(block, "model_dump"):
            blocks.append(block.model_dump(mode="json", exclude_none=True))
        else:
            blocks.append(copy.deepcopy(vars(block)))
    return blocks


@dataclass
class LoopResult:
    content: str
    tool_traces: List[Dict[str, Any]]
    usage: Usage


class AgentLoop:
    def __init__(self, client, model: str, toolbox: Toolbox, budget: TurnBudget, *,
                 max_rounds: int, max_tool_calls: int, reserve: int = 0,
                 run_id: str = "", stream_text: bool = False):
        """stream_text：有事件接收方时流式调用模型，并把文字增量作为 delta 事件发出（只用于面向用户的前台）。"""
        self.client, self.model, self.toolbox, self.budget = client, model, toolbox, budget
        self.max_rounds, self.max_tool_calls, self.reserve = max_rounds, max_tool_calls, reserve
        self.run_id, self.stream_text = run_id, stream_text

    async def run(self, *, messages, system: str, context: Dict[str, Any]) -> LoopResult:
        messages = copy.deepcopy(messages)
        definitions = self.toolbox.definitions()
        allowed = self.toolbox.names()
        traces: List[Dict[str, Any]] = []
        usage = Usage()
        seen_ids: set[str] = set()
        count = 0
        try:
            # 最后一轮只允许总结，避免工具不断自循环。
            for round_index in range(self.max_rounds + 1):
                final_round = (round_index == self.max_rounds or count >= self.max_tool_calls
                               or self.budget.remaining <= self.reserve + 1)
                self.budget.spend(self.reserve)
                kwargs = {"model": self.model, "max_tokens": get_max_tokens(),
                          "system": system, "messages": copy.deepcopy(messages)}
                if definitions:
                    kwargs["tools"] = copy.deepcopy(definitions)
                    kwargs["tool_choice"] = {"type": "none" if final_round else "auto"}
                if self.stream_text and events.active():
                    response = await self._stream(kwargs)
                else:
                    response = await self.client.messages.create(**kwargs)
                usage.llm_calls += 1
                usage.input_tokens += getattr(response.usage, "input_tokens", 0) or 0
                usage.output_tokens += getattr(response.usage, "output_tokens", 0) or 0
                blocks = _content_blocks(response.content)
                calls = [block for block in blocks if block.get("type") == "tool_use"]
                stop_reason = getattr(response, "stop_reason", None)
                if stop_reason == "max_tokens":
                    raise RuntimeError("模型输出达到上限，未执行本轮未完成的工具请求")
                if not calls:
                    text = extract_text_content(blocks).strip()
                    if stop_reason == "tool_use" or not text:
                        raise RuntimeError("模型未返回完整的回复或工具调用")
                    return LoopResult(text, traces, usage)
                if final_round:
                    raise RuntimeError("模型超过工具调用上限，本轮新增调用未执行")
                ids = [call.get("id") for call in calls]
                if any(not isinstance(value, str) or not value for value in ids):
                    raise RuntimeError("模型工具调用缺少有效编号")
                if len(set(ids)) != len(ids) or seen_ids.intersection(ids):
                    raise RuntimeError("模型重复使用工具调用编号，本轮新增调用未执行")
                seen_ids.update(ids)
                messages.append({"role": "assistant", "content": blocks})

                outcomes: Dict[str, ToolOutcome] = {}
                runnable = []
                for call in calls:
                    name, params = call.get("name"), call.get("input")
                    if count >= self.max_tool_calls:
                        outcomes[call["id"]] = ToolOutcome(False, error="工具调用数量达到上限，本次未执行")
                    elif not isinstance(name, str) or name not in allowed:
                        outcomes[call["id"]] = ToolOutcome(False, error="工具不在当前 Agent 可用列表中")
                    elif not isinstance(params, dict):
                        outcomes[call["id"]] = ToolOutcome(False, error="工具参数必须是 JSON 对象")
                    else:
                        runnable.append(call)
                    count += 1
                timings: Dict[str, tuple[float, float]] = {}
                for call in runnable:
                    events.emit({"type": "tool_start", "run_id": self.run_id, "agent": context["agent_type"],
                                 "tool": call["name"], "tool_use_id": call["id"]})
                reads = [call for call in runnable if not self.toolbox.is_write(call["name"])]
                writes = [call for call in runnable if self.toolbox.is_write(call["name"])]
                read_results = await asyncio.gather(*(self._execute(call, context, timings) for call in reads))
                outcomes.update(zip((call["id"] for call in reads), read_results))
                for call in writes:
                    outcomes[call["id"]] = await self._execute(call, context, timings)

                results = []
                for call in calls:
                    outcome = outcomes[call["id"]]
                    sent = {"success": outcome.success, "data": outcome.data, "error": outcome.error}
                    try:
                        encoded = json.dumps(sent, ensure_ascii=False, allow_nan=False)
                    except (TypeError, ValueError):
                        outcome = ToolOutcome(False, error="工具结果无法序列化为 JSON")
                        sent = {"success": False, "data": None, "error": outcome.error}
                        encoded = json.dumps(sent, ensure_ascii=False)
                    started, ended = timings.get(call["id"], (time.time(), time.time()))
                    traces.append({
                        "agent_type": context["agent_type"], "tool_name": call.get("name"),
                        "tool_use_id": call["id"], "input": copy.deepcopy(call.get("input")),
                        "success": outcome.success, "error": outcome.error, "result": sent,
                        "status": outcome.status, "source": outcome.source, "server": outcome.server,
                        "call_id": outcome.call_id, "completed_at": outcome.completed_at, "meta": outcome.meta,
                        "started_at": started, "latency_ms": round((ended - started) * 1000, 1),
                        "subagent": outcome.subagent.to_dict() if outcome.subagent else None,
                        "review": outcome.review.to_dict() if outcome.review else None,
                    })
                    events.emit({"type": "tool_end", "run_id": self.run_id, "agent": context["agent_type"],
                                 "tool": call.get("name"), "tool_use_id": call["id"], "success": outcome.success,
                                 "status": outcome.status, "error": outcome.error})
                    logger.info("工具调用 request_id=%s agent=%s tool=%s success=%s",
                                context["request_id"], context["agent_type"], call.get("name"), outcome.success)
                    results.append({"type": "tool_result", "tool_use_id": call["id"],
                                    "content": encoded, "is_error": not outcome.success})
                messages.append({"role": "user", "content": results})
        except Exception as ex:
            raise AgentLoopError(str(ex), traces, usage) from ex

    async def _stream(self, kwargs):
        streamed = False
        async with self.client.messages.stream(**kwargs) as stream:
            async for text in stream.text_stream:
                streamed = True
                events.emit({"type": "delta", "run_id": self.run_id, "text": text})
            response = await stream.get_final_message()
        # 这一轮的文字后面跟着工具调用，说明还不是最终回复，通知前端丢弃已显示的草稿。
        if streamed and any(getattr(block, "type", None) == "tool_use" for block in response.content):
            events.emit({"type": "reset", "run_id": self.run_id})
        return response

    async def _execute(self, call, context, timings) -> ToolOutcome:
        started = time.time()
        try:
            return await self.toolbox.call(call["name"], call["input"], {**context, "tool_use_id": call["id"]})
        except Exception:
            logger.exception("工具执行异常 request_id=%s tool=%s", context["request_id"], call["name"])
            return ToolOutcome(False, error="工具执行异常，请重试或调整请求")
        finally:
            timings[call["id"]] = (started, time.time())
