"""MCP 工具注册表：按角色暴露工具定义，转发调用，并提供缓存、超时与熔断。

工具业务流程在 MCP Server 中执行；角色权限在 Server 端再次校验。
"""
import asyncio
import copy
import hashlib
import json
import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional

from jsonschema import ValidationError

from tooling.mcp_client import MCPProtocolError, MCPTransportError
from tooling.mcp_protocol import ToolPolicy, validate_arguments

logger = logging.getLogger(__name__)


class CircuitState(Enum):
    CLOSED    = "closed"
    OPEN      = "open"
    HALF_OPEN = "half_open"


@dataclass
class ToolResult:
    success:          bool
    data:             Any
    tool_name:        str
    error:            str = ""
    cached:           bool = False
    latency_ms:       float = 0.0
    reranked:         bool = False
    executed:         bool = False   # 是否实际到达 MCP Server 执行（缓存命中不算）
    execution_status: str = "rejected"
    receipt:          Dict[str, Any] = field(default_factory=dict)
    retrievals:       List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class ToolStats:
    """只统计已经结束的调用；refused 是业务规则拒绝，属于工具正常工作，不计入失败。"""
    total:             int = 0
    success:           int = 0
    refused:           int = 0
    failed:            int = 0
    executed:          int = 0
    total_latency_ms:  float = 0.0
    consecutive_fails: int = 0

    @property
    def success_rate(self) -> float:
        return 1 - self.failed / self.total if self.total else 1.0

    @property
    def avg_latency_ms(self) -> float:
        return self.total_latency_ms / self.executed if self.executed else 0.0


class CircuitBreaker:
    """连续失败 threshold 次后打开；recovery_s 秒后放行一次探测，成功则关闭。"""

    def __init__(self, failure_threshold: int = 5, recovery_s: float = 60.0):
        self.threshold  = failure_threshold
        self.recovery_s = recovery_s
        self.state      = CircuitState.CLOSED
        self.fail_count = 0
        self.opened_at: Optional[float] = None

    def allow(self) -> bool:
        if self.state == CircuitState.OPEN:
            if time.monotonic() - self.opened_at >= self.recovery_s:  # type: ignore[operator]
                self.state = CircuitState.HALF_OPEN
                return True
            return False
        return True

    def record_success(self) -> None:
        self.fail_count = 0
        self.state = CircuitState.CLOSED

    def record_failure(self) -> None:
        self.fail_count += 1
        if self.fail_count >= self.threshold or self.state == CircuitState.HALF_OPEN:
            self.state = CircuitState.OPEN
            self.opened_at = time.monotonic()
            logger.warning("熔断器打开（连续失败 %s 次）", self.fail_count)


@dataclass
class Tool:
    name:        str
    description: str
    schema:      Dict[str, Any]
    policy:      ToolPolicy
    stats:   ToolStats      = field(default_factory=ToolStats, init=False)
    breaker: CircuitBreaker = field(default_factory=CircuitBreaker, init=False)


class MCPToolManager:
    def __init__(self, client):
        self.mcp_client = client
        self._tools: Dict[str, Tool] = {}
        self._cache: Dict[tuple[str, str], tuple] = {}
        self._cache_versions: Dict[str, int] = {}

    async def start(self) -> None:
        await self.mcp_client.start()
        for discovered in self.mcp_client.tools:
            policy = self.mcp_client.catalog[discovered.name]
            self._tools[discovered.name] = Tool(discovered.name, discovered.description,
                                                discovered.inputSchema, policy)

    async def close(self) -> None:
        await self.mcp_client.close()

    def policy(self, name: str) -> Optional[ToolPolicy]:
        tool = self._tools.get(name)
        return tool.policy if tool else None

    def definitions(self, role: str) -> List[Dict[str, Any]]:
        """该角色可见的 Anthropic 原生工具定义。"""
        return [{"name": tool.name, "description": tool.description, "input_schema": copy.deepcopy(tool.schema)}
                for tool in self._tools.values() if role in tool.policy.scopes]

    async def call(self, name: str, params: Dict[str, Any], context: Dict[str, Any], *,
                   use_cache: bool = True) -> ToolResult:
        """范围与参数校验 → 缓存 → 熔断 → MCP 执行 → 缓存写入。"""
        tool = self._tools.get(name)
        if tool is None:
            return ToolResult(False, None, name, error=f"工具不存在: {name}")
        if context.get("agent_type") not in tool.policy.scopes:
            return ToolResult(False, None, name, error="当前角色不允许使用此工具")
        try:
            validate_arguments(tool.schema, params)
        except ValidationError as ex:
            tool.stats.total += 1
            tool.stats.failed += 1
            return ToolResult(False, None, name, error=ex.message)
        except ValueError as ex:
            tool.stats.total += 1
            tool.stats.failed += 1
            return ToolResult(False, None, name, error=str(ex))

        if use_cache and tool.policy.cache_ttl > 0:
            cached = self._get_cache(name, params, context)
            if cached is not None:
                tool.stats.total += 1
                tool.stats.success += 1
                cached.cached, cached.executed = True, False
                cached.execution_status, cached.latency_ms = "cached", 0
                return cached

        if not tool.breaker.allow():
            return ToolResult(False, None, name, error=f"工具熔断中: {name}，请稍后重试")

        started = time.monotonic()
        cache_version = self._cache_versions.get(name, 0)
        try:
            payload = await asyncio.wait_for(self.mcp_client.call(name, params, context),
                                             timeout=tool.policy.timeout + 5)
        except (MCPTransportError, MCPProtocolError, asyncio.TimeoutError) as ex:
            tool.stats.total += 1
            tool.stats.failed += 1
            tool.stats.consecutive_fails += 1
            tool.breaker.record_failure()
            error = "MCP 调用超时，执行结果未确认" if isinstance(ex, asyncio.TimeoutError) else str(ex)
            return ToolResult(False, None, name, error=error, execution_status="unknown")

        result = ToolResult(
            success=payload["success"], data=payload["data"], tool_name=name, error=payload["error"],
            executed=payload["executed"], execution_status=payload["execution_status"],
            receipt=payload["receipt"], latency_ms=(time.monotonic() - started) * 1000,
            reranked=payload["reranked"], retrievals=payload["retrievals"],
        )
        tool.stats.total += 1
        if result.executed:
            tool.stats.executed += 1
            tool.stats.total_latency_ms += result.latency_ms
        if result.execution_status == "refused":
            tool.stats.refused += 1
            tool.stats.consecutive_fails = 0
            tool.breaker.record_success()
            return result
        if not result.success:
            tool.stats.failed += 1
            if result.executed:
                tool.stats.consecutive_fails += 1
                tool.breaker.record_failure()
            return result

        tool.stats.success += 1
        tool.stats.consecutive_fails = 0
        tool.breaker.record_success()
        if tool.policy.invalidates_cache_for:
            self._invalidate_caches(tool.policy.invalidates_cache_for)
        # 缓存失效前发出的调用可能返回旧结果，跳过回写。
        if tool.policy.cache_ttl > 0 and cache_version == self._cache_versions.get(name, 0):
            self._set_cache(name, params, result, tool.policy.cache_ttl, context)
        return result

    # ── 缓存 ──────────────────────────────────────────────────────────────────

    def _invalidate_caches(self, names: tuple[str, ...]) -> None:
        for name in names:
            self._cache_versions[name] = self._cache_versions.get(name, 0) + 1
        for key in list(self._cache):
            if key[0] in names:
                del self._cache[key]

    @staticmethod
    def _cache_key(name: str, params: Dict, context: Dict[str, Any]) -> tuple[str, str]:
        # 缓存按用户与会话隔离；调用编号和对话原文不影响结果。
        scope = {key: context.get(key) for key in ("user_id", "conv_id")}
        payload = json.dumps({"params": params, "scope": scope}, sort_keys=True, ensure_ascii=False)
        return name, hashlib.sha256(payload.encode()).hexdigest()

    def _get_cache(self, name, params, context):
        key = self._cache_key(name, params, context)
        if key in self._cache:
            result, expires = self._cache[key]
            if time.monotonic() < expires:
                return copy.deepcopy(result)
            del self._cache[key]
        return None

    def _set_cache(self, name, params, result, ttl, context):
        if len(self._cache) >= 5000:
            for key in list(self._cache)[:1250]:
                del self._cache[key]
        self._cache[self._cache_key(name, params, context)] = (copy.deepcopy(result), time.monotonic() + ttl)

    def get_stats(self) -> Dict[str, Any]:
        return {
            name: {
                "total": t.stats.total,
                "refused": t.stats.refused,
                "success_rate": round(t.stats.success_rate, 3),
                "avg_latency_ms": round(t.stats.avg_latency_ms, 1),
                "consecutive_fails": t.stats.consecutive_fails,
                "circuit_state": t.breaker.state.value,
            }
            for name, t in self._tools.items()
        }
