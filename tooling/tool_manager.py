"""host 侧的工具调用中间层：参数校验、缓存、超时、熔断和统计。

工具来自 MCPHost 的动态发现。这里不认识具体工具，超时和缓存按 ToolSettings 中的通配符模式匹配。

一次调用的 status：
- succeeded：server 正常返回
- error：server 返回 isError（业务规则拒绝或工具内部失败），这是 server 的答复，连接正常
- rejected：host 没有发出调用（工具不存在、参数不合法、熔断中）
- unknown：没有拿到答复（超时、断开），执行结果未知，不能自动重试写操作
- cached：直接使用缓存结果
熔断器只统计 unknown：它保护的是 server 的可用性，不是业务结果。
"""
import asyncio
import copy
import fnmatch
import hashlib
import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable, Dict, List, Mapping, Optional

from jsonschema import Draft202012Validator, ValidationError
from mcp.types import TextContent

from tooling.mcp_host import HostTool, MCPError, MCPHost

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ToolSettings:
    timeout: float = 30
    cache_ttl: float = 0                 # 只对只读工具生效
    invalidates: tuple[str, ...] = ()    # 成功后清空这些工具（通配符）的缓存


# 本项目两个 server 的运行策略；没有匹配的工具使用默认值。
ECHOMIND_TOOL_SETTINGS = {
    "mcp__knowledge__search": ToolSettings(timeout=95, cache_ttl=300),
    "mcp__knowledge__add_documents": ToolSettings(timeout=60, invalidates=("mcp__knowledge__search",)),
    "mcp__business__*": ToolSettings(timeout=20),
}


def identity_of(context: Mapping[str, Any]) -> Dict[str, str]:
    """从 Agent 的调用上下文中取出发给 server 的身份；对话内容和 Agent 角色不发给 server。"""
    return {key: context[key] for key in ("user_id", "conv_id", "request_id")}


class CircuitState(Enum):
    CLOSED    = "closed"
    OPEN      = "open"
    HALF_OPEN = "half_open"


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
class ToolResult:
    success: bool
    data: Any
    tool_name: str
    error: str = ""
    status: str = "rejected"
    server: str = ""
    call_id: str = ""        # host 为每次实际发出的调用生成的编号
    completed_at: str = ""
    meta: Dict[str, Any] = field(default_factory=dict)   # server 在结果 _meta 中附带的诊断信息
    latency_ms: float = 0.0

    @property
    def cached(self) -> bool:
        return self.status == "cached"


@dataclass
class ToolStats:
    total:             int = 0
    errors:            int = 0     # server 返回 isError
    failures:          int = 0     # 没有拿到答复
    answered:          int = 0
    total_latency_ms:  float = 0.0
    consecutive_fails: int = 0

    @property
    def success_rate(self) -> float:
        """可用率：发出的调用中拿到 server 答复的比例。"""
        return 1 - self.failures / self.total if self.total else 1.0

    @property
    def avg_latency_ms(self) -> float:
        return self.total_latency_ms / self.answered if self.answered else 0.0


class ToolManager:
    def __init__(self, host: MCPHost, settings: Mapping[str, ToolSettings] = ECHOMIND_TOOL_SETTINGS):
        self.host = host
        self.settings = dict(settings)
        self._stats: Dict[str, ToolStats] = {}
        self._breakers: Dict[str, CircuitBreaker] = {}
        self._validators: Dict[str, Draft202012Validator] = {}
        self._cache: Dict[tuple[str, str], tuple[ToolResult, float]] = {}
        self._cache_versions: Dict[str, int] = {}

    async def start(self) -> None:
        await self.host.start()
        for name, tool in self.host.tools.items():
            self._stats[name], self._breakers[name] = ToolStats(), CircuitBreaker()
            self._validators[name] = Draft202012Validator(tool.input_schema)

    async def close(self) -> None:
        await self.host.close()

    # ── 工具信息 ──────────────────────────────────────────────────────────────

    @property
    def tools(self) -> Dict[str, HostTool]:
        return self.host.tools

    def definitions(self, allow: Callable[[str], bool]) -> List[Dict[str, Any]]:
        """allow 返回 True 的工具，转换成 Anthropic 原生工具定义。"""
        return [copy.deepcopy(tool.definition()) for name, tool in self.tools.items() if allow(name)]

    def is_read_only(self, name: str) -> bool:
        return name in self.tools and self.tools[name].read_only

    def settings_for(self, name: str) -> ToolSettings:
        return next((value for pattern, value in self.settings.items() if fnmatch.fnmatchcase(name, pattern)),
                    ToolSettings())

    def validate(self, name: str, params: Dict[str, Any]) -> None:
        """按 server 声明的 inputSchema 校验参数；不合法时抛出 ValueError。"""
        if name not in self.tools:
            raise ValueError(f"工具不存在: {name}")
        try:
            self._validators[name].validate(params)
            json.dumps(params, allow_nan=False)
        except ValidationError as ex:
            raise ValueError(ex.message) from ex
        except (TypeError, ValueError) as ex:
            raise ValueError("工具参数不是合法 JSON") from ex

    # ── 调用 ──────────────────────────────────────────────────────────────────

    async def call(self, name: str, params: Dict[str, Any], identity: Dict[str, str], *,
                   use_cache: bool = True) -> ToolResult:
        """参数校验 → 缓存 → 熔断 → tools/call → 缓存写入。"""
        try:
            self.validate(name, params)
        except ValueError as ex:
            return ToolResult(False, None, name, error=str(ex))
        settings, stats, breaker = self.settings_for(name), self._stats[name], self._breakers[name]
        cacheable = settings.cache_ttl > 0 and self.is_read_only(name)
        if use_cache and cacheable:
            cached = self._get_cache(name, params, identity)
            if cached is not None:
                return cached
        if not breaker.allow():
            return ToolResult(False, None, name, error=f"工具熔断中: {name}，请稍后重试")

        call_id, started, version = uuid.uuid4().hex, time.monotonic(), self._cache_versions.get(name, 0)
        stats.total += 1
        try:
            response = await asyncio.wait_for(self.host.call(name, params, identity=identity, timeout=settings.timeout),
                                              timeout=settings.timeout + 5)
        except (MCPError, asyncio.TimeoutError) as ex:
            stats.failures += 1
            stats.consecutive_fails += 1
            breaker.record_failure()
            error = str(ex) if isinstance(ex, MCPError) else "MCP 调用超时，执行结果未确认"
            logger.warning("工具调用未完成 tool=%s request_id=%s: %s", name, identity.get("request_id"), error)
            return ToolResult(False, None, name, error=error, status="unknown", server=self.tools[name].server,
                              call_id=call_id)

        latency = (time.monotonic() - started) * 1000
        stats.answered += 1
        stats.total_latency_ms += latency
        stats.consecutive_fails = 0
        breaker.record_success()
        text = "\n".join(block.text for block in response.content if isinstance(block, TextContent))
        result = ToolResult(
            success=not response.isError, tool_name=name, server=self.tools[name].server, call_id=call_id,
            data=None if response.isError else (response.structuredContent if response.structuredContent is not None else text),
            error=(text or "工具返回错误") if response.isError else "",
            status="error" if response.isError else "succeeded",
            completed_at=datetime.now(timezone.utc).isoformat(), meta=dict(response.meta or {}), latency_ms=latency,
        )
        if response.isError:
            stats.errors += 1
            return result
        for pattern in settings.invalidates:
            self._invalidate_caches(pattern)
        # 缓存失效前发出的调用可能返回旧结果，跳过回写。
        if cacheable and version == self._cache_versions.get(name, 0):
            self._set_cache(name, params, identity, result, settings.cache_ttl)
        return result

    # ── 缓存 ──────────────────────────────────────────────────────────────────

    def _invalidate_caches(self, pattern: str) -> None:
        for name in self.tools:
            if fnmatch.fnmatchcase(name, pattern):
                self._cache_versions[name] = self._cache_versions.get(name, 0) + 1
        for key in [key for key in self._cache if fnmatch.fnmatchcase(key[0], pattern)]:
            del self._cache[key]

    @staticmethod
    def _cache_key(name: str, params: Dict, identity: Dict[str, str]) -> tuple[str, str]:
        # 缓存按用户与会话隔离；请求编号不影响结果。
        scope = {key: identity.get(key) for key in ("user_id", "conv_id")}
        payload = json.dumps({"params": params, "scope": scope}, sort_keys=True, ensure_ascii=False)
        return name, hashlib.sha256(payload.encode()).hexdigest()

    def _get_cache(self, name, params, identity) -> Optional[ToolResult]:
        key = self._cache_key(name, params, identity)
        if key in self._cache:
            result, expires = self._cache[key]
            if time.monotonic() < expires:
                cached = copy.deepcopy(result)
                cached.status, cached.latency_ms = "cached", 0
                return cached
            del self._cache[key]
        return None

    def _set_cache(self, name, params, identity, result, ttl):
        if len(self._cache) >= 5000:
            for key in list(self._cache)[:1250]:
                del self._cache[key]
        self._cache[self._cache_key(name, params, identity)] = (copy.deepcopy(result), time.monotonic() + ttl)

    def get_stats(self) -> Dict[str, Any]:
        return {
            name: {
                "total": stats.total,
                "errors": stats.errors,
                "failures": stats.failures,
                "success_rate": round(stats.success_rate, 3),
                "avg_latency_ms": round(stats.avg_latency_ms, 1),
                "consecutive_fails": stats.consecutive_fails,
                "circuit_state": self._breakers[name].state.value,
            }
            for name, stats in self._stats.items()
        }
