"""一轮对话的过程事件：工作流阶段、Agent 起止、工具起止、前台回复的文字增量。

LangGraph 状态只能保存可序列化的数据，不能放回调，所以用 ContextVar 传递事件接收方。
asyncio 创建任务时会复制上下文，LangGraph 节点和并发执行的子 Agent 都能拿到同一个接收方。
没有接收方时（普通 /chat、测试、评测）emit 什么也不做。
"""
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Callable, Dict, Optional

Sink = Callable[[Dict[str, Any]], None]
_sink: ContextVar[Optional[Sink]] = ContextVar("turn_events", default=None)


def emit(event: Dict[str, Any]) -> None:
    sink = _sink.get()
    if sink is not None:
        sink(event)


def active() -> bool:
    return _sink.get() is not None


@contextmanager
def capture(sink: Sink):
    token = _sink.set(sink)
    try:
        yield
    finally:
        _sink.reset(token)
