"""PreToolUse hook：工具执行前由 host 运行的确定性检查，对应 Claude Code 的 PreToolUse hook。

hook 是普通代码，不是模型，提示词注入改变不了它的结论。check 返回 None 表示放行，返回字符串表示拒绝理由，
拒绝后工具不会被调用。hook 在 Reviewer 之前运行。
"""
import fnmatch
import re
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Dict, Optional

from tooling.tool_manager import identity_of

Check = Callable[[str, Dict[str, Any], Dict[str, Any]], Awaitable[Optional[str]]]


@dataclass(frozen=True)
class Hook:
    matcher: str   # 工具名模式（通配符）
    check: Check

    def matches(self, name: str) -> bool:
        return fnmatch.fnmatchcase(name, self.matcher)


GENERIC_CONFIRMATIONS = {"确认", "确认提交", "确认退货", "同意提交", "确认，提交", "是的，确认提交"}


def normalize_display(text: str) -> str:
    """忽略空白和 Markdown 加粗等格式，只比较文字。"""
    return re.sub(r"[\s*`]+", "", text)


def confirm_return_submit(tool_manager) -> Hook:
    """退货提交前核对：上一轮客服回复完整展示了这份明细，并且用户本轮原话明确确认。

    待确认明细从业务 server 的 return_status 查询；对话原文只在 host 内比对，不发给 server。
    """
    async def check(name: str, params: Dict[str, Any], ctx: Dict[str, Any]) -> Optional[str]:
        status = await tool_manager.call("mcp__business__return_status", {}, identity_of(ctx), use_cache=False)
        if not status.success:
            return f"无法核对待确认的退货明细：{status.error}"
        pending = status.data.get("preparations", [])
        prep = next((item for item in pending if item["preparation_id"] == params.get("preparation_id")), None)
        if prep is None:
            return None   # 已提交过（重复提交）、不存在或已失效：由业务 server 给出权威结果
        if normalize_display(prep["display_text"]) not in normalize_display(ctx.get("previous_reply", "")):
            return "上一轮未完整展示这份退货明细，请原样展示 display_text 后再等待用户确认"
        message = ctx.get("user_message", "").strip().rstrip("。.!！")
        generic = message in GENERIC_CONFIRMATIONS
        if message != prep["confirmation_text"] and not (generic and len(pending) == 1):
            return "当前用户原话没有明确确认这份退货，请用户回复 confirmation_text；模型不能代为确认"
        return None

    return Hook("mcp__business__return_submit", check)
