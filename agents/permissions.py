"""host 端的工具权限：每个 Agent 能用哪些工具、哪些工具执行前必须经过 Reviewer。

相当于 Claude Code 里子 Agent 定义的 tools 列表加上 permissions 配置。MCP server 不知道 Agent 角色，
工具对谁可见只在这里决定；没有列出的工具不会出现在任何 Agent 的工具清单里（例如知识导入和统计接口）。
模式支持通配符（fnmatch）。
"""
import fnmatch
from dataclasses import dataclass
from typing import Mapping


@dataclass(frozen=True)
class Permissions:
    tools: Mapping[str, tuple[str, ...]]   # 角色 → 可用工具的模式
    review: tuple[str, ...] = ()           # 执行前必须由 Reviewer 审核的工具模式

    def allows(self, role: str, name: str) -> bool:
        return any(fnmatch.fnmatchcase(name, pattern) for pattern in self.tools.get(role, ()))

    def needs_review(self, name: str) -> bool:
        return any(fnmatch.fnmatchcase(name, pattern) for pattern in self.review)


_LOOKUP = ("mcp__business__customer_lookup", "mcp__business__order_*", "mcp__business__product_get")
_STATUS = ("mcp__business__return_status", "mcp__business__handoff_status")
_KNOWLEDGE = ("mcp__knowledge__search",)
_ACTIONS = ("mcp__business__return_prepare", "mcp__business__return_submit", "mcp__business__handoff_create")

ECHOMIND_PERMISSIONS = Permissions(
    tools={
        "concierge": _ACTIONS + _STATUS,             # 只做带副作用的操作，事实交给子 Agent 查
        "investigator": _LOOKUP + _STATUS,
        "researcher": _KNOWLEDGE,
        "reviewer": _LOOKUP + _STATUS + _KNOWLEDGE,  # 审核时自己重新核实事实
    },
    review=_ACTIONS,
)
