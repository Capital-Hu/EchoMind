"""server 共用的两件事：读取 host 在请求 _meta 中传来的调用身份，把结果包装成标准 CallToolResult。"""
import json
from typing import Any, Dict, Optional

from mcp.server.fastmcp import Context
from mcp.types import CallToolResult, TextContent

# MCP 规范允许在 _meta 中用带前缀的键传递扩展信息；host 和 server 约定这一个键。
IDENTITY_KEY = "echomind/identity"
IDENTITY_FIELDS = ("user_id", "conv_id", "request_id")


def identity(ctx: Context) -> Dict[str, str]:
    """本次调用代表的用户和会话，由 host 提供；模型无法通过工具参数修改。"""
    meta = ctx.request_context.meta
    value = (meta.model_extra or {}).get(IDENTITY_KEY) if meta is not None else None
    if not isinstance(value, dict):
        raise ValueError("工具调用缺少调用身份")
    clean = {}
    for key in IDENTITY_FIELDS:
        item = value.get(key)
        if not isinstance(item, str) or not item.strip() or len(item) > 512:
            raise ValueError(f"工具调用身份字段无效: {key}")
        clean[key] = item
    return clean


def result(data: Dict[str, Any], meta: Optional[Dict[str, Any]] = None) -> CallToolResult:
    """content 给模型读，structuredContent 给程序用，_meta 放不需要模型看到的诊断信息。"""
    return CallToolResult(content=[TextContent(type="text", text=json.dumps(data, ensure_ascii=False))],
                          structuredContent=data, _meta=meta)
