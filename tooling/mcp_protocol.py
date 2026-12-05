"""stdio 两端共用的工具合同和调用上下文。"""
import hmac
import json
from dataclasses import dataclass

from jsonschema import Draft202012Validator


@dataclass(frozen=True)
class ToolPolicy:
    description: str
    schema: dict
    scopes: tuple[str, ...]
    timeout: float = 30
    cache_ttl: float = 0
    invalidates_cache_for: tuple[str, ...] = ()
    write: bool = False    # 有副作用：同一轮内串行执行
    review: bool = False   # 执行前必须经过 Reviewer 审核


# scope 即 Agent 角色名；MCP 服务端按 scope 拒绝越权调用，子 Agent 的只读边界不依赖 prompt。
CONCIERGE = ("concierge",)
LOOKUP = ("investigator", "reviewer")
PROCESS_STATUS = ("concierge", "investigator", "reviewer")
KNOWLEDGE = ("researcher", "reviewer")
ADMIN = ("admin",)


def _business_tool(description, properties=None, required=(), *, scopes, write=False, review=False):
    return ToolPolicy(description,
        {"type": "object", "properties": properties or {}, "required": list(required), "additionalProperties": False},
        scopes, timeout=15, write=write, review=review)


_ID = {"type": "string", "minLength": 1, "maxLength": 80, "pattern": "^[A-Z0-9][A-Z0-9-]*$"}
_TEXT = {"type": "string", "minLength": 1, "maxLength": 500, "pattern": r"\S"}

CATALOG = {
    "knowledge_search": ToolPolicy(
        "搜索平台知识库，核实政策、业务规则和办理要求。返回文档标题、正文和相关度；不能查询用户订单或执行退款。",
        {"type": "object", "properties": {
            "query": {"type": "string", "minLength": 1, "maxLength": 2000, "pattern": r"\S"},
            "top_k": {"type": "integer", "minimum": 1, "maximum": 8, "default": 5},
        }, "required": ["query"], "additionalProperties": False},
        KNOWLEDGE + ADMIN, timeout=90, cache_ttl=300,
    ),
    "knowledge_add": ToolPolicy(
        "知识管理接口使用：向知识库导入文档。",
        {"type": "object", "properties": {"documents": {
            "type": "array", "minItems": 1, "maxItems": 100,
            "items": {"type": "object", "properties": {
                "title": {"type": "string", "maxLength": 500},
                "content": {"type": "string", "minLength": 1, "maxLength": 50000},
            }, "required": ["title", "content"], "additionalProperties": False},
        }}, "required": ["documents"], "additionalProperties": False},
        ADMIN, timeout=60, invalidates_cache_for=("knowledge_search",),
    ),
    "knowledge_stats": ToolPolicy(
        "知识管理接口使用：读取知识库文档片段数量。",
        {"type": "object", "properties": {}, "additionalProperties": False}, ADMIN,
    ),
    "customer_lookup": _business_tool("定位当前聊天用户关联的业务客户资料；身份由后端提供，不能查询其他用户。", scopes=LOOKUP),
    "order_list": _business_tool("查询当前用户的订单列表、商品明细、实付单价（分）和剩余可退数量。", scopes=LOOKUP),
    "order_get": _business_tool("查询当前用户某个订单的实际状态和商品明细。", {"order_id": _ID}, ("order_id",), scopes=LOOKUP),
    "product_get": _business_tool("根据商品编号查询商品介绍与标价（分）；退款金额以订单实付为准。", {"product_id": _ID}, ("product_id",),
                                  scopes=LOOKUP),
    "return_prepare": _business_tool(
        "准备一件订单明细的退货申请，校验归属、数量、已签收和购买后7天自助期限；写入待确认明细，尚未正式提交。"
        "必须完整原样展示返回的 display_text，等待用户下一轮明确确认后才能 return_submit。",
        {"order_id": _ID, "item_id": _ID, "quantity": {"type": "integer", "minimum": 1, "maximum": 99, "default": 1},
         "reason": _TEXT, "reason_code": {"type": "string", "enum": ["unwanted", "quality_issue", "other"], "default": "unwanted"}},
        ("order_id", "item_id", "reason"), scopes=CONCIERGE, write=True, review=True),
    "return_submit": _business_tool(
        "正式提交已展示且由用户在下一轮确认的待退货明细。只接受 preparation_id，不能代用户确认。"
        "服务端检查用户原话与上一轮明细；重复提交返回同一退货编号，不会重复写入。仅创建退货申请，不执行支付退款。",
        {"preparation_id": _ID}, ("preparation_id",), scopes=CONCIERGE, write=True, review=True),
    "return_status": _business_tool(
        "查询当前用户的退货申请、事件和当前聊天待确认明细；不传参数可找回待确认 preparation_id。"
        "支持按订单号或退货编号筛选；提交状态不等于款项到账。", {"order_id": _ID, "return_id": _ID},
        scopes=PROCESS_STATUS),
    "handoff_create": _business_tool(
        "将交接原因和处理摘要真实写入 SQLite。同一用户同一聊天同一订单重复调用返回同一条记录。"
        "只记录交接申请，未连接人工客服；摘要是客服整理的信息，不代表工具核实的事实。"
        "仅在用户明确要求人工或同意转人工后调用。",
        {"reason": _TEXT, "summary": {"type": "string", "minLength": 1, "maxLength": 2000, "pattern": r"\S"}, "order_id": _ID},
        ("reason", "summary"), scopes=CONCIERGE, write=True, review=True),
    "handoff_status": _business_tool("查询当前用户当前聊天已记录的人工交接申请；recorded 不表示已接通人工。", scopes=PROCESS_STATUS),
    "business_stats": _business_tool("管理接口使用：查询业务库路径、演示数据来源和业务表数量。", scopes=ADMIN),
}


def validate_arguments(schema, arguments):
    try:
        Draft202012Validator(schema).validate(arguments)
        json.dumps(arguments, allow_nan=False)
    except (ValueError, TypeError) as ex:
        raise ValueError("工具参数不是合法 JSON") from ex


def parse_meta(meta, expected_token):
    data = meta if isinstance(meta, dict) else meta.model_dump() if meta is not None else {}
    context = data.get("echomind", {})
    token = context.get("session_token") if isinstance(context, dict) else None
    if not isinstance(token, str) or not hmac.compare_digest(token, expected_token):
        raise PermissionError("工具调用缺少有效的进程会话凭据")
    clean = {}
    for key in ("user_id", "conv_id", "request_id", "agent_type", "call_id"):
        value = context.get(key)
        if not isinstance(value, str) or not value.strip() or len(value) > 512:
            raise ValueError(f"工具调用上下文字段无效: {key}")
        clean[key] = value
    tool_use_id = context.get("tool_use_id", "")
    if not isinstance(tool_use_id, str) or len(tool_use_id) > 512:
        raise ValueError("工具调用编号无效")
    for key, maximum in (("user_message", 20000), ("previous_reply", 32000)):
        value = context.get(key, "")
        if not isinstance(value, str) or len(value) > maximum:
            raise ValueError(f"工具调用上下文字段无效: {key}")
        clean[key] = value
    return {**clean, "tool_use_id": tool_use_id}
