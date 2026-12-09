"""业务 MCP Server：客户、订单、商品、退货与人工交接，数据在 server 自己持有的 SQLite 中。

工具的参数 Schema 由函数签名生成，读写属性用标准 annotations 声明。
server 只根据 _meta 中的用户身份做数据归属校验，不知道调用它的是哪个 Agent，也看不到对话内容。
"""
import asyncio
import logging
import uuid
from typing import Annotated, Any, Dict, Literal, Optional

from mcp.server.fastmcp import Context, FastMCP
from mcp.types import CallToolResult, ToolAnnotations
from pydantic import Field

from mcp_servers.common import identity, result
from tooling.business_store import BusinessStore

logger = logging.getLogger("echomind.mcp.business")

ID = Annotated[str, Field(min_length=1, max_length=80, pattern=r"^[A-Z0-9][A-Z0-9-]*$")]
TEXT = Annotated[str, Field(min_length=1, max_length=500, pattern=r"\S")]
READ = ToolAnnotations(readOnlyHint=True, openWorldHint=False)
# 写操作都有去重：重复调用返回同一条记录，所以标为幂等；不会删除已有数据。
WRITE = ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=True, openWorldHint=False)


def build_server(store: BusinessStore) -> FastMCP:
    server = FastMCP("echomind-business", log_level="WARNING")

    async def run(name: str, arguments: Dict[str, Any], ctx: Context) -> CallToolResult:
        caller = {**identity(ctx), "call_id": uuid.uuid4().hex}
        try:
            data = await store.call(name, arguments, caller)
        except ValueError:
            raise  # 业务规则拒绝，原因直接返回给模型
        except Exception:
            logger.exception("工具执行失败 tool=%s request_id=%s", name, caller["request_id"])
            raise RuntimeError("工具服务执行失败") from None
        return result(data, {"echomind/database": data.pop("database")})

    @server.tool(annotations=READ)
    async def customer_lookup(ctx: Context) -> CallToolResult:
        """定位当前聊天用户关联的业务客户资料；身份由后端提供，不能查询其他用户。"""
        return await run("customer_lookup", {}, ctx)

    @server.tool(annotations=READ)
    async def order_list(ctx: Context) -> CallToolResult:
        """查询当前用户的订单列表、商品明细、实付单价（分）和剩余可退数量。"""
        return await run("order_list", {}, ctx)

    @server.tool(annotations=READ)
    async def order_get(order_id: ID, ctx: Context) -> CallToolResult:
        """查询当前用户某个订单的实际状态和商品明细。"""
        return await run("order_get", {"order_id": order_id}, ctx)

    @server.tool(annotations=READ)
    async def product_get(product_id: ID, ctx: Context) -> CallToolResult:
        """根据商品编号查询商品介绍与标价（分）；退款金额以订单实付为准。"""
        return await run("product_get", {"product_id": product_id}, ctx)

    @server.tool(annotations=WRITE)
    async def return_prepare(order_id: ID, item_id: ID, reason: TEXT, ctx: Context,
                             quantity: Annotated[int, Field(ge=1, le=99)] = 1,
                             reason_code: Literal["unwanted", "quality_issue", "other"] = "unwanted") -> CallToolResult:
        """准备一件订单明细的退货申请，校验归属、数量、已签收和购买后7天自助期限；写入待确认明细，尚未正式提交。必须完整原样展示返回的 display_text，等待用户下一轮明确确认后才能 return_submit。"""
        return await run("return_prepare", {"order_id": order_id, "item_id": item_id, "reason": reason,
                                            "quantity": quantity, "reason_code": reason_code}, ctx)

    @server.tool(annotations=WRITE)
    async def return_submit(preparation_id: ID, ctx: Context) -> CallToolResult:
        """正式提交已展示且由用户在下一轮确认的待退货明细。只接受 preparation_id，不能代用户确认。重复提交返回同一退货编号，不会重复写入。仅创建退货申请，不执行支付退款。"""
        return await run("return_submit", {"preparation_id": preparation_id}, ctx)

    @server.tool(annotations=READ)
    async def return_status(ctx: Context, order_id: Optional[ID] = None,
                            return_id: Optional[ID] = None) -> CallToolResult:
        """查询当前用户的退货申请、事件和当前聊天待确认明细；不传参数可找回待确认 preparation_id。支持按订单号或退货编号筛选；提交状态不等于款项到账。"""
        filters = {key: value for key, value in (("order_id", order_id), ("return_id", return_id)) if value}
        return await run("return_status", filters, ctx)

    @server.tool(annotations=WRITE)
    async def handoff_create(reason: TEXT, summary: Annotated[str, Field(min_length=1, max_length=2000, pattern=r"\S")],
                             ctx: Context, order_id: Optional[ID] = None) -> CallToolResult:
        """将交接原因和处理摘要真实写入 SQLite。同一用户同一聊天同一订单重复调用返回同一条记录。只记录交接申请，未连接人工客服；摘要是客服整理的信息，不代表工具核实的事实。仅在用户明确要求人工或同意转人工后调用。"""
        arguments = {"reason": reason, "summary": summary, **({"order_id": order_id} if order_id else {})}
        return await run("handoff_create", arguments, ctx)

    @server.tool(annotations=READ)
    async def handoff_status(ctx: Context) -> CallToolResult:
        """查询当前用户当前聊天已记录的人工交接申请；recorded 不表示已接通人工。"""
        return await run("handoff_status", {}, ctx)

    @server.tool(annotations=READ)
    async def stats(ctx: Context) -> CallToolResult:
        """管理接口使用：查询业务库路径、演示数据来源和业务表数量。"""
        return await run("business_stats", {}, ctx)

    return server


async def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s mcp-business %(levelname)s %(message)s")
    await build_server(BusinessStore()).run_stdio_async()


if __name__ == "__main__":
    asyncio.run(main())
