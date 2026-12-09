"""
EchoMind 智能客服系统 — FastAPI 入口

启动时打印小熊饼干图案。
所有核心组件在 lifespan 中初始化，通过环境变量配置。
"""
import asyncio
import json
import logging
import os
import pathlib
import sys
import uuid
from contextlib import AsyncExitStack, asynccontextmanager
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional


_ROOT = str(pathlib.Path(__file__).parent.parent.resolve())
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Response, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse

from agents import events
from core.llm_utils import get_max_tokens
from agents.chat_workflow import ChatWorkflow, WorkflowConflict, WorkflowExecutionError
from api.evaluation import router as evaluation_router

load_dotenv()

logging.basicConfig(
    level=getattr(logging, os.getenv("LOG_LEVEL", "INFO")),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

BANNER = r"""
    ʕ•ᴥ•ʔ  ʕ•ᴥ•ʔ  ʕ•ᴥ•ʔ
   ╔══════════════════════╗
   ║   EchoMind  v2.0     ║
   ║   智能客服 AI 系统    ║
   ╚══════════════════════╝
    ʕ•ᴥ•ʔ  ʕ•ᴥ•ʔ  ʕ•ᴥ•ʔ
"""

# ── 全局组件（lifespan 中初始化）─────────────────────────────────────────────
_runtime      = None
_memory       = None
_tool_manager = None
_monitor      = None
_skill_manager = None
_workflow = None

def _anthropic_cfg() -> Dict[str, Any]:
    key = os.getenv("ANTHROPIC_API_KEY", "")
    if not key:
        raise RuntimeError("未设置 ANTHROPIC_API_KEY")
    get_max_tokens()  # 启动时校验，避免配置错误被后续各阶段降级掩盖。
    cfg: Dict[str, Any] = {
        "api_key":  key,
        "model":    os.getenv("ANTHROPIC_MODEL", "claude-3-5-sonnet-20241022").strip(),
    }
    base_url = os.getenv("ANTHROPIC_BASE_URL", "").strip()
    if base_url:
        cfg["base_url"] = base_url
    return cfg


def _admin_identity(source):
    """管理接口直接调用 MCP 工具时使用的身份；这些工具不在任何 Agent 的权限里。"""
    return {"user_id": "system", "conv_id": source, "request_id": uuid.uuid4().hex}


def _mcp_servers(cfg):
    from tooling.mcp_host import load_config

    path = os.getenv("ECHOMIND_MCP_CONFIG") or str(pathlib.Path(_ROOT) / "config" / "mcp.json")
    return load_config(path, {**os.environ, "PYTHON": sys.executable, "ANTHROPIC_API_KEY": cfg["api_key"],
                              "ANTHROPIC_MODEL": cfg["model"], "ANTHROPIC_BASE_URL": cfg.get("base_url", "")})


async def _create_tool_manager(cfg):
    from tooling.mcp_host import MCPHost
    from tooling.tool_manager import ToolManager

    manager = ToolManager(MCPHost(_mcp_servers(cfg)))
    try:
        await manager.start()
        stats = await manager.call("mcp__knowledge__stats", {}, _admin_identity("startup"), use_cache=False)
        if not stats.success:
            raise RuntimeError(f"MCP 知识服务未就绪: {stats.error}")
        business = await manager.call("mcp__business__stats", {}, _admin_identity("startup"), use_cache=False)
        if not business.success:
            raise RuntimeError(f"MCP 业务库未就绪: {business.error}")
        logger.info("MCP 业务库: %s，订单: %s", business.data["path"], business.data["counts"]["orders"])
        logger.info("MCP 已连接: %s，知识片段: %s", ", ".join(manager.host.status()["servers"]),
                    stats.data["total_chunks"])
        return manager
    except BaseException:
        await manager.close()
        raise


async def _admin_tool_call(name, params):
    if _tool_manager is None:
        raise HTTPException(503, "工具服务未初始化")
    result = await _tool_manager.call(name, params, _admin_identity("knowledge-api"), use_cache=False)
    if not result.success:
        raise HTTPException(503, result.error or "工具服务调用失败")
    return result.data


def _create_skills():
    from core.skill_loader import SkillManager

    skills = SkillManager(os.getenv("ECHOMIND_SKILLS_DIR", str(pathlib.Path(_ROOT) / "skills")))
    skills.load()
    return skills


def _create_runtime(cfg, tool_manager, skills):
    from anthropic import AsyncAnthropic
    from agents.hooks import confirm_return_submit
    from agents.permissions import ECHOMIND_PERMISSIONS
    from agents.roles import DEMO_POLICY
    from agents.runtime import AgentRuntime

    client = AsyncAnthropic(**{k: v for k, v in cfg.items() if k != "model"})
    return AgentRuntime(client, cfg["model"], tool_manager, permissions=ECHOMIND_PERMISSIONS, policy=DEMO_POLICY,
                        skills=skills, hooks=[confirm_return_submit(tool_manager)],
                        turn_llm_budget=int(os.getenv("ECHOMIND_TURN_LLM_BUDGET", "24")),
                        clock=lambda: datetime.now(timezone.utc))


def _create_memory(cfg, *, redis_url, chroma_host, chroma_path):
    from memory.conversation_memory import MemoryManager

    return MemoryManager(
        redis_url=redis_url, chroma_host=chroma_host, chroma_port=int(os.getenv("CHROMA_PORT", "8000")),
        chroma_path=chroma_path,
        cross_conv_history=os.getenv("MEMORY_CROSS_CONV_HISTORY", "true").lower() == "true",
        api_key=cfg["api_key"], base_url=cfg.get("base_url"), model=cfg["model"],
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _runtime, _memory, _tool_manager, _monitor, _skill_manager, _workflow

    print(BANNER, flush=True)
    from monitor.performance_monitor import PerformanceMonitor

    cfg = _anthropic_cfg()
    logger.info(f"模型: {cfg['model']}  base_url: {cfg.get('base_url', '(官方)')}")
    logger.info(f"模型统一输出上限: {get_max_tokens()} tokens")
    _skill_manager = _create_skills()
    _memory = _create_memory(cfg, redis_url=os.getenv("REDIS_URL", "redis://redis:6379/0"),
                             chroma_host=os.getenv("CHROMA_HOST", "chromadb"),
                             chroma_path=os.getenv("CHROMA_PERSIST_DIRECTORY", "/app/data/chroma"))

    async with AsyncExitStack() as resources:
        resources.push_async_callback(_memory.close)
        _tool_manager = await _create_tool_manager(cfg)
        resources.push_async_callback(_tool_manager.close)
        _runtime = _create_runtime(cfg, _tool_manager, _skill_manager)
        resources.push_async_callback(_runtime.client.close)

        prom_port = int(os.getenv("PROMETHEUS_PORT", "0")) or None
        _monitor = PerformanceMonitor(
            runtime=_runtime,
            tool_manager=_tool_manager,
            interval_s=float(os.getenv("MONITOR_INTERVAL", "10")),
            webhook_url=os.getenv("ALERT_WEBHOOK_URL") or None,
            prometheus_port=prom_port,
        )
        resources.push_async_callback(_monitor.stop)
        await _monitor.start()

        _workflow = ChatWorkflow(_memory, _runtime)
        resources.push_async_callback(_workflow.close)
        await _workflow.start()
        logger.info("LangGraph checkpoint: %s", _workflow.path)
        logger.info("EchoMind 已就绪")
        yield
    _workflow = None
    logger.info("EchoMind 已关闭")


# ── FastAPI ───────────────────────────────────────────────────────────────────
app = FastAPI(
    title="EchoMind 智能客服",
    version="2.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    description="[打开 τ 零售评测页面](/eval)",
)
app.include_router(evaluation_router)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── 请求/响应模型 ─────────────────────────────────────────────────────────────
class ChatRequest(BaseModel):
    message:     str
    user_id:     str = "anonymous"
    conv_id:     Optional[str] = None
    client_request_id: Optional[str] = Field(default=None, min_length=1, max_length=128, pattern=r"^[A-Za-z0-9_.-]+$")


class WorkflowResumeRequest(BaseModel):
    user_id: str = "anonymous"
    conv_id: str
    request_id: Optional[str] = Field(default=None, min_length=1, max_length=128, pattern=r"^[A-Za-z0-9_.-]+$")


class ChatResponse(BaseModel):
    conv_id:     str
    response:    str
    success:     bool                     # 前台 Agent 是否正常完成；失败时 response 为致歉文案
    escalated:   bool                     # 本轮是否成功记录人工交接
    latency_ms:  float
    agent_runs:  List[Dict[str, Any]]     # 本轮每个 Agent 的执行（含委派的子 Agent 和审核）
    tool_traces: List[Dict[str, Any]]     # 所有 Agent 的 MCP 工具调用记录
    usage:       Dict[str, int]
    problem_record: Dict[str, Any]
    problem_record_error: str
    workflow:    Dict[str, Any]


# ── 路由 ──────────────────────────────────────────────────────────────────────
@app.get("/health")
async def health():
    if _runtime is None:
        raise HTTPException(503, "服务未就绪")
    status = await _tool_manager.host.check_status()
    if not status["connected"]:
        raise HTTPException(503, "MCP 工具服务不可用")
    return {"status": "ok", "agents": _runtime.get_stats(), "mcp": status}


@app.get("/skills", tags=["Skills"])
async def skills_summary():
    """查看当前已加载的 Skills，便于确认热加载结果和排查解析错误。"""
    if _skill_manager is None:
        raise HTTPException(503, "Skills 未初始化")
    return _skill_manager.summary()


@app.post("/skills/reload", tags=["Skills"])
async def reload_skills():
    """运行时重新扫描 Skill 目录，不需要重启服务。"""
    if _skill_manager is None:
        raise HTTPException(503, "Skills 未初始化")
    _skill_manager.load()
    return _skill_manager.summary()


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    """LangGraph 持久化执行；用同一 client_request_id 重试可恢复或返回已完成结果。"""
    if _workflow is None:
        raise HTTPException(503, "服务未就绪")
    return await _workflow_response(_workflow.handle_turn(
        req.message, req.user_id, _conv_id(req), req.client_request_id,
    ))


_stream_turns: set = set()


@app.post("/chat/stream")
async def chat_stream(req: ChatRequest):
    """与 /chat 相同的一轮对话，以 SSE 推送过程事件。

    事件：start、stage、agent_start、agent_end、tool_start、tool_end、hook、review、
    delta（前台回复的文字增量）、reset（丢弃已显示的草稿），最后是 done（完整 ChatResponse）
    或 error（status + detail）。这一轮在独立任务里执行，客户端断开不会中断；
    用同一 client_request_id 重试会拿到已完成的结果。
    """
    if _workflow is None:
        raise HTTPException(503, "服务未就绪")
    conv_id = _conv_id(req)
    queue: asyncio.Queue = asyncio.Queue()

    async def turn():
        with events.capture(queue.put_nowait):
            try:
                result = ChatResponse(**await _workflow.handle_turn(
                    req.message, req.user_id, conv_id, req.client_request_id,
                ))
                queue.put_nowait({"type": "done", "response": result.model_dump()})
            except WorkflowConflict as ex:
                queue.put_nowait({"type": "error", "status": 409, "detail": str(ex)})
            except WorkflowExecutionError as ex:
                queue.put_nowait({"type": "error", "status": 503, "detail": str(ex)})
            except Exception:
                logger.exception("流式对话失败 conv_id=%s", conv_id)
                queue.put_nowait({"type": "error", "status": 500, "detail": "服务内部错误"})

    task = asyncio.create_task(turn())
    _stream_turns.add(task)
    task.add_done_callback(_stream_turns.discard)

    async def stream():
        yield {"event": "start", "data": json.dumps({"type": "start", "conv_id": conv_id})}
        while True:
            event = await queue.get()
            yield {"event": event["type"], "data": json.dumps(event, ensure_ascii=False)}
            if event["type"] in ("done", "error"):
                return

    return EventSourceResponse(stream())


def _conv_id(req: ChatRequest) -> str:
    return req.conv_id or (
        str(uuid.uuid5(uuid.NAMESPACE_URL, f"echomind:{req.user_id}:{req.client_request_id}"))
        if req.client_request_id else str(uuid.uuid4())
    )


async def _workflow_response(call):
    try:
        return ChatResponse(**await call)
    except WorkflowConflict as ex:
        raise HTTPException(409, str(ex)) from ex
    except WorkflowExecutionError as ex:
        raise HTTPException(503, str(ex)) from ex


@app.get("/workflow/status", tags=["Workflow"])
async def workflow_status(user_id: str, conv_id: str):
    if _workflow is None:
        raise HTTPException(503, "服务未就绪")
    return await _workflow.status(user_id, conv_id)


@app.post("/workflow/resume", response_model=ChatResponse, tags=["Workflow"])
async def workflow_resume(req: WorkflowResumeRequest):
    if _workflow is None:
        raise HTTPException(503, "服务未就绪")
    return await _workflow_response(_workflow.resume(req.user_id, req.conv_id, req.request_id))


@app.get("/memory/problems", tags=["Memory"])
async def problem_records(user_id: str, conv_id: str):
    """查看同一用户同一会话的问题处理记录，包含已切换的旧问题。"""
    if _memory is None:
        raise HTTPException(503, "服务未就绪")
    try:
        records = await asyncio.to_thread(_memory.problem_records.store.list, user_id, conv_id)
    except Exception:
        raise HTTPException(503, "问题处理记录暂时无法读取")
    return {"records": records}


@app.get("/monitor")
async def monitor_summary():
    """实时监控摘要：Agent 成功率、工具统计、告警、优化建议。"""
    if _monitor is None:
        raise HTTPException(503, "服务未就绪")
    return _monitor.summary()


@app.get("/metrics")
async def prometheus_metrics():
    """Prometheus 指标入口。"""
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


SEARCH_TOOL = "mcp__knowledge__search"


@app.post("/search")
async def search(query: str, top_k: int = 5):
    """
    演示混合检索：查询改写 → 向量与 BM25 召回 → RRF 融合 → 重排。
    此接口主动调用 MCP 工具 mcp__knowledge__search；聊天里由 researcher 选择同一工具。
    """
    if _tool_manager is None:
        raise HTTPException(503, "服务未就绪")
    params = {"query": query, "top_k": top_k}
    try:
        _tool_manager.validate(SEARCH_TOOL, params)
    except ValueError as ex:
        raise HTTPException(422, str(ex)) from ex
    result = await _tool_manager.call(SEARCH_TOOL, params, _admin_identity("search-api"), use_cache=False)
    if not result.success:
        raise HTTPException(503, result.error or "知识检索失败")
    search = result.meta.get("echomind/search", {})
    return {"query": query, "results": result.data["results"], "reranked": search.get("reranked", False),
            "retrievals": search.get("retrievals", []), "server": result.server, "call_id": result.call_id}


class DocInput(BaseModel):
    """单篇文档输入。"""
    title:   str
    content: str


class BatchDocInput(BaseModel):
    """批量文档导入请求体。"""
    documents: List[DocInput]


@app.post("/knowledge/add", tags=["知识库"])
async def add_knowledge(body: BatchDocInput):
    """
    批量导入文档到知识库。

    文档会自动切片（每片 500 字）并存入 ChromaDB，ChromaDB 内置 Embedding 模型自动向量化。

    示例请求体：
    ```json
    {
      "documents": [
        {"title": "退款政策", "content": "用户在购买后 7 天内可以申请无理由退款..."},
        {"title": "配送说明", "content": "标准配送 3-5 个工作日..."}
      ]
    }
    ```
    """
    data = await _admin_tool_call("mcp__knowledge__add_documents", {"documents": [d.model_dump() for d in body.documents]})
    return {"message": f"成功导入 {data['added_chunks']} 个文档片段", **data}


@app.post("/knowledge/upload", tags=["知识库"])
async def upload_knowledge(file: UploadFile = File(...)):
    """
    上传文件导入知识库。

    支持格式：
    - `.txt` / `.md`：整个文件作为一篇文档，文件名作为标题
    - `.json`：JSON 数组格式 `[{"title": "...", "content": "..."}, ...]`

    文件大小限制：10MB
    """
    content = await file.read()
    if len(content) > 10 * 1024 * 1024:
        raise HTTPException(413, "文件大小超过 10MB 限制")

    text = content.decode("utf-8", errors="ignore")
    filename = file.filename or "unknown"

    if filename.endswith(".json"):
        import json as _json
        try:
            docs = _json.loads(text)
            if not isinstance(docs, list):
                raise HTTPException(400, "JSON 文件应为数组格式: [{title, content}, ...]")
        except _json.JSONDecodeError as e:
            raise HTTPException(400, f"JSON 解析失败: {e}")
    else:
        # txt / md：整个文件作为一篇文档
        title = filename.rsplit(".", 1)[0] if "." in filename else filename
        docs = [{"title": title, "content": text}]

    data = await _admin_tool_call("mcp__knowledge__add_documents", {"documents": docs})
    return {
        "message": f"文件 {filename} 导入成功",
        **data,
    }


@app.get("/knowledge/stats", tags=["知识库"])
async def knowledge_stats():
    """查看知识库统计信息（文档片段总数）。"""
    return await _admin_tool_call("mcp__knowledge__stats", {})


@app.get("/business/stats", tags=["业务库"])
async def business_stats():
    """通过 MCP 查看业务 SQLite 路径、演示数据来源和表数量。"""
    return await _admin_tool_call("mcp__business__stats", {})


@app.get("/mcp/status", tags=["MCP"])
async def mcp_status():
    if _tool_manager is None:
        raise HTTPException(503, "工具服务未初始化")
    return await _tool_manager.host.check_status()


# ── 交互式 CLI ────────────────────────────────────────────────────────────────
async def _cli(user_id: str = "cli_user", conv_id: Optional[str] = None):
    print(BANNER)
    print("EchoMind CLI — 输入 quit 退出，/resume 恢复未完成请求\n")

    cfg = _anthropic_cfg()
    mem = _create_memory(cfg, redis_url=os.getenv("REDIS_URL", "redis://localhost:6379/0"),
                         chroma_host=os.getenv("CHROMA_HOST", "localhost"),
                         chroma_path=os.getenv("CHROMA_PERSIST_DIRECTORY", "/tmp/chroma"))

    async with AsyncExitStack() as resources:
        resources.push_async_callback(mem.close)
        tools = await _create_tool_manager(cfg)
        resources.push_async_callback(tools.close)
        runtime = _create_runtime(cfg, tools, _create_skills())
        resources.push_async_callback(runtime.client.close)
        conv_id = conv_id or str(uuid.uuid4())
        print(f"当前会话：{conv_id}（重启时可用 --conv-id 接续）")
        workflow = ChatWorkflow(mem, runtime)
        resources.push_async_callback(workflow.close)
        await workflow.start()
        while True:
            try:
                msg = (await asyncio.to_thread(input, "你: ")).strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not msg or msg.lower() in ("quit", "exit", "退出"):
                break
            try:
                result = await workflow.resume(user_id, conv_id) if msg == "/resume" else await workflow.handle_turn(msg, user_id, conv_id)
                agents = " → ".join(run["agent"] for run in result["agent_runs"])
                print(f"\nEchoMind [{agents}]: {result['response']}\n")
                if result["problem_record_error"]:
                    print(f"处理记录：{result['problem_record_error']}\n")
            except (WorkflowConflict, WorkflowExecutionError) as ex:
                print(f"处理提示：{ex}\n")
    print("再见 ʕ•ᴥ•ʔ")


if __name__ == "__main__":
    if "--cli" in sys.argv:
        import argparse
        parser = argparse.ArgumentParser()
        parser.add_argument("--cli", action="store_true")
        parser.add_argument("--user-id", default="cli_user")
        parser.add_argument("--conv-id")
        args = parser.parse_args()
        asyncio.run(_cli(args.user_id, args.conv_id))
    else:
        uvicorn.run(
            "api.main:app",
            host=os.getenv("API_HOST", "0.0.0.0"),
            port=int(os.getenv("API_PORT", "8000")),
            reload=os.getenv("APP_ENV") == "development",
        )
