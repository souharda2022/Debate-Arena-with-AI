"""FastAPI routes — REST + WebSocket for live debate streaming."""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse

from debate_arena.config import load_config
from debate_arena.engine.debate import DebateOrchestrator
from debate_arena.models import DebateRequest, WSEvent
from debate_arena.storage.db import DebateStore

logger = logging.getLogger(__name__)
router = APIRouter()

# Active WebSocket connections
_ws_clients: set[WebSocket] = set()
# Currently running debate task (only one at a time for resource sanity)
_active_debate: asyncio.Task | None = None


def _get_store() -> DebateStore:
    cfg = load_config()
    return DebateStore(cfg.storage.db_path)


async def _broadcast(event: WSEvent):
    """Send event to all connected WebSocket clients."""
    global _ws_clients
    payload = json.dumps({"event": event.event, "data": event.data})
    dead = set()
    for ws in _ws_clients:
        try:
            await ws.send_text(payload)
        except Exception:
            dead.add(ws)
    _ws_clients -= dead


# ── REST Endpoints ────────────────────────────────────────────────────

@router.post("/api/debates")
async def start_debate(request: DebateRequest):
    global _active_debate
    if _active_debate and not _active_debate.done():
        return JSONResponse(
            {"error": "A debate is already running. Wait for it to complete."},
            status_code=409,
        )

    cfg = load_config()
    store = _get_store()
    await store.init()

    async def run_debate():
        try:
            orchestrator = DebateOrchestrator(cfg)
            result = await orchestrator.run(request, on_event=_broadcast)
            await store.save(result)
            return result
        except Exception as e:
            import traceback
            traceback.print_exc()
            raise

    _active_debate = asyncio.create_task(run_debate())
    return {"status": "started", "topic": request.topic}


@router.get("/api/debates")
async def list_debates():
    store = _get_store()
    await store.init()
    return await store.list_all()


@router.get("/api/debates/{debate_id}")
async def get_debate(debate_id: str):
    store = _get_store()
    await store.init()
    result = await store.get(debate_id)
    if not result:
        return JSONResponse({"error": "Not found"}, status_code=404)
    return result.model_dump()


@router.get("/api/config")
async def get_config():
    cfg = load_config()
    return {
        "judge": cfg.models.judge,
        "debaters": [{"name": d.name, "persona": d.persona} for d in cfg.models.debaters],
        "max_rounds": cfg.debate.max_rounds,
    }


@router.get("/api/health")
async def health():
    import httpx
    cfg = load_config()
    try:
        async with httpx.AsyncClient(timeout=5) as client:
            resp = await client.get(f"{cfg.ollama.base_url}/api/tags")
            models = resp.json().get("models", [])
            return {"status": "ok", "ollama": "connected", "models": len(models)}
    except Exception as e:
        return {"status": "degraded", "ollama": "unreachable", "error": str(e)}


# ── WebSocket ─────────────────────────────────────────────────────────

@router.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()
    _ws_clients.add(ws)
    logger.info("WebSocket client connected (%d total)", len(_ws_clients))
    try:
        while True:
            # Keep alive; client can also send commands here
            data = await ws.receive_text()
            msg = json.loads(data)
            if msg.get("type") == "ping":
                await ws.send_text(json.dumps({"event": "pong", "data": {}}))
    except WebSocketDisconnect:
        pass
    finally:
        _ws_clients.discard(ws)
        logger.info("WebSocket client disconnected (%d remaining)", len(_ws_clients))
