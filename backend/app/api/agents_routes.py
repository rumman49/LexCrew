"""HTTP API for the multi-agent system and the Agent Control Center."""
import asyncio
import hmac
import json
import logging
import os
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ValidationError

from app.agents import connectors, events, registry, review, runner
from app.agents.llm import RunContext, call_agent, gpu_status, list_ollama_models, validate_configuration
from app.agents.orchestrator import finalize_review, run_multi_agent
from app.agents.schemas import ConnectorConfig
from app.agents.store import read_logs

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/agents")


def is_admin(request: Request) -> bool:
    token = os.environ.get("AGENT_ADMIN_TOKEN", "")
    if token:
        return hmac.compare_digest(request.headers.get("x-admin-token", ""), token)
    return (request.client.host if request.client else "") in ("127.0.0.1", "::1", "localhost", "testclient")


def require_admin(request: Request) -> None:
    """Admin endpoints: X-Admin-Token must match AGENT_ADMIN_TOKEN when it is set; otherwise only loopback callers."""
    if not is_admin(request):
        raise HTTPException(status_code=403, detail="Admin token required (X-Admin-Token)." if os.environ.get("AGENT_ADMIN_TOKEN")
                            else "Admin endpoints are limited to localhost unless AGENT_ADMIN_TOKEN is set.")


admin = [Depends(require_admin)]


class AskAgentsRequest(BaseModel):
    query: Optional[str] = None
    question: Optional[str] = None
    languages: Optional[List[str]] = None
    explain: Optional[bool] = None
    use_external: bool = False
    style: Optional[str] = None          # short | detailed | long | simple | structured (None: legacy bullet list)
    scribe: bool = False                 # let the Scribe agent write and stream the answer body
    request_id: Optional[str] = None     # idempotency key: a retried POST returns the same run
    client_id: Optional[str] = None      # the browser's own random id: its runs are listed back to it (GET /runs)


@router.post("/ask")
def ask_multi_agent(req: AskAgentsRequest):
    q = (req.query or req.question or "").strip()
    if not q:
        raise HTTPException(status_code=400, detail="Query string cannot be empty.")
    try:
        return run_multi_agent(q, languages=req.languages, use_external=req.use_external, explain=req.explain)
    except Exception:
        logger.exception("Multi-agent pipeline failed")
        raise HTTPException(status_code=500, detail="The question could not be processed. See server logs.")


@router.get("/roster")
def get_roster():
    """Read-only roster for the 3D room: each real agent's id, name, role, kind and the model it uses. No prompts or
    settings are exposed (those stay behind the admin endpoints)."""
    out = []
    for a in registry.list_agents():
        model = registry.resolve_model(a.id)[1] if a.kind in ("llm", "hybrid") else ""
        out.append({"id": a.id, "name": a.name, "role": a.role, "kind": a.kind, "enabled": a.enabled, "model": model})
    return out


# ---- live runs (Agents 3D control room) ---------------------------------------------------------------------------

@router.post("/runs")
def start_run(req: AskAgentsRequest):
    """Starts a run in the background and returns its id immediately; subscribe to /runs/{id}/events."""
    q = (req.query or req.question or "").strip()
    if not q:
        raise HTTPException(status_code=400, detail="Query string cannot be empty.")
    run_id, created = runner.submit_ex(q, languages=req.languages, explain=req.explain, use_external=req.use_external,
                                       style=req.style, scribe=req.scribe, request_id=req.request_id,
                                       owner=events.owner_key(req.client_id))
    return {"run_id": run_id, "created": created}


@router.get("/runs")
def list_runs(request: Request, limit: int = 30, kind: str = "production"):
    """Run history. Production runs by default; benchmark/test runs only with kind=benchmark|test|all. The full list shows
    other people's questions, so it is limited to localhost unless AGENT_ADMIN_TOKEN is set and sent. Any other browser
    (a visitor through a tunnel) gets only the production runs it started itself, named by its X-Client-Id; a run's own
    id stays sufficient to open that run."""
    limit = min(max(limit, 1), 100)
    if is_admin(request):
        return events.list_runs(limit, None if kind == "all" else kind)
    owner = events.owner_key(request.headers.get("x-client-id", "").strip()[:128])
    if not owner:
        require_admin(request)
    return events.list_runs(limit, "production", owner=owner, strict=True)


@router.post("/runs/{run_id}/cancel")
def cancel_run(run_id: str, request: Request):
    """Stops a running run at its next checkpoint. The run ends as `cancelled` and its events stay in the history."""
    require_admin(request)
    if not events.get_run(run_id):
        raise HTTPException(status_code=404, detail="Unknown run")
    return {"run_id": run_id, "cancelling": runner.cancel(run_id)}


@router.get("/cache/stats")
def cache_stats(request: Request):
    require_admin(request)
    from app.agents import answer_cache
    return answer_cache.get_stats()


@router.get("/runs/{run_id}")
def get_run(run_id: str, after: int = 0):
    """Snapshot: run summary plus every event after `after` (used to fill gaps after a dropped connection)."""
    run = events.get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Unknown run")
    return {**run.summary(), "events": events.events_after(run_id, max(after, 0)), "result": runner.get_result(run_id)}


def _sse(event: str, data: Any, seq: Optional[int] = None) -> str:
    head = f"id: {seq}\n" if seq is not None else ""
    return f"{head}event: {event}\ndata: {json.dumps(data, ensure_ascii=False, default=str)}\n\n"


@router.get("/runs/{run_id}/events")
async def stream_run(run_id: str, request: Request, after: int = 0):
    """Server-Sent Events. Resumes after `Last-Event-ID` (sent by EventSource on reconnect) or `?after=`; a finished
    run replays its whole history and then ends. A run held for human review stays open until it is decided."""
    run = events.get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Unknown run")
    last = request.headers.get("last-event-id", "")
    seq = int(last) if last.isdigit() else max(after, 0)

    async def gen():
        nonlocal seq
        yield "retry: 2000\n\n"
        synced, quiet = False, 0.0
        while True:
            if await request.is_disconnected():
                return
            finished = run.finished
            new = events.events_after(run_id, seq)
            for ev in new:
                seq = ev["seq"]
                yield _sse("agent", ev, seq)
            if not synced:                         # everything before this marker is history, after it is live
                synced = True
                yield _sse("sync", {"last_seq": seq, **run.summary()})
            if finished and not new:
                yield _sse("end", run.summary())
                return
            quiet = 0.0 if new else quiet + 0.2
            if quiet >= 15:
                quiet = 0.0
                yield ": keep-alive\n\n"
            await asyncio.sleep(0.2)

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "Connection": "keep-alive"})


# ---- registry & settings ------------------------------------------------------------------------------------------

@router.get("", dependencies=admin)
def get_registry():
    return {"settings": registry.global_settings().model_dump(),
            "agents": [a.model_dump() for a in registry.list_agents()],
            "models_in_use": registry.models_in_use()}


@router.put("/settings", dependencies=admin)
def put_settings(patch: Dict[str, Any]):
    try:
        return registry.update_global(patch).model_dump()
    except (ValueError, ValidationError) as e:
        raise HTTPException(status_code=422, detail=str(e))


@router.get("/models", dependencies=admin)
def get_models():
    return list_ollama_models()


@router.get("/validate", dependencies=admin)
def get_validation():
    return validate_configuration()


@router.get("/gpu", dependencies=admin)
def get_gpu():
    return gpu_status()


@router.put("/registry/{agent_id}", dependencies=admin)
def put_agent(agent_id: str, patch: Dict[str, Any]):
    try:
        return registry.update_agent(agent_id, patch).model_dump()
    except KeyError:
        raise HTTPException(status_code=404, detail="Unknown agent")
    except (ValueError, ValidationError) as e:
        raise HTTPException(status_code=422, detail=str(e))


@router.get("/registry/{agent_id}/history", dependencies=admin)
def get_history(agent_id: str):
    return registry.prompt_history(agent_id)


@router.post("/registry/{agent_id}/restore", dependencies=admin)
def restore(agent_id: str, body: Dict[str, int]):
    try:
        return registry.restore_prompt(agent_id, int(body.get("version", 0))).model_dump()
    except KeyError:
        raise HTTPException(status_code=404, detail="Unknown agent or version")


@router.post("/registry/{agent_id}/test", dependencies=admin)
def test_agent(agent_id: str, body: Dict[str, str]):
    """Runs one agent in isolation. LLM agents get the text as user message and must satisfy their output schema."""
    from app.agents import schemas as S
    text = (body.get("input") or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="input is required")
    try:
        a = registry.get_agent(agent_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="Unknown agent")
    ctx = RunContext()
    if a.kind == "llm" or agent_id == "supervisor":
        schema = {"supervisor": S.PlanOutput, "legal_analysis": S.AnalysisOutput, "opposing_counsel": S.OpposingOutput,
                  "explainer": S.ExplainerOutput}[agent_id]
        out, err = call_agent(ctx, agent_id, text, schema)
        return {"ok": out is not None, "output": out.model_dump() if out else None, "error": err,
                "model": ctx.models_used.get(agent_id), "ms": round(ctx.llm_ms)}
    if agent_id.endswith("_research"):
        from app.agents.research import research_one, supervisor_plan
        from app.api.routes import get_active_retriever
        plan = supervisor_plan(text, ctx, use_llm=False)
        docs = research_one(agent_id, get_active_retriever(), text, plan)
        return {"ok": True, "found": len(docs), "items": [{"title": d.metadata.get("act_name"),
                "type": d.metadata.get("document_type"), "snippet": d.page_content[:200]} for d in docs]}
    raise HTTPException(status_code=400, detail="This agent is deterministic and runs inside /api/agents/ask.")


# ---- connectors -------------------------------------------------------------------------------------------------

@router.get("/connectors", dependencies=admin)
def get_connectors():
    return {"available_internal_agents": sorted(connectors.INTERNAL_AGENTS),
            "connectors": [c.model_dump() for c in connectors.list_connectors()]}


@router.put("/connectors/{cid}", dependencies=admin)
def put_connector(cid: str, body: Dict[str, Any]):
    try:
        return connectors.save_connector(ConnectorConfig(**{**body, "id": cid})).model_dump()
    except (ValueError, ValidationError) as e:
        raise HTTPException(status_code=422, detail=str(e))


@router.delete("/connectors/{cid}", dependencies=admin)
def del_connector(cid: str):
    connectors.delete_connector(cid)
    return {"status": "deleted", "id": cid}


@router.post("/connectors/{cid}/health", dependencies=admin)
def connector_health(cid: str):
    try:
        return connectors.health_check(cid)
    except KeyError:
        raise HTTPException(status_code=404, detail="Unknown connector")


@router.post("/connectors/{cid}/test", dependencies=admin)
def connector_test(cid: str, body: Dict[str, Any]):
    try:
        return connectors.call_connector(connectors.get_connector(cid), body)
    except KeyError:
        raise HTTPException(status_code=404, detail="Unknown connector")


# ---- logs and human review ----------------------------------------------------------------------------------------

@router.get("/logs", dependencies=admin)
def get_logs(limit: int = 100, agent: str = "", run_id: str = ""):
    return read_logs(min(limit, 500), agent, run_id)


@router.get("/reviews", dependencies=admin)
def get_reviews(status: Optional[str] = None):
    return [t.model_dump() for t in review.list_reviews(status)]


class DecisionBody(BaseModel):
    reviewer: str
    decision: str
    notes: str = ""
    edited_answer: str = ""


@router.post("/reviews/{rid}/decision", dependencies=admin)
def review_decision(rid: str, body: DecisionBody):
    try:
        review.decide(rid, body.reviewer, body.decision, body.notes, body.edited_answer)
        return finalize_review(rid)
    except KeyError:
        raise HTTPException(status_code=404, detail="Unknown review")
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))


@router.get("/benchmarks", dependencies=admin)
def get_benchmarks():
    """Answer-level benchmark summaries written by benchmark/answer_bench.py (newest first)."""
    import json
    from pathlib import Path
    out = []
    for f in sorted((Path(__file__).resolve().parents[3] / "benchmark" / "results").glob("answer_bench_*.json"), reverse=True)[:6]:
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
            out.append({"name": f.stem, "finished": d.get("finished", ""), "summary": d.get("summary_text", "")})
        except Exception:
            continue
    return out
