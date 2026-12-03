"""Ollama access for the agents: one shared model by default, per-agent models optionally.

Every LLM agent call goes through `call_agent`, which resolves the model, enforces timeout/retry, validates the JSON
against the agent's Pydantic schema, counts the call and writes a (redacted) execution log entry.
"""
import json
import logging
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple, Type

import httpx
from pydantic import BaseModel, ValidationError

from app.agents import events, registry
from app.agents.store import log_event

logger = logging.getLogger(__name__)

class RunCancelled(Exception):
    """Raised at a checkpoint after events.request_cancel(run_id)."""


@dataclass
class RunContext:
    """Per-question state: counters, trace and an optional injected LLM (tests/benchmarks)."""
    run_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    llm_calls: int = 0
    llm_ms: float = 0.0
    trace: List[Dict[str, Any]] = field(default_factory=list)
    llm_fn: Optional[Callable[[str, str, str], str]] = None   # (agent_id, system, user) -> raw text
    models_used: Dict[str, str] = field(default_factory=dict)
    tokens: Dict[str, Dict[str, int]] = field(default_factory=dict)       # agent_id -> {prompt, completion} (Ollama counts)
    max_calls: int = 99                      # set by Nexus: total model calls this run may make
    deadline: Optional[float] = None         # epoch seconds after which optional model stages are skipped
    truncated: Dict[str, bool] = field(default_factory=dict)   # agent_id -> the last generation stopped at its token limit
    budgets: Dict[str, Dict[str, int]] = field(default_factory=dict)   # agent_id -> {max_tokens, num_ctx} actually used

    def can_call(self) -> bool:
        """Optional model stages (counter-argument, revision) check this first. The first analysis call is always allowed."""
        return self.llm_calls < self.max_calls and (self.deadline is None or time.time() < self.deadline)

    def cancelled(self) -> bool:
        return events.is_cancelled(self.run_id)

    def check_cancel(self) -> None:
        if self.cancelled():
            raise RunCancelled(self.run_id)

    def emit(self, agent: str, event_type: str, status: str, task: str = "", **kw) -> None:
        """Structured execution event for the live Agents view. Never raises into the pipeline."""
        try:
            if "model" not in kw:                     # only agents that really call an LLM report a model
                kw["model"] = None
                if registry.get_agent(agent).kind == "llm":
                    kw["model"] = self.models_used.get(agent) or (
                        "injected" if self.llm_fn else registry.resolve_model(agent)[1])
            if agent in self.tokens:
                kw.setdefault("tokens", dict(self.tokens[agent]))
            events.emit(self.run_id, agent, event_type, status, task, **kw)
        except Exception:                             # the run goes on, but a lost event must be visible in the server log
            logger.exception("agent event not recorded: run %s, agent %s, event %s (%s)", self.run_id, agent, event_type, status)

    def step(self, agent: str, status: str, ms: float = 0.0, **info) -> None:
        rec = {"agent": agent, "status": status, "ms": round(ms), **info}
        self.trace.append(rec)
        log_event({"run_id": self.run_id, "agent": agent, "status": status, "ms": round(ms), **info})


TOKEN_EVERY = 40
_THINK = re.compile(r"<think>.*?</think>", re.S | re.I)


def extract_json(text: str) -> Any:
    """Lenient parse: repairs trailing commas, surrounding prose and output cut off at the token limit."""
    from app.agents.jsonfix import parse_lenient
    return parse_lenient(_THINK.sub("", text or ""))


THINKING_FAMILY = re.compile(r"qwen3|deepseek-r1|gpt-oss|magistral", re.I)


def is_cloud_model(model: str) -> bool:
    """Ollama cloud models carry a `cloud` tag (e.g. `gpt-oss:120b-cloud`). Production runs local only."""
    return bool(re.search(r"(^|[:\-_])cloud$", (model or "").strip().lower()))


def _ollama_chat(agent_id: str, system: str, user: str, ctx: RunContext, max_tokens: Optional[int] = None,
                 num_ctx: Optional[int] = None) -> str:
    g = registry.global_settings()
    a = registry.get_agent(agent_id)
    base, model = registry.resolve_model(agent_id)
    ctx.models_used[agent_id] = model
    if is_cloud_model(model):
        raise PermissionError(f"cloud model '{model}' refused: Ollama cloud features are disabled (local models only)")
    body = {"model": model, "stream": True, "format": "json", "keep_alive": g.keep_alive,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "options": {"temperature": a.temperature, "num_predict": max_tokens or a.max_tokens, "num_ctx": num_ctx or g.num_ctx}}
    ctx.budgets[agent_id] = {"max_tokens": max_tokens or a.max_tokens, "num_ctx": num_ctx or g.num_ctx}
    if THINKING_FAMILY.search(model):
        body["think"] = False        # reasoning tokens would burn the context and the JSON budget
    # Streamed so the live view sees real generation progress: one model_token event per TOKEN_EVERY tokens received.
    parts, n, last = [], 0, {}
    with httpx.stream("POST", base.rstrip("/") + "/api/chat", json=body, timeout=g.timeout_s) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            ctx.check_cancel()
            if not line:
                continue
            j = json.loads(line)
            piece = (j.get("message") or {}).get("content") or ""
            if piece:
                parts.append(piece)
                n += 1
                if n % TOKEN_EVERY == 0:
                    ctx.emit(agent_id, "model_token", "working", "Generating", tokens_generated=n, model=model)
            if j.get("done"):
                last = j
    t = ctx.tokens.setdefault(agent_id, {"prompt": 0, "completion": 0})
    t["prompt"] += int(last.get("prompt_eval_count") or 0)
    t["completion"] += int(last.get("eval_count") or n)
    ctx.truncated[agent_id] = last.get("done_reason") == "length"
    return "".join(parts)


ANSWER_TOKEN_EVERY = 6          # pieces per answer_token event: small enough to look live, large enough to keep the log small


def stream_text(ctx: RunContext, agent_id: str, system: str, user: str, max_tokens: Optional[int] = None,
                num_ctx: Optional[int] = None) -> Optional[str]:
    """Plain-text generation whose pieces are forwarded AS THE MODEL PRODUCES THEM (one `answer_token` event per few
    pieces, carrying the text and its running offset). Returns the full text, or None on failure/cancel.
    With an injected `ctx.llm_fn` (tests) the function's text is delivered in the same chunked form."""
    g = registry.global_settings()
    a = registry.get_agent(agent_id)
    base, model = registry.resolve_model(agent_id)
    ctx.models_used[agent_id] = model
    buf, offset, parts, n = [], 0, [], 0
    ctx.truncated[agent_id] = False

    def flush():
        nonlocal buf, offset
        if buf:
            chunk = "".join(buf)
            ctx.emit(agent_id, "answer_token", "working", "Writing the answer", text=chunk, offset=offset, model=model)
            offset += len(chunk)
            buf = []

    def piece(p: str):
        nonlocal n
        parts.append(p)
        buf.append(p)
        n += 1
        if n % ANSWER_TOKEN_EVERY == 0:
            flush()

    if not ctx.can_call():
        return None
    t0 = time.time()
    ctx.emit(agent_id, "model_started", "working", "Writing the answer", model=model)
    ctx.llm_calls += 1
    try:
        if ctx.llm_fn:
            for w in re.findall(r"\S+\s*", ctx.llm_fn(agent_id, system, user) or ""):
                ctx.check_cancel()
                piece(w)
        else:
            if is_cloud_model(model):
                raise PermissionError(f"cloud model '{model}' refused: local models only")
            body = {"model": model, "stream": True, "keep_alive": g.keep_alive,
                    "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                    "options": {"temperature": a.temperature, "num_predict": max_tokens or a.max_tokens, "num_ctx": num_ctx or g.num_ctx}}
            ctx.budgets[agent_id] = {"max_tokens": max_tokens or a.max_tokens, "num_ctx": num_ctx or g.num_ctx}
            if THINKING_FAMILY.search(model):
                body["think"] = False
            with httpx.stream("POST", base.rstrip("/") + "/api/chat", json=body, timeout=g.timeout_s) as r:
                r.raise_for_status()
                for line in r.iter_lines():
                    ctx.check_cancel()                       # leaving the `with` closes the connection: Ollama stops generating
                    if not line:
                        continue
                    j = json.loads(line)
                    p = (j.get("message") or {}).get("content") or ""
                    if p:
                        piece(p)
                    if j.get("done"):
                        ctx.truncated[agent_id] = j.get("done_reason") == "length"
                        t = ctx.tokens.setdefault(agent_id, {"prompt": 0, "completion": 0})
                        t["prompt"] += int(j.get("prompt_eval_count") or 0)
                        t["completion"] += int(j.get("eval_count") or n)
        flush()
        ctx.llm_ms += (time.time() - t0) * 1000
        ctx.step(agent_id, "ok", (time.time() - t0) * 1000, streamed=True, model=model)
        return _THINK.sub("", "".join(parts)).strip()
    except RunCancelled:
        raise
    except Exception as e:
        flush()
        ctx.llm_ms += (time.time() - t0) * 1000
        ctx.step(agent_id, "error", (time.time() - t0) * 1000, error=f"{type(e).__name__}: {str(e)[:200]}")
        return None


def call_agent(ctx: RunContext, agent_id: str, user: str, schema: Type[BaseModel],
               system_override: Optional[str] = None, essential: bool = False, max_tokens: Optional[int] = None,
               num_ctx: Optional[int] = None) -> Tuple[Optional[BaseModel], Optional[str]]:
    """Returns (validated model, None) or (None, error). Retries once on invalid JSON/schema with the error fed back.
    `max_tokens`/`num_ctx` are the caller's adaptive budgets; when a generation stopped at its token limit the retry gets a
    larger budget (a cut-off JSON is not a reason to ask for the same thing again)."""
    agent = registry.get_agent(agent_id)
    g = registry.global_settings()
    system = system_override or agent.system_prompt
    prompt, err = user, None
    if not essential and not ctx.can_call():
        return None, "model-call budget or run deadline exhausted"
    for attempt in range(g.retries + 1):
        if attempt > 0 and not essential and not ctx.can_call():
            break
        t0 = time.time()
        ctx.emit(agent_id, "model_started", "working", "Generating" if attempt == 0 else f"Generating again (attempt {attempt + 1}): the previous output was invalid",
                 attempt=attempt + 1, **({"error": err} if err else {}))
        try:
            ctx.llm_calls += 1
            raw = (ctx.llm_fn(agent_id, system, prompt) if ctx.llm_fn else
                   _ollama_chat(agent_id, system, prompt, ctx, max_tokens, num_ctx))
            from app.agents.jsonfix import coerce
            parsed = schema.model_validate(coerce(extract_json(raw)))
            ctx.llm_ms += (time.time() - t0) * 1000
            ctx.step(agent_id, "ok", (time.time() - t0) * 1000, attempt=attempt,
                     model=ctx.models_used.get(agent_id, "injected"))
            return parsed, None
        except (ValidationError, ValueError) as e:
            err = f"invalid output: {str(e)[:200]}"
            if ctx.truncated.get(agent_id) and max_tokens:
                max_tokens = int(max_tokens * 1.5)
                if num_ctx:
                    num_ctx = max(num_ctx, min(num_ctx + 1024, 8192))
            prompt = user + f"\n\nYour previous output was rejected ({err}). Return ONLY valid JSON matching the schema."
        except RunCancelled:
            raise
        except Exception as e:                                  # network, timeout, HTTP error
            err = f"{type(e).__name__}: {str(e)[:200]}"
        ctx.llm_ms += (time.time() - t0) * 1000
        ctx.step(agent_id, "error", (time.time() - t0) * 1000, attempt=attempt, error=err)
        if err.startswith(("ConnectError", "ConnectTimeout", "ReadTimeout")):
            break              # Ollama is down or stalled: a second 150 s attempt only doubles the wait (18 timeouts in the logs)
    return None, err


# ---- admin helpers ------------------------------------------------------------------------------------

def list_ollama_models(base_url: Optional[str] = None, timeout: float = 5.0) -> Dict[str, Any]:
    base = (base_url or registry.global_settings().ollama_base_url).rstrip("/")
    try:
        r = httpx.get(base + "/api/tags", timeout=timeout)
        r.raise_for_status()
        return {"ok": True, "models": [m["name"] for m in r.json().get("models", [])]}
    except Exception as e:
        return {"ok": False, "models": [], "error": f"{type(e).__name__}: {str(e)[:150]}"}


def validate_configuration() -> Dict[str, Any]:
    """Checks the Ollama endpoint is reachable and every model the current mode needs is pulled."""
    g = registry.global_settings()
    tags = list_ollama_models(g.ollama_base_url)
    needed = registry.models_in_use()
    names = set(tags["models"])
    have = lambda m: m in names or (":" not in m and f"{m}:latest" in names)
    missing = sorted({m for m in needed.values() if not have(m)})
    return {"ok": tags["ok"] and not missing, "mode": g.mode, "reachable": tags["ok"], "error": tags.get("error"),
            "models_in_use": needed, "distinct_models": sorted(set(needed.values())), "missing_models": missing,
            "installed": sorted(names)}


def gpu_status() -> Dict[str, Any]:
    """Loaded Ollama models (VRAM per model) and nvidia-smi totals; empty fields when unavailable."""
    out: Dict[str, Any] = {"ollama_loaded": [], "gpu_used_mib": None, "gpu_total_mib": None}
    try:
        r = httpx.get(registry.global_settings().ollama_base_url.rstrip("/") + "/api/ps", timeout=3)
        out["ollama_loaded"] = [{"model": m["name"], "vram_mib": round(m.get("size_vram", 0) / 2**20)}
                                for m in r.json().get("models", [])]
    except Exception:
        pass
    try:
        import subprocess
        s = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=5).stdout.strip().splitlines()[0]
        out["gpu_used_mib"], out["gpu_total_mib"] = [int(x) for x in s.split(",")]
    except Exception:
        pass
    return out
