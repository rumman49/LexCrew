"""Structured agent-execution events: the single source for the Agents (3D control room) view.

Event types: run_started, plan_created, agent_queued (queued), agent_started (started), agent_progress, retrieval_completed,
model_started, model_token, agent_completed (completed), agent_skipped (skipped), agent_failed (failed), verification_completed,
human_review_required, run_completed, run_failed (plus handoff and revision events). Each is emitted only when it happens.

Every event is emitted by the code that actually runs the agent (orchestrator / research pool / LLM layer). Nothing
here simulates activity. Events are numbered per run (`seq`), kept in memory for live subscribers and appended to
`data/agents/runs/<run_id>.jsonl` so a finished or interrupted run can be reopened after a reload or restart.

Event fields: run_id, event_id, seq, agent_id, agent_name, event_type, status, timestamp, task_summary (= message),
parent_agent_id, duration / execution_duration (ms), evidence_count (= source_count), output_reference, error_details,
model_name, data (free-form structured detail: tools, input/output summaries,
token counts, error text, handoff target). No model reasoning text is ever recorded, only summaries.
"""
import json
import threading
import time
from collections import OrderedDict
from typing import Any, Dict, List, Optional

from app.agents.store import state_dir

# agent statuses the UI understands
STATUSES = {"idle", "queued", "working", "completed", "failed", "waiting", "awaiting_review", "skipped"}
TERMINAL_RUN = {"completed", "declined", "failed", "error", "cancelled"}      # run-level statuses after which no more events come
WORKFLOW_AGENTS = ["supervisor", "legislation_research", "rules_research", "case_law_research", "legal_analysis",
                   "opposing_counsel", "citation_checker", "compliance", "scribe", "explainer"]
MAX_RUNS_IN_MEMORY = 60
_lock = threading.RLock()


class RunLog:
    def __init__(self, run_id: str, question: str = ""):
        self.run_id = run_id
        self.question = question
        self.events: List[Dict[str, Any]] = []
        self.status = "running"            # queued | running | awaiting_review | completed | declined | failed
        self.started = time.time()
        self.ended: Optional[float] = None
        self.last_status: Dict[str, str] = {}      # agent_id -> last status (to close out untouched agents)
        self.kind = "production"           # production | benchmark | test: history views show production by default
        self.owner = ""                    # short hash of whoever started the run (browser/chat id); "" = unknown
        self.cancel = threading.Event()    # set by request_cancel(); the pipeline stops at its next checkpoint

    @property
    def finished(self) -> bool:
        return self.status in TERMINAL_RUN

    def summary(self) -> Dict[str, Any]:
        return {"run_id": self.run_id, "question": self.question[:300], "status": self.status, "started": self.started,
                "ended": self.ended, "events": len(self.events), "kind": self.kind}


_runs: "OrderedDict[str, RunLog]" = OrderedDict()


def owner_key(client_id: Optional[str]) -> str:
    """Short hash of the id a browser (or chat) names itself with. Runs are stored under the hash, never the id."""
    import hashlib
    return hashlib.sha1(client_id.encode()).hexdigest()[:10] if client_id else ""


def _path(run_id: str):
    d = state_dir() / "runs"
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{''.join(c for c in run_id if c.isalnum() or c in '-_')}.jsonl"


def _persist(ev: Dict[str, Any]) -> None:
    try:
        with open(_path(ev["run_id"]), "a", encoding="utf-8") as fh:
            fh.write(json.dumps(ev, ensure_ascii=False, default=str) + "\n")
    except OSError:
        pass                                  # persistence is best effort; live streaming still works


def _apply_run_status(run: RunLog, ev: Dict[str, Any]) -> None:
    t = ev["event_type"]
    if t == "run_queued":
        run.status = "queued"
    elif t == "run_started":
        run.status = "running"
    elif t == "run_awaiting_review":
        run.status = "awaiting_review"
    elif t in ("run_completed", "run_failed", "run_cancelled"):
        run.status = ev["data"].get("run_status") or {"run_failed": "failed", "run_cancelled": "cancelled"}.get(t, "completed")
        run.ended = ev["timestamp"]


def _agent_name(agent_id: str) -> str:
    try:
        from app.agents import registry
        return registry.get_agent(agent_id).name
    except Exception:
        return {"user": "You"}.get(agent_id, agent_id)


def get_run(run_id: str) -> Optional[RunLog]:
    """In-memory run, else rebuilt from its jsonl file."""
    with _lock:
        run = _runs.get(run_id)
        if run:
            return run
    f = _path(run_id)
    if not f.exists():
        return None
    run = RunLog(run_id)
    try:
        for ln in f.read_text(encoding="utf-8").splitlines():
            ev = json.loads(ln)
            run.events.append(ev)
            run.last_status[ev["agent_id"]] = ev["status"]
            if ev["event_type"] == "run_started" and not run.question:
                run.question = ev["data"].get("question", "")
                run.started = ev["timestamp"]
                run.kind = ev["data"].get("run_kind") or "production"
                run.owner = ev["data"].get("owner") or ""
            _apply_run_status(run, ev)
    except (OSError, ValueError, KeyError):
        return None
    if not run.finished and run.status != "awaiting_review":
        run.status = "failed"                 # process restarted mid-run: it will never finish
    with _lock:
        _runs[run_id] = run
    return run


def start_run(run_id: str, question: str, kind: str = "production", owner: str = "") -> RunLog:
    with _lock:
        run = _runs.get(run_id) or RunLog(run_id, question)
        run.question = run.question or question
        if kind != "production" or not run.events:
            run.kind = kind
        run.owner = run.owner or owner
        _runs[run_id] = run
        while len(_runs) > MAX_RUNS_IN_MEMORY:
            _runs.popitem(last=False)
        return run


def emit(run_id: str, agent_id: str, event_type: str, status: str, task: str = "", *, parent: Optional[str] = None,
         duration_ms: Optional[float] = None, evidence_count: Optional[int] = None, model: Optional[str] = None,
         **data: Any) -> Dict[str, Any]:
    assert status in STATUSES or event_type.startswith("run_") or event_type == "handoff", status
    with _lock:
        run = _runs.get(run_id) or start_run(run_id, data.get("question", ""))
        seq = len(run.events) + 1
        ev = {"run_id": run_id, "event_id": f"{run_id}:{seq}", "seq": seq, "agent_id": agent_id,
              "agent_name": _agent_name(agent_id),
              "event_type": event_type, "status": status, "timestamp": round(time.time(), 3), "task_summary": task,
              "message": task, "parent_agent_id": parent, "duration": None if duration_ms is None else round(duration_ms),
              "execution_duration": None if duration_ms is None else round(duration_ms),
              "evidence_count": evidence_count, "source_count": evidence_count,
              "output_reference": data.get("output_ref"), "error_details": data.get("error"), "model_name": model,
              "data": {k: v for k, v in data.items() if v is not None}}
        run.events.append(ev)
        if event_type != "handoff":
            run.last_status[agent_id] = status
        _apply_run_status(run, ev)
        _persist(ev)
        return ev


def request_cancel(run_id: str) -> bool:
    """Asks a running pipeline to stop at its next checkpoint (stage boundary or generated token)."""
    run = get_run(run_id)
    if not run or run.finished:
        return False
    run.cancel.set()
    return True


def is_cancelled(run_id: str) -> bool:
    with _lock:
        run = _runs.get(run_id)
    return bool(run and run.cancel.is_set())


def close_out(run_id: str, run_status: str, note: str = "", keep: tuple = ()) -> None:
    """End of run: agents that never started are reported as skipped (so the UI never shows them as pending)."""
    run = get_run(run_id)
    if not run:
        return
    for a in WORKFLOW_AGENTS:
        if a not in keep and run.last_status.get(a, "idle") in ("idle", "queued", "waiting"):
            emit(run_id, a, "skipped", "skipped", note or "Not needed for this question")


def events_after(run_id: str, after: int = 0) -> List[Dict[str, Any]]:
    run = get_run(run_id)
    if not run:
        return []
    with _lock:
        return run.events[after:]


_file_cache: Dict[str, Any] = {}          # path -> (mtime, size, summary): listing never re-parses an unchanged run file
_file_owner: Dict[str, str] = {}          # run_id -> owner hash of a stored run (kept out of the summary sent to clients)


def _file_summary(f) -> Optional[Dict[str, Any]]:
    """Cheap summary of a stored run: its first event (question, kind, start) and last few events (status). Listing a long
    history must not parse every event of every run."""
    try:
        st = f.stat()
        hit = _file_cache.get(str(f))
        if hit and hit[0] == st.st_mtime and hit[1] == st.st_size:
            return hit[2]
        raw = f.read_bytes()
        lines = [ln for ln in raw.splitlines() if ln.strip()]
        if not lines:
            return None
        first = json.loads(lines[0])
        run = RunLog(f.stem, first.get("data", {}).get("question", ""))
        run.started = first["timestamp"]
        run.kind = first.get("data", {}).get("run_kind") or "production"
        for ln in lines[:3]:                  # run_started carries the owner; a run_queued event may come before it
            owner = json.loads(ln).get("data", {}).get("owner")
            if owner:
                _file_owner[f.stem] = owner
                break
        for ln in lines[-12:]:
            ev = json.loads(ln)
            _apply_run_status(run, ev)
        if first["event_type"] == "run_queued":
            run.status = run.status if run.status != "running" else "queued"
        if not run.finished and run.status != "awaiting_review":
            run.status = "failed" if run_is_stale(f, st.st_mtime) else run.status
        summary = {**run.summary(), "events": len(lines)}
        _file_cache[str(f)] = (st.st_mtime, st.st_size, summary)
        return summary
    except (OSError, ValueError, KeyError):
        return None


def run_is_stale(f, mtime: float) -> bool:
    """A stored run that is not finished and has not been written for 30 minutes belongs to a process that is gone."""
    return time.time() - mtime > 1800


def list_runs(limit: int = 30, kind: Optional[str] = "production", owner: Optional[str] = None,
              strict: bool = False) -> List[Dict[str, Any]]:
    """Run history, newest first. `kind=None` lists every kind; benchmark and test runs never appear in the default view.
    `owner` keeps that owner's runs plus runs of unknown owner; with `strict` only runs that owner started (the view a
    remote browser gets), and nothing at all when the owner is empty."""
    if strict and not owner:
        return []
    seen: Dict[str, Dict[str, Any]] = {}
    with _lock:
        for r in _runs.values():
            seen[r.run_id] = r.summary()
    d = state_dir() / "runs"
    if d.exists():
        files = sorted(d.glob("*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)
        want = limit * 3
        for f in files:
            if len(seen) >= want:
                break
            if f.stem not in seen:
                sm = _file_summary(f)
                if sm:
                    seen[f.stem] = sm
    rows = [s for s in seen.values() if kind is None or s.get("kind", "production") == kind]
    if owner:
        with _lock:
            owners = {r.run_id: r.owner for r in _runs.values()}
        allowed = (owner,) if strict else ("", owner)
        rows = [s for s in rows if (owners.get(s["run_id"]) or _file_owner.get(s["run_id"], "")) in allowed]
    return sorted(rows, key=lambda s: s["started"], reverse=True)[:limit]
