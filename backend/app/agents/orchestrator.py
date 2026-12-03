"""Multi-agent workflow:

Question -> Supervisor -> parallel research -> evidence -> Legal Analysis -> Opposing Counsel -> revised analysis
-> Citation Checker -> Compliance -> Human Review (when required) -> Explainer -> final answer.

Every step also emits a structured event (app.agents.events) for the live Agents view. Events are emitted by the
code that does the work, at the moment it starts and ends, so the view mirrors real execution and dependencies.
"""
import logging
import re
import time
from typing import Any, Callable, Dict, List, Optional

from app.agents import connectors, events, registry, review
from app.agents.evidence import EvidenceStore, ablated, general_mode, sources_block
from app.agents.llm import RunCancelled, RunContext
from app.agents.answer_plan import QuestionProfile, prompt_item_count
from app.agents.answer_style import format_answer, important_block, normalize_style, short_claims
from app.agents.reasoning import compose_answer, run_analysis, run_compliance, run_explainer, run_opposing, run_scribe
from app.agents.extractive import extractive_claims, metadata_claims, scope_gate
from app.agents.final_validation import check_answer_text, validate_final_claims
from app.agents.research import baseline_fallback, case_law_status, run_research, supervisor_plan
from app.agents.schemas import Claim, ClaimVerdict, EvidenceItem
from app.agents.verify import amendment_note, detect_conflicts, status_issues, verify_claims
from app.rag.rag_pipeline import GREETING_PATTERN, IDENTITY_PATTERN, run_legal_rag_chain

logger = logging.getLogger(__name__)

PENDING_BANNER = ("PROVISIONAL DRAFT — NOT APPROVED. A human lawyer must review this before it is relied on.\n\n")
LANGS = {"english", "hindi", "hinglish"}
PROMPT_ITEMS_FALLBACK = 3


def _retriever():
    from app.api.routes import get_active_retriever
    return get_active_retriever()


def _ev_dict(e: EvidenceItem, snippet: int = 500) -> Dict[str, Any]:
    d = e.model_dump(exclude={"text", "meta"})
    d["snippet"] = " ".join(e.text.split())[:snippet]
    return d


def _citation(e: EvidenceItem) -> Dict[str, Any]:
    """Same shape the existing UI renders for /ask citations."""
    score = int(round(100 * min(1.0, max(0.0, e.score or 0.0)))) if e.score is not None else 60
    return {"source_no": int(e.id[1:]), "id": e.id, "kind": e.kind, "legal_reference": e.label(), "doc_name": e.label(),
            "act_name": e.title, "provision": e.provision, "document_type": e.meta.get("document_type", ""),
            "jurisdiction": e.jurisdiction, "status": e.status, "court": e.court, "decision_date": e.date,
            "citation": e.citation, "judgment_part": e.judgment_part, "score": f"{score}%", "score_val": score,
            "snippet": " ".join(e.text.split())[:600], "text": e.text[:6000]}


def _clip(s: str, n: int = 160) -> str:
    s = " ".join((s or "").split())
    return s if len(s) <= n else s[:n - 1] + "…"


def _decline(question: str, plan: Dict[str, Any], ctx: RunContext, t0: float, why: str, store: Optional[EvidenceStore],
             extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    canned = run_legal_rag_chain(question, [])["answer"]       # fixed decline text, no LLM call
    return _result(ctx, t0, status="declined", answer=canned, plan=plan, store=store, reason=why, **(extra or {}))


def _end_run(ctx: RunContext, t0: float, status: str, reason: Optional[str]) -> None:
    """Closes the event stream of this run. A run held for a human stays open (the explainer waits for the decision)."""
    elapsed = (time.time() - t0) * 1000
    if status == "pending_human_review":
        events.close_out(ctx.run_id, status, "Not needed for this question", keep=("explainer",))
        ctx.emit("supervisor", "run_awaiting_review", "awaiting_review", "Answer held for a human lawyer",
                 duration_ms=elapsed, run_status="awaiting_review")
        return
    run_status = {"answered": "completed", "declined": "declined"}.get(status, "failed")
    events.close_out(ctx.run_id, run_status, "Not needed for this question" if run_status == "completed"
                     else "Not reached: the run ended before this step")
    ctx.emit("supervisor", "run_failed" if run_status == "failed" else "run_completed",
             "failed" if run_status == "failed" else "completed", reason or f"Run finished ({status})", duration_ms=elapsed,
             run_status=run_status, llm_calls=ctx.llm_calls)


def _result(ctx: RunContext, t0: float, **kw) -> Dict[str, Any]:
    ctx.emit("supervisor", "final_answer_generated", "working", "Final answer assembled",
             output_summary=f"{kw.get('status', 'answered')}; {len(kw.get('answer') or '')} characters",
             answer_status=kw.get("status", "answered"))
    _end_run(ctx, t0, kw.get("status", "answered"), kw.get("reason"))
    store: Optional[EvidenceStore] = kw.pop("store", None)
    used_ids = set(kw.pop("used_ids", []) or [])
    ev = store.items if store else []
    return {"run_id": ctx.run_id, "architecture": "multi-agent", "llm_calls": ctx.llm_calls,
            "llm_seconds": round(ctx.llm_ms / 1000, 2), "elapsed_s": round(time.time() - t0, 2),
            "models": dict(ctx.models_used), "tokens": {k: dict(v) for k, v in ctx.tokens.items()}, "mode": registry.global_settings().mode, "trace": ctx.trace,
            "evidence": [_ev_dict(e) for e in ev], "citations": [_citation(e) for e in ev if e.id in used_ids],
            **kw}


def run_multi_agent(question: str, *, languages: Optional[List[str]] = None, retriever=None,
                    llm_fn: Optional[Callable[[str, str, str], str]] = None, use_external: bool = False,
                    explain: Optional[bool] = None, run_id: Optional[str] = None, style: Optional[str] = None,
                    scribe: bool = False, kind: str = "production", owner: str = "") -> Dict[str, Any]:
    """`style` (short|detailed|long|simple|structured) selects the answer layout; None keeps the legacy bullet list.
    `scribe=True` lets the Scribe agent write (and stream) the answer body from verified claims, with a deterministic
    fallback. `kind` separates production runs from benchmark/test runs in the history."""
    t0 = time.time()
    ctx = RunContext(llm_fn=llm_fn, **({"run_id": run_id} if run_id else {}))
    q = (question or "").strip()
    if not q:
        raise ValueError("empty question")
    style = normalize_style(style)
    events.start_run(ctx.run_id, q, kind=kind, owner=owner)
    ctx.emit("supervisor", "run_started", "working", "Legal question received.", question=q[:500],
             input_summary=_clip(q), run_kind=kind, owner=owner or None, style=style)
    try:
        return _run(ctx, t0, q, languages, retriever, use_external, explain, style, scribe)
    except RunCancelled:
        events.close_out(ctx.run_id, "cancelled", "Not reached: the run was cancelled")
        ctx.emit("supervisor", "run_cancelled", "failed", "Run cancelled", duration_ms=(time.time() - t0) * 1000,
                 run_status="cancelled")
        return {"run_id": ctx.run_id, "status": "cancelled", "answer": "", "citations": [], "evidence": [],
                "llm_calls": ctx.llm_calls, "elapsed_s": round(time.time() - t0, 2)}
    except Exception as e:                       # the stream must always end, even on an unexpected crash
        events.close_out(ctx.run_id, "failed", "Not reached: the run crashed")
        ctx.emit("supervisor", "run_failed", "failed", "Run crashed", duration_ms=(time.time() - t0) * 1000,
                 run_status="failed", error=f"{type(e).__name__}: {str(e)[:200]}")
        raise


def _run(ctx: RunContext, t0: float, q: str, languages, retriever, use_external: bool, explain, style=None,
         scribe: bool = False) -> Dict[str, Any]:
    if GREETING_PATTERN.match(q) or IDENTITY_PATTERN.search(q):
        r = run_legal_rag_chain(q, [])
        return _result(ctx, t0, status="answered", answer=r["answer"], plan={"agents": []}, store=None, claims=[],
                       compliance=None)

    why = scope_gate(q)
    if why:
        ctx.emit("supervisor", "scope_declined", "completed", f"Declined before research: {why}")
        return _decline(q, {"agents": [], "topics": [], "sub_questions": [q]}, ctx, t0, f"out of scope: {why}", None,
                        {"claims": [], "rejected_claims": []})

    from app.agents.clarify import needs_clarification
    ask = needs_clarification(q)
    if ask:
        ctx.emit("supervisor", "clarification_requested", "completed", "The question is ambiguous: asking one clarifying question")
        return _result(ctx, t0, status="answered", answer=ask, plan={"agents": [], "topics": [], "sub_questions": [q]},
                       store=None, claims=[], compliance=None, needs_clarification=True)

    gset = registry.global_settings()
    ctx.emit("supervisor", "plan_started", "working", "Creating the execution plan", input_summary=_clip(q))
    tp = time.time()
    plan = supervisor_plan(q, ctx, style=style)
    profile = QuestionProfile.from_dict(plan.get("profile"))
    ctx.emit("supervisor", "plan_created", "completed", "Execution plan ready", duration_ms=(time.time() - tp) * 1000,
             output_summary=f"Agents: {', '.join(plan['agents']) or 'none'}; topics: {', '.join(plan['topics'])}; "
                            f"planner: {plan['planner']}", plan=plan["agents"], sub_questions=len(plan["sub_questions"]),
             model=ctx.models_used.get("supervisor") or ("injected" if plan["planner"] == "llm" and ctx.llm_fn else None))
    if not _explain_langs(languages, explain, plan, style):      # known from the plan: say so now, not at the end of the run
        ctx.emit("explainer", "skipped", "skipped", "No plain-language version was requested")
    ctx.max_calls = ctx.llm_calls + plan["budget"]["max_llm_calls"]           # Nexus budget for the stages after planning
    ctx.deadline = t0 + plan["budget"]["deadline_s"]
    retriever = retriever or _retriever()
    ctx.check_cancel()
    store = run_research(q, plan, retriever, ctx)
    ctx.check_cancel()
    if not store.items or ("case_law_research" in plan["agents"] and not store.of_kind("judgment")):
        added = baseline_fallback(q, retriever, store)
        ctx.step("research_fallback", "ok", 0, added=added)
    gaps = [f"Research agent {ag} failed ({str(err)[:80]}); the evidence may be incomplete." for ag, err in getattr(store, "failures", [])]
    if "case_law_research" in plan["agents"] and not store.of_kind("judgment"):
        st = case_law_status()
        gaps.append("No judgments were found for this question." if st["operational"] else st["note"])
    external = connectors.run_enabled(q) if use_external else []
    ctx.step("evidence", "ok", 0, items=len(store.items),
             by_kind={k: len(store.of_kind(k)) for k in ("legislation", "rule", "judgment")})
    base = dict(plan=plan, external_findings=external, claims=[], rejected_claims=[])
    from app.agents.clarify import ambiguous_provision
    ask = ambiguous_provision(q, store.items)
    if ask:
        ctx.emit("supervisor", "clarification_requested", "completed", "A section is named without its Act: asking which Act is meant")
        for a_id in ("legal_analysis",):
            ctx.emit(a_id, "skipped", "skipped", "Waiting for the user to name the Act")
        return _result(ctx, t0, status="answered", answer=ask, store=store, needs_clarification=True, compliance=None, **base)
    if not store.items:
        ctx.emit("legal_analysis", "skipped", "skipped", "No evidence was retrieved, so there is nothing to analyse")
        return _decline(q, plan, ctx, t0, "no evidence retrieved", store, {k: v for k, v in base.items() if k != "plan"})

    # Legal Analysis
    t1 = time.time()
    ctx.emit("legal_analysis", "started", "working", "Combining legal evidence", parent="supervisor",
             evidence_count=len(store.items),
             input_summary=f"{len(store.items)} evidence items from {len(plan['agents'])} research agent(s)")
    draft = run_analysis(ctx, q, store, wants_judgments=plan["wants_case_law"], style=style, profile=profile)
    ctx.check_cancel()
    if draft is None:
        # The model gave no usable output: continue with claims quoted from the evidence itself (still verified below).
        ctx.emit("legal_analysis", "failed", "failed", "The analysis model returned no usable output; using "
                 "extractive claims from the retrieved text", duration_ms=(time.time() - t1) * 1000,
                 error="analysis model unavailable or invalid output")
        from app.agents.schemas import AnalysisOutput
        draft = AnalysisOutput(claims=[], caveats=["analysis model unavailable"])
    ctx.step("legal_analysis", "drafted", (time.time() - t1) * 1000, claims=len(draft.claims))
    ctx.emit("legal_analysis", "draft_ready", "completed", "Draft claims prepared", parent="supervisor",
             duration_ms=(time.time() - t1) * 1000, evidence_count=len(store.items),
             output_summary=f"{len(draft.claims)} claim(s), {len(draft.caveats)} caveat(s)")

    # Opposing Counsel (skipped for a pure provision lookup: nothing to argue about, saves an LLM call)
    objections = []
    skip_reason = ("an exact provision lookup has nothing to contest" if plan["exact_ref"] and not store.of_kind("judgment")
                   else "there are no draft claims to contest" if not draft.claims
                   else "disabled for this experiment" if ablated("counterpoint")
                   else "the model-call budget or run deadline was reached" if not ctx.can_call() else "")
    if skip_reason:
        ctx.step("opposing_counsel", "skipped", 0, reason=skip_reason)
        ctx.emit("opposing_counsel", "skipped", "skipped", f"Skipped: {skip_reason}")
    else:
        to = time.time()
        ctx.emit("legal_analysis", "handoff", "completed", "Draft sent for review", to="opposing_counsel")
        ctx.emit("opposing_counsel", "started", "working", "Reviewing counterarguments", parent="legal_analysis",
                 input_summary=f"{len(draft.claims)} draft claim(s)")
        objections = run_opposing(ctx, q, store, draft.claims, plan["wants_case_law"],
                                  n_items=prompt_item_count(profile, style, len(store.items)))
        hi = sum(o.severity == "high" for o in objections)
        ctx.emit("opposing_counsel", "completed", "completed", "Counterarguments reviewed", parent="legal_analysis",
                 duration_ms=(time.time() - to) * 1000,
                 output_summary=f"{len(objections)} objection(s), {hi} high severity")
    # one controlled revision cycle
    claims, caveats = draft.claims, list(draft.caveats)
    if gset.max_revision_cycles >= 1 and not ablated("revision") and ctx.can_call() and any(o.severity in ("medium", "high") for o in objections):
        tr = time.time()
        ctx.emit("opposing_counsel", "handoff", "completed", "Objections returned to analysis", to="legal_analysis")
        ctx.emit("legal_analysis", "revision_started", "working", "Revising the draft after objections",
                 parent="opposing_counsel", input_summary=f"{len(objections)} objection(s)")
        revised = run_analysis(ctx, q, store, prior=draft.claims, objections=objections, wants_judgments=plan["wants_case_law"],
                               style=style, profile=profile)
        kept = False
        if revised:
            ok0, bad0 = verify_claims(draft.claims, store.items, q)
            ok1, bad1 = verify_claims(revised.claims, store.items, q)
            if len(bad1) <= len(bad0) and ok1:                  # keep the revision only if it is not worse
                claims, caveats = revised.claims, list(revised.caveats)
                kept = True
                ctx.step("legal_analysis", "revised", 0, verified=len(ok1), rejected=len(bad1))
            else:
                ctx.step("legal_analysis", "revision_discarded", 0)
        ctx.emit("legal_analysis", "revision_done", "completed",
                 "Revision kept" if kept else "Revision discarded: it was not better than the original draft",
                 duration_ms=(time.time() - tr) * 1000, output_summary=f"{len(claims)} claim(s) after revision")

    ctx.check_cancel()
    # Citation Checker (deterministic)
    t2 = time.time()
    ctx.emit("legal_analysis", "handoff", "completed", "Claims sent for citation checking", to="citation_checker")
    ctx.emit("citation_checker", "started", "working", "Verifying citations", parent="legal_analysis",
             input_summary=f"{len(claims)} claim(s) against {len(store.items)} evidence item(s)")
    for i, c in enumerate(claims, 1):                      # stable claim ids from here to the final audit
        c.claim_id = c.claim_id or f"C{i}"
    verified, rejected = verify_claims(claims, store.items, q)
    if verified and not ablated("semantic_check"):
        # does each cited provision really say what the claim says? (agents/semantic.py: can only hold claims back)
        from app.agents.semantic import semantic_check
        verified, sem_held, sem_info = semantic_check(ctx, q, verified, store.by_id())
        rejected = rejected + sem_held
        base["semantic_check"] = sem_info
        ctx.step("citation_checker", "semantic_check", 0, **sem_info)
    verified, echoes = _drop_echoes(q, verified)
    from app.agents.answer_style import dedupe_claims
    verified = dedupe_claims(verified)                      # the same sentence twice is one statement
    rejected = rejected + echoes
    mclaims = metadata_claims(q, store.top(8))
    for i, c in enumerate(mclaims, 1):
        c.claim_id = f"M{i}"
    meta_ok, _ = verify_claims(mclaims, store.items, q)   # recorded date/citation asked for
    if meta_ok:
        verified = meta_ok + [v for v in verified if v.claim.text not in {m.claim.text for m in meta_ok}]
    if not verified:
        # Nothing the model drafted survived verification: quote the evidence itself (same verifier, no new facts).
        depth = {"short": 2, "long": 4}.get(style or "", 3) + (3 if profile.wants_all else 0)
        xclaims = extractive_claims(q, store.top(PROMPT_ITEMS_FALLBACK + (2 if style == "long" or profile.parts else 0)),
                                    max_items=2 + (1 if style == "long" else 0) + len(profile.parts), per_item=depth)
        for i, c in enumerate(xclaims, 1):
            c.claim_id = c.claim_id or f"X{i}"
        fb_ok, fb_bad = verify_claims(xclaims, store.items, q)
        ctx.step("citation_checker", "extractive_fallback", 0, verified=len(fb_ok), rejected=len(fb_bad))
        if fb_ok:
            verified, rejected = fb_ok, rejected + fb_bad
    if style is not None and verified and not ablated("statute_text"):
        verified = verified + _statute_text(q, verified, store, profile)
    verified, final_violations = validate_final_claims(verified, rejected, store.items, q)     # last deterministic gate
    ctx.step("citation_checker", "ok", (time.time() - t2) * 1000, verified=len(verified), rejected=len(rejected),
             final_violations=len(final_violations))
    by_id = store.by_id()
    used_ids = sorted({i for v in verified for i in (v.evidence_ids or v.claim.evidence_ids) if i in by_id}, key=lambda s: int(s[1:]))
    used = [by_id[i] for i in used_ids]
    ctx.emit("citation_checker", "verification_completed", "working", "Claim verification finished",
             output_summary=f"{len(verified)} verified, {len(rejected)} rejected or held back",
             verified=len(verified), rejected=sum(v.status == "rejected" for v in rejected),
             needs_check=sum(v.status == "needs_check" for v in rejected))
    ctx.emit("citation_checker", "completed", "completed", "Citations verified", parent="legal_analysis",
             duration_ms=(time.time() - t2) * 1000, evidence_count=len(used),
             output_summary=f"{len(verified)} verified, {len(rejected)} rejected")
    base["claims"] = [{"claim_id": v.claim_id or v.claim.claim_id, "text": v.claim.text, "evidence_ids": v.claim.evidence_ids,
                       "quote": v.claim.quote, "confidence": v.claim.confidence, "uncertainty": v.claim.uncertainty} for v in verified]
    base["rejected_claims"] = [{"text": v.claim.text, "status": v.status, "reasons": v.reasons} for v in rejected]
    base["claim_audit"] = [{"claim_id": v.claim_id or v.claim.claim_id, "text": v.claim.text, "status": v.status, "basis": v.basis,
                            "coverage": v.coverage, "evidence_ids": v.evidence_ids or v.claim.evidence_ids, "reasons": v.reasons,
                            "sources": v.sources, "model_confidence": v.claim.confidence, "model_uncertainty": v.claim.uncertainty}
                           for v in verified + rejected]
    base["final_validation"] = {"violations": list(final_violations)}

    # Compliance (deterministic)
    # The transition table's provenance is not verified against an official comparative schedule, so a mapping is
    # never treated as established fact: old-law questions answered from new-law text always go to a human.
    mapping_ok, mapping_notes, mapping_deliverable = False, [], False
    if plan.get("old_law_refs"):
        from app.rag.statute_mapping import old_law_refs_verified
        mapping_ok, mapping_notes = old_law_refs_verified(plan["old_law_refs"])
        from app.rag.statute_mapping import old_law_refs_deliverable
        mapping_deliverable = old_law_refs_deliverable(plan["old_law_refs"])     # exact or table-stated renumbering only
    try:
        from app.rag.legal_transition import transition_notes
        tn = transition_notes(q, plan.get("old_law_refs") or [], [{"act_name": e.title, **(e.meta or {})} for e in used])
        if tn:
            mapping_notes = tn              # the mapping-aware text replaces the generic "no mapping asserted" line
    except Exception as e:                  # a note must never break an answer
        ctx.step("transition_notes", "failed", 0, error=str(e)[:120])
    t3 = time.time()
    ctx.emit("citation_checker", "handoff", "completed", "Verified claims sent to compliance", to="compliance")
    ctx.emit("compliance", "started", "working", "Evaluating legal risks", parent="citation_checker",
             input_summary=f"{len(verified)} verified claim(s), {len(rejected)} rejected")
    comp = run_compliance(plan, verified, rejected, used, objections, status_issues(used),
                          detect_conflicts(used, set(plan["states"])), gaps + mapping_notes, mapping_ok or mapping_deliverable, amendment_note(used))
    ctx.step("compliance", "ok", 0, risk=comp["risk"], human_review=comp["requires_human_review"])
    ctx.emit("compliance", "completed", "completed", "Risk assessment complete", parent="citation_checker",
             duration_ms=(time.time() - t3) * 1000, risk=comp["risk"], flags=len(comp.get("flags", [])),
             requires_human_review=bool(comp["requires_human_review"]),
             output_summary=f"{comp['risk']} risk; human review "
                            f"{'required' if comp['requires_human_review'] else 'not required'}"
                            f"{'; answer declined' if comp['decline'] else ''}")
    base["compliance"] = comp
    base["objections"] = [o.model_dump() for o in objections]
    if comp["decline"]:
        return _decline(q, plan, ctx, t0, "no claim could be verified against the evidence", store,
                        {k: v for k, v in base.items() if k != "plan"})

    # Notes shown to the user come from deterministic checks only; the model's own caveats are unverified
    # free text (they can contain outside "knowledge"), so they are returned separately and never merged in.
    base["unverified_model_notes"] = caveats
    ctx.check_cancel()
    lang = plan.get("language") if plan.get("language") in ("hindi", "hinglish") else "english"
    src_block = sources_block(used) if (general_mode() and used) else ""
    base["answer_profile"] = {**profile.as_dict(), "style": style, "top_k": plan.get("top_k")}
    ev_by_id = {e.id: e for e in used}
    if style is None:
        answer = compose_answer(verified, comp["answer_notes"])
        if src_block:
            answer += "\n\n" + src_block
    else:
        answer = format_answer(verified, comp["answer_notes"], style, lang, src_block if style in ("long", "structured") else "",
                               profile=profile, evidence=ev_by_id, question=q)
        scribed = False
        if scribe and style != "simple" and verified and not comp["requires_human_review"]:
            ts = time.time()
            ctx.emit("compliance", "handoff", "completed", "Verified claims sent to the writer", to="scribe")
            ctx.emit("scribe", "started", "working", "Writing the final answer", parent="compliance",
                     input_summary=f"{len(verified)} verified claim(s), style: {style}")
            ctx.max_calls = max(ctx.max_calls, ctx.llm_calls + 2)      # the writer (and its one rewrite) is its own stage
            # Short is written from the statements a Short answer carries, not from everything that was verified
            for_writer = short_claims(verified, q, ev_by_id, profile) if style == "short" else verified
            body, why = run_scribe(ctx, q, for_writer, comp["answer_notes"], style, profile, ev_by_id)
            if body:
                answer = body.rstrip() + "\n\n" + important_block(comp["answer_notes"], lang)
                if src_block and style in ("long", "structured"):
                    answer = answer.replace("## Important", src_block + "\n\n## Important", 1)
                scribed = True
                ctx.emit("scribe", "completed", "completed", "Final answer written", parent="compliance",
                         duration_ms=(time.time() - ts) * 1000, output_summary=f"{len(body.split())} words, style {style}")
            else:
                ctx.step("scribe", "fallback", (time.time() - ts) * 1000, reason=why)
                ctx.emit("scribe", "answer_reset", "working", "Draft discarded: " + why[:120], reason=why)
                ctx.emit("scribe", "completed", "completed", "Used the deterministic verified-claims layout instead",
                         duration_ms=(time.time() - ts) * 1000, output_summary=why[:200], fallback=True)
        else:
            ctx.emit("scribe", "skipped", "skipped", "Answer laid out directly from the verified claims"
                     if not scribe or style == "simple" else "Held for human review: the verified layout is used")
        base["scribe"] = {"used_model_text": scribed, "style": style, "refusals": list(getattr(ctx, "scribe_tries", []) or [])}
    answer, tag_violations = check_answer_text(answer, verified)
    if style is not None:
        # a question that turns on territorial reach is answered jurisdiction first (rag/jurisdiction.py); others unchanged
        from app.rag.jurisdiction import jurisdiction_first
        answer = jurisdiction_first(answer, q, lang, style)
    base["final_validation"]["violations"] += tag_violations
    base["final_validation"]["ok"] = not base["final_validation"]["violations"]
    if base["final_validation"]["violations"]:
        # status completed: this comes after the checker's own `completed`, and nothing closes it afterwards
        ctx.emit("citation_checker", "verification_completed", "completed", "Final validation removed unverifiable content",
                 stage="final", output_summary="; ".join(base["final_validation"]["violations"])[:300])
    langs = _explain_langs(languages, explain, plan, style)

    # Human review: the answer is held as a draft; the explainer runs after a human approves it.
    if comp["requires_human_review"]:
        task = review.create_review(ctx.run_id, q, answer, comp["review_reasons"], base["claims"],
                                    [_ev_dict(e) for e in used], langs)
        ctx.step("human_review", "pending", 0, review_id=task.id)
        ctx.emit("compliance", "human_review_required", "awaiting_review", "Awaiting a human lawyer's decision",
                 parent="citation_checker", review_id=task.id,
                 output_summary="; ".join(comp["review_reasons"])[:300])
        if langs:                                # with no plain-language version asked for, the explainer stays skipped
            ctx.emit("explainer", "waiting", "waiting", "Waiting for human approval before explaining", parent="compliance")
        return _result(ctx, t0, status="pending_human_review", review_id=task.id, store=store, used_ids=used_ids,
                       answer=PENDING_BANNER + answer, verified_draft=answer, simple_explanation={}, **base)

    explanations: Dict[str, str] = {}
    if langs:                                    # no handoff to an explainer that will not run (it was reported skipped after planning)
        ctx.emit("compliance", "handoff", "completed", "Verified answer sent to the explainer", to="explainer")
        explanations = _explain(ctx, answer, langs, style)
    return _result(ctx, t0, status="answered", store=store, used_ids=used_ids, answer=answer,
                   simple_explanation=explanations, **base)


STATUTE_TEXT_ITEMS, STATUTE_TEXT_MAX, STATUTE_UNIT_CHARS = 3, 4, 900
_SUBSECTION = re.compile(r"\n(?=\(\d+[A-Z]?\)\s)")
_PENAL_UNIT = re.compile(r"\b(shall be punished|punishable|liable to (?:be punished|fine|imprisonment)|imprisonment)\b", re.I)
_EXEMPT_UNIT = re.compile(r"\b(shall not apply|nothing (?:contained )?in this (?:section|sub-section)|no punishment shall)\b", re.I)
_LIABILITY_Q = re.compile(r"\b(punish\w*|penalt\w*|sentence\w*|imprison\w*|jail|fine[ds]?|liab\w+|consequence\w*|"
                          r"what happens|responsib\w+|prosecut\w*)\b", re.I)


_UNIT_HEAD = re.compile(r"^\s*\d+[A-Z]{0,2}\.\s[^.\n]{0,140}\.\s?[-–—]+\s*")      # "21. Punishment for failure to report.—"
_UNIT_MARK = re.compile(r"^\s*\(\d+[A-Z]?\)\s*")
_PENAL_WORDS = {"death", "life", "fine", "both", "rigorous", "simple"}


def statute_units(text: str) -> List[str]:
    """A provision split into its numbered sub-sections; clauses, provisos and explanations stay with their sub-section, so a
    rule is never separated from its own proviso. A provision without numbered sub-sections is one unit. The section heading
    and the sub-section marker are left off (the source label already names the provision), the words are unchanged."""
    return [" ".join(_UNIT_MARK.sub("", _UNIT_HEAD.sub("", u)).split()) for u in _SUBSECTION.split(text or "") if u.strip()]


_REF_NUM = re.compile(r"\b(?:sub-?\s*)?(?:sections?|clauses?|articles?|rules?|chapters?)\s*\(?\d+[A-Z]{0,2}\)?(?:\(\w+\))*"
                      r"(?:\s*(?:,|or|and|of|to)\s*(?:(?:sub-?\s*)?(?:sections?|clauses?)\s*)?\(?\d+[A-Z]{0,2}\)?(?:\(\w+\))*)*"
                      r"|\(\d+ of \d{4}\)|\b(?:1[89]|20)\d{2}\b", re.I)


def _penalty_signature(text: str) -> set:
    """What a penal sentence fixes: its terms and amounts (as digits) and the words death/life/fine/both. Section and
    sub-section numbers and Act years are not part of it."""
    from app.agents.verify import norm
    from app.agents.reasoning import _ONE
    return {t for t in norm(_ONE.sub(r"1 \1", _REF_NUM.sub(" ", text or ""))) if t.isdigit() or t in _PENAL_WORDS}


COMPANION_MARGIN = 0.03      # legal_score distance from the best cited provision within which an uncited one is "as relevant"


def _companion_provision(question: str, verified: List[ClaimVerdict], store: EvidenceStore) -> List[Claim]:
    """Retrieval sometimes returns two provisions of the same Act that both answer the question (a general duty and a
    special one for named persons) and the analyst writes about only one, so the answer reads as if that one were the whole
    law. When an uncited provision of the lead's own Act scored within COMPANION_MARGIN of the best cited one and its heading
    shares the question's words, its opening sub-section is added verbatim, under its own source label. At most one."""
    from app.agents.verify import _content_words
    by = store.by_id()
    cited = [by[i] for v in verified for i in (v.evidence_ids or v.claim.evidence_ids) if i in by and by[i].kind == "legislation"]
    if not cited or any(e.score is None for e in cited):
        return []
    lead, best = cited[0], max(e.score for e in cited)
    qw = _content_words(question)
    for e in store.items:
        if e in cited or e.kind != "legislation" or e.title != lead.title or e.score is None or e.score < best - COMPANION_MARGIN:
            continue
        if e.meta.get("retrieval_via") == "cross_reference" or not (qw & _content_words(str(e.meta.get("section_title") or ""))):
            continue
        units = [u for u in statute_units(e.text) if len(u.split()) >= 6 and len(u) <= STATUTE_UNIT_CHARS]
        if units:
            return [Claim(text=units[0], evidence_ids=[e.id], quote=units[0], role="law")]
    return []


def _statute_text(question: str, verified: List[ClaimVerdict], store: EvidenceStore, profile) -> List[ClaimVerdict]:
    """The model's claims often name a provision and leave out what it actually says (the term of imprisonment, 'or with fine',
    the sub-section for a person in charge), keeping those words only in the claim's `quote`. For each statutory provision the
    verified claims rely on, the sub-sections that matter are added verbatim as "law" claims:
      - a sub-section a verified claim quotes from (the claim's own basis), unless a claim's text already states it;
      - a sub-section that states a punishment, when the question is about punishment, liability or consequences;
      - a short exemption of the same provision ("shall not apply to ...") beside a selected sub-section.
    Sub-sections that are merely in the same provision (how a report is recorded, what the police do next) are NOT added.
    Nothing is generated and no new source is introduced; the text goes through the same verifier."""
    from app.agents.verify import _content_words, match_quote
    by = store.by_id()
    used = list(dict.fromkeys(i for v in verified for i in (v.evidence_ids or v.claim.evidence_ids) if i in by and by[i].kind != "judgment"))
    stated = [_content_words(v.claim.text) for v in verified]
    said = [(_penalty_signature(v.claim.text), set(v.evidence_ids or v.claim.evidence_ids)) for v in verified]
    asks_liability = bool(_LIABILITY_Q.search(question))
    from app.agents.answer_style import _lead_first
    lead = (_lead_first(list(verified), question) or [None])[0]
    out: List[Claim] = []
    for eid in used[:STATUTE_TEXT_ITEMS]:
        units = [u for u in statute_units(by[eid].text) if len(u.split()) >= 6]
        quotes = [v.claim.quote for v in verified if eid in (v.evidence_ids or v.claim.evidence_ids) and len(v.claim.quote.split()) >= 5]
        lead_q = lead.claim.quote if lead is not None and eid in (lead.evidence_ids or lead.claim.evidence_ids) else ""
        # the lead's own basis; a quoted sub-section that fixes a term or amount; a penal one when liability is asked
        pick = [k for k, u in enumerate(units) if len(u) <= STATUTE_UNIT_CHARS and (
            (len(lead_q.split()) >= 5 and match_quote(lead_q, u)[0])
            or (_penalty_signature(u) and _PENAL_UNIT.search(u) and any(match_quote(q, u)[0] for q in quotes))
            or (asks_liability and _PENAL_UNIT.search(u)))]
        if pick or profile.wants_all:
            pick += [k for k, u in enumerate(units) if k not in pick and len(u) <= (STATUTE_UNIT_CHARS if profile.wants_all else 300)
                     and (profile.wants_all or _EXEMPT_UNIT.search(u))]
        for k in sorted(set(pick)):
            cw = _content_words(units[k])
            sig = _penalty_signature(units[k]) if _PENAL_UNIT.search(units[k]) else set()
            if sig and any(eid in ids and sig <= s for s, ids in said):                # a claim already states this penalty in full
                continue
            same = [v for v in verified if eid in (v.evidence_ids or v.claim.evidence_ids)]
            pooled = set().union(*[_content_words(v.claim.text) for v in same]) if same else set()
            pooled_sig = set().union(*[_penalty_signature(v.claim.text) for v in same]) if same else set()
            if cw and len(cw & pooled) / len(cw) >= 0.85 and sig <= pooled_sig:        # the claims on this provision say it together
                continue
            # a claim already IS this text, word for word, and leaves out none of its penalty
            if any(match_quote(v.claim.text, units[k])[0] and sig <= _penalty_signature(v.claim.text) for v in same):
                continue
            if cw and not any(len(cw & s) / len(cw) >= 0.75 for s in stated):          # not already said by a claim's own text
                out.append(Claim(text=units[k], evidence_ids=[eid], quote=units[k], role="law", claim_id=f"S{len(out) + 1}"))
                stated.append(cw)
    out = out[:STATUTE_TEXT_MAX + (4 if profile.wants_all else 0)]
    if not ablated("companion_provision"):
        out += _companion_provision(question, verified, store)
    for i, c in enumerate(out, 1):
        c.claim_id = f"S{i}"
    ok, _ = verify_claims(out, store.items, question)
    return ok


def _drop_echoes(question: str, verified: List[ClaimVerdict]):
    """A claim that only restates the question adds no legal content; it must not count as a verified answer."""
    from app.agents.verify import _content_words
    qw, keep, echo = _content_words(question), [], []
    for v in verified:
        cw = _content_words(v.claim.text)
        (echo if cw and qw and len(cw & qw) / len(cw) >= 0.8 and len(cw) <= 12 else keep).append(v)
    if keep:
        # With verified legal content beside it, a verified claim in the question's own words IS the direct answer
        # ("Yes, school staff can be punished ..."): it leads the answer instead of being discarded.
        for v in echo:
            v.claim.role = v.claim.role or "answer"
        return [v for v in verified if v in keep or v in echo], []
    drop = [ClaimVerdict(claim=v.claim, supported=False, status="rejected",
                         reasons=["restates the question without adding legal content"], coverage=v.coverage) for v in echo]
    return keep, drop


def _explain_langs(languages, explain, plan: Dict[str, Any], style: Optional[str]) -> List[str]:
    """The languages the explainer will write in; empty when no plain-language version is wanted. Known once the plan exists."""
    langs = [l for l in (languages or []) if l in LANGS]
    if not langs and (explain or (explain is None and plan["language"] != "english")):
        langs = [plan["language"]]
    if style == "simple" and not langs:
        langs = ["english"]                      # simple English = the Outline (explainer) agent on the verified answer
    return langs


def _explain(ctx: RunContext, answer: str, langs: List[str], style: Optional[str] = None) -> Dict[str, str]:
    out: Dict[str, str] = {}
    if not langs:
        ctx.emit("explainer", "skipped", "skipped", "No plain-language version was requested")
        return out
    for lang in langs:
        te = time.time()
        ctx.max_calls = max(ctx.max_calls, ctx.llm_calls + 2)          # the explainer (and its one retry) has its own budget
        ctx.emit("explainer", "started", "working", "Preparing final answer", parent="compliance",
                 input_summary=f"Verified answer, language: {lang}")
        text = run_explainer(ctx, answer, lang, style)
        if text:
            out[lang] = text
            ctx.emit("explainer", "completed", "completed", "Final answer prepared", parent="compliance",
                     duration_ms=(time.time() - te) * 1000, output_summary=f"{lang} version, {len(text.split())} words")
        else:
            ctx.step("explainer", "failed_validation", 0, language=lang)
            ctx.emit("explainer", "failed", "failed", "Plain-language version failed validation",
                     duration_ms=(time.time() - te) * 1000,
                     error="Explainer output was missing or altered the facts; the verified answer is shown unchanged")
    return out


def finalize_review(review_id: str) -> Dict[str, Any]:
    """After a human decision: approved/edited answers get their plain-language versions. Rejected ones get nothing."""
    t = review.get_review(review_id)
    known = events.get_run(t.run_id) is not None
    ctx = RunContext(run_id=t.run_id)
    if known:
        ctx.emit("compliance", "review_decided", "completed", f"Human review decision: {t.status}",
                 parent="human_review")
    if t.status in ("approved", "edited") and t.languages and not t.simple_explanation:
        out = _explain(ctx, t.final_answer, t.languages)
        review.attach_explanations(review_id, out)
    elif known:
        events.close_out(t.run_id, "completed", "Not produced: the answer was rejected" if t.status == "rejected"
                         else "No plain-language version was requested")
    if known:
        events.close_out(t.run_id, "completed", "Not needed")
        ctx.emit("supervisor", "run_completed", "completed", f"Run finished after human review ({t.status})",
                 run_status="completed")
    return review.get_review(review_id).model_dump()
