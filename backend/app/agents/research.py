"""Supervisor (Nexus) planning and the three research agents.

Research agents do not call an LLM: they run the existing hybrid retriever with type filters and keep only
documents of their own kind, so legislation, rules and judgments stay distinguishable in the shared evidence.
"""
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional

from langchain_core.documents import Document

from app.agents import registry
from app.agents.answer_plan import profile_question, retrieval_top_k
from app.agents.evidence import EvidenceStore
from app.agents.llm import RunContext, call_agent
from app.agents.schemas import PlanOutput
from app.rag.hybrid_retriever import _CASE_V, JUDGMENT_INTENT_RE
from app.rag.legal_refs import extract_references
from app.rag.query_filters import DELEGATED_TYPES, QueryFilters, parse_filters
from app.rag.rag_pipeline import detect_query_language
from app.rag.strategies import looks_complex

TOPIC_WORDS = {
    "criminal": r"\b(murder|theft|rape|bail|arrest|fir|offence|offense|punish\w*|imprisonment|bns|bnss|ipc|crpc|cognizable|"
                r"cheating|assault|kidnap\w*|dowry|pocso)\b",
    "constitutional": r"\b(article\s+\d+|fundamental right|constitution\w*|writ|habeas|directive principle)\b",
    "corporate": r"\b(compan(y|ies)|director|shareholder|insolvency|sebi|merger|llp|nclt)\b",
    "tax": r"\b(income tax|gst|tax(es|ation)?|tds|customs|excise)\b",
    "property": r"\b(property|land|tenant|landlord|eviction|lease|rent|registration|easement|transfer of property)\b",
    "family": r"\b(marriage|divorce|maintenance|custody|adoption|succession|hindu|muslim|guardian)\b",
    "labour": r"\b(employee|workman|wages|gratuity|industrial dispute|provident fund|esi|labour|termination)\b",
    "banking": r"\b(rbi|bank(ing)?|cheque|negotiable|loan|nbfc|sarfaesi|dishonour)\b",
    "technology": r"\b(information technology|cyber|data protection|telecom|electronic|digital)\b",
    "civil": r"\b(contract|civil procedure|cpc|limitation|injunction|decree|suit|specific relief|tort)\b",
}
RULES_WORDS = re.compile(r"\b(rules?|regulations?|notifications?|circulars?|gazette|rbi|sebi|master direction|"
                         r"office memorandum|delegated)\b", re.I)
OLD_LAW = re.compile(r"\b(IPC|CrPC|Cr\.P\.C|Indian Penal Code|Code of Criminal Procedure|Indian Evidence Act)\b", re.I)
LANDMARK = re.compile(r"(puttaswamy|d\.?\s?k\.?\s?basu|arnesh\s+kumar|maneka\s+gandhi|kesavananda|shreya\s+singhal|vishaka|"
                      r"navtej|joginder\s+kumar|lalita\s+kumari|bachan\s+singh|olga\s+tellis|a\.?\s?k\.?\s?gopalan|"
                      r"right\s+to\s+privacy|freedom\s+of\s+speech|precedents?|leading\s+cases?)", re.I)
HISTORICAL = re.compile(r"\b(repealed|historical(?:ly)?|formerly|previously|as it stood|before (?:19|20)\d\d|old law|"
                        r"superseded|replaced by|earlier law)\b", re.I)
PERSONAL = re.compile(r"\b(my|our)\s+(case|husband|wife|landlord|employer|father|mother|son|daughter|client|brother|"
                      r"neighbou?r|boss|company)\b", re.I)          # personal context: answered with a general-information note
PERSONAL_ADVICE = re.compile(r"\b(should I|can I be|I was (?:charged|arrested|booked)|I am being|I have been|am I liable|"
                             r"will I (?:get|go|win|lose)|am I (?:guilty|eligible))\b", re.I)   # advice on one's own exposure: human review


SCENARIO = re.compile(r"\b(i|my|me|we|our|someone|somebody|he|she|they|police|employer|landlord|neighbou?r|husband|wife|"
                      r"boss|company|bank)\b.*\b(was|were|has|have|had|did|does|not|without|refus\w+|threat\w+|beat\w+|"
                      r"arrest\w*|stole\w*|cheat\w+|asked|demand\w*|took|taken|fired|harass\w*)\b", re.I)


def _adds_law(question: str, sub: str) -> bool:
    """True when a planner sub-question names an Act or a provision number the user's question does not. The planner model
    may split a question, never decide which statute it is about ("Sections 19 and 21" became "... of the Indian Penal Code")."""
    from app.rag.legal_refs import strong_acts
    have = {a.code for a in strong_acts(question)}
    if any(a.code not in have for a in strong_acts(sub)):
        return True
    num = lambda t: {str(r.get("section_no") or r.get("article_no") or r.get("rule_no") or "") for r in extract_references(t)} - {""}
    return bool(num(sub) - num(question))


def classify_topics(q: str) -> List[str]:
    return [t for t, rx in TOPIC_WORDS.items() if re.search(rx, q, re.I)] or ["other"]


def supervisor_plan(question: str, ctx: RunContext, use_llm: bool = True, style: Optional[str] = None) -> Dict[str, Any]:
    """Deterministic routing; one LLM call (topics + sub-questions) only for multi-part questions."""
    t0 = time.time()
    filters = parse_filters(question)
    refs = extract_references(question)
    topics = classify_topics(question)
    plan: Dict[str, Any] = {
        "question": question, "language": detect_query_language(question),
        "old_law_refs": [(r["act_needle"], str(r["section_no"])) for r in refs
                         if r.get("act_needle") and r.get("section_no")
                         and re.search(r"indian penal code|criminal procedure|evidence act", str(r["act_needle"]), re.I)], "topics": topics, "sub_questions": [question],
        "exact_ref": any(r.get("act_needle") for r in refs), "references": [r.get("raw") for r in refs],
        "wants_case_law": bool(JUDGMENT_INTENT_RE.search(question) or _CASE_V.search(question) or LANDMARK.search(question)) or "judgment" in filters.document_types,
        "wants_rules": bool(RULES_WORDS.search(question)) or bool(filters.document_types & DELEGATED_TYPES),
        "old_law": bool(OLD_LAW.search(question)),
        "historical": bool(HISTORICAL.search(question) or OLD_LAW.search(question)), "personal_advice": bool(PERSONAL_ADVICE.search(question)), "personal_context": bool(PERSONAL.search(question)),
        "states": sorted(filters.jurisdictions), "complex": looks_complex(question), "planner": "deterministic",
    }
    plan["scenario"] = bool(SCENARIO.search(question)) and not plan["exact_ref"]
    from app.agents.evidence import ablated, general_mode
    spot = (plan["complex"] or (general_mode() and plan["scenario"])) and not ablated("redundant_research")      # issue spotting also for situation-style questions
    if spot and use_llm and registry.get_agent("supervisor").enabled and not plan["exact_ref"]:
        out, err = call_agent(ctx, "supervisor", f"Question: {question}", PlanOutput)
        if out:
            plan["planner"] = "llm"
            subs = [s.strip() for s in out.sub_questions if 8 < len(s.strip()) < 400 and not _adds_law(question, s)][:3]
            plan["sub_questions"] = ([question] + [s for s in subs if s != question])[:4] if general_mode() and subs else (subs or [question])
            plan["topics"] = sorted(set(topics) | {t.lower() for t in out.topics if t.lower() in TOPIC_WORDS})
    # Question intelligence: what kind of question is it and how deep must research and analysis go? (deterministic)
    prof = profile_question(question, plan=plan, language=plan["language"])
    plan["profile"] = prof.as_dict()
    plan["top_k"] = retrieval_top_k(prof, style)
    if general_mode() and prof.parts:
        # every comparison side / part of a multi-part question is researched on its own, whatever the planner model returned
        llm_subs = plan["sub_questions"][1:] if plan["planner"] == "llm" else []
        plan["sub_questions"] = list(dict.fromkeys([question] + prof.parts + llm_subs))[:4]
    agents = ["legislation_research"]
    if plan["wants_rules"] and not plan["exact_ref"]:
        agents.append("rules_research")
    if plan["wants_case_law"] or (plan["complex"] and not plan["exact_ref"]):
        agents.append("case_law_research")
    from app.agents.evidence import ablated
    if ablated("redundant_research"):
        agents = ["legislation_research"] + (["case_law_research"] if plan["wants_case_law"] else [])
        plan["sub_questions"] = [question]
    plan["agents"] = [a for a in agents if registry.get_agent(a).enabled]
    plan["why"] = [f"legislation research: always (the law is the evidence base)"] + \
                  (["rules research: the question mentions rules, regulations or notifications"] if "rules_research" in plan["agents"] else []) + \
                  (["case-law research: the question asks for judgments or names a case/landmark topic"] if "case_law_research" in plan["agents"] else []) + \
                  (["issue spotting by the supervisor model: a situation-style or multi-part question"] if plan["planner"] == "llm" else [])
    # Nexus call budget for the stages after planning: analysis + counter-argument + one revision. An exact provision lookup
    # needs only analysis (plus one spare for a retry).
    plan["budget"] = {"max_llm_calls": 2 if plan["exact_ref"] else 3, "deadline_s": 240}
    ctx.step("supervisor", "ok", (time.time() - t0) * 1000, planner=plan["planner"], plan=plan["agents"])
    return plan


# ---- research agents ---------------------------------------------------------------------------------------------

from app.rag.collections import AGENT_COLLECTIONS  # noqa: E402

LEGISLATION_TYPES = {"act", "amendment_act", "repeal_act", "constitution", "statute", "ordinance"}
RULE_TYPES = {"rule", "regulation", "notification", "circular", "order", "schedule", "form"}


def call_tool(agent_id: str, tool: str, fn, *a, **kw):
    """Tool permission gate: an agent may only use tools listed in its registry entry."""
    if tool not in registry.get_agent(agent_id).tools:
        raise PermissionError(f"{agent_id} is not permitted to use tool '{tool}'")
    return fn(*a, **kw)


def _filters(question: str, types: set, states: set, include_repealed: bool, agent_id: str = "") -> QueryFilters:
    return QueryFilters(jurisdictions=set(states), document_types=set(types), strict_types=True,
                        include_repealed=include_repealed, statute_only=("judgment" not in types),
                        collections=AGENT_COLLECTIONS.get(agent_id, ()))


def tool_for(agent_id: str, plan: Dict[str, Any]) -> str:
    if agent_id == "legislation_research":
        return "exact_lookup" if plan["exact_ref"] else "search_legislation"
    return {"rules_research": "search_rules", "case_law_research": "search_judgments"}[agent_id]


TASKS = {"legislation_research": "Searching applicable Acts", "rules_research": "Retrieving regulatory documents",
         "case_law_research": "Searching relevant judgments"}


def research_one(agent_id: str, retriever, question: str, plan: Dict[str, Any], top_k: int = 4) -> List[Document]:
    parsed = parse_filters(question)
    if agent_id == "legislation_research":
        # Exact-provision and generic queries use the retriever's own routing (it already handles named acts).
        return call_tool(agent_id, tool_for(agent_id, plan), retriever.retrieve,
                         question, top_k=top_k, filters=_filters(question, LEGISLATION_TYPES, parsed.jurisdictions,
                                                                  parsed.include_repealed or plan["old_law"],
                                                                  agent_id))
    if agent_id == "rules_research":
        return call_tool(agent_id, "search_rules", retriever.retrieve, question, top_k=top_k,
                         filters=_filters(question, RULE_TYPES, parsed.jurisdictions, parsed.include_repealed, agent_id))
    if agent_id == "case_law_research":
        f = QueryFilters(document_types={"judgment"}, strict_types=True, court_levels=set(parsed.court_levels),
                         year_from=parsed.year_from, year_to=parsed.year_to, collections=AGENT_COLLECTIONS[agent_id])
        return call_tool(agent_id, "search_judgments", retriever.retrieve, question, top_k=top_k, filters=f)
    raise KeyError(agent_id)


ALL_RESEARCH = ["legislation_research", "rules_research", "case_law_research"]
KIND_FOR = {"legislation_research": {"legislation"}, "rules_research": {"rule"}, "case_law_research": {"judgment"}}


def run_research(question: str, plan: Dict[str, Any], retriever, ctx: RunContext) -> EvidenceStore:
    """Independent research agents run in a small thread pool; results join the shared evidence store.

    Events: every planned agent is `queued` when the plan is made and `working` only when a pool thread really starts
    its first job, so a pool narrower than the plan shows true queueing rather than fake parallelism."""
    g = registry.global_settings()
    store = EvidenceStore()
    jobs = [(a, q) for q in plan["sub_questions"] for a in plan["agents"]]
    results: Dict[tuple, Any] = {}
    remaining = {a: sum(1 for j in jobs if j[0] == a) for a in plan["agents"]}
    found = {a: 0 for a in plan["agents"]}
    errors = {a: [] for a in plan["agents"]}
    started: set = set()
    t_first: Dict[str, float] = {}
    lock = threading.Lock()

    for a in ALL_RESEARCH:
        if a not in plan["agents"]:
            ctx.emit(a, "skipped", "skipped", "Not required by the execution plan")
    for a in plan["agents"]:
        ctx.emit(a, "queued", "queued", TASKS[a], parent="supervisor", tool=tool_for(a, plan),
                 input_summary=f"{remaining[a]} sub-question(s)")
    ctx.emit("legal_analysis", "waiting", "waiting", "Waiting for research agents to finish", parent="supervisor",
             waiting_on=list(plan["agents"]))

    def work(job):
        agent, sub = job
        with lock:
            first = agent not in started
            started.add(agent)
            t_first.setdefault(agent, time.time())
        if first:
            ctx.emit("supervisor", "handoff", "completed", "Task assigned", to=agent)
            ctx.emit(agent, "started", "working", TASKS[agent], parent="supervisor", tool=tool_for(agent, plan),
                     input_summary=_short(sub))
        t0 = time.time()
        try:
            docs = research_one(agent, retriever, sub, plan, top_k=int(plan.get('top_k') or 4))
            err = None
        except Exception as e:                       # one failing agent must not sink the run
            docs, err = [], f"{type(e).__name__}: {str(e)[:150]}"
        ms = (time.time() - t0) * 1000
        with lock:
            remaining[agent] -= 1
            found[agent] += len(docs)
            if err:
                errors[agent].append(err)
            last = remaining[agent] == 0
            total, errs, since = found[agent], list(errors[agent]), t_first[agent]
        if docs:
            ctx.emit(agent, "retrieval_completed", "working", f"Retrieved {len(docs)} source(s) for: {_short(sub, 90)}",
                     evidence_count=len(docs), tool=tool_for(agent, plan), duration_ms=ms)
        if last:
            failed = bool(errs) and total == 0
            ctx.emit(agent, "failed" if failed else "completed", "failed" if failed else "completed",
                     errs[0] if failed else TASKS[agent] + " — done", parent="supervisor",
                     duration_ms=(time.time() - since) * 1000, evidence_count=total, tool=tool_for(agent, plan),
                     output_summary=f"{total} source(s) retrieved", error=errs[0] if errs else None)
            if not failed:
                ctx.emit(agent, "handoff", "completed", "Evidence sent to Legal Analysis",
                         to="legal_analysis", evidence_count=total)
        return job, docs, err, ms

    with ThreadPoolExecutor(max_workers=g.max_parallel_research) as pool:
        for job, docs, err, ms in pool.map(work, jobs):
            results[job] = (docs, err)
            ctx.step(job[0], "error" if err else "ok", ms, found=len(docs), error=err)
    store.failures = [(job[0], err) for job, (docs, err) in results.items() if err]     # surfaced to compliance, never silent
    order = {a: i for i, a in enumerate(ALL_RESEARCH)}
    for job in sorted(results, key=lambda j: order[j[0]]):
        docs, _ = results[job]
        store.add_documents(docs, job[0], KIND_FOR[job[0]])
    return store


def _short(s: str, n: int = 160) -> str:
    s = " ".join((s or "").split())
    return s if len(s) <= n else s[:n - 1] + "…"


def case_law_status() -> Dict[str, Any]:
    """Is case-law research real in this deployment? Counts judgment chunks actually present in the corpus store."""
    try:
        from app.rag.corpus_store import get_corpus_store
        docs = get_corpus_store().docs
        n = sum(1 for d in docs if d.metadata.get("document_type") == "judgment")
        return {"operational": n > 0, "judgment_chunks": n,
                "note": "" if n else "No judgments are indexed: case-law research cannot run. Gap reported, nothing invented."}
    except Exception as e:
        return {"operational": False, "judgment_chunks": 0, "note": f"corpus unavailable: {e}"}


def baseline_fallback(question: str, retriever, store: EvidenceStore, want_judgments: bool = False) -> int:
    """Second chance when the typed research agents came back empty (or, for a case-law question, without any
    judgment): run the SAME retriever the baseline RAG uses, with its own parsed filters, and add what it finds. No new
    retrieval system: the retriever already handles named cases, named provisions and lay questions."""
    try:
        docs = retriever.retrieve(question, top_k=4)
    except Exception:
        return 0
    n = 0
    for d in docs:
        agent = "case_law_research" if d.metadata.get("document_type") == "judgment" else "legislation_research"
        n += store.add_documents([d], agent)
    return n
