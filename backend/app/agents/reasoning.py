"""LLM-backed agents (analysis, opposing counsel, explainer) and the deterministic Compliance agent."""
import json
import re
from typing import Any, Dict, List, Optional

from app.agents import registry
from app.agents.answer_plan import (QuestionProfile, analysis_tokens, coverage_instruction, ctx_budget, estimate_tokens,
                                    prompt_item_count, scribe_tokens)
from app.agents.evidence import EvidenceStore, format_for_prompt
from app.agents.llm import RunContext, call_agent, stream_text
from app.agents.schemas import (AnalysisOutput, Claim, ClaimVerdict, EvidenceItem, ExplainerOutput, Objection,
                                OpposingOutput)
from app.agents.verify import match_quote, numbers

PROMPT_ITEMS = 4
LANG_NAME = {"english": "simple English", "hindi": "simple Hindi (Devanagari script)",
             "hinglish": "simple Hinglish (Hindi in Roman script)"}


def _claims_json(claims: List[Claim]) -> str:
    return json.dumps([c.model_dump() for c in claims], ensure_ascii=False)


def evidence_chars_budget(g, want_out: int, system: str, extra_chars: int = 0) -> int:
    """Characters of evidence that still fit the context after the answer budget, the system prompt and the rest of the
    prompt. The context may grow to `max_num_ctx`; below the floor the evidence is compressed by relevance, never cut blind."""
    cap = max(g.num_ctx, g.max_num_ctx)
    avail = cap - want_out - estimate_tokens(len(system)) - estimate_tokens(extra_chars) - 160
    return int(max(2400, min(9000, avail * 3.2)))


def run_analysis(ctx: RunContext, question: str, store: EvidenceStore, prior: Optional[List[Claim]] = None,
                 objections: Optional[List[Objection]] = None, wants_judgments: bool = False,
                 style: Optional[str] = None, profile: Optional[QuestionProfile] = None) -> Optional[AnalysisOutput]:
    """With a `profile` the analysis adapts to the question and the selected style: how many evidence items it reads, how
    much of each, how many claims it should extract and how many tokens it may use. Without one (legacy callers) the old
    fixed budget applies."""
    g, agent = registry.global_settings(), registry.get_agent("legal_analysis")
    n_items = prompt_item_count(profile, style, len(store.items)) if profile else PROMPT_ITEMS
    items = store.top(n_items, wants_judgments)
    want_out = max(agent.max_tokens, analysis_tokens(profile, style)) if profile else agent.max_tokens
    tail = ""
    if prior is not None:
        tail = (f"\nDRAFT CLAIMS:\n{_claims_json(prior)}\n\nOBJECTIONS FROM OPPOSING COUNSEL:\n"
                f"{json.dumps([o.model_dump() for o in objections or []], ensure_ascii=False)}\n"
                "Revise the draft: remove or correct claims the objections show to be wrong, add a caveat for valid "
                "gaps, keep every quote verbatim from the evidence. Return the full revised JSON.")
    depth = ("\n" + coverage_instruction(profile, style) + "\n") if profile else ""
    total = evidence_chars_budget(g, want_out, agent.system_prompt, len(tail) + len(depth) + len(question)) if profile else None
    user = f"Question: {question}\n{depth}\nEVIDENCE:\n{format_for_prompt(items, query=question, total=total)}\n{tail}"
    b = ctx_budget(g.num_ctx, len(user), len(agent.system_prompt), want_out, g.max_num_ctx) if profile else {}
    out, _ = call_agent(ctx, "legal_analysis", user, AnalysisOutput, essential=prior is None,   # the first analysis is never budget-limited
                        max_tokens=b.get("max_tokens"), num_ctx=b.get("num_ctx"))
    return out


def run_opposing(ctx: RunContext, question: str, store: EvidenceStore, claims: List[Claim],
                 wants_judgments: bool = False, n_items: int = PROMPT_ITEMS) -> List[Objection]:
    if not registry.get_agent("opposing_counsel").enabled or not claims:
        return []
    user = (f"Question: {question}\n\nEVIDENCE:\n{format_for_prompt(store.top(n_items, wants_judgments), query=question)}\n\n"
            f"DRAFT CLAIMS:\n{_claims_json(claims)}")
    out, _ = call_agent(ctx, "opposing_counsel", user, OpposingOutput)
    if not out:
        return []
    by = {e.id: e for e in store.items}
    result = []
    # An objection may only point at evidence that exists (unknown ids are dropped, not trusted) AND must quote the evidence it
    # relies on. Without a quote that matches the cited text, the objection is kept as a low-severity note: it cannot hold an answer.
    for o in out.objections:
        if not o.issue.strip():
            continue
        ids = [i for i in o.evidence_ids if i in by]
        pool = [by[i] for i in ids] or list(by.values())
        backed = bool(o.quote.strip()) and any(match_quote(o.quote, e.text)[0] for e in pool)
        result.append(Objection(issue=(o.issue if backed else "(no verifiable evidence quote) " + o.issue)[:400],
                                severity=o.severity if backed else "low", evidence_ids=ids, quote=o.quote if backed else ""))
    return result[:6]


def compose_answer(verified: List[ClaimVerdict], notes: List[str]) -> str:
    """The user-facing answer is built ONLY from verified claims plus deterministic compliance notes; free-form model
    text is never shown."""
    lines = [f"- {v.claim.text.rstrip('.')}. [{', '.join(v.evidence_ids or v.claim.evidence_ids)}]" for v in verified]
    for c in notes[:3]:
        lines.append(f"- Note: {c}")
    return "\n".join(lines)


_TAG = re.compile(r"\[E\d+(?:,\s*E\d+)*\]")


def run_explainer(ctx: RunContext, answer: str, language: str, style: Optional[str] = None) -> Optional[str]:
    """Simple-language rendering of a VERIFIED answer. Rejected if it adds numbers or drops/invents evidence tags.
    The token budget follows the length of the answer being rewritten, so a long answer is not cut off."""
    if not registry.get_agent("explainer").enabled or not answer:
        return None
    g, agent = registry.global_settings(), registry.get_agent("explainer")
    user = f"Language: {LANG_NAME.get(language, 'simple English')}\n\nVERIFIED ANSWER:\n{answer}"
    if style == "simple" or language == "english":
        user += ("\n\nWrite it so a person with no legal training understands it. When a legal term first appears, explain it in a few "
                 "plain words next to it. Keep every condition, exception and punishment exactly as qualified, and keep the headings.")
    factor = 2.6 if language in ("hindi",) else 1.5            # Devanagari costs more tokens per word than English
    want = max(agent.max_tokens, int(estimate_tokens(len(answer)) * factor) + 160)
    b = ctx_budget(g.num_ctx, len(user), len(agent.system_prompt), want, g.max_num_ctx)
    for _ in range(2):
        out, _err = call_agent(ctx, "explainer", user, ExplainerOutput, max_tokens=b["max_tokens"], num_ctx=b["num_ctx"])
        if not out:
            return None
        text = out.explanation.strip()
        if numbers(text) <= numbers(answer) and set(re.findall(r"E\d+", " ".join(_TAG.findall(text)))) <= \
                set(re.findall(r"E\d+", answer)):
            return text
        user += "\nYour explanation added numbers or evidence tags that are not in the verified answer. Use only those."
    return None


def run_scribe(ctx: RunContext, question: str, verified: List[ClaimVerdict], notes: List[str], style: str,
               profile: Optional[QuestionProfile] = None, evidence=None):
    """Scribe: the model writes the answer body from VERIFIED statements and its tokens are streamed as they are produced.
    Returns (text, reason): text is the accepted draft, or None with the reason it was refused (the caller then uses the
    deterministic composition and tells the viewers to discard the streamed draft). The token budget comes from how much
    verified material the style must express; a draft that still hit its limit is refused, never shown cut off."""
    from app.agents.answer_style import scribe_ok, scribe_user_prompt
    agent = registry.get_agent("scribe")
    if not agent.enabled or not verified:
        return None, "scribe disabled or nothing verified"
    profile = profile or QuestionProfile()
    g = registry.global_settings()
    user = scribe_user_prompt(question, verified, style, profile, evidence)
    words = sum(len(v.claim.text.split()) for v in verified)
    qwords = sum(len((v.claim.quote or "").split()) for v in verified)
    want = max(agent.max_tokens, scribe_tokens(profile, style, words, qwords))
    b = ctx_budget(g.num_ctx, len(user), len(agent.system_prompt), want, g.max_num_ctx)
    text = stream_text(ctx, "scribe", agent.system_prompt, user, max_tokens=b["max_tokens"], num_ctx=b["num_ctx"])
    if text is None:
        return None, "the writing model produced no usable output"
    ok, why = scribe_ok(text, verified, notes, style, profile, truncated=bool(ctx.truncated.get("scribe")), evidence=evidence)
    return (text, "") if ok else (None, why)


# ---- Compliance (deterministic) -----------------------------------------------------------------------------------

def run_compliance(plan: Dict[str, Any], verified: List[ClaimVerdict], rejected: List[ClaimVerdict],
                   used: List[EvidenceItem], objections: List[Objection], status_notes: List[str],
                   conflicts: List[str], gaps: List[str], mapping_verified: bool,
                   amendments: Optional[List[str]] = None) -> Dict[str, Any]:
    """Deterministic risk triage. Human review is reserved for genuinely uncertain, conflicting or high-risk answers:
    repealed law presented without a historical question, differing texts of one provision, an old-law mapping that
    cannot be verified, or a high-severity objection that points at evidence the answer actually uses.
    A partly rejected draft is NOT a reason for review: the unsupported claims are removed and the rest is answered."""
    flags: List[str] = []
    review: List[str] = []
    notes: List[str] = []          # deterministic text only: the only compliance text allowed into the answer
    if not verified:
        return {"risk": "high", "flags": ["No claim could be verified against retrieved evidence."], "answer_notes": [],
                "requires_human_review": False, "review_reasons": [], "decline": True, "disclaimer": DISCLAIMER}
    if rejected:
        dropped = sum(v.status == "rejected" for v in rejected)
        unsure = len(rejected) - dropped
        flags.append(f"{dropped} drafted claim(s) rejected as unsupported and {unsure} held back as needing further "
                     "verification; none of them is in the answer.")
        notes.append(f"{len(rejected)} drafted statement(s) could not be verified against the sources and were left out.")
    if status_notes:
        flags += status_notes
        notes.append("Part of this answer rests on law the corpus records as repealed or no longer in force.")
        if not plan.get("historical"):
            review.append("Answer relies on law that is recorded as repealed or historical.")
    flags += amendments or []
    notes += amendments or []
    for c in conflicts:
        flags.append(c)
        notes.append(c)
        if c.startswith("Two different texts"):
            review.append("Conflicting texts of the same provision were retrieved.")
    used_ids = {e.id for e in used}
    from app.agents.verify import _content_words

    seen_issues: set = set()

    def _overlap(o: Objection, text: str) -> bool:
        ow, cw = _content_words(o.issue), _content_words(text)
        return bool(ow) and len(ow & cw) >= 2        # two distinctive shared words: the objection is about this claim

    def _still_contests_answer(o: Objection) -> bool:
        """CORROBORATED-OBJECTION RULE. A model's "high" objection holds the answer for a lawyer only when a deterministic
        check backs it; otherwise it is recorded as a flag. Corroboration means one of:
          1. conflicting or mixed authorities were detected;
          2. the answer rests on law recorded as repealed/historical;
          3. the objection targets a claim the checker could only verify weakly (no quote match and coverage < 75%),
             or a claim it held back as needing further verification;
          4. it is about an exception/proviso/limitation AND the evidence really contains such language that the
             targeted claim does not carry.
        'Not supported by the evidence' disputes of a strongly verified claim are the checker's job and never hold."""
        if conflicts or status_notes:
            return True
        if any(v.status == "needs_check" and _overlap(o, v.claim.text) for v in rejected):
            return True
        targets = [v for v in verified if _overlap(o, v.claim.text)]
        if any("quote" not in v.basis and v.coverage < 0.75 for v in targets):
            return True
        if _EXCEPTION_OBJ.search(o.issue) and any(
                _EXCEPTION_TEXT.search(e.text) and not _EXCEPTION_TEXT.search(v.claim.text)
                for e in used for v in targets):
            return True
        return False

    for o in objections:
        key = " ".join(o.issue.lower().split())[:120]
        if key in seen_issues:
            continue                                # the same objection repeated per claim counts once
        seen_issues.add(key)
        if o.severity == "high" and used_ids & set(o.evidence_ids) and _still_contests_answer(o):
            review.append(f"Unresolved high-severity objection: {o.issue[:160]}")
        elif o.severity == "high" and used_ids & set(o.evidence_ids):
            flags.append(f"Uncorroborated objection (no deterministic check backs it, so it does not hold the answer): "
                         f"{o.issue[:120]}")
        elif o.severity in ("medium", "high"):
            flags.append(f"Opposing counsel noted: {o.issue[:160]}")
    if plan.get("old_law") and not mapping_verified:
        msg = ("The question refers to the IPC/CrPC/Evidence Act. No verified old-to-new section mapping is available, "
               "so none is asserted.")
        flags.append(msg)
        notes.append(msg)
        if any("nyaya" in e.title.lower() or "nagarik" in e.title.lower() or "sakshya" in e.title.lower() for e in used):
            review.append("Old-law to new-law correspondence cannot be verified.")
    if plan.get("personal_advice"):
        review.append("The question seeks advice on a personal legal exposure.")
    if plan.get("personal_advice") or plan.get("personal_context"):
        flags.append("The question describes a personal situation.")
        notes.append("This is general legal information from the sources above, not advice on your specific case; "
                     "a lawyer should look at the facts.")
    if any(e.kind == "judgment" for e in used):
        flags.append("Case-law statements come from retrieved judgment text; confirm the citation in an official report.")
        if any(not e.citation for e in used if e.kind == "judgment"):
            flags.append("At least one judgment has no recorded citation.")
    for n in completeness_notes(plan, verified, used):
        flags.append(n)
        notes.append(n)
    flags += gaps
    notes += gaps
    risk = "high" if review else ("medium" if flags else "low")
    return {"risk": risk, "flags": flags, "answer_notes": notes, "requires_human_review": bool(review), "review_reasons": review,
            "decline": False, "disclaimer": DISCLAIMER}


_EXCEPTION_OBJ = re.compile(r"\b(exception|exceptions|proviso|provisos|unless|except|limitation|limitations|condition|conditions|"
                            r"qualif\w+|does not account|ignores?|omit\w*)\b", re.I)
_EXCEPTION_TEXT = re.compile(r"\b(provided that|provided further|except|unless|exception|notwithstanding|subject to)\b", re.I)
_SUPPORT_DISPUTE = re.compile(r"(not supported|unsupported|not (?:in|found in) the (?:evidence|text|source)|does not (?:accurately )?"
                              r"(?:reflect|match|support)|misinterpret|no evidence)", re.I)
_ASKS_PUNISHMENT = re.compile(r"\b(punish\w*|sentence|imprisonment|penalt\w*|jail|fine)\b", re.I)
_HAS_PUNISHMENT = re.compile(r"\b(imprison\w*|fine|death|punish\w*|penalt\w*|liable)\b", re.I)


def completeness_notes(plan: Dict[str, Any], verified: List[ClaimVerdict], used: List[EvidenceItem]) -> List[str]:
    """Final-answer checklist, deterministic: what the question asked for that the verified answer does NOT contain.
    The gap is disclosed instead of being filled from memory."""
    q, out = plan.get("question") or "", []
    if q and _ASKS_PUNISHMENT.search(q) and not any(_HAS_PUNISHMENT.search(v.claim.text) for v in verified):
        out.append("The question asks about punishment, but no verified statement of the punishment was found in the retrieved text.")
    if plan.get("wants_case_law") and not any(e.kind == "judgment" for e in used):
        out.append("The question asks for judgments, but no judgment could be verified for it; none is cited and none is inferred.")
    from app.agents.research import LANDMARK
    for m in {x.group(0).lower() for x in LANDMARK.finditer(q)}:
        words = [w for w in re.findall(r"[a-z]{3,}", m) if w not in ("right", "privacy", "freedom", "speech", "leading", "cases", "case", "precedent", "precedents")]
        if words and not any(e.kind == "judgment" and all(w in e.title.lower() for w in words) for e in used):
            out.append(f"The judgment named in the question ('{m}') was not itself retrieved; any case-law text above comes "
                       "from other judgments and must not be read as that case's holding.")
    if plan.get("wants_rules") and not any(e.kind == "rule" for e in used):
        out.append("The question refers to rules or regulations, but none was verified; only the Act text above is relied on.")
    return out


DISCLAIMER = ("Research aid based on the retrieved texts only; not legal advice and not a substitute for a "
              "qualified advocate. Verify currency of the law before relying on it.")
