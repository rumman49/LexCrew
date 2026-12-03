"""Answer styles for the multi-agent workflow.

The style chosen in the chat travels with the run (chat -> runner -> orchestrator -> Scribe). The text is always built
from VERIFIED claims only: `format_answer` is the deterministic composer (also the fallback when the Scribe model's draft
fails validation), and `scribe_ok` is the check a model-written draft must pass before it replaces that composition.
Compliance notes and the disclaimer are never written by a model: they are appended by code under "Important".
"""
import re
from typing import Dict, List, Optional, Tuple

from app.agents.answer_plan import STRUCTURES, QuestionProfile, length_limits, scribe_brief
from app.agents.schemas import ClaimVerdict
from app.agents.verify import numbers

STYLES = ("short", "detailed", "long", "simple", "structured")
DISCLAIMER = "This is legal information from the retrieved sources, not legal advice."
TAG = re.compile(r"\[(E\d+(?:\s*,\s*E\d+)*)\]")
_HEAD = {"english": ("Short answer", "Details", "Important"), "hindi": ("संक्षिप्त उत्तर", "विवरण", "महत्वपूर्ण"),
         "hinglish": ("Short answer", "Details", "Important")}


def normalize_style(style: Optional[str]) -> Optional[str]:
    """None means the legacy plain bullet list (used by older callers and the 'existing system' benchmark)."""
    s = (style or "").strip().lower()
    return s if s in STYLES else None


def _tags(v: ClaimVerdict) -> str:
    return ", ".join(v.evidence_ids or v.claim.evidence_ids)


def _line(v: ClaimVerdict) -> str:
    return f"{v.claim.text.rstrip('.')}. [{_tags(v)}]"


def important_block(notes: List[str], lang: str = "english") -> str:
    h3 = _HEAD.get(lang, _HEAD["english"])[2]
    return "\n".join([f"## {h3}", *[f"- {n}" for n in notes[:6]], f"- {DISCLAIMER}"])


_QUAL = re.compile(r"\b(provided that|provided further|except\w*|unless|exception\w*|subject to|shall not|notwithstanding|"
                   r"only if|only when|provided)\b", re.I)
_PUN = re.compile(r"\b(punish\w*|imprison\w*|fine|death|penalt\w*|liable|liability|for a term|sentence\w*|convict\w*)\b", re.I)
_JPART = {"facts": "Case background", "header": "Case background", "headnote": "Case background", "submissions": "Case background",
          "issues": "Legal question", "analysis": "Court reasoning", "conclusion": "Decision"}


def _ev(evidence, v: ClaimVerdict):
    ids = v.evidence_ids or v.claim.evidence_ids
    return (evidence or {}).get(ids[0]) if ids else None


def _label(evidence, v: ClaimVerdict) -> str:
    e = _ev(evidence, v)
    return e.label() if e else ""


def _groups(items: List[ClaimVerdict], evidence) -> List[Tuple[str, List[ClaimVerdict]]]:
    """Claims grouped by the source they rest on, in first-appearance order."""
    out: Dict[str, List[ClaimVerdict]] = {}
    for v in items:
        out.setdefault(_label(evidence, v) or _tags(v), []).append(v)
    return list(out.items())


def _same(a: str, b: str) -> bool:
    a, b = " ".join(a.lower().split()), " ".join(b.lower().split())
    return bool(a) and bool(b) and (a in b or b in a)


def _quote_line(v: ClaimVerdict) -> str:
    q = " ".join((v.claim.quote or "").split())
    if len(q.split()) < 6 or _same(q, v.claim.text):
        return ""
    return f"  > \"{q[:420]}\" [{_tags(v)}]"


def _qualifying(v: ClaimVerdict) -> bool:
    return bool(_QUAL.search(v.claim.text) or _PUN.search(v.claim.text))


def _structured(verified: List[ClaimVerdict], profile: Optional[QuestionProfile], evidence, question: str) -> List[str]:
    intent = profile.intent if profile else "general"
    heads = list(profile.structure if profile else STRUCTURES["general"])
    tags = ", ".join(dict.fromkeys(i for v in verified for i in (v.evidence_ids or v.claim.evidence_ids)))
    pointer = f"The conclusion rests only on the verified sources cited above [{tags}]."
    buckets: Dict[str, List[str]] = {h: [] for h in heads}
    lead, rest = (verified[0], verified[1:]) if verified else (None, [])

    def put(h, v):
        buckets[h].append(f"- {_line(v)}")

    if intent in ("provision", "punishment", "definition"):
        h_main, h_cond, h_pun = heads
        for v in verified:
            put(h_pun if _PUN.search(v.claim.text) and v is not lead else h_cond if _QUAL.search(v.claim.text) and v is not lead
                else h_main, v)
    elif intent == "procedure":
        h_proc, h_steps, h_req, h_out = heads
        for v in verified:
            put(h_proc if v is lead else h_req if _QUAL.search(v.claim.text) else h_out if _PUN.search(v.claim.text) else h_steps, v)
        buckets[h_steps] = [f"{i}. " + x[2:] for i, x in enumerate(buckets[h_steps], 1)]
    elif intent == "judgment":
        h_bg, h_q, h_reason, h_dec = heads
        for v in verified:
            e = _ev(evidence, v)
            put(_JPART.get(getattr(e, "judgment_part", "") or "", h_q if not e or e.kind != "judgment" else h_reason), v)
    elif intent == "comparison":
        h_cmp, h_diff, _h_sim, h_conc = heads
        for label, group in _groups(verified, evidence):
            main = [g for g in group if not _qualifying(g)] or group[:1]
            for g in main:
                buckets[h_cmp].append(f"- **{label}**: {_line(g)}" if label else f"- {_line(g)}")
            for g in group:
                if g not in main:
                    buckets[h_diff].append(f"- **{label}**: {_line(g)}" if label else f"- {_line(g)}")
        buckets[h_conc] = [pointer]
    else:                                                  # issue -> rule -> conclusion (also the default)
        h_issue, h_rule, h_conc = heads[0], heads[1], heads[-1]
        buckets[h_issue] = [question.strip() if question.strip() else (_line(lead) if lead else "")]
        use = rest if (question.strip() or len(verified) == 1) and rest else (rest or verified)
        for v in use:
            put(h_rule, v)
        if question.strip() and lead is not None and rest:
            buckets[h_rule] = [f"- {_line(lead)}"] + buckets[h_rule]
        buckets[h_conc] = [pointer]
    out: List[str] = []
    for h in heads:
        body = buckets.get(h) or []
        if body or intent in ("general", "scenario", "rights", "multi_part"):
            out += [f"## {h}", *body, ""]
    return out


def format_answer(verified: List[ClaimVerdict], notes: List[str], style: Optional[str], lang: str = "english",
                  sources: str = "", *, profile: Optional[QuestionProfile] = None, evidence=None, question: str = "") -> str:
    """Deterministic styled composition from VERIFIED claims only (also the fallback when a model draft fails validation).
    The styles differ in the information they carry, not just in wording: Short keeps the direct answer plus every
    qualification; Detailed adds the remaining verified statements grouped by source; Long adds source sub-headings and the
    verbatim source passages; Structured chooses headings that fit the question. `style=None` keeps the legacy bullet list."""
    style = normalize_style(style)
    if style is None:
        lines = [f"- {_line(v)}" for v in verified] + [f"- Note: {c}" for c in notes[:3]]
        return "\n".join(lines)
    h1, h2, _ = _HEAD.get(lang, _HEAD["english"])
    if style == "structured":
        out = _structured(verified, profile, evidence, question)
    else:
        lead, rest = verified[:1], verified[1:]
        if style == "short":
            keep = lead + [v for v in rest if _qualifying(v)]
            out = [f"## {h1}", " ".join(_line(v) for v in keep), ""]
        else:
            out = [f"## {h1}", " ".join(_line(v) for v in lead), ""]
            if rest:
                out.append(f"## {h2}")
                groups = _groups(rest, evidence)
                if style == "long":
                    for label, group in groups:
                        out.append(f"### {label}" if label and not label.startswith("E") else "")
                        for v in group:
                            out.append(f"- {_line(v)}")
                            q = _quote_line(v)
                            if q:
                                out.append(q)
                        out.append("")
                    if not groups:
                        out.append("")
                else:
                    many = len(groups) > 1
                    for label, group in groups:
                        if many and label and not label.startswith("E"):
                            out.append(f"**{label}**")
                        out += [f"- {_line(v)}" for v in group]
                        out.append("")
    if sources and style in ("long", "structured"):
        out += [sources.strip(), ""]
    out.append(important_block(notes, lang))
    return "\n".join(out)


# kept for callers that read the old table; the real brief is built per question by answer_plan.scribe_brief
STYLE_BRIEF = {
    "short": "A concise answer that keeps every qualification.",
    "detailed": "A short answer, then a properly explained Details section.",
    "long": "A comprehensive explanation with sub-headings.",
    "simple": "Very plain English a non-lawyer understands. Keep section numbers exact.",
    "structured": "Headings chosen for the question.",
}


def scribe_user_prompt(question: str, verified: List[ClaimVerdict], style: str, profile: Optional[QuestionProfile] = None,
                       evidence=None) -> str:
    """What the Scribe receives: ALL verified statements (with their source and, for fuller styles, the verbatim passage they
    were verified against) and the style brief built for this question. No unverified evidence text is ever passed."""
    profile = profile or QuestionProfile()
    rows = []
    for i, v in enumerate(verified, 1):
        src = _label(evidence, v)
        row = f"{i}. {v.claim.text.rstrip('.')}. [{_tags(v)}]" + (f"  (source: {src})" if src else "")
        if style in ("long", "structured", "detailed") and _quote_line(v):
            row += f'\n   verified passage: "{" ".join(v.claim.quote.split())[:420]}"'
        rows.append(row)
    heading_rule = ("Write ONLY the answer body in Markdown starting with a '## ' heading. " if style == "structured" else
                    "Write ONLY the answer body in Markdown starting with the heading '## Short answer'"
                    + ("." if style == "short" else "; then '## Details'. ")
                    )
    return (f"Question: {question}\n\nVERIFIED STATEMENTS (the only facts you may use; cover every one of them):\n"
            + "\n".join(rows) + f"\n\nStyle: {style}. {scribe_brief(profile, style)}\n{heading_rule}"
            "Copy each statement's [E#] tag next to the words that rely on it. Do not add facts, numbers, sections, cases or "
            "advice. Never repeat a sentence. Do not write an 'Important' section or a disclaimer: the system adds them. "
            "Finish every sentence; the answer must end cleanly.")


_STEM = re.compile(r"[a-zऀ-ॿ]{4,}")


def _stems(text: str) -> set:
    return {w[:5] for w in _STEM.findall(TAG.sub("", text.lower()))}


def uncovered_claims(text: str, verified: List[ClaimVerdict], threshold: float = 0.4) -> List[str]:
    """Verified statements whose content does not appear in the draft (a model that silently drops a qualification)."""
    have, missing = _stems(text), []
    for v in verified:
        cw = _stems(v.claim.text)
        if cw and len(cw & have) / len(cw) < threshold:
            missing.append(v.claim.text[:60])
    return missing


def scribe_ok(text: str, verified: List[ClaimVerdict], notes: List[str], style: Optional[str] = None,
              profile: Optional[QuestionProfile] = None, truncated: bool = False) -> Tuple[bool, str]:
    """Deterministic gate for a model-written draft. Returns (accepted, reason). A refused draft is replaced by the
    deterministic layout, which carries every verified claim, so a refusal never costs the user any information."""
    t = (text or "").strip()
    if not t:
        return False, "empty draft"
    if truncated:
        return False, "the model hit its token limit: the draft is cut off"
    if not re.search(r"[.!?।)\]\"”*`|]\s*$", t):
        return False, "the draft ends in the middle of a sentence"
    allowed = {i for v in verified for i in (v.evidence_ids or v.claim.evidence_ids)}
    used = {i.strip() for m in TAG.findall(t) for i in m.split(",")}
    if not used:
        return False, "no evidence tags"
    if used - allowed:
        return False, f"unknown evidence tags {sorted(used - allowed)}"
    missing = allowed - used
    if missing:
        return False, f"dropped evidence tags {sorted(missing)}"
    src = " ".join(v.claim.text for v in verified)
    src_full = src + " " + " ".join(v.claim.quote for v in verified)       # a verified passage may legitimately be quoted
    n_out, n_src = numbers(TAG.sub("", t)), numbers(src)
    if n_out - numbers(src_full):
        return False, f"numbers not in the verified statements: {sorted(n_out - numbers(src_full))[:5]}"
    if n_src - n_out:
        return False, f"verified numbers missing from the draft: {sorted(n_src - n_out)[:5]}"
    heads = [h.strip().lower() for h in re.findall(r"(?m)^[ \t]{0,3}##(?!#)\s*(.+?)\s*$", t)]
    structure = [h.lower() for h in (profile.structure if profile else STRUCTURES["general"])]
    want = {"short": ["short answer"], "detailed": ["short answer", "details"], "long": ["short answer", "details"],
            "structured": structure}.get(style or "")
    if want:
        if not heads or any(h not in want for h in heads) or len(set(heads)) != len(heads):
            return False, f"headings {heads} do not match the {style} layout"
        if style != "structured" and heads[0] != want[0]:
            return False, f"headings {heads} do not match the {style} layout"
        if not t.lstrip().startswith("##"):
            return False, "text before the first heading"
        for blk in re.split(r"(?m)^[ \t]{0,3}##(?!#).*$", t)[1:]:
            if not blk.strip():
                return False, "a heading with no content"
    sents = [" ".join(x.lower().split()) for x in re.split(r"(?<=[.!?])\s+|\n+", TAG.sub("", t)) if len(x.split()) > 6]
    if len(sents) != len(set(sents)):
        return False, "repeats the same sentence"
    if re.search(r"(?im)^\s*#+\s*(important|disclaimer)", t):
        return False, "wrote its own Important section"
    lim = length_limits(style)
    base = len(src_full) if style == "long" else len(src)
    if len(t) > lim["over"] * base + lim["plus"]:
        return False, f"far longer than the verified statements ({style})"
    gone = uncovered_claims(t, verified)
    if gone:
        return False, f"leaves out verified statement(s): {gone[:2]}"
    return True, ""
