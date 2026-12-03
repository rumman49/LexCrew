"""Question intelligence and answer policy: ONE place that decides, for any question, how much evidence to retrieve, how deep
the analysis must go, how many tokens each stage needs and which structure the answer should have.

Everything here is deterministic (regex + counts, no model call). Nothing is keyed to a particular Act, section or question:
the inputs are the question's *shape* (definition / provision / comparison / procedure / judgment / scenario / multi-part ...),
its complexity and the selected answer style. The same policy feeds retrieval depth, the analysis prompt, the Scribe prompt,
the validation of the Scribe draft and the deterministic fallback layout, so the style can never be lost between stages.
"""
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

STYLE_NAMES = ("short", "detailed", "long", "simple", "structured")

# ---- question shape ------------------------------------------------------------------------------------------------
_COMPARE = re.compile(r"\b(difference|differences|differ|differs|compare|compared|comparison|distinguish|versus|vs\.?|"
                      r"similarit\w+|contrast)\b|अंतर|फर्क|तुलना|\b(?:antar|farak|fark)\b", re.I)
_COMPARE_SIDES = re.compile(r"(?:difference[s]?\s+between|compare|comparison\s+(?:of|between)|distinguish\s+between|"
                            r"contrast)\s+(.+?)\s+(?:and|vs\.?|versus|with|&|aur)\s+(.+?)\s*[?.!]*$", re.I)
_VS_SIDES = re.compile(r"^(.+?)\s+(?:vs\.?|versus)\s+(.+?)\s*[?.!]*$", re.I)
_PROCEDURE = re.compile(r"\b(procedure|process|steps?|how (?:to|do|can|does|should)|how is|how are|file an? |filing|"
                        r"apply for|appeal|bail application|kaise|prakriya)\b|कैसे|प्रक्रिया", re.I)
_DEFINITION = re.compile(r"\b(what is|what are|what does .{1,60} mean|define|definition|meaning of|explain the term|"
                         r"kya hai|kya hota hai)\b|क्या है|क्या होता|परिभाषा|मतलब", re.I)
_PUNISH = re.compile(r"\b(punish\w*|penalt\w*|sentence|imprisonment|jail|fine|saza|dand)\b|सज़ा|सजा|दंड|दण्ड", re.I)
_RIGHTS = re.compile(r"\b(rights?|entitle\w*|obligations?|dut(?:y|ies)|liabilit\w+|remed(?:y|ies)|can I|am I allowed)\b|अधिकार", re.I)
_ALL = re.compile(r"\b(all|every|each|complete(?:ly)?|entire|full(?:y)?|list (?:of )?all|sub-?sections?|clauses?|"
                  r"provisos?|ingredients?|exceptions?)\b", re.I)
_ALL_STRONG = re.compile(r"\b(all|every|each|entire|complete|full text|list all|all the)\b[^?.]{0,40}\b(sub-?sections?|clauses?|"
                         r"provisos?|exceptions?|ingredients?|parts?|illustrations?|explanations?)\b|"
                         r"\b(sub-?sections?|clauses?|provisos?|exceptions?|ingredients?)\b[^?.]{0,30}\b(of|in|under)\b", re.I)
_NUMBERED = re.compile(r"(?:^|\s)(?:\(\s*[a-d1-4]\s*\)|[1-4][.)])\s+(?=\S)")
_AND_ALSO = re.compile(r"\b(?:and also|as well as|in addition|also explain|and what|and how|and whether|and which|and when|"
                       r"and who)\b", re.I)

# Structures offered to the "structured" style; the question picks one (never one template for everything).
STRUCTURES: Dict[str, List[str]] = {
    "general": ["Issue", "Rule", "Application", "Conclusion"],
    "provision": ["Provision", "Sub-sections and conditions", "Punishment and consequences"],
    "punishment": ["Provision", "Sub-sections and conditions", "Punishment and consequences"],
    "definition": ["Definition", "Conditions and exceptions", "Consequences"],
    "comparison": ["Provisions compared", "Differences", "Similarities", "Conclusion"],
    "judgment": ["Case background", "Legal question", "Court reasoning", "Decision"],
    "procedure": ["Procedure", "Steps", "Requirements", "Outcome"],
    "scenario": ["Issue", "Rule", "Application", "Conclusion"],
    "rights": ["Issue", "Rule", "Application", "Conclusion"],
    "multi_part": ["Issue", "Rule", "Application", "Conclusion"],
}

INTENT_GUIDE = {
    "definition": "State the definition first, then the conditions or ingredients, then exceptions and consequences if the evidence has them.",
    "provision": "Cover the provision as written: its main rule, each sub-section or clause the evidence contains, its provisos and exceptions, and the punishment or consequence.",
    "punishment": "State the punishment or penalty exactly, then the conditions, grades or alternatives attached to it, then related provisions in the evidence.",
    "comparison": "Cover EACH item being compared from its own evidence, then the meaningful differences and the similarities. Do not just define both.",
    "judgment": "Follow the court's own route: the facts (as facts), the legal question, the court's reasoning, and the decision. Never present counsel's submissions as the court's finding.",
    "procedure": "Give the steps in the order the law requires them, with the requirement and the time or authority attached to each step, then the outcome.",
    "scenario": "Identify the legal issue(s) the facts raise, state the provision that governs each, and apply it only as far as the evidence allows.",
    "rights": "State the right or duty, who holds it, its conditions and limits, and the remedy if the evidence provides one.",
    "multi_part": "Answer EVERY part of the question separately and label each part; do not leave any part unanswered.",
    "general": "Answer the question directly, then support it with the conditions, exceptions and consequences the evidence contains.",
}


@dataclass
class QuestionProfile:
    intent: str = "general"
    parts: List[str] = field(default_factory=list)       # standalone sub-questions (comparison sides, multi-part parts)
    n_refs: int = 0                                      # statutory references named in the question
    exact_ref: bool = False
    wants_all: bool = False                              # the user asked for every sub-section / clause / exception
    wants_case_law: bool = False
    complexity: int = 0                                  # 0 simple fact ... 3 many-part / judgment / scenario
    language: str = "english"
    structure: List[str] = field(default_factory=lambda: list(STRUCTURES["general"]))

    @classmethod
    def from_dict(cls, d: Optional[dict]) -> "QuestionProfile":
        d = d or {}
        known = {k: d[k] for k in ("intent", "parts", "n_refs", "wants_all", "complexity", "language", "structure") if k in d}
        return cls(**known)

    def as_dict(self) -> dict:
        return {"intent": self.intent, "parts": self.parts, "n_refs": self.n_refs, "wants_all": self.wants_all,
                "complexity": self.complexity, "structure": self.structure, "language": self.language}


def _clean(s: str) -> str:
    return " ".join((s or "").strip(" ,;:.?!").split())


def split_parts(q: str, n_refs: int = 0) -> List[str]:
    """Deterministic split of a question into the things that each need their own evidence. [] means one single question."""
    q = (q or "").strip()
    m = _COMPARE_SIDES.search(q) or _VS_SIDES.search(q)
    if m and n_refs < 2:                                  # two named provisions are retrieved together by the retriever itself
        a, b = _clean(m.group(1)), _clean(m.group(2))
        if 2 < len(a) < 120 and 2 < len(b) < 120:
            return [a, b]
    segs = [s.strip() for s in re.split(r"\?+\s+", q) if len(s.strip()) > 10]
    if len(segs) >= 2:
        return [_clean(s) for s in segs[:4]]
    if _NUMBERED.search(q):
        pieces = [p for p in _NUMBERED.split(q) if len(p.strip()) > 10]
        if len(pieces) >= 3:                              # first piece is the lead-in
            return [_clean(p) for p in pieces[1:5]]
    m2 = _AND_ALSO.search(q)
    if m2 and m2.start() > 15 and len(q) - m2.end() > 8:
        return [_clean(q[:m2.start()]), _clean(q[m2.end():])]
    return []


def profile_question(question: str, *, plan: Optional[dict] = None, language: str = "english") -> QuestionProfile:
    """What is being asked, what shape is it, and how hard is it? `plan` is the supervisor's plan (references, judgment intent,
    scenario flag, complexity) so the same facts are never re-derived differently in two places."""
    q = (question or "").strip()
    plan = plan or {}
    refs = [r for r in (plan.get("references") or []) if r]
    exact = bool(plan.get("exact_ref"))
    parts = split_parts(q, len(refs))
    comparing = bool(_COMPARE.search(q)) and (len(parts) == 2 or len(refs) >= 2 or bool(re.search(r"\bbetween\b", q, re.I)))
    if comparing:
        intent = "comparison"
    elif plan.get("wants_case_law"):
        intent = "judgment"
    elif plan.get("scenario"):
        intent = "scenario"
    elif len(parts) >= 2 or len(refs) >= 3:
        intent = "multi_part"
    elif _PROCEDURE.search(q) and not exact:
        intent = "procedure"
    elif _PUNISH.search(q):
        intent = "punishment"
    elif exact and not _DEFINITION.search(q):
        intent = "provision"
    elif _DEFINITION.search(q):
        intent = "definition"
    elif _RIGHTS.search(q):
        intent = "rights"
    else:
        intent = "provision" if exact else "general"
    wants_all = bool(_ALL_STRONG.search(q)) or (exact and bool(_ALL.search(q)))
    score = {"definition": 0, "general": 1, "provision": 1, "punishment": 1, "rights": 1, "procedure": 2, "comparison": 2,
             "judgment": 3, "scenario": 3, "multi_part": 3}[intent]
    score += int(len(q) > 140) + int(bool(plan.get("complex"))) + int(len(refs) >= 2) + int(wants_all) + int(len(parts) >= 3)
    return QuestionProfile(intent=intent, parts=parts, n_refs=len(refs), exact_ref=exact, wants_all=wants_all,
                           wants_case_law=bool(plan.get("wants_case_law")), complexity=min(3, score), language=language,
                           structure=list(STRUCTURES.get(intent, STRUCTURES["general"])))


# ---- retrieval depth -----------------------------------------------------------------------------------------------
_BASE_K = {"definition": 3, "general": 4, "provision": 4, "punishment": 4, "rights": 4, "procedure": 5, "comparison": 4,
           "judgment": 6, "scenario": 5, "multi_part": 4}


def retrieval_top_k(profile: QuestionProfile, style: Optional[str], *, per_query: bool = True) -> int:
    """Evidence per research query. The question sets the base (a definition needs less than a judgment or a scenario);
    the style only adds supporting evidence when the user asked for a fuller answer. Parts and comparison sides are searched
    one by one, so each keeps its own full depth."""
    k = _BASE_K.get(profile.intent, 4) + (1 if profile.complexity >= 3 else 0) + (1 if profile.wants_all else 0)
    k += {"long": 2, "structured": 1}.get(style or "", 0)
    return max(2, min(k, 9))


def prompt_item_count(profile: QuestionProfile, style: Optional[str], available: int) -> int:
    """How many evidence items the analysis may read (they must also fit the model's context; see `analysis_policy`)."""
    n = retrieval_top_k(profile, style)
    if profile.intent in ("comparison", "multi_part"):
        n = max(n, 2 * max(1, len(profile.parts)))
    return max(1, min(available, n, 8))


# ---- analysis / scribe policy --------------------------------------------------------------------------------------
_CLAIMS_BASE = {"short": 4, "detailed": 7, "simple": 7, "structured": 8, "long": 12}
_COMPLEX_MULT = (1.0, 1.0, 1.4, 1.8)


def claim_target(profile: QuestionProfile, style: Optional[str]) -> int:
    """How many verified statements the question + style realistically need (a planning number for token budgets and for
    the instruction to the analyst; never a limit that cuts a required part)."""
    base = _CLAIMS_BASE.get(style or "detailed", 7)
    if profile.intent == "definition" and style in ("short", "detailed", "simple"):
        base = max(3, base - 2)
    n = base * _COMPLEX_MULT[profile.complexity] + (4 if profile.wants_all else 0) + 2 * max(0, len(profile.parts) - 1)
    return int(min(24, max(3, round(n))))


def estimate_tokens(chars: int) -> int:
    return int(chars / 3.2) + 1          # conservative for English legal text and for qwen/llama tokenizers


def ctx_budget(num_ctx: int, prompt_chars: int, system_chars: int, want_out: int, max_num_ctx: int = 0) -> Dict[str, int]:
    """Fit prompt + answer inside the model context. The answer budget is what the question needs; if the context is too
    small the context window is raised (up to `max_num_ctx`), and only then is the evidence shortened by the caller. The
    answer is never silently cut: a draft that still hits the limit is detected (done_reason=length) and discarded."""
    need_in = estimate_tokens(prompt_chars) + estimate_tokens(system_chars) + 96
    ctx = num_ctx
    cap = max(num_ctx, max_num_ctx or num_ctx)
    if need_in + want_out > ctx:
        ctx = min(cap, ((need_in + want_out + 255) // 256) * 256)
    return {"num_ctx": ctx, "max_tokens": max(128, min(want_out, ctx - need_in)), "prompt_tokens": need_in,
            "fits": need_in + want_out <= ctx}


def analysis_tokens(profile: QuestionProfile, style: Optional[str]) -> int:
    return min(2600, 260 + 110 * claim_target(profile, style))        # each claim is ~100 tokens of JSON (text + verbatim quote)


def scribe_tokens(profile: QuestionProfile, style: Optional[str], verified_words: int, quote_words: int = 0) -> int:
    """Tokens the answer needs, from the verified material it must express (not from a fixed length for the style)."""
    mult = {"short": 0.9, "simple": 1.3, "detailed": 1.5, "structured": 1.5, "long": 2.2}.get(style or "detailed", 1.5)
    words = verified_words * mult + (0.5 * quote_words if style == "long" else 0)
    return int(min(3000, max(160, words * 1.5 + 120)))


def coverage_instruction(profile: QuestionProfile, style: Optional[str]) -> str:
    """Per-request depth instruction for the analyst. The extra claims for Detailed/Long are real statements from the evidence
    (each still needs its own verbatim quote), so a fuller style adds verified information instead of longer wording."""
    n = claim_target(profile, style)
    depth = {
        "short": "Return only the claims the answer cannot do without: the direct answer plus every condition, exception, proviso "
                 "or punishment that changes it. No background and no related provisions.",
        "detailed": "Return the direct answer and every claim needed to explain it properly: its conditions, the relevant "
                    "sub-sections, exceptions or provisos, and the punishment or consequence when the question touches them. "
                    "Leave out evidence that is not relevant to the question.",
        "simple": "Return the direct answer and every claim needed to explain it properly, including conditions, exceptions "
                  "and the punishment or consequence when relevant. Keep each claim in plain words.",
        "long": "Be comprehensive in proportion to the question: besides the direct answer, include the definitions used, each "
                "sub-section or clause, conditions, exceptions and provisos, illustrations or explanations in the evidence, "
                "consequences, related provisions the evidence itself connects to it, and the court's reasoning when a judgment "
                "is present. Do not repeat a claim and do not pad.",
        "structured": "Return claims that fill each part of this structure from the evidence: " + " → ".join(profile.structure) + ".",
    }.get(style or "detailed")
    extra = INTENT_GUIDE.get(profile.intent, "")
    if profile.wants_all:
        extra += " The user asked for completeness: give one claim for EVERY sub-section, clause, proviso or exception in the evidence."
    if profile.parts:
        extra += " Parts to cover: " + " | ".join(profile.parts[:4]) + "."
    return (f"ANSWER DEPTH (selected style: {style or 'detailed'}): {depth}\n{extra}\n"
            f"Plan for about {n} claims when the evidence supports that many; return fewer only when the evidence has no more "
            "relevant statements. Every claim needs evidence ids and a verbatim quote; never add anything the evidence does not say.")


def scribe_brief(profile: QuestionProfile, style: str) -> str:
    guide = INTENT_GUIDE.get(profile.intent, INTENT_GUIDE["general"])
    if style == "short":
        return ("A concise answer that goes straight to the point and still keeps EVERY qualification, condition, exception and "
                "punishment among the statements that changes the answer. Only the heading '## Short answer'. No background.")
    if style == "detailed":
        return ("'## Issue' states the legal question in one plain sentence. '## Short answer' gives the direct answer. '## Relevant "
                "law' explains each relevant provision with its exact section and sub-section number in simple English "
                f"({guide}). '## Application' connects those provisions to the situation in the question. '## Conclusion' sums up "
                "the legal position in one or two sentences. Use every statement; do not repeat a sentence.")
    if style == "long":
        return ("'## Issue' states the legal question in one plain sentence. '## Short answer' gives the direct answer. '## Relevant "
                "law' is a comprehensive explanation: use ### sub-headings for each provision and full paragraphs that explain how "
                "the provisions connect, what each condition, exception or qualification means and what follows from it "
                f"({guide}). '## Application' connects the law to the situation in the question. '## Conclusion' sums up the legal "
                "position. Use all statements and the source quotations given. No repetition, no filler, nothing the statements "
                "do not support.")
    if style == "structured":
        return ("Use these headings and only these, in this order, leaving out any heading the statements give nothing for: "
                + ", ".join(f"'## {h}'" for h in profile.structure) + ". Each heading holds different content; never repeat a "
                f"sentence under two headings. ({guide})")
    return "Plain English a non-lawyer understands. Keep section numbers exact and keep every qualification."


def length_limits(style: Optional[str]) -> Dict[str, float]:
    """Padding guard for a model draft, as ratios of the verified material it must express (not word counts)."""
    return {"short": {"over": 1.0, "plus": 220}, "simple": {"over": 2.5, "plus": 400}, "detailed": {"over": 2.5, "plus": 1400},
            "structured": {"over": 2.5, "plus": 700}, "long": {"over": 4.5, "plus": 1300}}.get(style or "detailed",
                                                                                              {"over": 2.5, "plus": 450})
