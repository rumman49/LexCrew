"""Shared evidence structure: every agent reads and writes EvidenceItems, never raw documents."""
import os
import re
from typing import Dict, Iterable, List, Optional

from langchain_core.documents import Document

from app.agents.schemas import EvidenceItem
from app.rag.hybrid_retriever import provision_key
from app.rag.rag_pipeline import provision_label

RULE_TYPES = {"rule", "regulation", "notification", "circular", "order", "schedule", "form", "ordinance"}
PROMPT_TOTAL_GENERAL = 6400   # general mode: larger budget (still inside num_ctx=4096 with the prompt and the answer)
PROMPT_TOTAL_CHARS = 4800    # evidence budget per model call (~1.2k tokens) so prompt + answer fit num_ctx=4096
PROMPT_MIN_CHARS = 1000      # verification always uses the full text


def ablated(name: str) -> bool:
    """Ablation switch for controlled experiments: LEXCREW_ABLATE="counterpoint,redundant_research,revision".
    counterpoint: no Opposing Counsel call (and so no revision); redundant_research: only the research agents the question
    needs (legislation, plus case law when judgments are asked for) and the question itself as the only query;
    revision: no second analysis call after objections. Unset in production."""
    return name in {x.strip() for x in os.environ.get("LEXCREW_ABLATE", "").split(",") if x.strip()}


def general_mode() -> bool:
    """LEXCREW_GENERAL=0 restores the previous behaviour (used to compare old and new on identical code)."""
    return os.environ.get("LEXCREW_GENERAL", "1") != "0"


_SPLIT = re.compile(r"(?<=[.;:])\s+(?=[A-Z(\[0-9\u201c\"])")
_STRUCT = re.compile(r"\b(provided that|provided further|exception|except|unless|explanation|illustration|notwithstanding|"
                     r"shall not|held|we hold|conclude[ds]?|directed?|punish\w*|imprisonment|fine|liable|ingredients?)\b", re.I)
_WORD = re.compile(r"[a-z]{4,}")


def compress(text: str, query: str, budget: int) -> str:
    """Fit `text` into `budget` characters by RELEVANCE, not by cutting the tail: the opening sentence (heading /
    definition) is always kept, then the sentences that share words with the query or carry structure that changes the
    legal meaning (provisos, exceptions, explanations, holdings, punishments), re-joined in their original order with
    an ellipsis wherever text was left out. Nothing is rewritten."""
    body = " ".join((text or "").split())
    if len(body) <= budget:
        return body
    sents = [s for s in _SPLIT.split(body) if s.strip()] or [body]
    qw = {w[:5] for w in _WORD.findall((query or "").lower())}
    score = []
    for i, s in enumerate(sents):
        sw = {w[:5] for w in _WORD.findall(s.lower())}
        score.append((10 if i == 0 else 0) + 2 * len(qw & sw) + (3 if _STRUCT.search(s) else 0) - i * 0.01)
    keep, used = set(), 0
    for i in sorted(range(len(sents)), key=lambda i: -score[i]):
        n = len(sents[i]) + 1
        if used + n > budget and keep:
            continue
        keep.add(i)
        used += n
    out, prev = [], -1
    for i in sorted(keep):
        out.append(("… " if i != prev + 1 and out else "") + sents[i][:budget])
        prev = i
    return " ".join(out)[:budget + 40]


def kind_of(meta: Dict) -> str:
    t = meta.get("document_type") or ""
    if t == "judgment":
        return "judgment"
    return "rule" if t in RULE_TYPES else "legislation"


def _int(v):
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def provenance(e: EvidenceItem) -> Dict:
    """Where a piece of evidence came from, for the claim audit. Built only from corpus metadata."""
    return {"evidence_id": e.id, "doc_id": e.doc_id, "title": e.title, "provision": e.provision, "kind": e.kind,
            "pages": [p for p in (e.page_start, e.page_end) if p is not None], "version": e.source_version,
            "date": e.date, "citation": e.citation, "judgment_part": e.judgment_part, "source_file": e.source_file}


def _date(meta: Dict) -> str:
    return str(meta.get("decision_date") or meta.get("issued_date") or meta.get("act_year") or "")


def from_document(doc: Document, eid: str, source_agent: str) -> EvidenceItem:
    m = doc.metadata
    kind = kind_of(m)
    title = (m.get("case_title") if kind == "judgment" else None) or m.get("act_name") or m.get("document_name") or ""
    score = m.get("legal_score") if m.get("legal_score") is not None else m.get("rerank_score")
    return EvidenceItem(
        id=eid, kind=kind, title=str(title), provision=provision_label(m), jurisdiction=str(m.get("jurisdiction") or ""),
        status=str(m.get("status") or ""), court=str(m.get("court") or ""), date=_date(m),
        citation=str(m.get("citation") or ""), judgment_part=str(m.get("judgment_role") or ""),
        text=doc.page_content, source_agent=source_agent, verified=True,
        doc_id=str(m.get("doc_id") or m.get("parent_id") or ""), source_file=str(m.get("document_name") or m.get("source_file") or ""),
        page_start=_int(m.get("page_start")), page_end=_int(m.get("page_end")),
        source_version=str(m.get("version") or m.get("decision_date") or m.get("act_year") or ""),
        score=float(score) if isinstance(score, (int, float)) else None,
        meta={k: m.get(k) for k in ("document_type", "section_no", "article_no", "rule_no", "section_title", "parent_act",
                                    "amended_by", "document_name", "source_url", "chunk_id", "replaces_legacy", "mapped_provision",
                                    "retrieval_via", "cited_by") if m.get(k) is not None})


def _key(item: EvidenceItem) -> str:
    if item.kind == "judgment":
        return f"j|{item.title.lower()}|{item.judgment_part}|{item.meta.get('chunk_id') or item.text[:60]}"
    return f"{item.kind}|{provision_key({'act_name': item.title, **{k: v for k, v in item.meta.items() if k.endswith('_no')}})}"


class EvidenceStore:
    """Ordered, de-duplicated collection with stable ids E1, E2, ..."""

    def __init__(self) -> None:
        self.items: List[EvidenceItem] = []
        self._keys: set = set()
        self.failures: List = []          # (agent_id, error) for research agents that raised

    def add_documents(self, docs: Iterable[Document], source_agent: str, kinds: Optional[set] = None) -> int:
        n = 0
        for d in docs:
            if kinds and kind_of(d.metadata) not in kinds:
                continue
            item = from_document(d, f"E{len(self.items) + 1}", source_agent)
            k = _key(item)
            if k in self._keys or not item.text.strip():
                continue
            self._keys.add(k)
            self.items.append(item)
            n += 1
        return n

    def by_id(self) -> Dict[str, EvidenceItem]:
        return {e.id: e for e in self.items}

    def of_kind(self, kind: str) -> List[EvidenceItem]:
        return [e for e in self.items if e.kind == kind]

    def top(self, limit: int, wants_judgments: bool = False) -> List[EvidenceItem]:
        """Prompt budget: legislation and rules first (they are the law), then judgments, in retrieval order.
        General mode: when the question asks for judgments, at least two slots are reserved for them (otherwise four
        statute items push every judgment out of the prompt), and items are ranked by retrieval score within a kind."""
        order = {"legislation": 0, "rule": 1, "judgment": 2, "external": 3}
        if not general_mode():
            return sorted(self.items, key=lambda e: order[e.kind])[:limit]
        ranked = sorted(self.items, key=lambda e: (order[e.kind], -(e.score if e.score is not None else 0.0)))
        if not wants_judgments:
            return ranked[:limit]
        judg = [e for e in ranked if e.kind == "judgment"][:max(2, limit // 2)]
        rest = [e for e in ranked if e not in judg][:max(0, limit - len(judg))]
        return rest + judg


KIND_LABEL = {"legislation": "LEGISLATION", "rule": "RULE/REGULATION/NOTIFICATION", "judgment": "JUDGMENT",
              "external": "EXTERNAL (unverified)"}
PART_LABEL = {"facts": "FACTS of the case, not law", "submissions": "COUNSEL'S SUBMISSIONS, not the court's finding",
              "analysis": "court's reasoning", "conclusion": "court's conclusion", "headnote": "headnote",
              "issues": "issues framed", "header": "case header"}


def header(e: EvidenceItem) -> str:
    bits = [f"[{e.id}] {KIND_LABEL[e.kind]}: {e.label()}"]
    if e.kind == "judgment":
        bits += [x for x in (e.court, e.date, e.citation and f"Citation: {e.citation}") if x]
        if e.judgment_part:
            bits.append(f"Part: {PART_LABEL.get(e.judgment_part, e.judgment_part)}")
    else:
        bits.append("Central" if e.jurisdiction == "Central" else (f"{e.jurisdiction} only" if e.jurisdiction else ""))
        if e.status and e.status not in ("in_force", "decided"):
            bits.append(f"STATUS: {e.status.upper()}")
        if e.meta.get("retrieval_via") == "cross_reference":
            by = e.meta.get("cited_by")
            bits.append("CONNECTED PROVISION" + (f": section {by} refers to it, read the two together" if by else ""))
    return " | ".join(b for b in bits if b)


def format_for_prompt(items: List[EvidenceItem], chars: Optional[int] = None, query: str = "",
                      total: Optional[int] = None) -> str:
    """Evidence block for a model. Delimited so that text inside it is read as data. `total` is the character budget the
    caller worked out for this question and style (it must fit the model context together with the answer budget)."""
    if not items:
        return "(no evidence retrieved)"
    general = general_mode()
    total = total or (PROMPT_TOTAL_GENERAL if general else PROMPT_TOTAL_CHARS)
    chars = chars or max(PROMPT_MIN_CHARS, total // len(items))
    parts = []
    for e in items:
        body = compress(e.text, query, chars) if general else " ".join(e.text.split())[:chars]
        parts.append(f"{header(e)}\n<<<EVIDENCE_TEXT\n{body}\nEVIDENCE_TEXT>>>")
    return "\n\n".join(parts)


def sources_block(items: List[EvidenceItem]) -> str:
    """Deterministic list of what the answer rests on (from metadata only): which Act/case, which provision or paragraph,
    court, date, citation and which part of a judgment the text came from. Lets the reader see, for example, that a
    cited judgment is a different case or year than the one they had in mind."""
    lines = []
    for e in items:
        bits = [e.label()]
        if e.kind == "judgment":
            bits += [x for x in (e.court, e.date[:4] if e.date else "", e.citation,
                                 PART_LABEL.get(e.judgment_part, e.judgment_part)) if x]
        elif e.status and e.status not in ("in_force", "decided"):
            bits.append(e.status)
        lines.append(f"- [{e.id}] " + " | ".join(b for b in bits if b))
    return "Sources used:\n" + "\n".join(lines) if lines else ""
