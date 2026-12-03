"""Current-law priority, legacy -> current resolution and offence-date applicability.

The IPC, CrPC and Indian Evidence Act were replaced by the BNS, BNSS and BSA for offences committed on or after
1 July 2024; offences before that date stay under the old Acts (repeal and savings: BNS s.358, BNSS s.531, BSA s.170).
Both generations are in the corpus, so a plain question ("punishment for theft") used to be answered from whichever
text scored highest, often the repealed Act. This module is deterministic and uses only:

  * `statute_mapping` records (data/mappings/verified/statute_mapping.jsonl: cross-checked against the statute texts,
    never presented as lawyer-verified),
  * the offence catalogue in `law_mapping_service` (lay offence word -> the current provision that defines it),
  * the question's own words for the offence date.

Nothing here invents a mapping: a legacy section with no `exact`/`partial` record is reported as unmapped, never guessed.
Internal diagnostics (`Outcome`) are for logs and tests; user text is produced by `transition_note`.
"""
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from langchain_core.documents import Document

from app.rag import statute_mapping as sm

COMMENCEMENT = "1 July 2024"

# act-name fragment (lower case) -> mapping-table code. Year-qualified so amendment Acts do not match.
_LEGACY = {"indian penal code, 1860": "IPC", "code of criminal procedure, 1973": "CrPC", "indian evidence act, 1872": "IEA"}
_CURRENT = {"bharatiya nyaya sanhita, 2023": "BNS", "bharatiya nagarik suraksha sanhita, 2023": "BNSS",
            "bharatiya sakshya adhiniyam, 2023": "BSA"}
NEEDLE = {"IPC": "indian penal code", "CrPC": "code of criminal procedure", "IEA": "indian evidence act",
          "BNS": "bharatiya nyaya sanhita", "BNSS": "bharatiya nagarik suraksha", "BSA": "bharatiya sakshya"}
PAIR_OF = {"IPC": "BNS", "CrPC": "BNSS", "IEA": "BSA"}
FULL_NAME = {"IPC": "Indian Penal Code, 1860", "CrPC": "Code of Criminal Procedure, 1973", "IEA": "Indian Evidence Act, 1872",
             "BNS": "Bharatiya Nyaya Sanhita, 2023", "BNSS": "Bharatiya Nagarik Suraksha Sanhita, 2023",
             "BSA": "Bharatiya Sakshya Adhiniyam, 2023"}


class Outcome(str, Enum):
    """Internal diagnostic classes. Never shown to users."""
    FOUND_CURRENT_PROVISION = "FOUND_CURRENT_PROVISION"
    FOUND_LEGACY_PROVISION = "FOUND_LEGACY_PROVISION"
    FOUND_VERIFIED_MAPPING = "FOUND_VERIFIED_MAPPING"          # an `exact` cross-checked record
    FOUND_PARTIAL_MAPPING = "FOUND_PARTIAL_MAPPING"            # modified / merged / split / renumbered as a sub-section
    PROVISION_NOT_IN_CORPUS = "PROVISION_NOT_IN_CORPUS"        # the Act itself (or that section) is not in the library
    PROVISION_NOT_INDEXED = "PROVISION_NOT_INDEXED"            # Act present, section text absent from the index
    MAPPING_UNVERIFIED = "MAPPING_UNVERIFIED"                  # only an `uncertain` record, or none, for a legacy section
    TEMPORAL_APPLICABILITY_UNCLEAR = "TEMPORAL_APPLICABILITY_UNCLEAR"


def act_code(act_name: str) -> str:
    low = (act_name or "").lower()
    for frag, code in {**_LEGACY, **_CURRENT}.items():
        if frag in low:
            return code
    return ""


def is_legacy(meta: Dict) -> bool:
    return act_code(meta.get("act_name") or meta.get("document_name") or "") in PAIR_OF


# ---- offence date -------------------------------------------------------------------------------------------------

_MONTHS = "jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec"
_PRE = re.compile(r"\b(before|prior to|until|till|up to|on or before|earlier than)\s+(the\s+)?(1(st)?\s+)?(july|jul)\.?\s*(1(st)?,?\s*)?2024\b|"
                  r"\bbefore\s+(the\s+)?(bns|bharatiya nyaya)\b|\bunder\s+the\s+(ipc|indian penal code)\b|"
                  r"\b(old|former|earlier)\s+(law|code|ipc)\b|\bipc[- ]era\b", re.I)
_POST = re.compile(r"\b(after|since|on or after|from|post)\s+(the\s+)?(1(st)?\s+)?(july|jul)\.?\s*(1(st)?,?\s*)?2024\b|"
                   r"\bafter\s+(the\s+)?(bns|bharatiya nyaya)\b|\b(under|in)\s+(the\s+)?(new\s+law|bns)\b", re.I)
_YEAR = re.compile(r"\b(?:in|during|of|year)\s+((?:19|20)\d{2})\b|\b(?:" + _MONTHS + r")[a-z]*\.?\s+((?:19|20)\d{2})\b", re.I)


def temporal_signal(query: str) -> str:
    """'pre' (before 1 July 2024), 'post' (on or after it) or 'unknown'. A bare 2024 straddles the date: 'unknown'."""
    q = query or ""
    if _PRE.search(q):
        return "pre"
    if _POST.search(q):
        return "post"
    years = [int(y) for g in _YEAR.findall(q) for y in g if y]
    if years:
        if all(y <= 2023 for y in years):
            return "pre"
        if all(y >= 2025 for y in years):
            return "post"
    return "unknown"


_NAMES_LEGACY = re.compile(r"\b(ipc|i\.p\.c|indian penal code|crpc|cr\.p\.c|code of criminal procedure|indian evidence act|"
                           r"evidence act)\b", re.I)


def names_legacy_act(query: str) -> bool:
    return bool(_NAMES_LEGACY.search(query or ""))


def date_matters(query: str) -> bool:
    """The offence date changes the answer when the question is about criminal liability and gives no date."""
    return temporal_signal(query) == "unknown"


# ---- mapping ------------------------------------------------------------------------------------------------------

@dataclass
class Resolution:
    legacy: Tuple[str, str]                      # (code, section) as asked
    outcomes: List[Outcome] = field(default_factory=list)
    current: List[Dict] = field(default_factory=list)   # [{act, section, provision, heading, relation, note}]
    notes: List[str] = field(default_factory=list)

    @property
    def primary(self) -> Optional[Outcome]:
        return self.outcomes[0] if self.outcomes else None


def strength_note(rec: Dict) -> str:
    """What the cross-check supports, in words that do not overstate it. Never says 'verified'."""
    t = sm.tier(rec)
    if t == sm.EXACT:
        return "one-to-one correspondence in the machine cross-check (headings, text and figures match)"
    if t == sm.RESTRUCTURED:
        return "the official comparison table records no change except that the old section became a sub-section"
    if t == sm.RELATED:
        return "a related provision only, not an equivalent"
    if t == sm.UNVERIFIED:
        return "correspondence not confirmed"
    if (rec.get("change") or {}).get("numbers_changed"):
        return "partial correspondence: a penalty figure or period differs between the two Acts"
    return "partial correspondence: modified, merged or split in the new Act"


def resolve_legacy(code: str, section: str, records: Optional[List[Dict]] = None,
                   fetch: Optional[Callable[[str, str], List[Document]]] = None) -> Resolution:
    """Legacy (act code, section) -> diagnostics + the current provision(s). Missing legacy text triggers the mapping
    check, never a refusal on its own."""
    code = sm.canonical_act(code)
    res = Resolution(legacy=(code, str(section)))
    if code not in PAIR_OF:
        return res
    have_legacy = bool(fetch and fetch(NEEDLE[code], str(section)))
    res.outcomes.append(Outcome.FOUND_LEGACY_PROVISION if have_legacy else Outcome.PROVISION_NOT_INDEXED)
    recs = [r for r in sm.lookup(code, section, records) if r["original_act"] == code]
    usable = [r for r in recs if sm.tier(r) in (sm.EXACT, sm.RESTRUCTURED, sm.PARTIAL)]
    if not usable:
        res.outcomes.append(Outcome.MAPPING_UNVERIFIED)
        res.notes.append(f"No cross-checked mapping for {code} {section}; none is asserted.")
        return res
    seen = set()
    for r in usable:
        new_code = r["current_act"]
        for s in r["current_sections"]:
            if (new_code, s) in seen:
                continue
            seen.add((new_code, s))
            found = bool(fetch and fetch(NEEDLE[new_code], s))
            res.current.append({"act": new_code, "section": s, "provision": r.get("current_provision") or s,
                                "heading": r.get("current_heading", ""), "relation": r["relation"], "tier": sm.tier(r), "in_corpus": found,
                                "note": strength_note(r)})
    kinds = {c["tier"] for c in res.current}
    res.outcomes.append(Outcome.FOUND_VERIFIED_MAPPING if kinds == {sm.EXACT} else Outcome.FOUND_PARTIAL_MAPPING)
    if any(c["in_corpus"] for c in res.current):
        res.outcomes.append(Outcome.FOUND_CURRENT_PROVISION)
    else:
        res.outcomes.append(Outcome.PROVISION_NOT_INDEXED)
    return res


def current_counterparts(meta: Dict, records: Optional[List[Dict]] = None) -> List[Tuple[str, str, str]]:
    """[(current code, section, provision label)] for a retrieved legacy provision; [] when none is cross-checked."""
    code, sec = act_code(meta.get("act_name") or ""), str(meta.get("section_no") or "")
    if code not in PAIR_OF or not sec:
        return []
    out: List[Tuple[str, str, str]] = []
    for r in sm.lookup(code, sec, records):
        if r["original_act"] != code or sm.tier(r) not in (sm.EXACT, sm.RESTRUCTURED, sm.PARTIAL):
            continue
        for s in r["current_sections"]:
            if (r["current_act"], s, r.get("current_provision") or s) not in out:
                out.append((r["current_act"], s, r.get("current_provision") or s))
    return out


def transition_note(code: str, section: str, res: Resolution, query: str = "") -> str:
    """One user-facing paragraph: both Acts, which is current, the offence-date rule, and how far the mapping is checked."""
    if not res.current:
        return (f"{code} {section} belongs to the repealed {FULL_NAME[code]} and applies only to offences committed before "
                f"{COMMENCEMENT}. No cross-checked equivalent in the {FULL_NAME[PAIR_OF[code]]} is available, so none is asserted.")
    parts = []
    for c in res.current[:3]:
        parts.append(f"{c['act']} {c['provision']} ({c['note']})")
    s = (f"{code} {section} was in the {FULL_NAME[code]}, which applies to offences committed before {COMMENCEMENT}. "
         f"For offences committed on or after {COMMENCEMENT} the corresponding provision is " + "; ".join(parts) + ".")
    if temporal_signal(query) == "unknown":
        s += " The date of the offence decides which Act applies: tell me the date to be sure."
    return s + " This mapping is machine cross-checked, not verified by a lawyer."


# ---- current-law priority for a retrieved set ----------------------------------------------------------------------

# Circumstance words that turn an offence into a special or aggravated one. A provision whose heading or Act name carries
# one of them is a special provision: it must not stand in for the general offence unless the question mentions it.
SPECIAL = re.compile(r"\b(railway|vessel|ship|aircraft|dwelling|warehouse|worship|electricity|post office|forest|armed forces|"
                     r"mine|cantonment|customs|excise|wild ?life)\b", re.I)

Fetch = Callable[[str, str], List[Document]]


def _tag(d: Document, **kv) -> Document:
    d.metadata.update(kv)
    return d


def special_circumstance(meta: Dict) -> Optional[str]:
    m = SPECIAL.search(" ".join(str(meta.get(k) or "") for k in ("section_title", "act_name")))
    return m.group(1).lower() if m else None


def prefer_current_law(query: str, docs: List[Document], fetch: Fetch, top_k: int,
                       catalog: Sequence[Tuple[str, str]] = (), records: Optional[List[Dict]] = None) -> List[Document]:
    """Reorders/replaces a retrieved set for a question that names no Act and gives no pre-July-2024 date.

    1. `catalog` ((act needle, section) the offence catalogue says defines the offence asked about) is pinned first.
    2. A retrieved legacy provision (IPC/CrPC/IEA) is replaced by its cross-checked current counterpart, tagged with the
       legacy section it replaces; with no counterpart it is kept as it is (it may be the only text there is).
    3. A special-circumstance provision is dropped when a general provision for the offence is pinned and the question
       does not mention that circumstance.
    Questions that name an old Act, or place the offence before the commencement date, are returned unchanged.
    """
    if not docs and not catalog:
        return docs
    if names_legacy_act(query) or temporal_signal(query) == "pre":
        return docs
    from app.rag.hybrid_retriever import provision_key

    out: List[Document] = []
    seen = set()

    def add(d: Document) -> None:
        k = provision_key(d.metadata)
        if k not in seen:
            seen.add(k)
            out.append(d)

    pinned_general = False
    for needle, sec in catalog:
        for d in fetch(needle, sec)[:1]:
            add(_tag(d, retrieval_via="offence_catalog", general_provision=True, rerank_score=0.99))
            pinned_general = True
    q_low = (query or "").lower()
    for d in docs:
        sp = special_circumstance(d.metadata)
        if sp and pinned_general and sp not in q_low and not d.metadata.get("is_exact_match"):
            continue                                          # special offence must not displace the general one
        if is_legacy(d.metadata):
            replaced = False
            for code, sec, label in current_counterparts(d.metadata, records):
                for c in fetch(NEEDLE[code], sec)[:1]:
                    leg = f"{act_code(d.metadata.get('act_name'))} {d.metadata.get('section_no')}"
                    add(_tag(c, retrieval_via="legacy_mapping", replaces_legacy=leg, mapped_provision=label,
                             rerank_score=d.metadata.get("rerank_score")))
                    replaced = True
            if replaced:
                continue
        add(d)
    return out[: max(top_k, len(catalog))]


def add_counterparts(docs: List[Document], fetch: Fetch, records: Optional[List[Dict]] = None, limit: int = 2) -> List[Document]:
    """For a question that named a legacy provision: keep the legacy text first and append its current counterpart(s)."""
    from app.rag.hybrid_retriever import provision_key
    have = {provision_key(d.metadata) for d in docs}
    extra: List[Document] = []
    for d in docs:
        for code, sec, label in current_counterparts(d.metadata, records):
            for c in fetch(NEEDLE[code], sec)[:1]:
                k = provision_key(c.metadata)
                if k in have:
                    continue
                have.add(k)
                leg = f"{act_code(d.metadata.get('act_name'))} {d.metadata.get('section_no')}"
                extra.append(_tag(c, retrieval_via="legacy_mapping", replaces_legacy=leg, mapped_provision=label,
                                  rerank_score=d.metadata.get("rerank_score")))
                if len(extra) >= limit:
                    return docs + extra
    return docs + extra


# ---- "which law applies?" questions ---------------------------------------------------------------------------------

_TRANSITION_Q = re.compile(
    r"which\s+(?:law|act|code|sanhita)\s+(?:applies|is\s+applicable|governs|would\s+apply|will\s+apply)|applicable\s+law|"
    r"(?:committed|happened|occurred|registered|filed)\s+before\s+(?:the\s+)?(?:1(?:st)?\s+)?(?:july|jul)[\s.,]*(?:1(?:st)?,?\s*)?2024|"
    r"(?:ipc|indian\s+penal\s+code)\s+(?:or|vs\.?|versus|and)\s+(?:bns|bharatiya)|retrospective|savings?\s+(?:clause|provision)|"
    r"(?:bns|bnss|bsa)\s+(?:came|comes|come)\s+into\s+(?:force|effect)|new\s+criminal\s+laws?|old\s+(?:criminal\s+)?law\s+or\s+new", re.I)
_PROC = re.compile(r"\b(trial|investigation|inquiry|pending|appeal|bail|arrest|fir|procedure|court|cognizable)\b", re.I)
_EVID = re.compile(r"\b(evidence|witness|proof|admissib\w+|confession)\b", re.I)


def transition_pins(query: str) -> List[Tuple[str, str]]:
    """The repeal-and-savings provisions that decide which Act governs an offence/proceeding that straddles 1 July 2024."""
    if not _TRANSITION_Q.search(query or ""):
        return []
    pins = [(NEEDLE["BNS"], "358")]
    if _PROC.search(query):
        pins.append((NEEDLE["BNSS"], "531"))
    if _EVID.search(query):
        pins.append((NEEDLE["BSA"], "170"))
    return pins


def with_transition_provisions(query: str, docs: List[Document], fetch: Fetch) -> List[Document]:
    from app.rag.hybrid_retriever import provision_key
    pins = []
    for needle, sec in transition_pins(query):
        pins += [_tag(d, retrieval_via="transition_savings", general_provision=True, rerank_score=0.99) for d in fetch(needle, sec)[:1]]
    if not pins:
        return docs
    have = {provision_key(d.metadata) for d in pins}
    return pins + [d for d in docs if provision_key(d.metadata) not in have]


# ---- notes for the final answer --------------------------------------------------------------------------------------

def _fetch_default(needle: str, section: str) -> List[Document]:
    from app.rag.hybrid_retriever import query_exact_provisions
    return query_exact_provisions(section_no=str(section), act_needle=needle, limit=1)


def transition_notes(question: str, old_law_refs: Sequence[Tuple[str, str]], used_meta: Sequence[Dict],
                     fetch: Optional[Fetch] = None, records: Optional[List[Dict]] = None) -> List[str]:
    """Deterministic, user-facing notes: how a legacy section maps to the current Act, and why the offence date matters.
    Built only from the cross-checked mapping and the commencement rule; never from a model."""
    fetch = fetch or _fetch_default
    notes: List[str] = []
    done = set()
    for act, sec in old_law_refs:
        code = sm.canonical_act(act)
        if code in PAIR_OF and (code, sec) not in done:
            done.add((code, sec))
            notes.append(transition_note(code, sec, resolve_legacy(code, sec, records, fetch), question))
    for m in used_meta:
        leg = m.get("replaces_legacy")
        if leg and leg.split(" ")[0] in PAIR_OF:
            code, sec = leg.split(" ", 1)
            if (code, sec) not in done:
                done.add((code, sec))
                notes.append(transition_note(code, sec, resolve_legacy(code, sec, records, fetch), question))
    secs = {m.get("section_no") for m in used_meta if act_code(m.get("act_name") or m.get("title") or "") == "BNS"}
    if secs & {"100", "101", "103", "105"} and re.search(r"\b(kill\w*|murder\w*|death|homicide|died)\b", question or "", re.I):
        notes.append("Not every killing is murder. Causing death with the intention or knowledge described in BNS 100 is culpable "
                     "homicide; BNS 101 makes it murder only where it falls within the cases listed there and none of the stated "
                     "exceptions applies. Murder is punished under BNS 103 (death or imprisonment for life, and fine); culpable "
                     "homicide not amounting to murder is punished under BNS 105. Which one applies depends on the facts, "
                     "especially the person's intention or knowledge.")
    from app.rag.jurisdiction import note as jurisdiction_note
    jn = jurisdiction_note(question)
    if jn:
        notes.append(jn)
    current_used = [m for m in used_meta if act_code(m.get("act_name") or m.get("title") or "") in PAIR_OF.values()]
    if current_used and not done and temporal_signal(question) == "unknown":
        codes = sorted({act_code(m.get("act_name") or m.get("title") or "") for m in current_used})
        olds = "/".join(next(o for o, n in PAIR_OF.items() if n == c) for c in codes)
        notes.append(f"The {'/'.join(codes)} applies to offences committed on or after {COMMENCEMENT}; an earlier offence stays "
                     f"under the {olds}. The date of the offence decides which applies.")
    return notes
