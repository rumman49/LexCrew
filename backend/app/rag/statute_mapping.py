"""Historical <-> current statute mapping with a machine cross-check against the actual statute texts.

The raw correspondence table (data/mappings/transition_mappings.csv: IPC->BNS, CrPC->BNSS, Evidence Act->BSA) has no recorded
provenance and a blanket confidence of 1.0, so it is never trusted as it stands. This module builds a SEPARATE record per
row that says how far the row is supported by the statutes themselves:

  relation     exact     one old provision, one new provision, headings equal, texts equal after Code/Sanhita-style renaming,
                         same numbers/durations/fines
               partial   the law is modified, merged or split, or the texts differ in substance
               uncertain a provision cannot be found in the corpus, or heading/text support is weak
  verification how each side was checked (found in corpus, heading similarity, text similarity, numbers compared)
  change       what the cross-check found changed (numbers, durations, wording) in addition to the table's own summary
  status       "machine_cross_checked" at best. Nothing here is "human_verified": that needs a person (see `human_verified`).

Section numbers are never assumed equal. A judgment keeps its historical meaning: `describe` always states which Act the
judgment interpreted and which Act applies now. Pure functions plus an injectable provision getter, so tests need no corpus.
"""
import csv
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[3]
TABLE = ROOT / "data" / "mappings" / "transition_mappings.csv"
OUT = ROOT / "data" / "mappings" / "verified" / "statute_mapping.jsonl"

# data, not logic: which table "pair" maps which historical Act to which current Act
PAIRS: Dict[str, Dict[str, str]] = {
    "ipc-bns": {"old": "IPC", "old_needle": "indian penal code", "new": "BNS", "new_needle": "bharatiya nyaya sanhita"},
    "crpc-bnss": {"old": "CrPC", "old_needle": "code of criminal procedure", "new": "BNSS", "new_needle": "bharatiya nagarik suraksha"},
    "iea-bsa": {"old": "IEA", "old_needle": "indian evidence act", "new": "BSA", "new_needle": "bharatiya sakshya"},
}
EFFECTIVE = "2024-07-01"           # BNS, BNSS and BSA came into force on this date (public fact; recorded on every record)
_NOISE = {"code", "sanhita", "act", "adhiniyam", "the", "of", "and", "in", "to", "a", "an", "is", "or", "shall", "be", "by"}
_WORDNUM = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
            "twelve": 12, "fourteen": 14, "fifteen": 15, "twenty": 20, "thirty": 30}
_QTY = re.compile(r"\b(\d[\d,]*|" + "|".join(_WORDNUM) + r")[\s-]+(years?|months?|days?|rupees|thousand|lakh|crore)\b", re.I)
_SUMMARY_CHANGE = re.compile(r"\b(increased|enhanced|reduced|decreased|omitted|deleted|removed|inserted|added|new|replaced|"
                             r"substituted|no change|not changed|same)\b", re.I)


def tokens(s: str) -> List[str]:
    return [t for t in re.findall(r"[a-z0-9]+", (s or "").lower()) if t not in _NOISE]


def quantities(s: str) -> set:
    out = set()
    for n, u in _QTY.findall(s or ""):
        n = n.lower().replace(",", "")
        out.add(f"{_WORDNUM.get(n, n)} {u.lower().rstrip('s')}")
    return out


# penal/procedural boilerplate that every provision shares; it must not make two unrelated offences look alike
_BOILER = {"whoever", "shall", "punished", "punishable", "punishment", "imprisonment", "description", "term", "extend", "fine", "liable",
           "either", "years", "year", "may", "also", "both", "any", "person", "such", "which", "with", "for", "than", "not", "less",
           "months", "month", "rupees", "provided", "section", "sub", "clause"}


def jaccard(a: str, b: str, drop_boilerplate: bool = False) -> float:
    x, y = set(tokens(a)), set(tokens(b))
    if drop_boilerplate:
        x, y = x - _BOILER, y - _BOILER
    return len(x & y) / len(x | y) if x | y else 0.0


def split_sections(field_: str) -> List[str]:
    """'126, 127' -> ['126','127']; '132(1)&(2), 132(3)' -> ['132']; '141-143' -> ['141','142','143']."""
    out: List[str] = []
    for part in re.split(r"[,;/]|\band\b", field_ or ""):
        part = part.strip()
        m = re.match(r"(\d+[A-Za-z]{0,2})\s*-\s*(\d+[A-Za-z]{0,2})$", part)
        if m and m.group(1).isdigit() and m.group(2).isdigit() and 0 < int(m.group(2)) - int(m.group(1)) < 12:
            out += [str(i) for i in range(int(m.group(1)), int(m.group(2)) + 1)]
            continue
        m = re.match(r"(\d+[A-Za-z]{0,2})", part)
        if m and m.group(1) not in out:
            out.append(m.group(1))
    return out


@dataclass
class Mapping:
    pair: str
    original_act: str
    original_sections: List[str]
    original_heading: str
    current_act: str
    current_sections: List[str]
    current_provision: str
    current_heading: str
    table_relation: str                 # as given by the raw table: same / modified / merged / split
    relation: str = "uncertain"         # exact | partial | uncertain  (our cross-checked tier)
    table_change_summary: str = ""
    verification: Dict = field(default_factory=dict)
    change: Dict = field(default_factory=dict)
    status: str = "machine_cross_checked"
    human_verified: bool = False
    effective_from: str = EFFECTIVE
    source: str = "data/mappings/transition_mappings.csv (provenance not recorded in the file)"


ProvisionGetter = Callable[[str, str], Optional[Tuple[str, str]]]   # (act_key 'ipc'|'bns'|.., section) -> (heading, text) or None


def focus(text: str, section: str, provision: str) -> str:
    """When the table points at sub-sections ('318(4)'), compare only those sub-sections' text, not the whole section."""
    subs = re.findall(rf"\b{re.escape(section)}\((\d+)\)", provision or "")
    if not subs:
        return text
    parts = []
    for n in dict.fromkeys(subs):
        m = re.search(rf"\(\s*{n}\s*\)\s", text)
        if not m:
            return text                          # layout not recognised: fall back to the whole section
        nxt = re.search(rf"\(\s*{int(n) + 1}\s*\)\s", text[m.end():])
        parts.append(text[m.start(): m.end() + nxt.start()] if nxt else text[m.start():])
    return " ".join(parts)


def cross_check(row: Dict[str, str], get: ProvisionGetter) -> Mapping:
    p = PAIRS[row["pair"]]
    old_secs, new_secs = split_sections(row["from_section"]), split_sections(row["to_section"])
    m = Mapping(pair=row["pair"], original_act=p["old"], original_sections=old_secs, original_heading=row["from_heading"],
                current_act=p["new"], current_sections=new_secs, current_provision=row["to_provision"],
                current_heading=row["to_heading"], table_relation=row["relation"],
                table_change_summary=(row.get("change_summary") or "")[:1200])
    old = [(s, get(p["old"], s)) for s in old_secs]
    new = [(s, get(p["new"], s)) for s in new_secs]
    missing = [f"{p['old']} {s}" for s, g in old if g is None] + [f"{p['new']} {s}" for s, g in new if g is None]
    old_text = " ".join(g[1] for _, g in old if g)
    new_text = " ".join(focus(g[1], sec, row["to_provision"]) for sec, g in new if g)
    old_head = " / ".join(g[0] for _, g in old if g and g[0])
    new_head = " / ".join(g[0] for _, g in new if g and g[0])
    hs_old = jaccard(row["from_heading"], old_head) if old_head else 0.0       # table heading vs the statute's own heading
    hs_new = jaccard(row["to_heading"], new_head) if new_head else 0.0
    hs_actual = jaccard(old_head, new_head, drop_boilerplate=True) if old_head and new_head else 0.0   # old statute's heading vs new statute's heading
    ts = jaccard(old_text[:3000], new_text[:3000], drop_boilerplate=True) if old_text and new_text else 0.0
    q_old, q_new = quantities(old_text), quantities(new_text)
    m.verification = {"missing_in_corpus": missing, "table_heading_matches_original": round(hs_old, 2),
                      "table_heading_matches_current": round(hs_new, 2), "statute_heading_similarity": round(hs_actual, 2),
                      "text_similarity": round(ts, 2), "original_found": len(old) - sum(g is None for _, g in old),
                      "current_found": len(new) - sum(g is None for _, g in new)}
    added, removed = sorted(q_new - q_old), sorted(q_old - q_new)
    m.change = {"quantities_in_current_only": added, "quantities_in_original_only": removed,
                "numbers_changed": bool(added or removed), "table_summary_keywords": sorted({k.lower() for k in _SUMMARY_CHANGE.findall(row.get("change_summary") or "")})}
    single = len(old_secs) == 1 and len(new_secs) == 1
    # Evidence comes from the two statutes themselves; the table's own headings are only a consistency signal (they often
    # describe the NEW provision for a merged row, so a mismatch with the old statute's heading is not by itself an error).
    if missing or not old_text or not new_text:
        m.relation = "uncertain"
    elif row["relation"] == "same" and single and hs_actual >= 0.8 and ts >= 0.75 and not m.change["numbers_changed"]:
        m.relation = "exact"
    elif hs_actual < 0.3 and ts < 0.2:
        m.relation = "uncertain"           # nothing in the texts supports the pairing beyond the table's say-so
    else:
        m.relation = "partial"
    m.change["legal_position"] = ("unchanged" if m.relation == "exact" else
                                  "changed (numbers/penalty differ)" if m.change["numbers_changed"] else
                                  "modified or restructured: read the table summary and both texts" if m.relation == "partial" else "unknown")
    return m


def build(get: ProvisionGetter, table: Path = TABLE) -> List[Mapping]:
    with open(table, encoding="utf-8", newline="") as fh:
        return [cross_check(r, get) for r in csv.DictReader(fh) if r.get("pair") in PAIRS]


def write(mappings: List[Mapping], out: Path = OUT) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        for m in mappings:
            fh.write(json.dumps(asdict(m), ensure_ascii=False) + "\n")
    return out


# ---- lookup (runtime) -----------------------------------------------------------------------------------------------

_cache: Optional[List[Dict]] = None


def load(path: Path = OUT) -> List[Dict]:
    global _cache
    if _cache is None:
        _cache = [json.loads(l) for l in open(path, encoding="utf-8")] if path.exists() else []
    return _cache


def reset_cache() -> None:
    global _cache
    _cache = None


ALIASES = {"ipc": "IPC", "indian penal code": "IPC", "crpc": "CrPC", "cr.p.c": "CrPC", "code of criminal procedure": "CrPC",
           "iea": "IEA", "evidence act": "IEA", "indian evidence act": "IEA", "bns": "BNS", "bharatiya nyaya sanhita": "BNS",
           "bnss": "BNSS", "bharatiya nagarik suraksha sanhita": "BNSS", "bsa": "BSA", "bharatiya sakshya adhiniyam": "BSA"}


def canonical_act(name: str) -> str:
    return ALIASES.get((name or "").strip().lower().rstrip("."), (name or "").strip())


def lookup(act: str, section: str, records: Optional[List[Dict]] = None) -> List[Dict]:
    """Records in which `act` `section` appears, as the historical side or the current side. IPC 302 never matches BNS 302."""
    act, section = canonical_act(act), str(section).strip().lower()
    out = []
    for r in records if records is not None else load():
        if (r["original_act"] == act and section in [s.lower() for s in r["original_sections"]]) or \
           (r["current_act"] == act and section in [s.lower() for s in r["current_sections"]]):
            out.append(r)
    return out


def describe(r: Dict) -> str:
    """One deterministic sentence: states both Acts and the strength of the mapping; never implies the old law still applies."""
    old = f"{r['original_act']} {', '.join(r['original_sections'])}"
    new = f"{r['current_act']} {r['current_provision'] or ', '.join(r['current_sections'])}"
    strength = {"exact": "exact correspondence (headings and texts match; no change in numbers)",
                "partial": "partial correspondence (the provision was modified, merged or split)",
                "uncertain": "uncertain correspondence (not confirmed against the statute texts)"}[r["relation"]]
    return (f"{old} (historical, in force until 30 June 2024) corresponds to {new} (current, from {r['effective_from']}): {strength}. "
            f"Machine cross-checked, not verified by a lawyer.")


# The raw table's own words for a change that is only a renumbering: one sentence, "No change", the only exception being that
# the old section became a sub-section. Anything else (an added penalty, a replaced word, a clause that differs) is not matched.
RENUMBER_ONLY = re.compile(r"^\s*no\s+change\s*,?\s*(except\s+)?(?:the\s+)?(?:ipc|crpc|evidence act|iea)?\s*(?:section\s+)?"
                           r"(?:is\s+)?(?:included|presented|incorporated)\s+as\s+(?:a\s+)?sub-?\s?section(?:\s+in\s+\w+)?\s*\.?\s*$", re.I)

EXACT, RESTRUCTURED, PARTIAL, RELATED, UNVERIFIED = "exact", "restructured", "partial", "related", "unverified"


def tier(r: Dict) -> str:
    """Five tiers; none of them is lawyer-verified (`human_verified` stays False).
      exact         one provision to one provision; headings, texts and figures match after renaming (machine cross-check)
      restructured  the table itself says only 'no change; included as a sub-section', headings equal, no figure differs
      partial       modified, merged or split, or a figure/period differs, or the table records any other change
      related       a neighbouring provision whose heading and text are not close: NOT an equivalent
      unverified    a provision is missing from the corpus or nothing in the texts supports the pairing
    Equal headings, unchanged figures or high text similarity alone never promote a record above `partial`."""
    rel = r["relation"]
    if rel == "exact":
        return EXACT
    if rel == "uncertain":
        return UNVERIFIED
    v, ch = r.get("verification") or {}, r.get("change") or {}
    if (RENUMBER_ONLY.match(r.get("table_change_summary") or "") and (v.get("statute_heading_similarity") or 0) >= 0.8
            and not ch.get("numbers_changed")):
        return RESTRUCTURED
    if (v.get("statute_heading_similarity") or 0) < 0.3 and (v.get("text_similarity") or 0) < 0.5:
        return RELATED
    return PARTIAL


def old_law_refs_verified(refs: List[Tuple[str, str]], records: Optional[List[Dict]] = None) -> Tuple[bool, List[str]]:
    """For (historical act, section) pairs from a question: (all have an EXACT cross-checked mapping, descriptions).
    Anything partial, uncertain or absent keeps the answer unverified: compliance then sends it to a human."""
    notes, ok = [], bool(refs)
    for act, sec in refs:
        found = [r for r in lookup(act, sec, records) if r["original_act"] == canonical_act(act)]
        if not found:
            ok = False
            notes.append(f"No cross-checked mapping is available for {canonical_act(act)} {sec}; none is asserted.")
            continue
        notes += [describe(r) for r in found[:2]]
        ok = ok and all(r["relation"] == "exact" for r in found)
    return ok, notes


def old_law_refs_deliverable(refs: List[Tuple[str, str]], records: Optional[List[Dict]] = None) -> bool:
    """True when every named historical provision has records and ALL of them are `exact` or `restructured`. This only decides
    whether the answer is held for a lawyer; it never makes a mapping 'verified'."""
    if not refs:
        return False
    for act, sec in refs:
        found = [r for r in lookup(act, sec, records) if r["original_act"] == canonical_act(act)]
        if not found or any(tier(r) not in (EXACT, RESTRUCTURED) for r in found):
            return False
    return True
