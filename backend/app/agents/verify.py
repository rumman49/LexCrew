"""Deterministic verification: quote matching, claim-to-evidence mapping, status and conflict checks.

No LLM is involved here on purpose: a claim is accepted only if Python can find its support in the retrieved text.
"""
import re
from difflib import SequenceMatcher
from typing import Dict, List, Optional, Tuple

from app.agents.schemas import Claim, ClaimVerdict, EvidenceItem
from app.rag.rag_pipeline import ACT_NAME_RE

MIN_QUOTE_WORDS = 5
FUZZY_QUOTE = 0.9

_WORDNUM = {"two": "2", "three": "3", "four": "4", "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
            "ten": "10", "twelve": "12", "fourteen": "14", "fifteen": "15", "twenty": "20", "thirty": "30"}
_STOP = set("this that with from which shall will have been under such other than their there where when also "
            "into upon may any the and for are not but its has who can must only each one section act".split())
_HOLD = re.compile(r"\b(held|holds|holding|ruled|decided|observed|laid down|concluded|found that)\b", re.I)
_SUBMIT = re.compile(r"\b(submitted|argued|contended|counsel|petitioner|respondent|appellant)\b", re.I)
_SECREF = re.compile(r"\b(?:sections?|sec\.?|s\.|articles?|art\.|rules?|regulations?)\s+(\d+[A-Za-z]{0,2})\b", re.I)


def norm(s: str) -> List[str]:
    """Lowercase word tokens; number words become digits so 'three years' matches '3 years'."""
    toks = re.findall(r"[\w]+", (s or "").lower())
    return [_WORDNUM.get(t, t) for t in toks]


def numbers(s: str) -> set:
    return {t for t in norm(s) if t.isdigit()}


def match_quote(quote: str, text: str) -> Tuple[bool, float]:
    """(found, score). Exact token-sequence match, else a >=0.9 fuzzy match of a same-length window."""
    q, t = norm(quote), norm(text)
    if len(q) < MIN_QUOTE_WORDS or not t:
        return False, 0.0
    n = len(q)
    qset = set(q)
    best = 0.0
    for i in range(0, max(1, len(t) - n + 1)):
        if t[i] not in qset:
            continue
        w = t[i:i + n]
        if w == q:
            return True, 1.0
        r = SequenceMatcher(None, q, w, autojunk=False).ratio()
        best = max(best, r)
    return best >= FUZZY_QUOTE, round(best, 3)


def _content_words(s: str) -> set:
    return {w[:5] for w in norm(s) if len(w) >= 4 and not w.isdigit() and w not in _STOP}


_NEG = {"not", "no", "never", "neither", "nor", "cannot", "without", "except", "unless"}
PARAPHRASE_MIN = 0.6      # share of the claim's content words found in the cited evidence
POOLED_MIN = 0.7          # stricter share when support must be pooled from evidence the claim did not cite
NEEDS_CHECK_MIN = 0.4     # below PARAPHRASE_MIN but above this: neither accepted nor silently dropped


def _coverage(claim_text: str, evidence_text: str) -> float:
    cw = _content_words(claim_text)
    return len(cw & _content_words(evidence_text)) / len(cw) if cw else 1.0


_DUR = re.compile(r"\b(\d+|" + "|".join(_WORDNUM) + r"|one)[\s-]+(years?|months?|days?)\b", re.I)


def durations(s: str) -> set:
    """Imprisonment-style durations ('3 years') so a bare number elsewhere in the text cannot support them."""
    return {f"{_WORDNUM.get(n.lower(), '1' if n.lower() == 'one' else n)} {u.lower().rstrip('s')}" for n, u in _DUR.findall(s or "")}


_SUBJECT = re.compile(r"\b([A-Z][a-z]{2,}(?:\s+[A-Z][a-z.]+){1,3})\s+(?:observed|held|ruled|laid down|stated|noted|said|reasoned|concluded)\b")
_NOT_A_CASE = {"court", "tribunal", "bench", "parliament", "legislature", "government", "judge", "justice", "committee", "commission",
               "supreme", "high", "apex", "constitution", "state", "union", "authority", "magistrate"}
_GENERIC_Q = {"suprem", "court", "judgm", "held", "hold", "case", "cases", "law", "legal", "india", "indian", "what", "does", "expla",
              "about", "state", "union", "matte", "under", "which", "decis", "decid", "says", "tell", "said", "explain"}


def _case_identity_problems(claim: Claim, evidence: List[EvidenceItem]) -> List[str]:
    """A claim that names a person or case as the author of a holding ("Arnesh Kumar observed ...") must rest on a judgment whose
    own title carries that name; a later judgment that merely quotes it is not that case."""
    judg = [e for e in evidence if e.kind == "judgment"]
    if not judg:
        return []
    out = []
    for m in _SUBJECT.finditer(claim.text):
        toks = re.findall(r"[a-z]{3,}", m.group(1).lower())
        if not toks or any(t in _NOT_A_CASE for t in toks):
            continue
        if not any(all(t in e.title.lower() for t in toks) for e in judg):
            out.append(f"'{m.group(1)}' is named as the source of a holding but the cited judgment is "
                       f"{'; '.join(sorted({e.title for e in judg}))[:140]}")
    return out


def _relevance_problem(claim: Claim, question: str, cited: List[EvidenceItem]) -> Optional[str]:
    """Support is not relevance: a judgment paragraph can be quoted accurately and still not answer the question asked.
    Judgment-based claims must share at least one distinctive term with the question."""
    if not question or not any(e.kind == "judgment" for e in cited):
        return None
    qw = _content_words(question) - _GENERIC_Q
    if len(qw) < 2:
        return None
    return None if qw & _content_words(claim.text) else "claim does not address the question (shares no distinctive term with it)"


def _attribution_problems(claim: Claim, evidence: List[EvidenceItem]) -> List[str]:
    """A provision named WITH its act ("section 406 BNS", "Article 19 of the Constitution") must exist in that act in the
    evidence: either as an evidence provision of that act, or quoted inside that act's evidence text (cross-reference).
    An IPC section can therefore never pass as a BNS section, nor the reverse."""
    from app.rag.legal_refs import extract_references
    out: List[str] = _case_identity_problems(claim, evidence)
    for r in extract_references(claim.text):
        needle = (r.get("act_needle") or "").lower()
        num = str(r.get("section_no") or r.get("article_no") or "")
        if not needle or not num:
            continue
        kind = "section_no" if r.get("section_no") else "article_no"
        same_act = [e for e in evidence if needle in e.title.lower()]
        ok = any(str(e.meta.get(kind) or "").lower() == num.lower() for e in same_act) or any(
            re.search(rf"\b(?:sections?|articles?|s\.)\s*{re.escape(num)}\b", e.text, re.I) for e in same_act)
        if not ok:
            # a judgment restating "Article 21 of the Constitution" / "section 406 of the IPC": the judgment's own words must pair the
            # provision with the SAME Act (its name, a key word of it, or its initials), so IPC 406 still cannot pass as BNS 406
            words = [w for w in re.findall(r"[a-z]{4,}", needle) if w not in ("code", "india", "indian", "act")]
            initials = "".join(w[0] for w in needle.split() if w not in ("of", "the"))
            alts = "|".join(map(re.escape, words + ([initials] if len(initials) >= 3 else [])))
            ok = any(e.kind == "judgment" and re.search(
                rf"\b(?:sections?|articles?|s\.)\s*{re.escape(num)}\b[^.]{{0,100}}?\b(?:{alts})\b", e.text, re.I) for e in evidence)
        if not ok:
            have = ", ".join(sorted({f"{e.title} {e.provision}".strip() for e in evidence}))[:160]
            out.append(f"{kind[:-3]} {num} is attributed to '{r.get('act_needle')}' but the cited evidence is: {have}")
    return sorted(set(out))


_PENALTY_ROOTS = ("death", "life", "imprison", "fine", "rigorous", "transportation", "whipping", "forfeit", "confiscat", "compensation")


def _penalty_problems(claim_text: str, evidence_text: str) -> List[str]:
    """Punishment terms are operative facts, like numbers. 'Punishable with death' cannot rest on a text that never says death,
    however many of the claim's other words the text shares."""
    c, e = claim_text.lower(), evidence_text.lower()
    return [f"penalty term '{r}' is not in the cited evidence" for r in _PENALTY_ROOTS if r in c and r not in e]


# Outcome-defining words: a claim that says "death" / "life" / "rigorous" / "non-bailable" must find that word in the evidence,
# however well the rest of the sentence is covered (otherwise "punishable with imprisonment up to three years" would also
# validate "punishable with death" at 2/3 coverage).
_OPERATIVE = {"death", "life", "rigor", "simpl", "fine", "capit", "baila", "cogni", "compo", "acqui", "convi", "forfe", "solit"}


def _operative_problems(claim: Claim, evidence_text: str) -> List[str]:
    have = {w[:5] for w in norm(evidence_text) if len(w) >= 4}
    miss = sorted({w[:5] for w in norm(claim.text) if len(w) >= 4 and w[:5] in _OPERATIVE} - have)
    return [f"outcome term(s) not in cited evidence: {miss}"] if miss else []


_YEAR = re.compile(r"^(?:18|19|20)\d\d$")


def _jurisdiction_problems(claim_text: str, question: str) -> List[str]:
    """A foreign national's offence abroad is not within the BNS merely because of the offence (BNS 1(4)/(5) give conditions).
    An unconditional 'the BNS applies' claim for that case contradicts the text it paraphrases, so it is rejected."""
    if not question:
        return []
    from app.rag.jurisdiction import scenario
    if scenario(question) != "C":
        return []
    t = claim_text or ""
    if re.search(r"\b(applies|applicable|liable|punishable|prosecut\w*|covered)\b", t, re.I) and \
            not re.search(r"\b(if|only|unless|provided|where|another|not|cannot|except|computer resource|registered)\b", t, re.I):
        return ["unconditional claim that the BNS reaches a foreign national's offence abroad; BNS 1(4)/(5) apply only on conditions"]
    return []


def _identifier_problems(claim: Claim, full: str, question: str = "") -> List[str]:
    """Hard checks, independent of wording: numbers, provision numbers and act names must exist in the evidence."""
    out: List[str] = _operative_problems(claim, full)
    missing_nums = numbers(claim.text) - numbers(full)
    # a year the user wrote (a date condition such as "after 1 July 2024") may be echoed; no other number may
    missing_nums -= {n for n in numbers(question) if _YEAR.match(n)}
    if missing_nums:
        out.append(f"numbers not in cited evidence: {sorted(missing_nums)}")
    out += _penalty_problems(claim.text, full)
    out += _fine_conjunction_problems(claim.text, full)
    out += _modality_problems(claim.text, full)
    out += _jurisdiction_problems(claim.text, question)
    missing_dur = durations(claim.text) - durations(full)
    if missing_dur and not missing_nums:
        out.append(f"duration not stated in cited evidence: {sorted(missing_dur)}")
    for ref in {m.group(1).lower() for m in _SECREF.finditer(claim.text)}:
        if not re.search(rf"\b{re.escape(ref)}\b", full.lower()):
            out.append(f"provision {ref} is not in cited evidence")
    plain = " ".join(norm(full))
    for m in ACT_NAME_RE.findall(claim.text):
        name = " ".join(norm(re.sub(r"^The\s+", "", m.strip())))
        if name not in plain:
            out.append(f"act '{m.strip()}' is not in cited evidence")
    return out


# Phrases that change WHAT a provision does. A claim may use them only if the cited text does ("may include community service in
# addition to or instead of imprisonment" rested on a proviso that says the person "shall be punished with community service").
_MODALITY = re.compile(r"\b(in addition to|instead of|in lieu of|alternatively|at the (?:court's|discretion)|may also include)\b", re.I)


def _modality_problems(claim_text: str, evidence_text: str) -> List[str]:
    claim_m = {m.group(1).lower() for m in _MODALITY.finditer(claim_text or "")}
    ev_m = {m.group(1).lower() for m in _MODALITY.finditer(evidence_text or "")}
    missing = sorted(claim_m - ev_m)
    return [f"the claim says '{', '.join(missing)}' but the cited text does not" ] if missing else []


_FINE_AND = re.compile(r"\band\s+(?:shall\s+)?(?:also\s+)?(?:be\s+liable\s+to\s+)?(?:with\s+)?(?:a\s+)?fine\b", re.I)
_FINE_OR = re.compile(r"\bor\s+(?:with\s+)?(?:a\s+)?fine\b|\bor\s+(?:with\s+)?both\b|and/or", re.I)


def _fine_conjunction_problems(claim_text: str, evidence_text: str) -> List[str]:
    """'Imprisonment up to six months OR fine or both' and 'imprisonment up to one year AND fine' are different punishments.
    A claim that states a term with the fine as an addition must rest on text that makes it one for THAT term, and the reverse.
    Checked only when both the claim and the evidence sentence carrying the same term are unambiguous."""
    out: List[str] = []
    ev_sents = [s for s in re.split(r"(?<=[.;:])\s+|\n+", evidence_text or "") if re.search(r"\bfine\b", s, re.I)]
    for sent in re.split(r"(?<=[.;])\s+", claim_text or ""):
        durs = durations(sent)
        c_and, c_or = bool(_FINE_AND.search(sent)), bool(_FINE_OR.search(sent))
        if not durs or c_and == c_or:
            continue
        rel = [s for s in ev_sents if durs & durations(s)]
        if not rel:
            continue
        e_or = any(_FINE_OR.search(s) for s in rel)
        e_and = any(_FINE_AND.search(s) and not _FINE_OR.search(s) for s in rel)
        if c_and and e_or and not e_and:
            out.append(f"for {sorted(durs)} the cited text makes the fine an alternative ('or with fine'), not an addition")
        if c_or and e_and and not e_or:
            out.append(f"for {sorted(durs)} the cited text adds the fine to imprisonment ('and with fine'), it is not an alternative")
    return out


def _provkey(e: EvidenceItem):
    return tuple(str(e.meta.get(k) or "") for k in ("section_no", "article_no", "rule_no"))


def check_claim(claim: Claim, ev: Dict[str, EvidenceItem], pool: Optional[List[EvidenceItem]] = None,
                question: str = "") -> ClaimVerdict:
    """Auditable verdict. Hard failures (identifiers, judgment-part misuse) reject. Support is then established by,
    in order: a verbatim/fuzzy quote; paraphrase coverage of the cited evidence; pooled coverage across the cited
    evidence plus the other verified evidence. Weak support is `needs_check`, never silently approved."""
    reasons: List[str] = []

    def verdict(status, basis=(), cov=0.0, ids=None):
        from app.agents.evidence import provenance
        used_ids = list(ids or [])
        return ClaimVerdict(claim=claim, claim_id=claim.claim_id, supported=status == "verified", reasons=reasons, status=status,
                            basis=list(basis), coverage=round(cov, 2), evidence_ids=used_ids,
                            sources=[provenance(ev[i]) for i in dict.fromkeys(used_ids) if i in ev])

    if len(claim.text.split()) < 3:
        reasons.append("claim is empty")
    cited = [ev[i] for i in claim.evidence_ids if i in ev]
    if not claim.evidence_ids:
        reasons.append("no evidence cited")
    elif len(cited) != len(set(claim.evidence_ids)):
        reasons.append("cites evidence ids that do not exist")
    if cited and not any(e.verified for e in cited):
        reasons.append("only unverified (external) sources cited")
    cited = [e for e in cited if e.verified]
    if not cited:
        return verdict("rejected") if reasons else (reasons.append("no verified evidence") or verdict("rejected"))

    full = " ".join(" ".join((e.text, e.title, e.provision, e.court, e.date, e.citation)) for e in cited)
    # other chunks of the same document (parent/child, adjoining sub-sections) may carry a number or reference the
    # claim relies on; identifiers are checked against the cited evidence plus those siblings, nothing else
    sibs = [e for e in (pool or []) if e.verified and e.id not in {c.id for c in cited}
            and e.kind == cited[0].kind and e.title == cited[0].title
            and (e.kind == "judgment" or _provkey(e) == _provkey(cited[0]))]
    ident_text = full + " " + " ".join(e.text for e in sibs)
    reasons += _identifier_problems(claim, ident_text, question)
    reasons += _attribution_problems(claim, cited + sibs)

    # judgments: a holding must rest on the court's own words, not on counsel's submissions or the facts
    for e in cited:
        if e.kind == "judgment" and e.judgment_part in ("submissions", "facts", "header"):
            if _HOLD.search(claim.text) and not any(x.kind == "judgment" and x.judgment_part in
                                                    ("analysis", "conclusion", "headnote") for x in cited):
                reasons.append(f"holding attributed to the court but cited text is {e.judgment_part}")
            if e.judgment_part == "submissions" and not _SUBMIT.search(claim.text) and len(cited) == 1:
                reasons.append("counsel's submission presented as a finding")
    if reasons:
        return verdict("rejected", cov=_coverage(claim.text, full))

    # support
    quote_ok = any(match_quote(claim.quote, e.text)[0] for e in cited)
    cov = _coverage(claim.text, full)
    neg_claim = {w for w in norm(claim.text) if w in _NEG}
    neg_ev = {w for w in norm(full) if w in _NEG}
    # A negative answer rarely uses the statute's own negative word ("No, a child cannot be punished" rests on "shall not
    # apply to a child"). It passes when its own verbatim quote is found in the cited text AND that quote is itself negative;
    # without such a quote the old rule stands (every negative word of the claim must occur in the cited text).
    quoted_negative = quote_ok and any(w in _NEG for w in norm(claim.quote))
    if neg_claim - neg_ev and not quoted_negative:
        reasons.append(f"claim is negated ({sorted(neg_claim - neg_ev)}) but the cited evidence is not")
        return verdict("needs_check", ["negation"], cov)
    off_topic = _relevance_problem(claim, question, cited)
    if off_topic:
        reasons.append(off_topic)
        return verdict("needs_check", ["off-topic"], cov)
    if not quote_ok and len(norm(claim.quote)) >= MIN_QUOTE_WORDS:
        reasons.append("supplied quote not found in the cited evidence; claim supported by paraphrase coverage only")
    if quote_ok:
        return verdict("verified", ["quote"] + (["wording"] if cov >= PARAPHRASE_MIN else []), cov,
                       [e.id for e in cited])
    if cov >= PARAPHRASE_MIN:
        return verdict("verified", ["paraphrase"], cov, [e.id for e in cited])
    # pooled support: the claim may rest on an adjoining chunk it did not cite (parent/child, same provision)
    others = sibs
    if others:
        pooled = full + " " + " ".join(e.text for e in others)
        if _coverage(claim.text, pooled) >= POOLED_MIN and not _identifier_problems(claim, pooled, question):
            helpers = [e.id for e in others if _coverage(claim.text, e.text) > 0]
            return verdict("verified", ["multi-source"], _coverage(claim.text, pooled),
                           [e.id for e in cited] + helpers)
    if cov >= NEEDS_CHECK_MIN:
        reasons.append(f"paraphrase only partly covered by the cited evidence ({cov:.0%})")
        return verdict("needs_check", ["partial-paraphrase"], cov)
    reasons.append("claim wording is not supported by the cited evidence")
    return verdict("rejected", cov=cov)


def verify_claims(claims: List[Claim], evidence: List[EvidenceItem], question: str = "") -> Tuple[List[ClaimVerdict], List[ClaimVerdict]]:
    """-> (verified, not_verified). `not_verified` holds rejected AND needs_check verdicts; read `.status`."""
    ev = {e.id: e for e in evidence}
    ok, bad = [], []
    for c in claims:
        v = check_claim(c, ev, evidence, question)
        (ok if v.supported else bad).append(v)
    return ok, bad


# ---- status, jurisdiction and conflict checks -----------------------------------------------------------

_REPEALED_ACTS = re.compile(r"\b(indian penal code|code of criminal procedure|indian evidence act)\b", re.I)


def status_issues(used: List[EvidenceItem]) -> List[str]:
    """Law the corpus records as repealed/spent, plus the three colonial codes the BNS/BNSS/BSA replaced on 1 July 2024:
    historical, must not be presented as current. (The corpus records no status for them, so the title is checked.)"""
    out = [f"{e.id} ({e.label()}) is recorded as {e.status}: historical, not current law"
           for e in used if e.kind != "judgment" and e.status and e.status not in ("in_force", "decided")]
    out += [f"{e.id} ({e.label()}) is the {_REPEALED_ACTS.search(e.title).group(1).title()}, replaced from 1 July 2024 by the "
            "BNS/BNSS/BSA: it applies only to older offences, not as current law"
            for e in used if e.kind != "judgment" and _REPEALED_ACTS.search(e.title)
            and not any(e.id in x for x in out)]
    return out


def amendment_note(used: List[EvidenceItem]) -> List[str]:
    """One advisory line when cited law has recorded amendments (the corpus holds the consolidated text)."""
    ids = [e.id for e in used if e.kind != "judgment" and e.meta.get("amended_by")]
    return [f"{', '.join(ids)} has recorded amendments; the text shown is the corpus version, so confirm it is "
            "current on the official portal."] if ids else []


def detect_conflicts(evidence: List[EvidenceItem], query_states: set) -> List[str]:
    out = []
    law = [e for e in evidence if e.kind in ("legislation", "rule")]
    juris = {e.jurisdiction for e in law if e.jurisdiction}
    if len(juris) > 1 and not query_states:
        out.append("Evidence mixes Central and State law (" + ", ".join(sorted(juris)) + ") and the question names no "
                   "state: the applicable law depends on the state.")
    titles = " ".join(e.title.lower() for e in law)
    if "indian penal code" in titles and "bharatiya nyaya sanhita" in titles:
        out.append("Evidence contains both the repealed Indian Penal Code and the Bharatiya Nyaya Sanhita: "
                   "old and new law must not be mixed.")
    seen: Dict[str, str] = {}
    for e in law:
        k = f"{e.title.lower()}|{e.provision}"
        sig = " ".join(norm(e.text))[:300]
        if k in seen and seen[k] != sig:
            out.append(f"Two different texts were retrieved for {e.label()}: check which version applies.")
        seen.setdefault(k, sig)
    return out
