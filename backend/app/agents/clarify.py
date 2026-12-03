"""Intent clarification: ask ONE question instead of building a criminal case on a guess.

A lay accusation such as "someone accused me of robbing money and charging me more of it" can mean theft, robbery, extortion,
cheating, overcharging, a false complaint, or a demand for extra money. Each is a different offence with a different answer, and
none of them is an arrest/custody question until the user says so. This gate is deterministic (no model call) and fires only
when the question carries an accusation and the offence words are non-technical or contradictory; a question that names one
clear offence or provision goes straight to research.
"""
import re
from typing import Optional

_ACCUSED = re.compile(r"\b(accus\w+|alleg\w+|blam\w+|complain\w*\s+(?:against|about)\s+me|charged\s+me|says?\s+i|claims?\s+i|"
                      r"saying\s+i|said\s+i|booked\s+me|case\s+against\s+me)\b", re.I)
_ROB = re.compile(r"\b(rob(?:bing|bed|s)?|looting|looted|loot)\b", re.I)
_MORE = re.compile(r"\b(charg\w+\s+(?:me\s+)?(?:more|extra|too\s+much)|overcharg\w+|extra\s+(?:money|amount|charges?)|"
                   r"more\s+(?:money|amount)\s+than)\b", re.I)
_MONEY = re.compile(r"\b(money|cash|amount|rupees|rs\.?|payment)\b", re.I)
_CLEAR = re.compile(r"\b(weapon|knife|gun|violence|force|threat\w*|snatch\w*|section\s+\d+|\bipc\b|\bbns\b|\bfir\b|police\s+(?:case|complaint)|"
                    r"theft|stole|stealing|cheat\w*|fraud|extort\w*|dacoity|defam\w*|false\s+(?:case|complaint)|forg\w+)\b", re.I)

CLARIFYING_QUESTION = (
    "Before I look up the law, I want to be sure what this is about. When you say you are accused of \"robbing money and "
    "charging more\", which of these is closest to what was said against you: (1) taking money or property without the owner's "
    "consent, (2) taking it by force or threat, (3) charging a customer or client more than the agreed or lawful price, "
    "(4) deceiving someone to get money, or (5) something else, such as someone demanding extra money from you or making a "
    "false complaint? Also tell me who made the accusation (a private person, an employer, or the police) and whether any "
    "FIR or written notice has been issued."
)


def needs_clarification(question: str) -> Optional[str]:
    q = question or ""
    if not _ACCUSED.search(q) or _CLEAR.search(q.replace("robbing", "").replace("robbed", "")) and not _ROB.search(q):
        return None
    rob, more, money = bool(_ROB.search(q)), bool(_MORE.search(q)), bool(_MONEY.search(q))
    # "robbing money" is not a legal term; "robbing" together with a charging/overcharging complaint mixes two offences
    if (rob and (more or money)) or (more and money and _ACCUSED.search(q)):
        if re.search(r"\b(weapon|knife|gun|violence|threat\w*|snatch\w*|section\s+\d+|ipc|bns)\b", q, re.I):
            return None
        return CLARIFYING_QUESTION
    return None


AMBIGUITY_MARGIN = 0.12      # a retrieved provision this far ahead of every other Act's is taken as the one meant


def ambiguous_provision(question: str, items) -> Optional[str]:
    """"What is the purpose of Section 23?" names a section but no Act. If retrieval then returns that section number from
    several Acts and none clearly fits the rest of the question, answering from whichever ranked first cites the wrong law
    with full confidence. One question is asked instead. Articles are not covered (a bare Article means the Constitution)."""
    from app.rag.legal_refs import extract_references, strong_acts
    refs = extract_references(question or "")
    bare = [str(r["section_no"]) for r in refs if r.get("section_no") and not r.get("act_needle")]
    if not bare or any(r.get("act_needle") for r in refs) or strong_acts(question):
        return None
    try:
        from app.rag.corpus_store import get_corpus_store
        if get_corpus_store().act_named_in(question):
            return None
    except Exception:
        pass
    best = {}
    for e in items:
        if e.kind == "judgment" or not e.title:
            continue
        best[e.title] = max(best.get(e.title, 0.0), e.score or 0.0)
    if len(best) < 2:
        return None
    ranked = sorted(best.items(), key=lambda kv: -kv[1])
    if ranked[0][1] - ranked[1][1] >= AMBIGUITY_MARGIN:
        return None
    secs = " and ".join(dict.fromkeys(bare))
    names = "; ".join(t for t, _ in ranked[:4])
    return (f"Which Act do you mean? Section {secs} exists in many Acts, and your question does not name one. My database has, "
            f"for example: {names}. Please ask again with the Act's name (for example \"Section {bare[0]} of the ... Act\"), "
            "so that I answer from the right law instead of guessing.")
