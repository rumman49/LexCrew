"""Territorial reach of the BNS for an offence with a foreign element. Four different situations, never merged:

  A  committed IN India, accused later leaves/flees abroad   -> BNS 1(3) (territorial liability); BNSS 84 proclamation and
                                                               BNSS 356 trial in absence of a proclaimed offender. Leaving does
                                                               not end liability. Bringing the person back is a separate
                                                               extradition/treaty process that the retrieved text does not decide.
  B  committed OUTSIDE India by a citizen of India           -> BNS 1(5)(a); BNSS 208 (needs the Central Government's sanction)
  C  committed OUTSIDE India by a foreign national           -> NOT covered merely because the victim/place is abroad: only
                                                               BNS 1(4) (liable under another Indian law), 1(5)(b) Indian ship/
                                                               aircraft, 1(5)(c) offence targeting a computer resource in India
  D  aboard an Indian-registered ship or aircraft            -> BNS 1(5)(b) (any person, wherever the vessel is); BNSS 208(b)

Sub-section numbers were read from the corpus text of BNS section 1 and BNSS 208/84/356 (not from memory). Detection is by
the question's own words; when the facts do not decide between the cases, no scenario is asserted and the note asks.
"""
import re
from typing import List, Optional, Tuple

from app.rag.legal_transition import NEEDLE

_PLACES = (r"usa|us|uk|america|england|dubai|uae|canada|australia|germany|france|singapore|china|pakistan|nepal|bangladesh|london|paris|"
           r"new york|sydney|toronto|tokyo|doha|riyadh|kathmandu|dhaka|karachi|colombo|thailand|malaysia|italy|russia|dubai|abu dhabi|"
           r"saudi arabia|qatar|kuwait|oman|sri lanka|bhutan|myanmar|nigeria|south africa|new zealand|europe|gulf|middle east")
_FLEE = re.compile(r"\b(flee|fled|fleeing|abscond\w*|escap\w+|leav(?:e|es|ing)|left|run\s+away|ran\s+away|go(?:es|ing)?\s+abroad|"
                   r"went\s+abroad|move[sd]?\s+abroad|evad\w+)\b[^.?!]{0,40}\b(country|india|abroad|overseas|nation)\b|"
                   r"\b(flee|fled|fleeing|abscond\w*|escap\w+|ran|run|went|go|going|travel\w*|move[sd]?)\s+(?:away\s+)?to\s+(?:" + _PLACES + r")\b", re.I)
_ABROAD = re.compile(r"\b(outside\s+india|abroad|overseas|foreign\s+(?:country|land|soil)|(?:in|at)\s+(?:the\s+)?(?:" + _PLACES + r")|beyond\s+india)\b", re.I)
_IN_INDIA = re.compile(r"\b(in\s+india|within\s+india|in\s+(?:delhi|mumbai|bombay|chennai|kolkata|bengaluru|bangalore|hyderabad|pune|"
                       r"jaipur|lucknow|punjab|kerala|gujarat)|here\s+in\s+india)\b", re.I)
_CITIZEN = re.compile(r"\b(indian\s+(?:citizen|national)|citizen\s+of\s+india|i\s+am\s+(?:an\s+)?indian|nri|non[- ]resident\s+indian)\b", re.I)
_FOREIGNER = re.compile(r"\b(foreign\s+(?:national|citizen|tourist)|foreigner|non[- ]citizen|not\s+an?\s+indian|american|british|"
                        r"pakistani|bangladeshi|chinese|nepali|national\s+of\s+(?!india))\b", re.I)
_CRAFT = re.compile(r"\b(ship|vessel|aircraft|airplane|aeroplane|flight|plane|air\s+india|on\s+board|aboard|cruise)\b", re.I)
_REGISTERED_IN_INDIA = re.compile(r"\b(indian[- ](?:registered|flag(?:ged)?|ship|vessel|aircraft|airline|flight)|registered\s+in\s+india|"
                                  r"air\s+india|indigo|spicejet|vistara)\b", re.I)
_OFFENCE_WORD = re.compile(r"\b(kill\w*|murder\w*|stab\w*|rob\w*|steal\w*|stole|theft|rape\w*|assault\w*|cheat\w*|fraud|offen[cs]e|"
                           r"crime|hack\w*|commit\w*|attack\w*|shot|shoot\w*|hurt)\b", re.I)


def scenario(question: str) -> Optional[str]:
    """'A'|'B'|'C'|'D' or None. Order matters: a ship/aircraft fact decides D before nationality is looked at."""
    q = question or ""
    if not _OFFENCE_WORD.search(q) and not _FLEE.search(q):
        return None
    if _CRAFT.search(q) and (_REGISTERED_IN_INDIA.search(q)):
        return "D"
    if _FOREIGNER.search(q) and (_ABROAD.search(q) or not _IN_INDIA.search(q)) and not _FLEE.search(q):
        return "C"
    if _CITIZEN.search(q) and _ABROAD.search(q) and not _FLEE.search(q):
        return "B"
    if _FLEE.search(q) and not (_ABROAD.search(q) and re.search(r"\b(there|while\s+(?:i\s+was\s+)?(?:abroad|overseas)|when\s+i\s+was\s+(?:abroad|in))\b", q, re.I)):
        return "A"
    return None


PINS = {"A": [("bharatiya nyaya sanhita", "1"), ("bharatiya nagarik suraksha", "84"), ("bharatiya nagarik suraksha", "356")],
        "B": [("bharatiya nyaya sanhita", "1"), ("bharatiya nagarik suraksha", "208")],
        "C": [("bharatiya nyaya sanhita", "1"), ("bharatiya nagarik suraksha", "208")],
        "D": [("bharatiya nyaya sanhita", "1"), ("bharatiya nagarik suraksha", "208")]}


def pins(question: str) -> List[Tuple[str, str]]:
    return PINS.get(scenario(question) or "", [])


SEPARATE = ("Which law reaches the act (jurisdiction) is a different question from investigation, arrest, extradition, "
            "proclamation and trial in absence; none of these follows automatically from another.")

NOTES = {
    "A": ("Leaving India does not end liability for an offence committed in India: the BNS applies to every act done within India "
          "(BNS 1(3)). What happens next depends on the stage. Investigation and arrest are carried out under the BNSS, and an "
          "arrest abroad depends on the other country. A court may publish a proclamation only after a warrant has been issued "
          "against a person who has absconded or is concealing himself (BNSS 84(1)); he can be declared a proclaimed offender only "
          "if the offence is punishable with ten years or more, imprisonment for life or death and he fails to appear (BNSS 84(4)). "
          "Trial in his absence is not automatic: BNSS 356 allows it only for a declared proclaimed offender who has absconded to "
          "evade trial with no immediate prospect of arrest, not before ninety days after the charge is framed, and only after two "
          "warrants and a newspaper notice. Bringing a person back from another country is a separate extradition process that "
          "depends on the country concerned and is not decided by these provisions."),
    "B": ("An offence committed outside India by a citizen of India falls within the BNS (BNS 1(5)(a)) and can be dealt with as if "
          "committed at any place in India where he is found or where the offence is registered; it cannot be inquired into or "
          "tried in India without the previous sanction of the Central Government (BNSS 208). Whether he can be arrested or brought "
          "back from the country concerned is a separate matter of that country's law and of extradition."),
    "C": ("A foreign national who commits an offence outside India is not within the BNS merely because of the offence. The BNS "
          "reaches such a person only if he is liable under another Indian law to be tried in India (BNS 1(4)), is on an "
          "Indian-registered ship or aircraft (BNS 1(5)(b)), or commits an offence targeting a computer resource located in India "
          "(BNS 1(5)(c)). BNSS 208 itself covers a non-citizen only on an Indian-registered ship or aircraft, and where it applies "
          "trial needs the previous sanction of the Central Government. Arrest and extradition are separate matters."),
    "D": ("An offence on a ship or aircraft registered in India is within the BNS for any person, wherever the vessel is "
          "(BNS 1(5)(b)); it can be dealt with as if committed at any place in India where the person is found or where the offence "
          "is registered, and no such offence may be tried in India without the previous sanction of the Central Government "
          "(BNSS 208). Arrest and extradition remain separate matters."),
}


def note(question: str) -> str:
    n = NOTES.get(scenario(question) or "", "")
    return f"{n} {SEPARATE}" if n else ""
