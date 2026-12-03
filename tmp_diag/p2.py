p="backend/app/rag/law_mapping_service.py"
s=open(p,encoding="utf-8").read()
def rep(a,b):
    global s
    assert a in s, a[:60]; s=s.replace(a,b,1)
# cheating: BNS 316 is criminal breach of trust, not cheating
rep('"new_sections": ["318", "316"],','"new_sections": ["318"],')
rep('"summary": "Cheating is defined under BNS Section 316 (formerly IPC 415) and punishable under BNS Section 318 (formerly IPC 420)."',
    '"summary": "Cheating is defined in BNS Section 318(1) (formerly IPC 415) and punished under the later sub-sections of BNS Section 318 (the transition table pairs IPC 417 with 318(2) and IPC 420 with 318(4)). BNS Section 316 is criminal breach of trust, not cheating."')
# hurt: 118 is hurt/grievous hurt by dangerous weapons; grievous hurt is 116/117
rep('"new_sections": ["115", "118"],','"new_sections": ["115", "117", "118"],')
rep('"summary": "Voluntarily causing hurt is BNS Section 115 (formerly IPC 323); grievous hurt is BNS Section 118 (formerly IPC 325/326)."',
    '"summary": "Voluntarily causing hurt is BNS Section 115 (formerly IPC 323). Grievous hurt is defined in BNS Section 116 and voluntarily causing grievous hurt is BNS Section 117 (formerly IPC 325); hurt or grievous hurt by dangerous weapons or means is BNS Section 118 (formerly IPC 324 and 326)."')
# misappropriation: BNS 314 fixes a minimum term and makes the fine mandatory
rep("(punishable with imprisonment up to 2 years, or fine, or both)","(punishable under BNS 314 with imprisonment of either description for not less than six months and up to two years, and with fine)")
# old pipeline: a raw table row is not an established correspondence
rep('''        note = f" (relation: {rel})" if rel and rel != "exact" else ""''','''        note = f" (relation: {rel})" if rel and rel != "exact" else ""
        note += self._tier_caveat(old, t["from_section"])''')
rep('''    def _transition_line(self, source: str, section: str)''','''    @staticmethod
    def _tier_caveat(old_code: str, old_section: str) -> str:
        """Machine cross-check tier of the pairing (statute_mapping), so the prompt never presents a raw table row as settled law."""
        try:
            from app.rag import statute_mapping as sm
            recs = [r for r in sm.lookup(old_code, str(old_section).split(",")[0].strip()) if r["original_act"] == sm.canonical_act(old_code)]
            tiers = sorted({sm.tier(r) for r in recs})
        except Exception:
            tiers = []
        if not tiers:
            return " [mapping status: not cross-checked; do not call these equivalent]"
        txt = "/".join(tiers)
        if set(tiers) <= {"exact", "restructured"}:
            return f" [mapping status: {txt}; machine cross-checked, not verified by a lawyer]"
        return f" [mapping status: {txt}; machine cross-checked, NOT verified by a lawyer; the provisions are NOT shown to be equivalent, so state the differences and do not say they are the same]"

    def _transition_line(self, source: str, section: str)''')
rep('"=== STATUTORY TRANSITION MAPPING (CURRENT LAW VS REPLACED LAW) ===\\n"','"=== TRANSITION MAPPING: HAND-COMPILED AND NOT VERIFIED BY A LAWYER (CURRENT LAW VS REPLACED LAW) ===\\n"')
rep('''            "- Offenses committed PRIOR TO July 1, 2024 continue under the OLD LAWS (IPC/CrPC/IEA).\\n\\n"''','''            "- Offenses committed PRIOR TO July 1, 2024 continue under the OLD LAWS (IPC/CrPC/IEA), subject to the repeal and savings "
            "provisions (BNS 358, BNSS 531, BSA 170), which also keep pending proceedings under the old law.\\n"
            "- The summaries below are hand-written and may be incomplete: the retrieved statute text, not this block, decides what a provision says.\\n\\n"''')
open(p,"w",encoding="utf-8").write(s)

p="backend/app/rag/jurisdiction.py"
s=open(p,encoding="utf-8").read()
i=s.index("NOTES = {"); j=s.index("def note(")
new = '''SEPARATE = ("Which law reaches the act (jurisdiction) is a different question from investigation, arrest, extradition, "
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


'''
s=s[:i]+new+s[j:]
s=s.replace('''    return NOTES.get(scenario(question) or "", "")''','''    n = NOTES.get(scenario(question) or "", "")
    return f"{n} {SEPARATE}" if n else ""''')
open(p,"w",encoding="utf-8").write(s)
