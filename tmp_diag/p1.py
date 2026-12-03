p="backend/app/agents/answer_style.py"
s=open(p,encoding="utf-8").read()
a=r'''        first = re.split(r"(?m)^[ \t]{0,3}##(?!#).*$", t)[1] if "##" in t else t'''
b=r'''        parts = re.split(r"(?m)^[ \t]{0,3}##(?!#)\s*(.+?)\s*$", t)           # [pre, head1, body1, head2, body2, ...]
        by_head = {parts[i].strip().lower(): parts[i + 1] for i in range(1, len(parts) - 1, 2)}
        first = by_head.get("short answer", parts[2] if len(parts) > 2 else t)  # the Short answer section, wherever it sits'''
assert a in s; s=s.replace(a,b,1); open(p,"w",encoding="utf-8").write(s)

p="backend/app/agents/verify.py"
s=open(p,encoding="utf-8").read()
a="    out += _fine_conjunction_problems(claim.text, full)\n"
b="    out += _fine_conjunction_problems(claim.text, full)\n    out += _modality_problems(claim.text, full)\n"
assert a in s; s=s.replace(a,b,1)
a="_FINE_AND = re.compile("
b=r'''# Phrases that change WHAT a provision does. A claim may use them only if the cited text does ("may include community service in
# addition to or instead of imprisonment" rested on a proviso that says the person "shall be punished with community service").
_MODALITY = re.compile(r"\b(in addition to|instead of|in lieu of|alternatively|at the (?:court's|discretion)|may also include)\b", re.I)


def _modality_problems(claim_text: str, evidence_text: str) -> List[str]:
    claim_m = {m.group(1).lower() for m in _MODALITY.finditer(claim_text or "")}
    ev_m = {m.group(1).lower() for m in _MODALITY.finditer(evidence_text or "")}
    missing = sorted(claim_m - ev_m)
    return [f"the claim says '{', '.join(missing)}' but the cited text does not" ] if missing else []


_FINE_AND = re.compile('''
assert a in s; s=s.replace(a,b,1)
open(p,"w",encoding="utf-8").write(s)
