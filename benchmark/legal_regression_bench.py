"""Legal accuracy regression benchmark (retrieval -> citations -> answer), live: real corpus, real retriever, local Ollama.

  python benchmark/legal_regression_bench.py --tag after
  python benchmark/legal_regression_bench.py --tag before --backend <another checkout>/backend     # same harness, older code

Scoring is deterministic against gold read from the corpus text (benchmark/legal_regression_questions.json): the model that
writes the answers never grades them. Per answered item:
  retrieval    recall@K (gold primary provisions among the K evidence items), precision@K (primary or supporting / K), MRR
  citations    completeness (primary provisions cited), precision (cited provisions that are primary or supporting),
               forbidden (a provision gold marks as not a source for this question is cited)
  correctness  share of `must` facts present; any `must_not` hit makes the answer wrong
  unsupported  durations and section numbers in the answer that occur nowhere in the cited source text
  format       the headings the selected style must have, in order, plus the disclaimer
  simple       Flesch reading ease of the Simple English answer (reported, not scored)
Item score (0-1) = 0.40 correctness + 0.20 citation completeness + 0.10 citation precision + 0.10 recall + 0.10 no unsupported
content + 0.10 format. A clarify/decline item scores 1 when the system clarified/declined and 0 when it answered.
STRICT = every fact present, no must_not, every primary cited, nothing forbidden cited, nothing unsupported, format right.
"""
import argparse
import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="run")
ap.add_argument("--backend", default=str(ROOT / "backend"))
ap.add_argument("--styles", default="short,long,simple,structured", help="extra styles for items marked all_styles")
ap.add_argument("--only", default="")
a = ap.parse_args()
os.environ.setdefault("AGENT_STATE_DIR", tempfile.mkdtemp(prefix="legal_reg_"))
sys.path.insert(0, a.backend)
import logging  # noqa: E402

logging.disable(logging.CRITICAL)
NUMW = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "ten": 10, "twenty": 20, "thirty": 30}
HEADS = {"short": ["short answer"], "detailed": ["issue", "short answer", "relevant law", "conclusion"],
         "long": ["issue", "short answer", "relevant law", "conclusion"], "structured": ["issue", "rule", "conclusion"],
         "simple": ["short answer"]}


def digits(t):
    return re.sub(r"\b(" + "|".join(NUMW) + r")\b", lambda m: str(NUMW[m.group(1).lower()]), t or "", flags=re.I)


def durs(t):
    return {f"{n} {u.lower().rstrip('s')}" for n, u in re.findall(r"\b(\d+)[\s-]+(years?|months?|days?)\b", digits(t), re.I)}


def has(prov, e):
    needle, sec = prov
    title = (e.get("title") or e.get("act_name") or "").lower()
    return needle in title and re.search(rf"\b{re.escape(sec)}\b", str(e.get("provision") or ""), re.I) is not None


def flesch(text):
    words = re.findall(r"[A-Za-z]+", text)
    sents = max(1, len(re.findall(r"[.!?]+", text)))
    syl = sum(max(1, len(re.findall(r"[aeiouy]+", w.lower()))) for w in words)
    return round(206.835 - 1.015 * len(words) / sents - 84.6 * syl / max(1, len(words)), 1) if words else None


def score(item, res, style):
    ans = res.get("answer") or ""
    status = res.get("status")
    outcome = ("clarify" if res.get("needs_clarification") else "decline" if status == "declined"
               else "held" if status == "pending_human_review" else "answer" if status == "answered" else "error")
    ev, cits = res.get("evidence") or [], res.get("citations") or []
    out = {"outcome": outcome, "style": style}
    prim, supp, forb = item["primary"], item["supporting"], item["forbidden"]
    if prim:
        ranks = [i for i, e in enumerate(ev, 1) if any(has(p, e) for p in prim)]
        out["recall"] = sum(any(has(p, e) for e in ev) for p in prim) / len(prim)
        out["precision"] = sum(any(has(p, e) for p in prim + supp) for e in ev) / len(ev) if ev else 0.0
        out["mrr"] = 1 / ranks[0] if ranks else 0.0
    if outcome != "answer":
        ok = outcome in item["expect"]
        out.update(score=1.0 if ok else 0.0, strict=ok, notes=[] if ok else [f"expected {item['expect']}, got {outcome}"])
        return out
    if "answer" not in item["expect"]:
        out.update(score=0.0, strict=False, notes=[f"answered, expected {item['expect']}"])
        return out
    body = ans.split("## Important")[0]
    if style == "simple":
        body = ans
    facts = [bool(re.search(rx, body, re.I | re.M)) for rx in item["must"]]
    bad = [rx for rx in item["must_not"] if re.search(rx, body, re.I | re.M)]
    correct = 0.0 if bad else (sum(facts) / len(facts) if facts else 1.0)
    cite_comp = sum(any(has(p, c) for c in cits) for p in prim) / len(prim) if prim else 1.0
    cite_prec = sum(any(has(p, c) for p in prim + supp) for c in cits) / len(cits) if cits else 0.0
    forbidden = [f"{p[1]}" for p in forb if any(has(p, c) for c in cits)]
    cited_text = digits(" ".join(str(c.get("text") or c.get("snippet") or "") + " " + str(c.get("provision") or "") for c in cits) + " " + item["q"])
    unsupported = sorted(durs(body) - durs(cited_text)) + sorted(
        "s." + s for s in set(re.findall(r"[Ss]ection\s+(\d+[A-Z]?)", body)) if not re.search(rf"\b{s}\b", cited_text))
    heads = [h.strip().lower() for h in re.findall(r"(?m)^##(?!#)\s*(.+?)\s*$", ans)]
    want = HEADS.get(style, [])
    pos = [heads.index(h) for h in want if h in heads]
    fmt = len(pos) == len(want) and pos == sorted(pos) and "not legal advice" in ans.lower()
    s = 0.4 * correct + 0.2 * cite_comp + 0.1 * cite_prec + 0.1 * out.get("recall", 1.0) + 0.1 * (not unsupported) + 0.1 * fmt
    notes = ([f"missing fact {item['must'][i]!r}" for i, f in enumerate(facts) if not f] + [f"wrong: {b!r}" for b in bad]
             + ([f"forbidden source cited: s.{', '.join(forbidden)}"] if forbidden else [])
             + ([f"unsupported: {unsupported}"] if unsupported else []) + ([] if fmt else [f"format: headings {heads}"]))
    out.update(score=round(s, 3), correct=round(correct, 2), cite_completeness=cite_comp, cite_precision=round(cite_prec, 2),
               forbidden_cited=bool(forbidden), unsupported=unsupported, format_ok=fmt, notes=notes,
               strict=bool(correct == 1.0 and cite_comp == 1.0 and not forbidden and not unsupported and fmt),
               flesch=flesch(re.sub(r"\[[^\]]*\]|#+", "", body)) if style == "simple" else None)
    return out


def main():
    from app.agents.orchestrator import run_multi_agent
    from app.api.routes import get_active_retriever
    items = json.loads((ROOT / "benchmark/legal_regression_questions.json").read_text("utf-8"))["items"]
    if a.only:
        items = [i for i in items if i["id"] in a.only.split(",")]
    get_active_retriever().retrieve("What is section 103 BNS?", top_k=2)
    out_path = ROOT / "benchmark" / "results" / f"legal_regression_{a.tag}.json"
    rows = []
    for it in items:
        for style in ["detailed"] + (a.styles.split(",") if it.get("all_styles") and a.styles else []):
            t0 = time.time()
            try:
                res = run_multi_agent(it["q"], style=style, scribe=True, kind="benchmark")
            except Exception as e:
                res = {"status": "error", "answer": "", "error": f"{type(e).__name__}: {e}"}
            if style == "simple" and res.get("status") == "answered":            # what the chat shows for Simple English
                res["simple_used"] = bool((res.get("simple_explanation") or {}).get("english"))
                res["answer"] = (res.get("simple_explanation") or {}).get("english") or res.get("answer")
            sc = score(it, res, style)
            rows.append({"id": it["id"], "q": it["q"], **sc, "seconds": round(time.time() - t0, 1), "llm_calls": res.get("llm_calls"),
                         "scribe_model_text": (res.get("scribe") or {}).get("used_model_text"), "simple_used": res.get("simple_used"),
                         "claims": len(res.get("claims") or []), "rejected": len(res.get("rejected_claims") or []),
                         "evidence": [f"{e.get('title', '')[:40]} {e.get('provision')}" for e in res.get("evidence") or []],
                         "cited": [f"{c.get('act_name', '')[:40]} {c.get('provision')}" for c in res.get("citations") or []],
                         "answer": res.get("answer"), "error": res.get("error")})
            r = rows[-1]
            print(f"{it['id']:10s} {style:10s} {r['outcome']:8s} score={r['score']:.2f} strict={int(r['strict'])} {r['seconds']:5.1f}s {'; '.join(r['notes'])[:150]}", flush=True)
            out_path.write_text(json.dumps({"rows": rows}, ensure_ascii=False, indent=1), "utf-8")
    det = [r for r in rows if r["style"] == "detailed"]
    ans = [r for r in rows if r["outcome"] == "answer" and "correct" in r]
    mean = lambda xs: round(100 * sum(xs) / len(xs), 1) if xs else None
    summary = {
        "items": len(det), "runs": len(rows),
        "overall_score_pct_detailed": mean([r["score"] for r in det]), "strict_correct_pct_detailed": mean([r["strict"] for r in det]),
        "overall_score_pct_all_runs": mean([r["score"] for r in rows]), "strict_correct_pct_all_runs": mean([r["strict"] for r in rows]),
        "recall_at_k": mean([r["recall"] for r in det if "recall" in r]), "precision_at_k": mean([r["precision"] for r in det if "precision" in r]),
        "mrr": mean([r["mrr"] for r in det if "mrr" in r]),
        "answer_correctness": mean([r["correct"] for r in ans]), "citation_completeness": mean([r["cite_completeness"] for r in ans]),
        "citation_precision": mean([r["cite_precision"] for r in ans]), "forbidden_source_cited_pct": mean([r["forbidden_cited"] for r in ans]),
        "unsupported_content_pct": mean([bool(r["unsupported"]) for r in ans]), "format_ok_pct": mean([r["format_ok"] for r in ans]),
        "expected_outcome_pct": mean([r["outcome"] in next(i for i in items if i["id"] == r["id"])["expect"] for r in det]),
        "writer_model_text_pct": mean([bool(r["scribe_model_text"]) for r in rows if r["outcome"] == "answer" and r["style"] != "simple"]),
        "simple_english_produced_pct": mean([bool(r["simple_used"]) for r in rows if r["style"] == "simple" and r["outcome"] == "answer"]),
        "simple_flesch": [r["flesch"] for r in rows if r.get("flesch") is not None],
        "by_style_score": {s: mean([r["score"] for r in rows if r["style"] == s]) for s in sorted({r["style"] for r in rows})},
        "avg_seconds": round(sum(r["seconds"] for r in rows) / max(1, len(rows)), 1),
    }
    out_path.write_text(json.dumps({"finished": time.strftime("%Y-%m-%d %H:%M"), "summary": summary, "rows": rows}, ensure_ascii=False, indent=1), "utf-8")
    print(json.dumps(summary, indent=1))


main()
