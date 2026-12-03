"""Answer-style benchmark across question categories (live: real corpus, real retriever, local Ollama).

  python benchmark/style_bench.py --model qwen2.5:3b --tag new
  python benchmark/style_bench.py --model qwen2.5:3b --tag old --backend <path to another checkout's backend>

For every category x style it records: answer words, verified claims, evidence items retrieved, retrieval top_k used, citation
integrity (every [E#] in the text is a cited, retrieved source; every section number in the answer occurs in the evidence),
clean ending (no cut-off), tokens (prompt+completion), model calls and latency. Scoring is deterministic (no LLM judge).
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
ap.add_argument("--model", default="qwen2.5:3b")
ap.add_argument("--tag", default="run")
ap.add_argument("--backend", default=str(ROOT / "backend"))
ap.add_argument("--styles", default="short,detailed,long,simple,structured")
ap.add_argument("--cats", default="")
a = ap.parse_args()
os.environ.setdefault("AGENT_STATE_DIR", tempfile.mkdtemp(prefix="style_bench_"))
sys.path.insert(0, a.backend)
import logging  # noqa: E402

logging.disable(logging.CRITICAL)

QUESTIONS = {
    "definition": "What is culpable homicide under the Bharatiya Nyaya Sanhita?",
    "punishment": "What is the punishment for murder under section 103 BNS?",
    "all_subsections": "Explain every sub-section and proviso of section 103 BNS",
    "comparison": "What is the difference between murder and culpable homicide under the BNS?",
    "multi_part": "What is the punishment for theft under section 303 BNS? What is the punishment for robbery under section 309 BNS?",
    "procedure": "How is a complaint for dishonour of a cheque filed under the Negotiable Instruments Act?",
    "scenario": "Someone took my phone without my consent and will not return it. Which offence is this and what is the punishment?",
    "judgment": "What did the Supreme Court hold in Puttaswamy about the right to privacy?",
    "not_indexed": "What is the punishment for murder under section 302 of the IPC?",
}
CLEAN_END = re.compile(r"[.!?\]\)\"\u0964]\s*$")


def main():
    from app.agents import registry
    from app.agents.orchestrator import run_multi_agent
    from app.api.routes import get_active_retriever
    registry.update_global({"mode": "shared", "shared_model": a.model})
    real = get_active_retriever()
    calls = []

    class Rec:
        def retrieve(self, q, top_k=4, filters=None):
            calls.append(top_k)
            return real.retrieve(q, top_k=top_k, filters=filters)

    real.retrieve("What is section 103 BNS?", top_k=2)
    out_path = ROOT / "benchmark" / "results" / f"style_bench_{a.tag}.json"
    rows = json.loads(out_path.read_text("utf-8")) if out_path.exists() else []
    done = {(r["category"], r["style"]) for r in rows}
    cats = [c for c in QUESTIONS if not a.cats or c in a.cats.split(",")]
    for cat in cats:
        for style in a.styles.split(","):
            if (cat, style) in done:
                continue
            calls.clear()
            t0 = time.time()
            try:
                res = run_multi_agent(QUESTIONS[cat], retriever=Rec(), style=style, scribe=True, kind="benchmark")
                err = None
            except Exception as e:                                   # a crash is a result too
                res, err = {}, f"{type(e).__name__}: {e}"
            ans = (res.get("answer") or "")
            body = re.sub(r"(?s)\n*Sources used:.*", "", ans.split("## Important")[0]).strip()
            ev = {e["id"]: e for e in res.get("evidence") or []}
            cited = {c for m in re.findall(r"\[(E[\d, E]+)\]", ans) for c in re.findall(r"E\d+", m)}
            evtext = " ".join(e.get("text", "") + " " + str(e.get("provision", "")) for e in ev.values()) + QUESTIONS[cat]
            secs = set(re.findall(r"[Ss]ection\s+(\d+[A-Z]?)", body))
            tok = res.get("tokens") or {}
            rows.append({
                "category": cat, "style": style, "status": res.get("status"), "error": err, "words": len(re.findall(r"\w+", body)),
                "claims": len(res.get("claims") or []), "evidence": len(ev), "top_k": max(calls) if calls else None,
                "retrieval_calls": len(calls), "citations_ok": bool(cited) and cited <= set(ev), "unknown_tags": sorted(cited - set(ev)),
                "sections_unsupported": sorted(s for s in secs if not re.search(rf"\b{s}\b", evtext)),
                "clean_end": bool(CLEAN_END.search(body)) if res.get("status") == "answered" else None,
                "scribe_used": (res.get("scribe") or {}).get("used_model_text"), "llm_calls": res.get("llm_calls"),
                "tokens_prompt": sum(v.get("prompt", 0) for v in tok.values()), "tokens_completion": sum(v.get("completion", 0) for v in tok.values()),
                "seconds": round(time.time() - t0, 1), "profile": (res.get("answer_profile") or {}).get("intent"),
                "final_validation_ok": (res.get("final_validation") or {}).get("ok"), "answer": ans,
            })
            out_path.write_text(json.dumps(rows, ensure_ascii=False, indent=1), "utf-8")
            r = rows[-1]
            print(f"{cat:16s} {style:10s} {str(r['status']):9s} words={r['words']:4d} claims={r['claims']:2d} ev={r['evidence']} k={r['top_k']} "
                  f"cite_ok={r['citations_ok']} scribe={r['scribe_used']} tok={r['tokens_prompt']}+{r['tokens_completion']} {r['seconds']}s", flush=True)


main()
