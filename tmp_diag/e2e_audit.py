import json, sys, time, urllib.request, re, logging
sys.path.insert(0, "backend"); logging.disable(logging.WARNING)
BASE = "http://localhost:8011"
Q = [
 ("theft-general", "What is the punishment for theft in India?"),
 ("theft-railway", "What is the punishment for stealing railway property?"),
 ("ipc-302", "What is Section 302 IPC?"),
 ("murder-post-2024", "If someone commits murder after 1 July 2024, what punishment applies?"),
 ("pre-2024", "If an offence was committed before 1 July 2024, which law applies?"),
 ("A-flight", "Suppose I commit murder in Delhi and then flee to Dubai, will I still be punished?"),
 ("B-citizen-abroad", "I am an Indian citizen and I stabbed someone in London. Can India prosecute me?"),
 ("C-foreigner-abroad", "A foreign national committed theft abroad. Is the BNS applicable?"),
 ("ambiguous", "Someone has accused me of robbing money and charging me more of it."),
 ("ipc-307-partial", "What is Section 307 IPC?"),
 ("ipc-379-partial", "What is Section 379 IPC?"),
 ("ipc-missing", "What is Section 9999 IPC?"),
]
def post(path, body, timeout=300):
    req = urllib.request.Request(BASE + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=timeout)
def get(path): return json.loads(urllib.request.urlopen(BASE + path, timeout=60).read())
out = []
for key, q in Q:
    t = time.time(); final = None
    try:
        with post("/api/ask/stream", {"query": q, "style": "detailed", "provider": "ollama"}) as r:
            for line in r:
                line = line.decode("utf-8", "replace").strip()
                if line.startswith("data:"):
                    ev = json.loads(line[5:])
                    if ev.get("type") in ("final", "error"): final = ev
    except Exception as e:
        final = {"type": "error", "text": str(e)}
    rec = {"key": key, "q": q, "secs": round(time.time() - t, 1), "final": final}
    try:
        run = get("/api/agents/runs/" + final["run_id"]); res = run.get("result") or {}
        rec["plan"] = {k: res.get("plan", {}).get(k) for k in ("topics", "old_law", "old_law_refs", "exact_ref", "historical", "scenario", "personal_advice")}
        rec["profile"] = (res.get("plan") or {}).get("profile")
        rec["evidence"] = [(e.get("title"), e.get("provision")) for e in res.get("evidence", [])]
        rec["rejected_claims"] = [(c.get("text", "")[:90], c.get("reasons")) for c in res.get("rejected_claims", [])]
        rec["compliance"] = {k: (res.get("compliance") or {}).get(k) for k in ("risk", "requires_human_review", "review_reasons")}
        rec["claims_verified"] = [(c.get("status"), c.get("text", "")[:110]) for c in res.get("claim_audit", []) if c.get("status") in ("verified", "supported", "ok")][:8]
        rec["models"] = res.get("models")
    except Exception as e:
        rec["run_error"] = str(e)[:100]
    out.append(rec); print(key, rec["secs"], (final or {}).get("run_status"), flush=True)
json.dump(out, open("tmp_diag/e2e_audit.json", "w"), indent=1, ensure_ascii=False)
