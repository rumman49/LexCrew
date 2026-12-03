"""Retrieval metrics on the gold-labelled sets in full_questions.json (+ lay_questions.json, act-level gold).

  .venv/Scripts/python.exe benchmark/retrieval_metrics.py [--n 0] [--types prov_exact,prov_nl,case_name,case_para,lay,none] [--tag base]

Per type: Recall@5/10/20, MRR (cut at 20), NDCG@10 (binary gain), mean latency; 'none' = correct abstentions (retrieve() == []).
Gold is the corpus' own act+section or judgment doc_id (see make_full_bench.py); no system output is used to derive it.
"""
import argparse, json, math, statistics, sys, time, os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
import logging; logging.disable(logging.CRITICAL)
ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=0); ap.add_argument("--types", default=""); ap.add_argument("--tag", default="run")
a = ap.parse_args()
Q = json.loads((ROOT / "benchmark/full_questions.json").read_text(encoding="utf-8"))
lay = json.loads((ROOT / "benchmark/lay_questions.json").read_text(encoding="utf-8"))
Q["lay"] = lay["lay"]; Q["none"] = list(Q["none"]) + lay["none"]
from app.api.routes import get_active_retriever
t0 = time.time(); r = get_active_retriever(); r.retrieve("What is section 103 BNS?", top_k=2); print(f"ready {time.time() - t0:.0f}s", flush=True)
norm = lambda s: "".join(c for c in (s or "").lower() if c.isalnum())


def hit(kind, it, d):
    m = d.metadata
    if kind.startswith("prov"):
        return norm(m.get("act_name")) == norm(it["act"]) and str(m.get("section_no")) == it["sec"]
    if kind == "lay":
        return any(x in (m.get("act_name") or "").lower() for x in it["acts"])
    return m.get("doc_id") == it["doc_id"] or norm(m.get("act_name")) == norm(it["title"]) or norm(m.get("document_name")) == norm(it["title"])


def first_hit(kind, it, docs):
    return next((i for i, d in enumerate(docs) if hit(kind, it, d)), None)


out, fails = {}, []
CK = ROOT / "benchmark/results" / f"retrieval_metrics_{a.tag}.partial.json"
saved = json.loads(CK.read_text(encoding="utf-8")) if CK.exists() else {}      # resume: {kind: [[rank, lat, ndcg, err], ...]}
for kind, items in Q.items():
    if a.types and kind not in a.types.split(","):
        continue
    items = items[:a.n] if a.n else items
    rows = saved.setdefault(kind, [])
    for j, it in enumerate(items):
        if j < len(rows):
            continue
        q = it if kind == "none" else it["q"]
        err, docs = None, []
        t = time.time()
        try:
            docs = r.retrieve(q, top_k=20)[:20]
        except Exception as e:                       # an exception is a retrieval failure, recorded, not fatal
            err = f"{type(e).__name__}: {e}"[:120]
        dt = time.time() - t
        if kind == "none":
            rows.append([0 if docs else -1, dt, 0.0, err])
            docs and fails.append((kind, q[:100], [(d.metadata.get("act_name") or "")[:30] for d in docs[:3]]))
        else:
            i = first_hit(kind, it, docs)
            rows.append([i if i is not None else 99, dt, 1 / math.log2(i + 2) if i is not None and i < 10 else 0.0, err])
            if i is None or i >= 5:
                fails.append((kind, q[:100], err or (f"rank {i}" if i is not None else [(d.metadata.get("act_name") or "")[:30] + "|" + str(d.metadata.get("section_no") or "") for d in docs[:3]])))
        CK.write_text(json.dumps(saved), encoding="utf-8")
        if (j + 1) % 20 == 0:
            print(kind, j + 1, "/", len(items), flush=True)
    rk, lat, ndcg = [x[0] for x in rows], [x[1] for x in rows], [x[2] for x in rows]
    n = len(rk)
    errs = sum(bool(x[3]) for x in rows)
    if kind == "none":
        out[kind] = {"n": n, "abstain_pct": round(100 * sum(x == -1 for x in rk) / n, 1), "lat_s": round(statistics.mean(lat), 2), "errors": errs}
    else:
        rec = lambda k: round(100 * sum(x < k for x in rk) / n, 1)
        out[kind] = {"n": n, "R@5": rec(5), "R@10": rec(10), "R@20": rec(20),
                     "MRR": round(sum(1 / (x + 1) for x in rk if x < 20) / n, 3), "NDCG@10": round(sum(ndcg) / n, 3),
                     "lat_s": round(statistics.mean(lat), 2), "errors": errs}
    print(kind, out[kind], flush=True)
for f in fails[:80]:
    print("MISS", f)
(ROOT / "benchmark/results" / f"retrieval_metrics_{a.tag}.json").write_text(json.dumps({"metrics": out, "misses": fails}, indent=1, ensure_ascii=False), encoding="utf-8")
