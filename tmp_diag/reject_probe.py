import sys, json, logging
sys.path.insert(0, "backend"); logging.disable(logging.WARNING)
import app.rag.hybrid_retriever as H
from app.rag.legal_transition import special_circumstance, is_legacy, act_code
from app.rag.chroma_manager import get_vectorstore
Q = [("theft-general","What is the punishment for theft in India?"),("theft-railway","What is the punishment for stealing railway property?"),
     ("ipc-302","What is Section 302 IPC?"),("murder-post-2024","If someone commits murder after 1 July 2024, what punishment applies?"),
     ("pre-2024","If an offence was committed before 1 July 2024, which law applies?"),
     ("A-flight","Suppose I commit murder in Delhi and then flee to Dubai, will I still be punished?"),
     ("B-citizen-abroad","I am an Indian citizen and I stabbed someone in London. Can India prosecute me?"),
     ("C-foreigner-abroad","A foreign national committed theft abroad. Is the BNS applicable?")]
r = H.LegalHybridRetriever(get_vectorstore())
cap = {}
orig = H.LegalHybridRetriever._prefer_current_law
def spy(self, query, docs, top_k):
    cap["before"] = [(d.metadata.get("act_name"), str(d.metadata.get("section_no"))) for d in docs]
    return orig(self, query, docs, top_k)
H.LegalHybridRetriever._prefer_current_law = spy
res = {}
for key, q in Q:
    cap.clear(); final = r.retrieve(q, top_k=6)
    fin = [(d.metadata.get("act_name"), str(d.metadata.get("section_no")), d.metadata.get("retrieval_via"), d.metadata.get("replaces_legacy")) for d in final]
    kept = {(a, s) for a, s, *_ in fin}
    rej = []
    for a, s in cap.get("before", []):
        if (a, s) in kept: continue
        meta = {"act_name": a, "section_title": ""}
        why = ("legacy provision replaced by its cross-checked current counterpart" if act_code(a or "") in ("IPC","CrPC","IEA") else
               "special-circumstance provision dropped: the question does not mention that circumstance" if special_circumstance({"act_name": a}) else
               "special-circumstance provision (title) or cut by the result cap")
        rej.append({"provision": f"{a} s.{s}", "reason": why})
    res[key] = {"retrieved_before_priority": cap.get("before"), "final": fin, "rejected": rej}
    print(key, "final:", [(a[:18], s) for a, s, *_ in fin][:6], "| rejected:", [(x['provision'][:30], x['reason'][:40]) for x in rej][:4], flush=True)
json.dump(res, open("tmp_diag/reject_probe.json","w"), indent=1)
