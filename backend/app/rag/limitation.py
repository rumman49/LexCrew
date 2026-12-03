"""Limitation-period questions: make sure the Limitation Act's own text reaches the answer.

Why this exists: "what is the limitation period for ..." matches the Limitation Act's procedural sections
(30, 4, 13, 2) far better than the Schedule that actually lists the periods, and section 3 (the bar of
limitation) is never retrieved. The model then fills the gap from memory ("seven years").

For a limitation question this module adds, as ranking-independent anchors:
  1. section 3 (suits, appeals and applications filed out of time are dismissed),
  2. the Schedule paragraph(s) whose article matches the question, found by a search restricted to the
     Schedule (vector and BM25 must agree, or the keyword match must be very strong, so a vague question
     adds none rather than an arbitrary article),
  3. the residuary article (a suit with no period provided elsewhere: three years), when no article matched.

Anchors are skipped when the question names another act (that act's own period is what is asked) or the
parsed filters exclude central acts. If the corpus has no Limitation Act, nothing is added.
"""
import logging
import re
from typing import Dict, List, Optional

from langchain_core.documents import Document

logger = logging.getLogger(__name__)

ACT_TITLE = "the limitation act, 1963"
ACT_NEEDLE = "limitation act, 1963"
RESIDUARY_MARK = "any suit for which no period of limitation is provided elsewhere"   # Article 113

VECTOR_TOP = 3        # a Schedule paragraph must be in the vector top N ...
BM25_TOP = 3          # ... and the BM25 top N, within the Schedule ...
BM25_MIN_SCORE = 12.0  # ... with BM25 at least this (a vague question tops out around 9-15 on arbitrary articles)
BM25_STRONG_SCORE = 22.0  # ... or the keyword score alone is this high (needs no vector agreement)
MAX_SCHEDULE_HITS = 3
ORIGINAL_KEEP = 2     # leading results of the ordinary retrieval kept after the anchors

INTENT_RE = re.compile(
    r"\blimitation\s+(?:period|act|for|to|of\s+(?:time|suit|appeal|action|claim)|law)\b"
    r"|\bperiod\s+of\s+limitation\b|\bperiods\s+of\s+limitation\b"
    r"|\btime[\s-]*barred?\b|\bbarred\s+by\s+(?:limitation|time)\b|\bstatute[\s-]*(?:of\s+limitation|barred)\b"
    r"|\btime\s+limit\s+(?:to|for|of)\s+(?:filing|file|appeal|sue|suit|bring|institut)"
    r"|\bhow\s+(?:long|many\s+(?:years|days|months))\b.{0,60}\b(?:file|sue|appeal|claim|recover)\b"
    r"|\bwithin\s+what\s+(?:time|period)\b.{0,60}\b(?:file|suit|appeal|sue)\b",
    re.I)

_schedule_cache: Dict[str, object] = {}


def is_limitation_question(query: str) -> bool:
    return bool(INTENT_RE.search(query or ""))


def _is_schedule(meta: Dict) -> bool:
    return (meta.get("act_name") or "").lower() == ACT_TITLE and bool(meta.get("schedule"))


def _schedule(store):
    """(docs, unit-normalised vectors) of the Limitation Act's Schedule chunks, loaded once per corpus."""
    key = id(store)
    if _schedule_cache.get("key") != key:
        import numpy as np
        from app.rag.chroma_manager import get_vectorstore
        docs = [d for d in store.docs if _is_schedule(d.metadata)]
        vectors = None
        if docs:
            ids = [d.metadata["chunk_id"] for d in docs]
            got = get_vectorstore()._collection.get(ids=ids, include=["embeddings"])
            by_id = {i: e for i, e in zip(got["ids"], got["embeddings"])}
            docs = [d for d in docs if d.metadata["chunk_id"] in by_id]
            if docs:
                vectors = np.array([by_id[d.metadata["chunk_id"]] for d in docs], dtype="float32")
                vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        _schedule_cache.update(key=key, docs=docs, vectors=vectors)
    return _schedule_cache["docs"], _schedule_cache["vectors"]


def schedule_hits(query: str, store) -> List[Document]:
    """Schedule paragraphs that both the embedding and keyword search, restricted to the Schedule, rank at the top."""
    import numpy as np
    from app.rag.bm25_index import get_bm25_index
    from app.rag.chroma_manager import get_embedding_function

    docs, vectors = _schedule(store)
    if not docs or vectors is None:
        return []
    q = np.array(get_embedding_function().embed_query(query), dtype="float32")
    q /= np.linalg.norm(q)
    order = list(np.argsort(-(vectors @ q))[:VECTOR_TOP])
    vec_rank = {docs[i].metadata["chunk_id"]: r for r, i in enumerate(order)}

    bm25 = get_bm25_index()
    scored = bm25.search(query, k=BM25_TOP, predicate=_is_schedule_meta)
    bm_rank = {bm25.docs[i].metadata["chunk_id"]: (r, s) for r, (i, s) in enumerate(scored)}

    # Both signals agree, or the keyword match alone is very strong (an article that names the very thing asked:
    # "possession of immovable property" scores 24-30, a vague question never passes ~16).
    picked = {}
    for c, (r, s) in bm_rank.items():
        if s >= BM25_STRONG_SCORE:
            picked[c] = r
        elif c in vec_rank and s >= BM25_MIN_SCORE:
            picked[c] = vec_rank[c] + r
    by_chunk = {d.metadata["chunk_id"]: d for d in docs}
    return [by_chunk[c] for c, _ in sorted(picked.items(), key=lambda kv: kv[1])[:MAX_SCHEDULE_HITS]]


def _is_schedule_meta(meta: Dict) -> bool:
    return _is_schedule(meta)


def _anchor(store, doc: Document, why: str) -> Document:
    d = store.merged(Document(page_content=doc.page_content, metadata=dict(doc.metadata)))
    # Top score: the agent pipeline ranks evidence by it and keeps only a few items, so a lower score would let
    # the near-1.0 procedural sections push the Schedule out of the prompt.
    d.metadata["rerank_score"] = 1.0
    d.metadata["legal_score"] = 1.0
    d.metadata["retrieval_via"] = why
    return d


def limitation_anchors(query: str, predicate=None) -> List[Document]:
    """The anchors for a limitation question, best first; [] when none apply."""
    from app.rag.corpus_store import get_corpus_store
    from app.rag.legal_refs import strong_acts

    if not is_limitation_question(query):
        return []
    if any(a.needle.lower() not in ACT_TITLE for a in strong_acts(query)):
        return []   # another act is named: its own provision is the answer
    store = get_corpus_store()
    if not store.has_act(ACT_NEEDLE):
        return []

    anchors: List[Document] = []
    try:
        hits = schedule_hits(query, store)
        anchors += [_anchor(store, d, "limitation_schedule") for d in hits]
        for d in store.find_provisions(act_needle=ACT_NEEDLE, limit=1, section_no="3"):
            anchors.append(_anchor(store, d, "limitation_section_3"))
        if not hits:
            docs, _ = _schedule(store)
            res = next((d for d in docs if RESIDUARY_MARK in d.page_content.lower()), None)
            if res is not None:
                anchors.append(_anchor(store, res, "limitation_residuary"))
    except Exception as e:      # an anchor failure must never break ordinary retrieval
        logger.warning(f"Limitation anchors failed: {e}")
        return []
    if predicate is not None:
        anchors = [d for d in anchors if predicate(d.metadata)]
    return anchors


def with_limitation_anchors(query: str, docs: List[Document], top_k: int, predicate=None) -> List[Document]:
    """Anchors first, then the leading ordinary results (duplicates dropped)."""
    anchors = limitation_anchors(query, predicate)
    if not anchors:
        return docs
    from app.rag.hybrid_retriever import provision_key
    have = {provision_key(d.metadata) for d in anchors}
    rest = [d for d in docs if provision_key(d.metadata) not in have]
    keep = max(ORIGINAL_KEEP, top_k - len(anchors))
    logger.info(f"Limitation question: {len(anchors)} anchor(s) "
                f"({', '.join(d.metadata['retrieval_via'] for d in anchors)}) + {min(keep, len(rest))} retrieved.")
    return anchors + rest[:keep]
