"""Statutory retrieval: exact provision lookup, vector + BM25 fusion (reciprocal rank), FlashRank rerank.

Routing:
- A section/article named together with its act is answered only from that provision. The in-memory
  corpus store lookup is exact and fast. If the act is not in the corpus (e.g. BNSS), the transition
  mapping gives the old-law equivalent (e.g. CrPC 154). If nothing matches, nothing is returned.
  Other acts are never substituted, since that is how wrong-statute answers happen.
- A section/article named without an act is a candidate boost, not a pin: the reranker decides.
- Everything else goes through vector + BM25 fused by reciprocal rank (RRF), restricted to any strongly
  named act, then reranked.

Chunk text and metadata come from the corpus store (rag/corpus_store.py); Chroma supplies vector
search. ChromaDB writes stay in vectorstore.add_texts().
"""
import logging
import os
import re
from typing import Dict, List, Optional

from langchain_core.documents import Document

from app.core.config import settings
from app.rag.bm25_index import get_bm25_index, reset_bm25_index
from app.rag.corpus_store import get_corpus_store, reset_corpus_store
from app.rag.legal_refs import extract_references, strong_acts
from app.rag.limitation import with_limitation_anchors
from app.rag.query_filters import QueryFilters, describe, make_predicate, parse_filters
from app.rag.strategies import cross_references, expand_legal_terms, topic_queries
from app.rag.reranker import get_shared_reranker, legal_rerank

logger = logging.getLogger(__name__)

RRF_K = 60            # standard reciprocal-rank-fusion constant
CANDIDATE_POOL = 40   # per-retriever candidates before fusion
RERANK_POOL = 30      # fused candidates passed to the reranker
XREF_LEADERS = 3      # leading results whose same-act cross-references are followed
EXACT_POOL_CAP = 12   # cap on unpinned exact hits so they cannot crowd out semantic candidates
CONSENSUS_DEPTH = 10  # vector and BM25 must both rank a provision in their top N ...
CONSENSUS_KEEP = 3    # ... for it to survive a below-threshold rerank (at most this many)
NEW_LAW_CODES = {"BNS", "BNSS", "BSA"}


_CASE_V = re.compile(r"([A-Z][\w.'&-]*(?: [\w.'&-]+){0,5}?) (?:v\.?|vs\.?|versus) ([A-Z][\w.'&-]*(?: [\w.'&-]+){0,5})")
_PARTY_STOP = {"union", "india", "state", "others", "other", "ors", "anr", "and", "the", "of", "another", "through",
               "summarise", "summarize", "what", "did", "court", "supreme", "high", "hold", "held", "about", "case",
               "explain", "tell", "judgment", "ruling"}


def _case_name_matches(query: str, docs: List[Document]) -> bool:
    """A query that names a case ("A v. B") is answered only if a retrieved judgment's title shares a party name.

    Otherwise the nearest judgments on a similar topic would be presented as the case asked about.
    """
    m = _CASE_V.search(query)
    if not m:
        return True
    sides = []
    for side in (m.group(1), m.group(2)):
        toks = {t for t in re.findall(r"[a-z]{4,}", side.lower()) if t not in _PARTY_STOP}
        if toks:
            sides.append(toks)
    if not sides:
        return True
    titles = " ".join((d.metadata.get("act_name") or "").lower() for d in docs)
    # Every side that has a distinctive name must match: "State of Kerala" alone does not make a case.
    return all(any(t in titles for t in toks) for toks in sides)


JUDGMENT_INTENT_RE = re.compile(
    r"\b(?:judg(?:e)?ments?|case\s*law|precedents?|supreme\s+court|high\s+court|landmark|ruling|rulings|"
    r"held|v\.|vs\.?|versus|cases?\s+on)\b", re.I)
LEGAL_MIN_STATUTE = float(os.environ.get('LEGAL_MIN_STATUTE', '0.62'))  # statutes: lay questions score lower
CENTRAL_BONUS = float(os.environ.get('CENTRAL_BONUS', '0.08'))  # central acts over state acts when no state is named
STATUTE_BONUS = float(os.environ.get('STATUTE_BONUS', '0.10'))          # ranking preference for statutes over cases
# When the question names its Act the candidates are already restricted to that Act, so the off-topic gates below only
# have to rank within it. The cross-encoder scores a correct section of a named Act at 0.55-0.60 for a lay question
# ("Who must report a suspected POCSO offence?" -> section 19 at 0.557), which the general gate (0.62) rejected.
LEGAL_MIN_NAMED_ACT = float(os.environ.get('LEGAL_MIN_NAMED_ACT', '0.55'))
LEGAL_POOL = 10          # first-stage survivors scored by the cross-encoder
LEGAL_MIN_SCORE = float(os.environ.get('LEGAL_MIN_SCORE', '0.65'))  # calibrated on the full benchmark
JUDGMENT_MIN_SCORE = 0.3  # minimum rerank score for a judgment to be shown
WEAK_FILTERED_SCORE = 0.5  # below this top rerank score, filtered results are retried without type filters


def _top_score(docs: List[Document]) -> float:
    return max((float(d.metadata.get('rerank_score') or 0.0) for d in docs), default=0.0)


def _judgments_only(predicate):
    # (flagged below: _hybrid must not add statute-only candidates to a judgments-only search)
    def pred(meta: Dict) -> bool:
        return meta.get("document_type") == "judgment" and (predicate is None or predicate(meta))
    pred.judgments_only = True
    return pred


def provision_key(meta: Dict) -> str:
    """Identifies the provision a chunk belongs to, so parent and child chunks of one section collapse."""
    act = (meta.get("act_name") or meta.get("document_name") or "").lower()
    ref = (
        meta.get("section_no") or meta.get("article_no") or meta.get("rule_no")
        or meta.get("regulation_no") or meta.get("order_no")
    )
    if ref:
        return f"{act}|{ref}"
    return f"{act}|{meta.get('parent_id') or meta.get('legal_reference') or ''}"


def dedupe_provisions(docs: List[Document]) -> List[Document]:
    """One document per provision, preferring the parent (full-text) chunk, keeping first-seen order."""
    best: Dict[str, Document] = {}
    order: List[str] = []
    for d in docs:
        key = provision_key(d.metadata)
        if key not in best:
            best[key] = d
            order.append(key)
        elif d.metadata.get("chunk_type") == "parent" and best[key].metadata.get("chunk_type") != "parent":
            best[key] = d
    return [best[k] for k in order]


def reset_retrieval_caches() -> None:
    """Call after ingesting documents so the corpus store and BM25 index are rebuilt."""
    reset_corpus_store()
    reset_bm25_index()


def query_exact_provisions(
    section_no: Optional[str] = None,
    article_no: Optional[str] = None,
    rule_no: Optional[str] = None,
    regulation_no: Optional[str] = None,
    act_needle: Optional[str] = None,
    limit: int = 12,
) -> List[Document]:
    """Exact provision lookup. Each result is a whole provision (its chunks merged)."""
    try:
        return get_corpus_store().find_provisions(
            act_needle=act_needle, limit=limit, section_no=section_no, article_no=article_no,
            rule_no=rule_no, regulation_no=regulation_no,
        )
    except Exception as e:
        logger.warning(f"Exact provision lookup failed: {e}")
        return []


class LegalHybridRetriever:
    """Routes a query to exact lookup, or to fused vector + BM25 retrieval followed by reranking."""

    def __init__(self, vectorstore, documents: Optional[List[Document]] = None, k: int = 10):
        # `documents` is accepted for backward compatibility; BM25 is built from the corpus itself.
        self.vectorstore = vectorstore
        self.k = k
        self.reranker = get_shared_reranker()

    def retrieve(self, query: str, top_k: int = 4, filters: Optional[QueryFilters] = None) -> List[Document]:
        """`filters` defaults to the ones parsed from the query (state, type, court, years, repealed).

        Parsed filters are a guess, so if they leave nothing (e.g. "judgments on bail" before any
        judgments are indexed) the search is retried with only the jurisdiction and repeal filters.
        Filters passed in explicitly (agent tools) are applied as given.
        """
        if filters is not None:
            return self._retrieve(query, top_k, filters)
        filters = parse_filters(query)
        if not filters.is_empty():
            logger.info(f"Query filters: {describe(filters)}")
        docs = self._retrieve(query, top_k, filters)
        typed = bool(filters.document_types or filters.court_levels or filters.year_from or filters.year_to)
        if typed and (not docs or _top_score(docs) < WEAK_FILTERED_SCORE):
            # "Rules" or "court" in a lay question is a guess at the document type ("POCSO Rules 2020" is
            # asked about a judgment too). If the filtered results are empty or weak, search again without
            # the type/court/year filters and keep whichever result set matches the question better.
            relaxed = QueryFilters(jurisdictions=filters.jurisdictions, include_repealed=filters.include_repealed)
            logger.info("Weak or no results under the parsed filters; retrying with jurisdiction/repeal filters only.")
            alt = self._retrieve(query, top_k, relaxed)
            if alt and (not docs or _top_score(alt) > _top_score(docs)):
                docs = alt
        return docs

    def _retrieve(self, query: str, top_k: int, filters: QueryFilters) -> List[Document]:
        docs = self._retrieve_inner(query, top_k, filters)
        if docs and not _case_name_matches(query, docs):
            logger.info("Query names a case that is not among the retrieved judgments; declining.")
            return []
        if docs and _CASE_V.search(query):
            docs = self._add_case_summary(docs, top_k)
        if docs:
            docs = self._add_cross_references(docs, top_k)
        return docs

    def _add_cross_references(self, docs: List[Document], top_k: int, limit: int = 2) -> List[Document]:
        """Appends (after the top_k results) the provisions of the same act that the leading statutory result
        cites ("subject to section 33B", "under sub-section (2) of section 7"). The answer then has the
        referenced text instead of a bare number. Judgments and unnumbered references are skipped."""
        lead = docs[0]
        meta = lead.metadata
        if meta.get("document_type") == "judgment" or not meta.get("act_name"):
            return docs
        have = {provision_key(d.metadata) for d in docs}
        store, added = get_corpus_store(), []
        # The provisions cited by the leading results of the SAME act are followed, not only those of the first one: a
        # punishment section ("fails to report ... under sub-section (1) of section 19") must bring the duty it enforces
        # even when another section of the act happens to rank above it.
        leaders = [d for d in docs[:XREF_LEADERS] if d.metadata.get("document_type") != "judgment"
                   and str(d.metadata.get("act_name")) == str(meta["act_name"])]
        refs = []
        for d in leaders:
            for ref in cross_references(d, limit=limit + 2):
                ref = {**ref, "cited_by": str(d.metadata.get("section_no") or d.metadata.get("article_no") or "")}
                if (ref["kind"], ref["number"]) not in {(r["kind"], r["number"]) for r in refs}:
                    refs.append(ref)
        for ref in refs:
            kind = {"section": "section_no", "article": "article_no", "rule": "rule_no",
                    "regulation": "regulation_no"}.get(ref["kind"])
            if not kind:
                continue
            try:
                found = store.find_provisions(act_needle=str(meta["act_name"]).lower(), limit=1,
                                              **{kind: ref["number"]})
            except Exception:
                continue
            for d in found:
                if provision_key(d.metadata) in have or str(d.metadata.get("act_name")) != str(meta["act_name"]):
                    continue
                d.metadata["rerank_score"] = lead.metadata.get("rerank_score")
                d.metadata["retrieval_via"] = "cross_reference"
                d.metadata["cited_by"] = ref.get("cited_by") or ""
                have.add(provision_key(d.metadata))
                added.append(d)
            if len(added) >= limit:
                break
        return docs + added

    def _add_case_summary(self, docs: List[Document], top_k: int) -> List[Document]:
        """For a question about a named case, make sure the judgment's conclusion and headnote are in the
        context: chunk-level retrieval can return only incidental passages of a very long judgment."""
        lead = docs[0]
        if lead.metadata.get("document_type") != "judgment":
            return docs
        have = {d.metadata.get("chunk_id") for d in docs}
        extra = [d for d in get_corpus_store().judgment_parts(lead.metadata.get("act_name") or "")
                 if d.metadata.get("chunk_id") not in have]
        for d in extra:
            d.metadata["rerank_score"] = lead.metadata.get("rerank_score")
        return (docs + extra)[: top_k + len(extra)]

    def _retrieve_inner(self, query: str, top_k: int, filters: QueryFilters) -> List[Document]:
        predicate = make_predicate(filters)
        refs = extract_references(query)
        if refs and any(not r.get("act_needle") for r in refs):
            # The alias table only knows the headline acts; any act title in the corpus can be named.
            needle = get_corpus_store().act_named_in(query)
            if needle:
                for r in refs:
                    if not r.get("act_needle"):
                        r["act_needle"] = needle
        # A bare "Article N" means the Constitution of India. Looking it up exactly beats a semantic search,
        # where the rest of the question ("Ajay Hasia v. ...") can push the article out of the top results.
        store = get_corpus_store()
        if any(r.get("article_no") and not r.get("act_needle") for r in refs) and store.has_act("constitution of india"):
            for r in refs:
                if r.get("article_no") and not r.get("act_needle"):
                    r["act_needle"] = "constitution of india"
        pinned, pool = self._exact_candidates(query, refs)

        named_refs = [r for r in refs if r.get("act_needle")]
        if named_refs:
            # The user named a provision and its act: answer from that provision or nothing.
            if pinned:
                return dedupe_provisions(self._with_current_counterparts(pinned))[:max(top_k, 3)]
            mapped = self._mapped_current_law(named_refs)
            if mapped:
                return dedupe_provisions(mapped)[:max(top_k, 3)]
            store = get_corpus_store()
            all_indexed = all(store.has_act(r["act_needle"]) for r in named_refs)
            if all_indexed and all(r["type"] in ("rule", "regulation") for r in named_refs):
                # Some acts' schedules (e.g. the CPC's First Schedule of Orders and Rules) were ingested
                # without rule numbers, so search within the named act. _hybrid restricts results to that
                # act, so no other statute is substituted.
                logger.info(f"No numbered match for {[r['raw'] for r in refs]}; searching within the named act.")
                docs = self._hybrid(query, top_k, pool, predicate, filters=filters)
                if docs:
                    return docs
            elif all_indexed:
                # The act is indexed but has no such provision: never answer from another act or from memory.
                logger.info(f"No provision found for named reference(s) {[r['raw'] for r in refs]}; declining.")
                return []
            # The statute's own text is not available (act not indexed, or only a schedule without rule
            # numbers). Judgments that discuss the provision can still answer; no other statute is substituted.
            logger.info(f"Statute text for {[r['raw'] for r in refs]} unavailable; searching judgments.")
            return self._hybrid(query, top_k, [], _judgments_only(predicate), restrict_act=False, filters=filters)

        docs = self._hybrid(query, top_k, pool, predicate, filters=filters)

        # A bare "Article 44" / "section 103" with no act: keep only results with that number, so
        # unrelated semantic neighbours are not shown as citations. Articles match only articles:
        # "Article 21" must never be answered with some act's section 21.
        bare = [r for r in refs if not r.get("act_needle")]
        sections = {str(r["section_no"]) for r in bare if r.get("section_no")}
        articles = {str(r["article_no"]) for r in bare if r.get("article_no")}
        if sections or articles:
            matched = [d for d in docs
                       if str(d.metadata.get("section_no") or "") in sections
                       or str(d.metadata.get("article_no") or "") in articles]
            if matched:
                docs = matched
            elif articles and not sections:
                # No indexed article with that number (the Constitution is not in this corpus).
                logger.info(f"No article(s) {sorted(articles)} in the corpus; declining.")
                return []
        if not refs:
            docs = self._prefer_current_law(query, docs, top_k)
        # Limitation questions: the Schedule of periods and section 3 are added, since they rank below the
        # Act's procedural sections for a lay question (rag/limitation.py).
        return with_limitation_anchors(query, docs, top_k, predicate)

    # ----- exact / structured candidates -------------------------------------------------------

    def _exact_candidates(self, query: str, refs: List[Dict]):
        """Returns (pinned, pool). Pinned docs answer a named act's provision; pool docs only boost ranking."""
        pinned: List[Document] = []
        pool: List[Document] = []

        for ref in refs:
            kwargs = self._ref_kwargs(ref)
            if not kwargs:
                continue
            needle = ref.get("act_needle")
            if needle:
                found = query_exact_provisions(act_needle=needle, **kwargs)
                if not found and ref["type"] == "section":
                    found = self._mapped_old_law(ref)
                for d in found:
                    d.metadata["is_exact_match"] = True
                    d.metadata["rerank_score"] = 0.99
                pinned.extend(found)
            else:
                pool.extend(query_exact_provisions(**kwargs, limit=6))

        # Offense-catalog bridge for plain-language crime queries ("murder", "cheating"): boost only.
        try:
            from app.rag.law_mapping_service import get_law_mapping_service
            for om in get_law_mapping_service().match_offense_catalog(query):
                for sec in om.get("new_sections", [])[:2]:
                    pool.extend(query_exact_provisions(section_no=sec, act_needle=om["new_act"], limit=2))
                for sec in om.get("old_sections", [])[:1]:
                    pool.extend(query_exact_provisions(section_no=sec, act_needle=om["old_act"], limit=2))
        except Exception as e:
            logger.warning(f"Offense catalog lookup error: {e}")

        return dedupe_provisions(pinned), dedupe_provisions(pool)[:EXACT_POOL_CAP]

    @staticmethod
    def _ref_kwargs(ref: Dict) -> Dict:
        if ref["type"] == "section" and ref.get("section_no"):
            return {"section_no": ref["section_no"]}
        if ref["type"] == "article" and ref.get("article_no"):
            return {"article_no": ref["article_no"]}
        if ref["type"] == "rule" and ref.get("rule_no"):
            return {"rule_no": ref["rule_no"]}
        if ref["type"] == "regulation" and ref.get("regulation_no"):
            return {"regulation_no": ref["regulation_no"]}
        return {}

    # ----- legacy <-> current law (rag/legal_transition.py) --------------------------------------------

    @staticmethod
    def _fetch_provision(needle: str, section: str) -> List[Document]:
        return query_exact_provisions(section_no=str(section), act_needle=needle, limit=1)

    def _with_current_counterparts(self, pinned: List[Document]) -> List[Document]:
        """A named IPC/CrPC/Evidence Act provision keeps its own text first; its cross-checked BNS/BNSS/BSA counterpart follows."""
        try:
            from app.rag.legal_transition import add_counterparts
            return add_counterparts(pinned, self._fetch_provision)
        except Exception as e:
            logger.warning(f"Legacy counterpart lookup failed: {e}")
            return pinned

    def _mapped_current_law(self, named_refs: List[Dict]) -> List[Document]:
        """A legacy section that is NOT in the index is not a reason to refuse: answer from its mapped current provision."""
        out: List[Document] = []
        try:
            from app.rag.legal_transition import PAIR_OF, current_counterparts
            from app.rag import statute_mapping as sm
            for ref in named_refs:
                code = sm.canonical_act(ref.get("act_code") or ref.get("act_needle") or "")
                if code not in PAIR_OF or ref["type"] != "section" or not ref.get("section_no"):
                    continue
                for new_code, sec, label in current_counterparts({"act_name": {"IPC": "Indian Penal Code, 1860",
                        "CrPC": "Code of Criminal Procedure, 1973", "IEA": "Indian Evidence Act, 1872"}[code],
                        "section_no": ref["section_no"]}):
                    from app.rag.legal_transition import NEEDLE
                    for d in self._fetch_provision(NEEDLE[new_code], sec):
                        d.metadata.update(retrieval_via="legacy_mapping", replaces_legacy=f"{code} {ref['section_no']}",
                                          mapped_provision=label, is_exact_match=True, rerank_score=0.9)
                        out.append(d)
        except Exception as e:
            logger.warning(f"Mapped current-law lookup failed: {e}")
        return out

    def _prefer_current_law(self, query: str, docs: List[Document], top_k: int) -> List[Document]:
        try:
            from app.rag.legal_transition import prefer_current_law, with_transition_provisions
            from app.rag.law_mapping_service import get_law_mapping_service
            catalog = []
            for om in get_law_mapping_service().match_offense_catalog(query)[:2]:
                for sec in (om.get("pin") or om.get("new_sections", [])[:1]):
                    catalog.append((om["new_act"], sec))
            from app.rag.jurisdiction import pins as jurisdiction_pins
            catalog += [(n, sec) for n, sec in jurisdiction_pins(query) if (n, sec) not in catalog]
            docs = with_transition_provisions(query, docs, self._fetch_provision)
            return prefer_current_law(query, docs, self._fetch_provision, top_k, catalog=catalog)
        except Exception as e:
            logger.warning(f"Current-law preference skipped: {e}")
            return docs

    def _mapped_old_law(self, ref: Dict) -> List[Document]:
        """For a new-law section whose act is not indexed, returns the old-law section it replaced."""
        code = (ref.get("act_code") or "").upper()
        if code not in NEW_LAW_CODES:
            return []
        try:
            from app.rag.law_mapping_service import get_law_mapping_service
            row = get_law_mapping_service().lookup_section(code.lower(), ref["section_no"])
        except Exception as e:
            logger.warning(f"Transition mapping lookup failed: {e}")
            return []
        if not row or str(row.get("to_section")) != str(ref["section_no"]):
            return []
        if (row.get("relation") or "none").lower() == "none":
            return []
        old_acts = strong_acts(row.get("from_act", ""))
        if not old_acts or not row.get("from_section"):
            return []
        logger.info(f"{code} {ref['section_no']} not indexed; using old-law {old_acts[0].code} {row['from_section']}.")
        return query_exact_provisions(section_no=str(row["from_section"]), act_needle=old_acts[0].needle)

    # ----- semantic hybrid ----------------------------------------------------------------------

    def _hybrid(self, query: str, top_k: int, pool: List[Document], predicate=None,
                restrict_act: bool = True, filters: Optional[QueryFilters] = None) -> List[Document]:
        store = get_corpus_store()
        collections = getattr(filters, "collections", ()) if filters is not None else ()
        if predicate is not None:
            pool = [d for d in pool if predicate(d.metadata)]
        # Lay phrasings are expanded to statutory wording for the embedding too, not only for BM25.
        vquery = expand_legal_terms(query)
        vector_docs = store.vector_search(vquery, k=CANDIDATE_POOL, predicate=predicate,
                                          collections=collections)

        # Devanagari queries: the corpus text is English, so BM25 only matches the few bilingual
        # notifications, and the English reranker scores Hindi at random. The multilingual embedding
        # ranks these well on its own, so use its order.
        devanagari = any("ऀ" <= ch <= "ॿ" for ch in query)
        if devanagari:
            bm25_docs = []
        else:
            bm25 = get_bm25_index()
            # Lay terms get their statutory phrasing added ("cheque bounce" -> "dishonour of cheque").
            bm25_query = expand_legal_terms(query)
            bm25_docs = [bm25.docs[i] for i, _ in bm25.search(bm25_query, k=CANDIDATE_POOL, predicate=predicate)]

        # Plain-language questions ("my cheque bounced") are answered by statutes. Judgments are longer and
        # more numerous, so they crowd statutes out of the candidate lists unless statutes get their own lists.
        statute_first = (not devanagari and not getattr(predicate, "judgments_only", False)
                         and not JUDGMENT_INTENT_RE.search(query))
        extra: List[List[Document]] = []
        central_first = False
        if statute_first:
            def stat_pred(m, _p=predicate):
                return m.get("document_type") != "judgment" and (_p is None or _p(m))
            extra.append(store.vector_search(vquery, k=CANDIDATE_POOL, predicate=stat_pred, collections=collections))
            extra.append([bm25.docs[i] for i, _ in bm25.search(bm25_query, k=CANDIDATE_POOL, predicate=stat_pred)])
            if not parse_filters(query).jurisdictions:
                # No state named: most plain-language questions mean the central act (Motor Vehicles Act, RERA),
                # but ~8,000 state acts outnumber them, so central statutes get their own candidate lists too.
                central_first = True
                def central_pred(m, _p=predicate):
                    return (m.get("document_type") != "judgment" and m.get("jurisdiction") == "Central"
                            and (_p is None or _p(m)))
                extra.append(store.vector_search(vquery, k=CANDIDATE_POOL, predicate=central_pred, collections=collections))
                extra.append([bm25.docs[i] for i, _ in bm25.search(bm25_query, k=CANDIDATE_POOL, predicate=central_pred)])
            # Mixed-topic lay questions: search each topic's statutory phrasing alone so none is drowned out.
            topic_pred = central_pred if central_first else stat_pred
            for topic in topic_queries(query):
                extra.append(store.vector_search(topic, k=CANDIDATE_POOL, predicate=topic_pred, collections=collections))
                extra.append([bm25.docs[i] for i, _ in bm25.search(topic, k=CANDIDATE_POOL, predicate=topic_pred)])

        named = strong_acts(query) if restrict_act else []
        if named and not devanagari:
            # The named Act gets its own candidate lists. Candidates were otherwise drawn from the whole corpus and only then
            # restricted to the Act, so a question whose wording is closer to other statutes ("... only apprehended and has
            # not yet occurred") reached the restriction with no provision of the named Act left.
            act_needles = [a.needle.lower() for a in named]
            def act_pred(m, _p=predicate):
                return any(n in (m.get("act_name") or "").lower() for n in act_needles) and (_p is None or _p(m))
            extra.append(store.vector_search(vquery, k=CANDIDATE_POOL, predicate=act_pred, collections=collections))
            extra.append([bm25.docs[i] for i, _ in bm25.search(bm25_query, k=CANDIDATE_POOL, predicate=act_pred)])

        fused: Dict[str, float] = {}
        rep: Dict[str, Document] = {}
        for ranked in (pool, vector_docs, bm25_docs, *extra):
            for rank, doc in enumerate(ranked, 1):
                key = provision_key(doc.metadata) or doc.page_content[:100]
                fused[key] = fused.get(key, 0.0) + 1.0 / (RRF_K + rank)
                current = rep.get(key)
                if current is None or (
                    doc.metadata.get("chunk_type") == "parent" and current.metadata.get("chunk_type") != "parent"
                ):
                    rep[key] = doc

        candidates = [rep[k] for k in sorted(fused, key=fused.get, reverse=True)]

        if named:
            needles = [a.needle.lower() for a in named]
            candidates = [
                d for d in candidates
                if any(n in (d.metadata.get("act_name") or "").lower() for n in needles)
            ]
            if not candidates:
                logger.info(f"No indexed provisions for act(s) named in query: {[a.code for a in named]}.")
                return []
        elif restrict_act:
            # An act named by its full title ("Right to Information Act") rather than an alias: keep its
            # provisions when the pool has any, so a topic expansion ("time limit" -> Limitation Act) cannot
            # replace the act the question is about.
            title = store.act_named_in(query)
            own = [d for d in candidates if title in (d.metadata.get("act_name") or "").lower()] if title else []
            if own:
                candidates = own

        # Copies, so reranker metadata writes never leak into the shared BM25 documents.
        def copies(ds):
            return [Document(page_content=d.page_content, metadata=dict(d.metadata)) for d in ds]

        pool_docs = copies(candidates[:RERANK_POOL])
        if devanagari:
            ranked = pool_docs[:top_k]
        else:
            # The cross-encoder scores statutory wording; lay questions get their legal phrasing appended.
            q2 = expand_legal_terms(query)
            if statute_first:
                stat = [d for d in candidates if d.metadata.get("document_type") != "judgment"]
                judg = [d for d in candidates if d.metadata.get("document_type") == "judgment"]
                topics = topic_queries(query)
                if topics:
                    # Mixed-topic question: the cross-encoder scores a diffuse combined question low against every
                    # provision, so each topic is scored on its own statutory phrasing and the lists are interleaved.
                    per_topic = []
                    for t in topics:
                        first_t = self.reranker.rerank(t, copies(stat[:RERANK_POOL]), top_k=LEGAL_POOL)
                        per_topic.append(legal_rerank(t, first_t, top_k=top_k, statute_bonus=STATUTE_BONUS,
                                                      central_bonus=CENTRAL_BONUS if central_first else 0.0))
                    ranked, seen_keys = [], set()
                    for rank in range(top_k):
                        for lst in per_topic:
                            if rank < len(lst):
                                k = provision_key(lst[rank].metadata) or lst[rank].page_content[:100]
                                if k not in seen_keys:
                                    seen_keys.add(k)
                                    ranked.append(lst[rank])
                    ranked = ranked[:top_k]
                else:
                    first = self.reranker.rerank(q2, copies(stat[:RERANK_POOL]), top_k=LEGAL_POOL)
                    if judg:
                        first += self.reranker.rerank(q2, copies(judg[:12]), top_k=3)
                    ranked = legal_rerank(q2, first, top_k=top_k, statute_bonus=STATUTE_BONUS,
                                          central_bonus=CENTRAL_BONUS if central_first else 0.0)
            else:
                ranked = self.reranker.rerank(q2, pool_docs, top_k=max(top_k, LEGAL_POOL))
                # Second stage: multilingual cross-encoder + legal priors (heading overlap, judgment part).
                ranked = legal_rerank(q2, ranked, top_k=top_k)
            # Drop weak matches so off-topic questions reach the "no provisions found" decline path.
            strong = [d for d in ranked if (d.metadata.get("rerank_score") or 0.0) >= settings.RETRIEVAL_MIN_SCORE]
            if not strong:
                # Consensus fallback: a provision that BOTH vector search and keyword search independently put
                # in their top 10 is relevant even when the cross-encoder under-scores a lay question
                # ("my cheque bounced"). Off-topic questions rarely produce such agreement, so the decline
                # gate still holds for them.
                agree = ({provision_key(d.metadata) for d in vector_docs[:CONSENSUS_DEPTH]}
                         & {provision_key(d.metadata) for d in bm25_docs[:CONSENSUS_DEPTH]})
                strong = [d for d in ranked if provision_key(d.metadata) in agree][:CONSENSUS_KEEP]
                if strong:
                    logger.info(f"Reranker below threshold; kept {len(strong)} provisions both retrievers agree on.")
                elif named:
                    # The Act is named, so the best-ranked provisions of that Act go to the second-stage gate.
                    strong = ranked[:CONSENSUS_KEEP]
            # Judgments are long and generic ("State of ... v. ..."), so a weak score on one is usually an
            # unrelated question that happens to share vocabulary; they must clear a higher bar.
            strong = [d for d in strong if d.metadata.get("document_type") != "judgment"
                      or (d.metadata.get("rerank_score") or 0.0) >= JUDGMENT_MIN_SCORE]
            # Off-topic gate: the cross-encoder gives near-zero probability to questions the text does not answer.
            strong = [d for d in strong if d.metadata.get("legal_score", 1.0)
                      >= (LEGAL_MIN_SCORE if d.metadata.get("document_type") == "judgment"
                          else LEGAL_MIN_NAMED_ACT if named else LEGAL_MIN_STATUTE)]
            ranked = strong
        # Ranking ran on the best-matching chunk; the LLM gets the whole provision it belongs to.
        # merged() copies the chunk's metadata, so rerank scores carry over.
        return [store.merged(d) for d in ranked]

    # ----- single-signal searches used by agent strategies ---------------------------------------

    def semantic_search(self, text: str, top_k: int = 5, filters: Optional[QueryFilters] = None,
                        as_passage: bool = False, rerank_query: Optional[str] = None) -> List[Document]:
        """Vector-only search. HyDE passes a hypothetical provision with as_passage=True and reranks the
        hits against the real question (rerank_query), since the hypothetical text is only a search key."""
        store = get_corpus_store()
        docs = store.vector_search(text, k=CANDIDATE_POOL, predicate=make_predicate(filters), as_passage=as_passage)
        docs = dedupe_provisions(docs)[:RERANK_POOL]
        if rerank_query and docs:
            pool = [Document(page_content=d.page_content, metadata=dict(d.metadata)) for d in docs]
            docs = self.reranker.rerank(rerank_query, pool, top_k=top_k)
        return [store.merged(d) for d in docs[:top_k]]
