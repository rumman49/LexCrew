"""In-memory view of the statutory corpus: chunk text joined to Chroma's vectors by chunk_id.

The index comes from an external ingestion pipeline. Its Chroma collection stores only vectors and
metadata, with no document text, so the text is read from the chunks.jsonl that data/manifest.json
names (chunks/<chunker_hash>/chunks.jsonl). Each record's fields are renamed to the metadata keys the
rest of the app uses (act_name, section_no, section_title, ...), so retrieval, prompts and citations
work unchanged.

Documents added later through /api/documents/upload go into the same Chroma collection with their
text stored by Chroma; those are loaded from Chroma and searched alongside the JSONL corpus.
"""
import json
import logging
import threading
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from langchain_core.documents import Document

from app.core.config import settings

logger = logging.getLogger(__name__)

REF_FIELDS = ("section_no", "article_no", "rule_no", "regulation_no")
# Long sections are trimmed to this many characters around the matched chunk when merged for the LLM.
MAX_PROVISION_CHARS = 6000
PASSTHROUGH_FIELDS = (
    "article_no", "rule_no", "regulation_no", "doc_id", "chunk_kind", "status", "jurisdiction", "department",
    "source_url", "act_number", "short_title", "parent_act", "parent_sections", "gazette_ref", "notification_no",
    "circular_no", "issued_date", "subject", "amended_by", "court", "court_level", "case_title", "case_number",
    "citation", "decision_date", "decision_year", "judges", "outcome", "judgment_role", "para_range",
)


def _chunks_file(corpus_dir: Path) -> Path:
    """The chunks.jsonl for the manifest's current chunker_hash (older runs sit beside it)."""
    manifest = json.loads((corpus_dir / "manifest.json").read_text(encoding="utf-8"))
    path = corpus_dir / "chunks" / manifest["chunker_hash"] / "chunks.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"Chunk text not found at {path}")
    return path


def _normalize(rec: Dict) -> Dict:
    """Maps a chunks.jsonl record to the metadata keys used across the app."""
    meta = {
        "chunk_id": rec.get("chunk_id"),
        "act_name": rec.get("act_title") or "",
        "act_year": rec.get("act_year"),
        "document_name": rec.get("source_file") or "",
        "document_type": rec.get("document_type"),
        "chapter_no": rec.get("chapter_no"),
        "chapter_title": rec.get("chapter_title"),
        "section_no": rec.get("section_no"),
        "section_title": rec.get("section_heading"),
        "schedule": rec.get("schedule"),
        "hierarchy_path": rec.get("provision_path"),
        # Act › Chapter › Section › heading; it was embedded with the text, and the reranker uses it too.
        "heading_context": rec.get("heading_context"),
        "parent_id": rec.get("provision_path"),
        "chunk_type": "parent",  # every chunk here is a full passage, there are no child chunks
        "page_start": rec.get("page_start"),
        "page_end": rec.get("page_end"),
    }
    # Schema 2.x (app/corpus_build) fields: provision numbers and the metadata queries filter on.
    for k in PASSTHROUGH_FIELDS:
        if rec.get(k) not in (None, ""):
            meta[k] = rec[k]
    # The pipeline files the Constitution's articles under section_no. They are articles: "Article 21"
    # is looked up by article_no and must never match some act's section 21.
    if (meta.get("section_no") and not meta.get("article_no") and not meta.get("schedule")
            and "constitution of india" in meta["act_name"].lower()):
        meta["article_no"] = meta.pop("section_no")
    return {k: v for k, v in meta.items() if v not in (None, "")}


def _group_key(meta: Dict) -> Tuple:
    """Chunks of one provision share a group: all parts and subsections of a section collapse."""
    act = (meta.get("act_name") or meta.get("document_name") or "").lower()
    for field in REF_FIELDS:
        if meta.get(field):
            return (act, field, str(meta[field]))
    return (act, "path", meta.get("parent_id") or meta.get("chunk_id") or "")


def d_is_judgment(low_name: str) -> bool:
    """Case titles ("a v. b") are not act titles."""
    return " v. " in low_name or " vs. " in low_name or " v " in low_name


class CorpusStore:
    def __init__(self):
        self.docs: List[Document] = []
        self.by_id: Dict[str, int] = {}
        self.groups: Dict[Tuple, List[int]] = {}
        self.refs: Dict[Tuple[str, str], List[Tuple]] = {}

    def _add(self, doc: Document, chunk_id: Optional[str]) -> None:
        idx = len(self.docs)
        self.docs.append(doc)
        if chunk_id:
            self.by_id[chunk_id] = idx
        key = _group_key(doc.metadata)
        members = self.groups.setdefault(key, [])
        if not members:
            if key[1] in REF_FIELDS:
                self.refs.setdefault((key[1], key[2]), []).append(key)
        members.append(idx)

    def load(self) -> None:
        path = _chunks_file(settings.corpus_path)
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                text = rec.get("text") or ""
                if text:
                    self._add(Document(page_content=text, metadata=_normalize(rec)), rec.get("chunk_id"))
        n_jsonl = len(self.docs)
        self.n_jsonl = n_jsonl                       # chunks.jsonl documents come first, uploads after
        st = path.stat()
        self.source_sig = (str(path.resolve()), st.st_size, st.st_mtime_ns)    # identity of the text the index covers

        # Uploaded documents carry chunk_type metadata and their text in Chroma.
        uploaded = 0
        try:
            from app.rag.chroma_manager import get_vectorstore
            collection = get_vectorstore()._collection
            offset, page = 0, 5000
            while True:
                res = collection.get(where={"chunk_type": "parent"}, include=["documents", "metadatas"],
                                     limit=page, offset=offset)
                ids = res.get("ids") or []
                for cid, text, meta in zip(ids, res.get("documents") or [], res.get("metadatas") or []):
                    if text and cid not in self.by_id:
                        self._add(Document(page_content=text, metadata=dict(meta or {})), cid)
                        uploaded += 1
                offset += len(ids)
                if len(ids) < page:
                    break
        except Exception as e:
            logger.warning(f"Could not load uploaded documents from Chroma: {e}")

        logger.info(f"[CORPUS] Loaded {n_jsonl} chunks from {path.parent.name}/chunks.jsonl"
                    f" and {uploaded} uploaded chunks; {len(self.groups)} provisions.")

    # ----- lookups ----------------------------------------------------------------------------

    def merged(self, doc: Document) -> Document:
        """The whole provision a chunk belongs to, as one Document (trimmed around the chunk if long)."""
        members = self.groups.get(_group_key(doc.metadata)) or []
        if len(members) <= 1:
            return Document(page_content=doc.page_content, metadata=dict(doc.metadata))
        texts = [self.docs[i].page_content for i in members]
        cid = doc.metadata.get("chunk_id")
        pos = next((n for n, i in enumerate(members) if self.docs[i].metadata.get("chunk_id") == cid), 0)
        lo = hi = pos
        size = len(texts[pos])
        while True:  # grow the window around the matched chunk, forwards first, within the cap
            grew = False
            if hi + 1 < len(texts) and size + len(texts[hi + 1]) <= MAX_PROVISION_CHARS:
                hi += 1
                size += len(texts[hi])
                grew = True
            if lo > 0 and size + len(texts[lo - 1]) <= MAX_PROVISION_CHARS:
                lo -= 1
                size += len(texts[lo])
                grew = True
            if not grew:
                break
        meta = dict(doc.metadata)
        first = self.docs[members[0]].metadata
        meta["hierarchy_path"] = first.get("hierarchy_path", meta.get("hierarchy_path"))
        return Document(page_content="\n".join(texts[lo:hi + 1]), metadata=meta)

    def find_provisions(self, act_needle: Optional[str] = None, limit: int = 12, **criteria) -> List[Document]:
        """Exact lookup by section/article/rule/regulation number, optionally within a named act."""
        needle = (act_needle or "").lower()
        out: List[Document] = []
        for field, val in criteria.items():
            if not val or field not in REF_FIELDS:
                continue
            for key in self.refs.get((field, str(val)), []):
                if needle and needle not in key[0]:
                    continue
                out.append(self.merged(self.docs[self.groups[key][0]]))
                if len(out) >= limit:
                    return out
        return out

    @staticmethod
    def _query_rows(collection, emb, n: int, collections: tuple = ()):
        """(id, text, meta, distance) rows. With preferred split collections, query those first and fall back
        to the original collection when they return too few rows (cross-collection fallback)."""
        def run(col, count):
            r = col.query(query_embeddings=[emb], n_results=count, include=["documents", "metadatas", "distances"])
            return list(zip(r["ids"][0], r["documents"][0], r["metadatas"][0], r["distances"][0]))
        if collections:
            try:
                from app.rag import collections as C
                if C.split_ready():
                    rows = []
                    for name in collections:
                        try:
                            rows += run(C.get_collection(name), n)
                        except Exception:
                            pass
                    rows.sort(key=lambda r: r[3])
                    if len(rows) >= max(3, n // 4):
                        return rows[:n]
                    seen = {r[0] for r in rows}
                    rows += [r for r in run(collection, n) if r[0] not in seen]
                    rows.sort(key=lambda r: r[3])
                    return rows[:n]
            except Exception:
                pass
        return run(collection, n)

    def vector_search(self, query: str, k: int = 40, predicate=None, as_passage: bool = False,
                      collections: tuple = ()) -> List[Document]:
        """Nearest chunks by embedding; Chroma returns ids, text comes from this store.

        With a metadata `predicate`, over-fetches and keeps the first k chunks that pass it (the store's
        metadata is authoritative; Chroma's copy may predate the filter fields).
        """
        from app.rag.chroma_manager import get_embedding_function, get_vectorstore
        collection = get_vectorstore()._collection
        # HyDE: a hypothetical provision is a passage, so it is embedded like the corpus ("passage: ").
        emb_fn = get_embedding_function()
        emb = emb_fn.embed_documents([query])[0] if as_passage else emb_fn.embed_query(query)
        rows = self._query_rows(collection, emb, k * 5 if predicate else k, collections)
        out: List[Document] = []
        for cid, text, meta, dist in rows:
            idx = self.by_id.get(cid)
            if idx is not None:
                base = self.docs[idx]
                doc = Document(page_content=base.page_content, metadata=dict(base.metadata))
            elif text:
                doc = Document(page_content=text, metadata=dict(meta or {}))
            else:
                continue
            if predicate is not None and not predicate(doc.metadata):
                continue
            # Squared L2 between unit vectors: cosine similarity = 1 - d/2.
            doc.metadata["similarity_score"] = round(1.0 - float(dist) / 2.0, 4)
            out.append(doc)
            if len(out) >= k:
                break
        return out

    def judgment_parts(self, title: str, roles=("conclusion", "headnote"), limit: int = 2) -> List[Document]:
        """A judgment's own summary parts (court's conclusion, headnote), found by its exact stored title."""
        idx = getattr(self, "_by_title", None)
        if idx is None:
            idx = self._by_title = {}
            for i, d in enumerate(self.docs):
                if d.metadata.get("document_type") == "judgment":
                    idx.setdefault(d.metadata.get("act_name") or "", []).append(i)
        out: List[Document] = []
        for role in roles:
            for i in idx.get(title, []):
                if self.docs[i].metadata.get("judgment_role") == role:
                    out.append(Document(page_content=self.docs[i].page_content, metadata=dict(self.docs[i].metadata)))
                    break
            if len(out) >= limit:
                break
        return out

    def has_act(self, needle: str) -> bool:
        """True if any indexed chunk belongs to an act whose stored name contains the needle."""
        names = getattr(self, "_act_names", None)
        if names is None:
            names = self._act_names = {(d.metadata.get("act_name") or "").lower() for d in self.docs}
        needle = (needle or "").lower()
        return any(needle in n for n in names)

    def act_named_in(self, query: str) -> Optional[str]:
        """The indexed act whose full title (with or without its year) appears in the query, as a lowercase
        needle for find_provisions; None if no title, or only an ambiguous one, is named. Covers every act in
        the corpus, not just the aliases in legal_refs ("section 175 of the Insolvency and Bankruptcy Code")."""
        import re as _re
        idx = getattr(self, "_act_title_index", None)
        if idx is None:
            def norm(t):
                t = _re.sub(r"[^a-z0-9]+", " ", t.lower()).strip()
                return _re.sub(r"^the ", "", t)
            full, bare = {}, {}
            for name in {(d.metadata.get("act_name") or "") for d in self.docs}:
                low = name.lower().strip()
                if not low or d_is_judgment(low):
                    continue
                n = norm(low)
                if len(n.split()) < 3:
                    continue
                needle = _re.sub(r"^the\s+", "", low)
                full.setdefault(n, needle)
                b = _re.sub(r"\s*\d{4}$", "", n).strip()
                if b != n and len(b.split()) >= 3:
                    bare.setdefault(b, set()).add(needle)
            idx = self._act_title_index = (
                full, {b: next(iter(v)) for b, v in bare.items() if len(v) == 1})
        full, bare = idx
        q = " " + _re.sub(r"[^a-z0-9]+", " ", query.lower()) + " "
        q = q.replace(" the the ", " the ")
        best = ""
        for table in (full, bare):
            for n, needle in table.items():
                if len(n) > len(best) and f" {n} " in q:
                    best, hit = n, needle
            if best:
                return hit
        return None

    def find_cards(self, title_needle: str, limit: int = 5, predicate=None) -> List[Document]:
        """Document overview ('card') chunks whose title contains the needle."""
        needle = (title_needle or "").lower().strip()
        out: List[Document] = []
        if not needle:
            return out
        for d in self.docs:
            m = d.metadata
            if m.get("chunk_kind") == "card" and needle in (m.get("act_name") or "").lower():
                if predicate is None or predicate(m):
                    out.append(d)
                    if len(out) >= limit:
                        break
        return out


_lock = threading.Lock()
_store: Optional[CorpusStore] = None


def get_corpus_store() -> CorpusStore:
    """Process-wide corpus store, loaded on first use (a few seconds for ~90k chunks)."""
    global _store
    with _lock:
        if _store is None:
            store = CorpusStore()
            store.load()
            _store = store
        return _store


def reset_corpus_store() -> None:
    """Drops the cached store so the next query reloads it, e.g. after an upload."""
    global _store
    with _lock:
        _store = None
