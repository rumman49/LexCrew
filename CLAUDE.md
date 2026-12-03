# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

Project conventions (MySQL must be running, Groq as the dev default) are in `AGENTS.md`. That file is a generated BMad block and still describes the old SQLite exact lookup; where it disagrees with this file about the corpus or retrieval, this file is current. This file covers commands and the cross-file architecture.

## Commands

Run everything from the repo root. The installed dependencies are in `backend/.venv` (there is no root `.venv` on this machine; `python` on PATH resolves to `backend\.venv\Scripts\python.exe`).

- Start the app (MySQL must be up first): `uv run main.py` (or `backend\.venv\Scripts\python.exe main.py`). This starts uvicorn on `0.0.0.0:8000` with reload enabled, watching `backend/app/`. The UI is served at `/`, the OpenAPI docs at `/docs`. Changes to `backend/.env` are not watched; restart after editing it.
- Smoke-test the query path: `curl -X POST localhost:8000/api/ask -H "Content-Type: application/json" -d "{\"query\":\"What is section 103 BNS?\"}"`
- Dependencies are declared in `backend/pyproject.toml` (Python 3.10–3.12). The repo root has no pyproject. To build the venv: `UV_PROJECT_ENVIRONMENT=.venv uv sync --project backend --frozen --python <python3.12>`.
- On Windows with Smart App Control on, build the venv on the signed python.org Python 3.12. uv's own downloaded Python builds are unsigned and get blocked (`ImportError: DLL load failed while importing _overlapped`).
- Config is read from `backend/.env` by `backend/app/core/config.py`. Do not print its values. The keys that matter are `GROQ_API_KEY`, `DEFAULT_LLM_PROVIDER`, and the `MYSQL_*` group. `CORPUS_DIRECTORY` and `CHROMA_PERSIST_DIRECTORY` in `.env` point the app at the shared library, `C:\agentic AI\library\acts` (see Corpus layout); the defaults in `config.py` are the older `data/` copy.
- Startup loads the corpus text and builds BM25 (about 10 seconds). The first ever start also downloads the FlashRank reranker into `data/cache`.
- There is no build step, lint or format config, or test suite for the application code. The only `test_*.py` files live under `.agents/skills/*/scripts/tests` and belong to the BMad skills, not the app. So there is no single-test command for the app.

## Corpus layout (`C:\agentic AI\library\acts`, set in `backend/.env`)

The corpus the app reads is the shared library folder `C:\agentic AI\library\acts` (864 documents, 93,888 chunks as of 2026-12-03), not this repo's `data/`. The paths below written as `data/...` have the same layout under that folder. This repo's `data/chunks`, `data/indexes` and `data/build_full` are an older, smaller copy (89,499 chunks, without the Constitution, IPC, CrPC, BNSS or the Evidence Act) that nothing reads; `data/models`, `data/cache` and `data/agents` are still used.

The index is the output of an external ingestion pipeline (`legal-rag` in `C:\RAG System`), not of this app's ingestion code. To add an Act: put its PDF in `C:\agentic AI\library\acts_pdfs`, stop anything reading the library, then from `C:\RAG System` run `.venv\Scripts\legal-rag.exe ingest` and `.venv\Scripts\legal-rag.exe index --variant full` with `LEGAL_RAG_PROJECT_ROOT=C:/RAG System`, `LEGAL_RAG_DATA_DIR=C:/agentic AI/library/acts`, `LEGAL_RAG_CORPUS_DIR=C:/agentic AI/library/acts_pdfs` and `PYTHONUTF8=1` set. Both steps are incremental (only new files are processed and embedded). Restart the app afterwards. The same library is read by the project in `C:\agentic AI`.

- `data/manifest.json`: its `chunker_hash` names the current chunk file.
- `data/chunks/<chunker_hash>/chunks.jsonl`: the chunk text and metadata (`act_title`, `section_no`, `section_heading`, `provision_path`, `heading_context`, ...). One record per chunk; a long section or each of its subsections is a separate chunk.
- `data/indexes/full/chroma`: Chroma collection `chunks`. It stores **only vectors and metadata, no document text**. Chroma ids are the `chunk_id`s in `chunks.jsonl`.
- `data/models/multilingual-e5-base`: the embedding model. The index was embedded as `"passage: {heading_context}\n{text}"`, normalized, so queries must be embedded as `"query: {text}"`. `PrefixedEmbeddings` in `rag/chroma_manager.py` does this. Using another model or dropping the prefixes degrades search without raising any error.
- `data/reports/ingestion_report.md` lists what was ingested and which documents failed.

## Architecture

The whole system is one FastAPI process. Start with `main.py`, which does three things:
- Puts `backend/` on `sys.path`, so every module is imported as `app.*`.
- Mounts `app.api.routes.router` under `/api` and serves `static/`.
- On startup, calls `init_db()`, then pre-warms the embeddings, the Chroma vectorstore, the reranker, and the corpus store plus BM25. Pre-warm errors are logged, not raised.

Process-wide singletons (the `get_*` functions in `rag/chroma_manager.py`, `rag/corpus_store.py`, `rag/bm25_index.py` and `rag/reranker.py`, plus `_vectorstore` and `_retriever` in `routes.py`) hold the models, the corpus and the retriever for the life of the process.

### Corpus store: `rag/corpus_store.py`

Because Chroma holds no text, `CorpusStore` loads `chunks.jsonl` into memory and is the source of document text for every retrieval path:
- `_normalize` renames the pipeline's fields to the metadata keys the rest of the app uses (`act_title`→`act_name`, `source_file`→`document_name`, `section_heading`→`section_title`, `provision_path`→`hierarchy_path`/`parent_id`). Every chunk is marked `chunk_type="parent"`.
- Chunks are grouped by provision (act + section/article/rule/regulation number, otherwise `provision_path`). `merged()` joins a provision's chunks into one Document, trimmed to `MAX_PROVISION_CHARS` around the matched chunk.
- `find_provisions()` is the exact lookup. `vector_search()` queries Chroma for ids and returns the store's text.
- Documents uploaded later through the API are stored in Chroma with their text and loaded from there.

### Query path: `POST /api/ask`

1. History comes from the request body or, if a `session_id` is given, from MySQL.
2. If there is history, `contextualize_query` (`rag/rag_pipeline.py`) rewrites the follow-up into a standalone retrieval query.
3. `LegalHybridRetriever.retrieve` (`rag/hybrid_retriever.py`) routes on the parsed query:
   - `rag/legal_refs.py` is the single source for statute references and act aliases (BNS, BNSS, BSA, IPC, CrPC, CPC, IEA, NI, Constitution, Hindi forms). It parses `section 103 BNS`, `BNS 103`, `103 of the BNS`, `Sections 103 and 104`, `Article 21(1)`, `Order 7 rule 11`, and `धारा 103`. `extract_references` is also used by follow-up rewriting in `rag_pipeline.py`. Act `needle`s are matched as substrings of `act_name`.
   - A section/article with a named act is answered only from that act's provision (`query_exact_provisions` → `CorpusStore.find_provisions`). If the act isn't indexed, `law_mapping_service.lookup_section` would give the old-law section, but that also needs the old act to be indexed. If nothing matches, retrieval returns `[]` and never substitutes another act.
   - A rule/order/regulation with a named act that has no numbered match falls back to semantic search restricted to that act (the CPC's First Schedule has no rule numbers in this corpus).
   - A reference with no act is a ranking boost. Afterwards, results are filtered to that number; a bare `Article N` with no matching article returns `[]` instead of citing some act's section N.
   - Everything else runs vector search and BM25 (`rag/bm25_index.py`, a compact in-memory index over all chunks). The two are fused with reciprocal rank fusion, restricted to any strongly named act, then reranked by FlashRank on `heading_context + text`. Results below `RETRIEVAL_MIN_SCORE` are dropped, then each is expanded to its full provision with `merged()`.
   - Limitation-period questions ("limitation period for a suit...", "within what time must I file...") get anchors from `rag/limitation.py` appended by `retrieve()`: Limitation Act section 3, the Schedule paragraph(s) whose article matches (restricted vector + BM25 search over the Schedule; none for a vague question), and the residuary Art. 113 when no article matched. Without them the procedural sections (30, 4, 13) outrank the Schedule and the model invents a period. Skipped when another act is named. Tests: `backend\.venv\Scripts\python.exe -m unittest backend.tests.test_limitation`.
   - Devanagari queries skip BM25 and the reranker (the corpus and the reranker are English) and use the multilingual vector order.
4. `run_legal_rag_chain` (`rag/rag_pipeline.py`) builds the answer:
   - Greetings and identity questions return canned replies without retrieval or an LLM call.
   - If retrieval returned nothing, it returns a fixed decline message and makes no LLM call. This is the gate that keeps the model from answering without statutory context.
   - Otherwise it builds a prompt from a language-aware system prompt, the last 6 history turns, and the retrieved context. It uses only the primary provider (`DEFAULT_LLM_PROVIDER`) unless `LLM_FALLBACK_PROVIDERS` in `.env` lists fallbacks (comma-separated, tried in order). The requested model name applies only to the primary provider.
   - It builds the `citations` list from document metadata, mapping raw scores to display percentages.
5. The route writes the user and assistant messages to MySQL (`core/db_service.py`).

### Ingestion path: `POST /api/documents/upload`

The upload is saved to `data/raw/`. Then `ingestion/pipeline.py` runs:
- `loaders.py` loads PDF, DOCX, MD, or TXT.
- `metadata_extractor.LegalHierarchyParser` recovers the Act, Chapter, Section, and Article hierarchy.
- `chunker.HierarchicalChunker` emits parent and child Documents that are linked by `parent_id`.
- The route calls `vectorstore.add_texts()` (embedded with the `passage: ` prefix into the same `chunks` collection) and then `invalidate_corpus_cache()` and `reset_retrieval_caches()`, which reloads the corpus store and BM25.

This is the only ingestion entry point in this repo. The main corpus was built by a separate pipeline (see Corpus layout).

### State

- Chroma: `data/indexes/full/chroma`, collection `chunks`. All writes go through `add_texts()`.
- Chunk text: `data/chunks/<chunker_hash>/chunks.jsonl`, read-only.
- MySQL holds chat sessions and messages (`core/database.py`, `core/db_service.py`, `core/models.py`). `init_db()` creates the database and tables.
- `core/corpus_service.py` reads Chroma's SQLite read-only to cache corpus stats for `/api/documents/stats`.

### Gotchas

- **Major acts are all indexed:** the Constitution, IPC, CrPC, the Indian Evidence Act, BNS, BNSS, BSA, CPC, the NI Act and about 850 other central acts. The Indian Evidence Act, 1872 was added on 2026-12-03 from a text export (`library\source_data\law-data-2026-11-30`, India Code text) typeset to PDF: all 185 sections, but no Part/Chapter headings and no amendment footnotes.
- The pipeline files the Constitution's articles under `section_no`; `CorpusStore._normalize` moves them to `article_no`. So `Article 21` matches, and "section 21 of the Constitution" does not.
- An act named by its full title rather than an alias ("Right to Information Act ...") keeps the semantic path to that act's provisions when the candidate pool has any (`store.act_named_in` in `hybrid_retriever.py`); otherwise a topic expansion such as "time limit" → Limitation Act could replace it.
- The CPC's First Schedule (Orders and Rules) was ingested as `Sch. I › Para N`, with no order or rule numbers and with every heading reading "ORDER I", so `Order 7 rule 11` cannot be matched exactly.
- `data/mappings/transition_mappings.csv` is not present, so `law_mapping_service` runs in offense-catalog fallback mode (it logs a warning at the first query).
- Plain-language queries rerank about 30 candidates on CPU, so they take one to two seconds. Section-named queries do not reach the reranker.
- `/api/ask` swallows MySQL persistence errors and returns `session_fallback` as the session id. `AGENTS.md` says the in-memory fallback is a problem to fix, not an acceptable state.
- The corpus store and BM25 together hold about 94k chunks in memory.
- When a section or article is named with its act, `retrieve()` returns only the matching provisions (one merged document per provision). It does not pad with unrelated vector hits.

## Legal accuracy audit and repairs (2026-12-03)

Full report, root causes and before/after numbers: `benchmark/results/legal_audit_2026-12-03/AUDIT_REPORT.md`. Do not undo the items below without rerunning `benchmark/legal_regression_bench.py`.

- **Answer layout** (`agents/answer_style.py`, `answer_plan.py`): Detailed and Long are `## Issue / ## Short answer / ## Relevant law / ## Application / ## Conclusion / ## Important` (Application is left out when no claim applies the law to facts). Structured is `Issue / Rule / Application / Conclusion` for general, scenario, rights and multi-part questions (provision, judgment, procedure and comparison keep their own headings). Short stays one `## Short answer`. Simple English is the Explainer's rewrite of the Detailed answer. A Scribe draft with the older `## Details` heading still passes `scribe_ok`.
- **Claim roles**: the Legal Analysis agent labels each claim `answer | law | application | exception` (`Claim.role`); the layout places claims by role. A verified claim that restates the question is kept as the direct answer when other verified claims stand beside it (`orchestrator._drop_echoes`); alone it is still rejected.
- **Writer and explainer budget**: the Scribe and the Explainer each get their own model call. Before this they shared the analysis budget (analysis + opposing counsel + revision = 3), so in practice the Scribe never wrote and Simple English was never produced.
- **Retrieval** (`rag/hybrid_retriever.py`): a strongly named Act gets its own vector and BM25 candidate lists and a lower second-stage gate (`LEGAL_MIN_NAMED_ACT`, 0.55; the general statute gate stays 0.62). Cross-references are followed from the three leading results of the lead's Act, so a punishment section brings the duty section it enforces. `POCSO` is an alias in `rag/legal_refs.py`.
- **Bare section numbers**: a section named with no Act, when retrieval finds that number in several Acts with no clear best match, gets one clarifying question (`agents/clarify.ambiguous_provision`) and no answer. The planner model's sub-questions are dropped if they add an Act or section number the user did not write (`research._adds_law`).
- **Verifier** (`agents/verify.py`): a claim that turns "or with fine" into "and with fine" (or the reverse) for the same term of imprisonment is rejected (`_fine_conjunction_problems`).
- **Benchmark**: `benchmark/legal_regression_bench.py` with gold in `benchmark/legal_regression_questions.json` (read from the corpus text). `--backend <path>` runs the same harness on another checkout for a before/after comparison; a checkout outside the repo needs a `data` junction beside its `backend` folder (the second-stage reranker is loaded from `data/models`) and `CORPUS_DIRECTORY`/`CHROMA_PERSIST_DIRECTORY` in the environment.

## Web UI

Plain HTML/JS in `static/`, no build step, served by `main.py`: `/` chat (`index.html`, calls `POST /api/ask` with the provider chosen in the composer; chat history is kept in the browser and the `session_id` is the browser chat id), `/lawyer` (`lawyer.html`, the human-review queue over `/api/agents/reviews`; loopback or admin token), `/coverage` (`coverage.html`, `/api/documents/stats`, slow on a big index), `/agents` (3D room, below), `/settings` redirects to the Agent Control Center `static/agents.html` (agent/model/prompt/connector customisation). Answers: `POST /api/ask/stream` (SSE `status|token|reset|final|error`; `style` = short|detailed|long|simple; identical no-history questions are cached 10 min) writes every answer with `##` headings (the agent path: see "Legal accuracy audit and repairs"; the plain RAG chain: `## Short answer / ## Details / ## Important`) (`ANSWER_STYLES`, `answer_format_rule`, and `ensure_structure` for models that ignore the layout in `rag/rag_pipeline.py`); the chat shows tokens as they arrive. `POST /api/ask` stays for non-streaming clients. Shared files: `style.css`, `common.js`, `hero.jpg`. The old chat (`app.js`, `styles.css`, document upload and Bare Acts library) was removed; it is in git history.

## Agents (3D) control room

A live view of the multi-agent workflow (`/api/agents/*`), opened from the sidebar item "Agents (3D)" in `static/index.html`, which links to `/agents` (served by `main.py` from `static/lexcrew.html`).

- **Events**: `backend/app/agents/events.py` is the per-run event log. `RunContext.emit` (and `events.emit`) is called by the code that does the work: `orchestrator.py` (plan, analysis, opposing counsel, citation checker, compliance, explainer, human review) and `research.py` (a research agent is `queued` when planned and `working` only when a pool thread really starts it, so a narrow pool shows true queueing). Handoff events (`event_type="handoff"`, `data.to`) drive the particle transfers. Events are appended to `data/agents/runs/<run_id>.jsonl`, so runs can be reopened after a reload or restart.
- **API**: `POST /api/agents/runs` starts a run in a background thread (`runner.py`, at most `AGENT_MAX_CONCURRENT_RUNS`, default 2, execute at once) and returns `run_id`. `GET /runs/{id}/events` is SSE (resumes from `Last-Event-ID` or `?after=`; a `sync` event marks the end of replayed history; `end` closes the stream). `GET /runs/{id}?after=N` returns events after N plus the final result. `GET /runs` lists runs. `/api/agents/ask` still works and also emits events.
- **Frontend (LexCrew 3D room)**: plain ES modules, no build step: `static/lexcrew.html`, `static/lexcrew/{agents,computers}.js`, `static/lexcrew/theme.css`, and Three.js r170 vendored in `static/vendor/three.module.js` (no CDN). Agent ids in the room are the backend ids; `GET /api/agents/roster` (public, read-only) supplies names, kinds and models. The page opens `/api/agents/runs/{id}/events` as SSE (resumes from the last seq after a drop) and shows an agent as working only between its real `started` and `completed/failed` events. Finished runs are replayed from `GET /runs/{id}`. The Graphics button (low/balanced/high) caps fps, pixel ratio, shadows and the floor mirror so Ollama keeps the GPU; drawing stops while the tab is hidden. Without WebGL the page shows live status cards instead.
- **Tests**: `backend\.venv\Scripts\python.exe -m unittest backend.tests.test_agent_events` (fake LLM and retriever; no Ollama needed).

## Shared execution: chat, agents and 3D room (one run per question)

- `POST /api/ask/stream` starts ONE multi-agent run through `agents/runner.submit_ex` and forwards that run's real events (`run`, `agent`, `status`, `token`, `reset`, `final`; each with the run's `seq`). The 3D room reads the same `run_id` from `/api/agents/runs/{id}/events`. `CHAT_USE_AGENTS=0` restores the plain RAG chain.
- Style (`short|detailed|long|simple|structured`) travels chat -> runner -> `run_multi_agent(style=, scribe=)` -> `agents/answer_style.py`. The Scribe agent (LLM, `stream_text` in `llm.py`) writes the body from verified claims; its tokens are `answer_token` events. `scribe_ok` must pass or the deterministic layout replaces it (`answer_reset`). Notes and disclaimer are code-written.
- Reconnect: `GET /api/ask/stream/{run_id}?after=<seq>` resumes without a new execution. Retries/double submits return the same run (`request_id`, or same owner+question+style while running). `POST /api/agents/runs/{id}/cancel`; `AGENT_RUN_TIMEOUT_S` (default 900) cancels hung runs.
- `agents/answer_cache.py`: key = question+style+lang+corpus fingerprint+agent/model/prompt config. A hit starts no run and emits no agent events (`cached: true`, `cached_from_run`). Stats: `GET /api/agents/cache/stats`.
- Run history has `kind` (production/benchmark/test); `GET /api/agents/runs` is production-only by default; the full list is localhost/admin-token only. Any other caller (a browser coming through ngrok) gets only the runs it started: the chat and the 3D room send a per-browser random id (`lexcrew-client` in localStorage; `client_id` in the POST body, `X-Client-Id` on the list) and the run's `owner` is its hash (`events.owner_key`).
- Tests: `backend\.venv\Scripts\python.exe -m unittest backend.tests.test_shared_execution backend.tests.test_agent_events`. Benchmark: `benchmark/answer_bench.py --systems baseline,agents,agents_styled,agents_fixed`.
