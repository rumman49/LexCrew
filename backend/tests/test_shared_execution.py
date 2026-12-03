"""Shared execution pipeline: chat and 3D room on ONE run. No Ollama, corpus, MySQL or network needed.
Run from the repo root:  .venv\\Scripts\\python.exe -m unittest backend.tests.test_shared_execution -v

Covers: answer styles, the Scribe token stream and its validation/fallback, cancellation and timeout, idempotent starts,
run history separation, the safe answer cache (and its invalidation), the chat stream protocol, reconnection/resume and
event ordering. The browser itself is NOT driven by these tests."""
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ["AGENT_STATE_DIR"] = tempfile.mkdtemp(prefix="shared_exec_test_")

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.agents import answer_cache, answer_style, events, registry, runner  # noqa: E402
from app.agents import orchestrator  # noqa: E402
from app.agents.llm import RunCancelled, RunContext, stream_text  # noqa: E402
from app.agents.schemas import Claim, ClaimVerdict  # noqa: E402
from backend.tests.test_agent_events import GOOD, Retriever, llm as base_llm  # noqa: E402

CLAIM = GOOD["claims"][0]["text"]
BODY = f"## Short answer\n{CLAIM}. [E1]\n"
_REAL_RUN = orchestrator.run_multi_agent


def verdict(text=CLAIM, ids=("E1",)):
    c = Claim(text=text, evidence_ids=list(ids), quote="shall be punished with death or imprisonment for life")
    return ClaimVerdict(claim=c, claim_id="C1", supported=True, status="verified", evidence_ids=list(ids), coverage=1.0)


def llm_with_scribe(text=BODY):
    def f(agent, system, user):
        return text if agent == "scribe" else base_llm(agent, system, user)
    return f


def run(q, llm_fn=None, **kw):
    rid = "s" + __import__("uuid").uuid4().hex[:10]
    res = _REAL_RUN(q, retriever=Retriever(), llm_fn=llm_fn or llm_with_scribe(), run_id=rid, **kw)
    return rid, res, events.get_run(rid).events


class StyleTests(unittest.TestCase):
    def test_every_style_has_its_own_layout_and_notes_are_code_written(self):
        v = [verdict(), verdict("Section 103 also allows a fine of an amount decided by the court", ("E1",))]
        notes = ["Case-law statements come from retrieved judgment text."]
        heads = {}
        for st in answer_style.STYLES:
            out = answer_style.format_answer(v, notes, st)
            heads[st] = [l for l in out.splitlines() if l.startswith("## ")]
            self.assertIn("## Important", out)
            self.assertIn(notes[0], out)
            self.assertIn(answer_style.DISCLAIMER, out)
        self.assertEqual(heads["short"], ["## Short answer", "## Important"])
        self.assertEqual(heads["detailed"], ["## Short answer", "## Relevant law", "## Conclusion", "## Important"])
        self.assertEqual(heads["structured"], ["## Issue", "## Rule", "## Conclusion", "## Important"])
        v[1].claim.role = "application"                       # the default layout: Issue, Short answer, law, Application, Conclusion
        full = answer_style.format_answer(v + [verdict("Murder is defined in section 101", ("E1",))], notes, "detailed",
                                          question="Who does section 103 cover?")
        self.assertEqual([l for l in full.splitlines() if l.startswith("## ")],
                         ["## Issue", "## Short answer", "## Relevant law", "## Application", "## Conclusion", "## Important"])
        self.assertTrue(answer_style.format_answer(v, [], None).startswith("- "))      # legacy layout untouched
        self.assertIsNone(answer_style.normalize_style("bogus"))

    def test_scribe_draft_validation(self):
        v = [verdict()]
        ok = lambda t: answer_style.scribe_ok(t, v, [])[0]
        self.assertTrue(ok(BODY))
        self.assertFalse(ok(""))                                                       # empty
        self.assertFalse(ok(BODY.replace("[E1]", "[E9]")))                             # tag that is not verified
        self.assertFalse(ok(BODY.replace(" [E1]", "")))                                # citations dropped
        self.assertFalse(ok(BODY + "It is punishable with 7 years.\n"))                # invented number
        self.assertFalse(ok(BODY.replace("103", "104")))                               # changed section number
        self.assertFalse(ok(BODY + "## Important\n- trust me\n"))                      # model must not write the notes
        ok_s = lambda t, st: answer_style.scribe_ok(t, v, [], st)[0]
        self.assertTrue(ok_s(BODY, "short"))
        self.assertFalse(ok_s("## Short answer\n## Details\n" + CLAIM + ". [E1]\n", "short"))      # wrong layout, empty heading
        self.assertFalse(ok_s(BODY + "\n## Details\n" + CLAIM + ". [E1]\n", "detailed"))           # repeats the same sentence
        self.assertFalse(ok_s("Intro text\n" + BODY, "detailed"))                                  # text before the first heading
        self.assertFalse(ok_s(BODY, "structured"))                                                 # not the structured headings

    def test_history_listing_does_not_reparse_runs(self):
        for i in range(70):                                  # more run files than the in-memory cache keeps
            events.emit(f"hist{i:02d}", "supervisor", "run_started", "working", "q", question=f"history question {i}")
            events.emit(f"hist{i:02d}", "supervisor", "run_completed", "completed", "done", run_status="completed")
        events._runs.clear()
        events.list_runs(30)
        t0 = time.time()
        rows = events.list_runs(30)
        self.assertLess(time.time() - t0, 0.5)
        self.assertEqual(len(rows), 30)
        self.assertTrue(all(r["status"] == "completed" for r in rows if r["run_id"].startswith("hist")))


class ScribeFlowTests(unittest.TestCase):
    def test_tokens_stream_as_events_and_form_the_answer(self):
        rid, res, evs = run("What is the punishment for murder under section 103 BNS?", style="detailed", scribe=True)
        self.assertEqual(res["status"], "answered")
        toks = [e for e in evs if e["event_type"] == "answer_token"]
        self.assertGreaterEqual(len(toks), 1)
        text = "".join(e["data"]["text"] for e in toks)
        self.assertEqual(text.strip(), BODY.strip())
        off = 0
        for e in toks:                                                                 # contiguous offsets: nothing lost or doubled
            self.assertEqual(e["data"]["offset"], off)
            off += len(e["data"]["text"])
        self.assertTrue(res["answer"].startswith("## Short answer"))
        self.assertIn("## Important", res["answer"])
        self.assertTrue(res["scribe"]["used_model_text"])
        self.assertEqual([e["seq"] for e in evs], list(range(1, len(evs) + 1)))
        self.assertEqual(evs[-1]["event_type"], "run_completed")
        self.assertLess(next(i for i, e in enumerate(evs) if e["event_type"] == "answer_token"),
                        next(i for i, e in enumerate(evs) if e["event_type"] == "final_answer_generated"))

    def test_invalid_draft_is_discarded_and_replaced_by_the_verified_layout(self):
        rid, res, evs = run("What is the punishment for murder under section 103 BNS?", llm_fn=llm_with_scribe(BODY + "Up to 7 years.\n"),
                            style="detailed", scribe=True)
        self.assertTrue(any(e["event_type"] == "answer_reset" for e in evs))
        self.assertFalse(res["scribe"]["used_model_text"])
        self.assertNotIn("7 years", res["answer"])
        self.assertIn("## Short answer", res["answer"])
        self.assertIn(CLAIM.rstrip("."), res["answer"])

    def test_style_travels_to_the_answer_and_legacy_is_unchanged(self):
        _, short, _ = run("What is the punishment for murder under section 103 BNS?", style="short")
        _, struct, _ = run("What is the punishment for murder under section 103 BNS?", style="structured")
        _, legacy, evs = run("What is the punishment for murder under section 103 BNS?")
        self.assertNotIn("## Details", short["answer"])
        self.assertIn("## Provision", struct["answer"])          # a punishment question gets a provision-shaped structure, not Issue/Rule/Conclusion
        self.assertTrue(legacy["answer"].lstrip().startswith("- "))
        self.assertEqual([e["status"] for e in evs if e["agent_id"] == "scribe"][-1], "skipped")

    def test_simple_style_uses_the_explainer(self):
        _, res, evs = run("What is the punishment for murder under section 103 BNS?", style="simple", scribe=True)
        self.assertTrue(res["simple_explanation"].get("english"))
        self.assertTrue([e for e in evs if e["agent_id"] == "explainer" and e["event_type"] == "completed"])

    def test_stream_text_cancels_between_tokens(self):
        rid = "c" + __import__("uuid").uuid4().hex[:8]
        events.start_run(rid, "q")
        ctx = RunContext(run_id=rid, llm_fn=lambda *a: " ".join(f"w{i}" for i in range(200)))
        seen = []
        orig = ctx.emit
        def spy(agent, et, st, task="", **kw):
            seen.append(et)
            if et == "answer_token":
                events.request_cancel(rid)
            orig(agent, et, st, task, **kw)
        ctx.emit = spy
        with self.assertRaises(RunCancelled):
            stream_text(ctx, "scribe", "s", "u")
        self.assertEqual(seen.count("answer_token"), 1)                                # stopped right after the first chunk


class CancelAndRunnerTests(unittest.TestCase):
    def setUp(self):
        orchestrator.run_multi_agent = _REAL_RUN

    def tearDown(self):
        orchestrator.run_multi_agent = _REAL_RUN

    def test_cancel_ends_the_run_as_cancelled(self):
        rid = "k" + __import__("uuid").uuid4().hex[:8]
        def f(agent, system, user):
            if agent == "legal_analysis":
                events.request_cancel(rid)                                            # the user presses cancel mid-run
            return base_llm(agent, system, user)
        res = _REAL_RUN("What is the punishment for murder under section 103 BNS?", retriever=Retriever(), llm_fn=f, run_id=rid)
        run_ = events.get_run(rid)
        self.assertEqual(res["status"], "cancelled")
        self.assertEqual(run_.status, "cancelled")
        self.assertEqual(run_.events[-1]["event_type"], "run_cancelled")
        self.assertTrue(run_.finished)
        self.assertFalse([e for e in run_.events if e["agent_id"] == "citation_checker" and e["event_type"] == "started"])

    def test_timeout_cancels_a_slow_run(self):
        old = runner.RUN_TIMEOUT_S
        runner.RUN_TIMEOUT_S = 0.3
        def slow(q, **kw):
            return _REAL_RUN(q, retriever=Retriever(), llm_fn=lambda a, s, u: (time.sleep(0.8), base_llm(a, s, u))[1], **kw)
        orchestrator.run_multi_agent = slow
        try:
            rid = runner.submit("What is the punishment for murder under section 103 BNS? timeout", kind="test")
            for _ in range(100):
                if events.get_run(rid).finished:
                    break
                time.sleep(0.1)
            self.assertEqual(events.get_run(rid).status, "cancelled")
        finally:
            runner.RUN_TIMEOUT_S = old

    def test_retries_and_double_submits_do_not_start_a_second_run(self):
        started = []
        def fake(q, **kw):
            started.append(kw["run_id"])
            time.sleep(0.5)
            events.emit(kw["run_id"], "supervisor", "run_completed", "completed", "done", run_status="completed")
            return {"status": "answered", "answer": "x", "citations": []}
        orchestrator.run_multi_agent = fake
        a, ca = runner.submit_ex("same question dedupe", owner="u1", request_id="req-1")
        b, cb = runner.submit_ex("same question dedupe", owner="u1", request_id="req-1")          # POST retried
        c, cc = runner.submit_ex("  Same QUESTION dedupe ", owner="u1")                           # double click
        d, cd = runner.submit_ex("same question dedupe", owner="u2")                              # another user: own run
        time.sleep(1.0)
        self.assertEqual((a, ca), (b, False) if False else (a, True))
        self.assertEqual((b, cb), (a, False))
        self.assertEqual((c, cc), (a, False))
        self.assertTrue(cd and d != a)
        self.assertEqual(sorted(started), sorted([a, d]))
        e, ce = runner.submit_ex("same question dedupe", owner="u1")                              # finished: a new ask is a new run
        time.sleep(0.7)
        self.assertTrue(ce and e != a)

    def test_benchmark_runs_are_kept_out_of_the_production_history(self):
        def fake(q, **kw):
            events.emit(kw["run_id"], "supervisor", "run_started", "working", "go", question=q, run_kind=kw["kind"])
            events.emit(kw["run_id"], "supervisor", "run_completed", "completed", "done", run_status="completed")
            return {"status": "answered", "answer": "x", "citations": []}
        orchestrator.run_multi_agent = fake
        prod = runner.submit("history separation production question")
        bench = runner.submit("history separation benchmark question", kind="benchmark")
        time.sleep(0.6)
        ids = lambda **kw: {r["run_id"] for r in events.list_runs(100, **kw)}
        self.assertIn(prod, ids())
        self.assertNotIn(bench, ids())
        self.assertIn(bench, ids(kind="benchmark"))
        self.assertTrue({prod, bench} <= ids(kind=None))
        # the kind survives a restart: it is rebuilt from the run's jsonl file
        events._runs.pop(bench, None)
        self.assertEqual(events.get_run(bench).kind, "benchmark")

    def test_a_remote_browser_lists_only_the_runs_it_started(self):
        """Through a tunnel the caller is not localhost: the 3D room still needs its own runs to follow them live."""
        from app.api.agents_routes import router
        def fake(q, **kw):
            events.emit(kw["run_id"], "supervisor", "run_started", "working", "go", question=q, run_kind=kw["kind"],
                        owner=kw["owner"] or None)
            events.emit(kw["run_id"], "supervisor", "run_completed", "completed", "done", run_status="completed")
            return {"status": "answered", "answer": "x", "citations": []}
        orchestrator.run_multi_agent = fake
        app = FastAPI()
        app.include_router(router)
        remote = TestClient(app, client=("203.0.113.9", 50000))
        mine = remote.post("/api/agents/runs", json={"query": "remote browser own question", "client_id": "browser-a"}).json()["run_id"]
        theirs = runner.submit("somebody else's question", owner=events.owner_key("browser-b"))
        anon = runner.submit("a question with no owner")
        time.sleep(0.6)
        ids = lambda headers: {r["run_id"] for r in remote.get("/api/agents/runs?kind=all", headers=headers).json()}
        self.assertEqual(ids({"X-Client-Id": "browser-a"}), {mine})
        self.assertEqual(remote.get("/api/agents/runs").status_code, 403)                     # no id: still refused
        self.assertEqual(ids({"X-Client-Id": "never-asked"}), set())
        self.assertEqual(remote.post(f"/api/agents/runs/{mine}/cancel").status_code, 403)     # admin actions stay closed
        self.assertTrue({mine, theirs, anon} <= {r["run_id"] for r in TestClient(app).get("/api/agents/runs?limit=100").json()})
        # after a restart the owner is read back from the run's file
        events._runs.pop(mine, None)
        self.assertEqual(ids({"X-Client-Id": "browser-a"}), {mine})


class CacheTests(unittest.TestCase):
    def setUp(self):
        answer_cache.clear()
        for k in answer_cache.stats:
            answer_cache.stats[k] = 0

    def payload(self, **kw):
        return {"answer": "a", "citations": [{"id": "E1"}], "run_status": "answered", **kw}

    def test_hit_requires_same_question_style_and_state(self):
        self.assertIsNone(answer_cache.lookup("cache q one", "detailed"))
        self.assertTrue(answer_cache.store("cache q one", "detailed", "r1", self.payload()))
        self.assertEqual(answer_cache.lookup("  Cache Q ONE ", "detailed")["run_id"], "r1")
        self.assertIsNone(answer_cache.lookup("cache q one", "short"))                          # another style
        self.assertEqual((answer_cache.stats["hits"], answer_cache.stats["misses"]), (1, 2))

    def test_not_cached_unless_a_verified_answer(self):
        self.assertFalse(answer_cache.store("q", "detailed", "r", self.payload(run_status="pending_human_review")))
        self.assertFalse(answer_cache.store("q", "detailed", "r", self.payload(run_status="declined")))
        self.assertFalse(answer_cache.store("q", "detailed", "r", self.payload(citations=[])))

    def test_config_or_corpus_change_invalidates(self):
        answer_cache.store("cache q two", "detailed", "r2", self.payload())
        self.assertIsNotNone(answer_cache.lookup("cache q two", "detailed"))
        cur = registry.get_agent("legal_analysis").system_prompt
        registry.update_agent("legal_analysis", {"system_prompt": cur + " Be careful."})
        try:
            self.assertIsNone(answer_cache.lookup("cache q two", "detailed"))
            self.assertEqual(answer_cache.stats["invalidated"], 1)
        finally:
            registry.update_agent("legal_analysis", {"system_prompt": cur})
        self.assertIsNotNone(answer_cache.lookup("cache q two", "detailed"))                   # back to the stored config
        before = answer_cache.corpus_fingerprint()
        import app.agents.answer_cache as ac
        orig = ac.corpus_fingerprint
        ac.corpus_fingerprint = lambda: before + "-reingested"
        try:
            self.assertIsNone(answer_cache.lookup("cache q two", "detailed"))
        finally:
            ac.corpus_fingerprint = orig


class ChatApiTests(unittest.TestCase):
    """The chat endpoint end to end, with the real orchestrator and fake model/retriever."""

    @classmethod
    def setUpClass(cls):
        from app.api import routes, agents_routes
        cls.routes = routes
        app = FastAPI()
        app.include_router(routes.router)
        app.include_router(agents_routes.router)
        cls.client = TestClient(app)
        routes._persist = lambda db, sid, q, payload, provider: sid or "sess-test"
        routes.SessionLocal = lambda: SimpleNamespace(close=lambda: None)
        routes.get_session_messages = lambda db, sid: []
        orchestrator.run_multi_agent = lambda q, **kw: _REAL_RUN(q, retriever=Retriever(), llm_fn=llm_with_scribe(), **kw)

    @classmethod
    def tearDownClass(cls):
        orchestrator.run_multi_agent = _REAL_RUN

    def setUp(self):
        answer_cache.clear()

    def ask(self, q, **kw):
        r = self.client.post("/api/ask/stream", json={"query": q, "style": "detailed", "session_id": "s1", **kw})
        self.assertEqual(r.status_code, 200)
        return [json.loads(l[6:]) for l in r.text.splitlines() if l.startswith("data: ")]

    def test_chat_uses_the_shared_run_and_streams_its_tokens(self):
        msgs = self.ask("What is the punishment for murder under section 103 BNS? chat api")
        run_id = msgs[0]["run_id"]
        self.assertEqual(msgs[0]["type"], "run")
        final = [m for m in msgs if m["type"] == "final"][0]
        self.assertEqual(final["run_id"], run_id)
        self.assertEqual(final["run_status"], "answered")
        tokens = "".join(m["text"] for m in msgs if m["type"] == "token")
        self.assertEqual(tokens.strip(), BODY.strip())                                         # streamed text IS the written body
        self.assertTrue(final["answer"].startswith(tokens.strip()))
        # the 3D room reads the SAME run: identical event sequence numbers
        snap = self.client.get(f"/api/agents/runs/{run_id}").json()
        chat_seqs = [m["seq"] for m in msgs if m["type"] in ("agent", "token")]
        self.assertEqual(sorted(chat_seqs), [e["seq"] for e in snap["events"]])
        self.assertEqual(snap["status"], "completed")
        self.assertEqual(sum(1 for r in events.list_runs(100) if r["question"].endswith("chat api")), 1)

    def test_resume_replays_only_what_was_missed_and_starts_nothing(self):
        msgs = self.ask("What is the punishment for murder under section 103 BNS? resume api")
        run_id = msgs[0]["run_id"]
        seqs = [m["seq"] for m in msgs if "seq" in m]
        cut = seqs[len(seqs) // 2]
        runs_before = len(events.list_runs(100))
        r = self.client.get(f"/api/ask/stream/{run_id}?after={cut}&style=detailed")
        again = [json.loads(l[6:]) for l in r.text.splitlines() if l.startswith("data: ")]
        self.assertEqual([m["seq"] for m in again if "seq" in m], [s for s in seqs if s > cut])    # no gaps, no repeats
        self.assertEqual([m for m in again if m["type"] == "final"][0]["run_id"], run_id)
        self.assertEqual(len(events.list_runs(100)), runs_before)                                  # no new execution
        self.assertEqual(self.client.get("/api/ask/stream/doesnotexist").status_code, 404)

    def test_repeat_question_is_cached_without_fake_agent_activity_until_config_changes(self):
        q = "What is the punishment for murder under section 103 BNS? cache api"
        first = self.ask(q)
        n = len(events.list_runs(100))
        second = self.ask(q)
        self.assertEqual([m["type"] for m in second], ["run", "final"])                           # no agent/token events
        self.assertTrue(second[0]["cached"] and second[1]["cached"])
        self.assertEqual(second[1]["cached_from_run"], first[0]["run_id"])
        self.assertEqual(len(events.list_runs(100)), n)
        cur = registry.get_agent("scribe").system_prompt
        registry.update_agent("scribe", {"system_prompt": cur + " Keep it brief."})
        try:
            third = self.ask(q)
            self.assertNotIn("cached", third[0])
            self.assertNotEqual(third[0]["run_id"], first[0]["run_id"])
        finally:
            registry.update_agent("scribe", {"system_prompt": cur})

    def test_event_stream_reconnect_gives_each_event_once_in_order(self):
        msgs = self.ask("What is the punishment for murder under section 103 BNS? sse api")
        run_id = msgs[0]["run_id"]
        def read(after):
            r = self.client.get(f"/api/agents/runs/{run_id}/events?after={after}")
            out, kind = [], ""
            for l in r.text.splitlines():
                if l.startswith("event: "):
                    kind = l[7:]
                elif l.startswith("data: ") and kind == "agent":
                    out.append(json.loads(l[6:])["seq"])
            return out, ("event: end" in r.text)
        full, ended = read(0)
        part, _ = read(full[10])
        self.assertTrue(ended)
        self.assertEqual(full, list(range(1, len(full) + 1)))
        self.assertEqual(part, full[11:])
        self.assertEqual(self.client.get(f"/api/agents/runs/{run_id}/events", headers={"Last-Event-ID": str(full[-3])}).text.count("event: agent"), 2)

    def test_cancel_endpoint(self):
        self.assertEqual(self.client.post("/api/agents/runs/nope/cancel").status_code, 404)
        self.assertGreaterEqual(self.client.get("/api/agents/cache/stats").json()["entries"], 0)


if __name__ == "__main__":
    unittest.main()
