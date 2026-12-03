"""Run lifecycle: how a run ends (cancel, crash, completion, human review) and how a run written by another process is read.
No Ollama, corpus or network needed. Run from the repo root:
    backend\\.venv\\Scripts\\python.exe -m unittest backend.tests.test_run_lifecycle -v"""
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
import uuid
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("AGENT_STATE_DIR", tempfile.mkdtemp(prefix="run_lifecycle_test_"))

from langchain_core.documents import Document  # noqa: E402

from app.agents import events  # noqa: E402
from app.agents.llm import RunContext  # noqa: E402
from app.agents.orchestrator import run_multi_agent  # noqa: E402

MURDER = ("103. Punishment for murder.-(1) Whoever commits murder shall be punished with death or imprisonment "
          "for life, and shall also be liable to fine.")
META = {"act_name": "Bharatiya Nyaya Sanhita, 2023", "jurisdiction": "Central", "status": "in_force", "section_no": "103"}
GOOD = {"claims": [{"text": "Murder under Section 103 of the Bharatiya Nyaya Sanhita, 2023 is punishable with death "
                            "or imprisonment for life and fine", "evidence_ids": ["E1"],
                    "quote": "shall be punished with death or imprisonment for life, and shall also be liable to fine"}]}
Q = "What is section 103 BNS?"
Q_BROAD = "What is the punishment for murder under the rules and judgments on bail?"
Q_OLD_LAW = "What is the punishment for murder under the old IPC?"


def llm(agent, system, user):
    if agent == "legal_analysis":
        return json.dumps(GOOD)
    if agent == "opposing_counsel":
        return json.dumps({"objections": []})
    if agent == "explainer":
        return json.dumps({"explanation": "Murder is punished with death or life imprisonment. [E1]"})
    return json.dumps({"topics": ["criminal"], "sub_questions": []})


class Retriever:
    def retrieve(self, q, top_k=4, filters=None):
        types = filters.document_types if filters else set()
        t = "judgment" if "judgment" in types else "rule" if types & {"rule", "regulation"} else "act"
        return [Document(page_content=MURDER, metadata={**META, "document_type": t})]


def new_id():
    return "t" + uuid.uuid4().hex[:10]


def run(q, llm_fn=llm, rid=None, **kw):
    rid = rid or new_id()
    res = run_multi_agent(q, retriever=Retriever(), llm_fn=llm_fn, run_id=rid, **kw)
    return rid, res, events.get_run(rid).events


def last_statuses(evs):
    last = {}
    for e in evs:
        if e["event_type"] != "handoff":
            last[e["agent_id"]] = e["status"]
    return last


def handoffs_to(evs, agent):
    return [e for e in evs if e["event_type"] == "handoff" and e["data"].get("to") == agent]


def index_of(evs, agent, etype):
    return next(i for i, e in enumerate(evs) if e["agent_id"] == agent and e["event_type"] == etype)


class CloseOutTests(unittest.TestCase):
    """F-03: nobody is left `working` when a run is cancelled or crashes; a completed run is closed as before."""

    def test_cancel_closes_the_working_agent(self):
        rid = new_id()

        def cancelling(agent, system, user):
            if agent == "legal_analysis":
                events.request_cancel(rid)            # arrives while the analysis agent is working
            return llm(agent, system, user)

        _, res, evs = run(Q_BROAD, llm_fn=cancelling, rid=rid)
        self.assertEqual(res["status"], "cancelled")
        self.assertEqual(evs[-1]["event_type"], "run_cancelled")
        self.assertEqual(events.get_run(rid).status, "cancelled")
        last = last_statuses(evs)
        self.assertNotIn("working", last.values(), last)
        stopped = [e for e in evs if e["event_type"] == "interrupted"]
        self.assertEqual([e["agent_id"] for e in stopped], ["legal_analysis"])
        self.assertEqual(stopped[0]["status"], "failed")
        self.assertEqual(stopped[0]["data"], {"interrupted": True, "reason": "cancelled"})
        self.assertIn("cancelled", stopped[0]["message"])
        self.assertLess(evs.index(stopped[0]), len(evs) - 1)          # before the run's own closing event
        self.assertEqual(set(last), set(events.WORKFLOW_AGENTS))      # every agent was closed one way or another
        self.assertEqual([e["seq"] for e in evs], list(range(1, len(evs) + 1)))

    def test_crash_closes_the_working_agent(self):
        rid = new_id()
        with mock.patch("app.agents.orchestrator.run_analysis", side_effect=RuntimeError("boom")):
            with self.assertRaises(RuntimeError):
                run_multi_agent(Q_BROAD, retriever=Retriever(), llm_fn=llm, run_id=rid)
        evs = events.get_run(rid).events
        self.assertEqual(evs[-1]["event_type"], "run_failed")
        self.assertEqual(events.get_run(rid).status, "failed")
        last = last_statuses(evs)
        self.assertNotIn("working", last.values(), last)
        stopped = [e for e in evs if e["event_type"] == "interrupted"]
        self.assertEqual([(e["agent_id"], e["status"], e["data"]["reason"]) for e in stopped],
                         [("legal_analysis", "failed", "failed")])

    def test_close_out_closes_every_working_agent_but_leaves_the_supervisor_to_the_run_event(self):
        rid = new_id()
        events.start_run(rid, "q")
        events.emit(rid, "supervisor", "run_started", "working", "q", question="q")
        events.emit(rid, "legislation_research", "started", "working", "x")
        events.emit(rid, "opposing_counsel", "started", "working", "x")
        events.emit(rid, "compliance", "completed", "completed", "x")
        before = len(events.get_run(rid).events)
        events.close_out(rid, "failed", "Not reached: the run crashed")
        run_log = events.get_run(rid)
        self.assertEqual(run_log.last_status["supervisor"], "working")
        self.assertEqual(run_log.last_status["legislation_research"], "failed")
        self.assertEqual(run_log.last_status["opposing_counsel"], "failed")
        self.assertEqual(run_log.last_status["compliance"], "completed")
        self.assertEqual(run_log.last_status["scribe"], "skipped")
        new = run_log.events[before:]
        self.assertEqual(sorted(e["agent_id"] for e in new if e["event_type"] == "interrupted"),
                         ["legislation_research", "opposing_counsel"])

    def test_close_out_of_a_completed_run_never_interrupts(self):
        rid = new_id()
        events.start_run(rid, "q")
        events.emit(rid, "supervisor", "run_started", "working", "q", question="q")
        events.emit(rid, "legal_analysis", "started", "working", "x")
        for status in ("completed", "declined", "pending_human_review"):
            events.close_out(rid, status)
        run_log = events.get_run(rid)
        self.assertEqual(run_log.last_status["legal_analysis"], "working")       # unchanged behaviour
        self.assertFalse([e for e in run_log.events if e["event_type"] == "interrupted"])

    def test_completed_run_is_unchanged(self):
        rid, res, evs = run(Q_BROAD, explain=True)
        self.assertEqual(res["status"], "answered")
        self.assertEqual(evs[-1]["event_type"], "run_completed")
        self.assertFalse([e for e in evs if e["event_type"] == "interrupted"])
        last = last_statuses(evs)
        self.assertEqual(set(last), set(events.WORKFLOW_AGENTS))
        self.assertTrue(all(v in ("completed", "skipped") for v in last.values()), last)
        self.assertFalse([e for e in evs if e["status"] == "failed"])

    def test_run_started_names_its_writer(self):
        rid, res, evs = run(Q)
        self.assertEqual(evs[0]["event_type"], "run_started")
        self.assertEqual(evs[0]["data"]["pid"], os.getpid())


class PlanTimeStateTests(unittest.TestCase):
    """F-09, F-10, S-03: what the plan excludes is said when the plan is made; no handoff to an agent that will not run."""

    def test_no_handoff_to_a_skipped_explainer_and_it_is_skipped_right_after_planning(self):
        rid, res, evs = run(Q)
        self.assertEqual(res["status"], "answered")
        self.assertEqual(handoffs_to(evs, "explainer"), [])
        mine = [e for e in evs if e["agent_id"] == "explainer"]
        self.assertEqual([(e["event_type"], e["status"]) for e in mine], [("skipped", "skipped")])   # once, not twice
        self.assertEqual(mine[0]["message"], "No plain-language version was requested")
        self.assertEqual(evs.index(mine[0]), index_of(evs, "supervisor", "plan_created") + 1)
        self.assertLess(evs.index(mine[0]), index_of(evs, "legal_analysis", "started"))

    def test_handoff_to_the_explainer_when_it_runs(self):
        rid, res, evs = run(Q, explain=True)
        self.assertEqual(len(handoffs_to(evs, "explainer")), 1)
        self.assertLess(evs.index(handoffs_to(evs, "explainer")[0]), index_of(evs, "explainer", "started"))
        self.assertFalse([e for e in evs if e["agent_id"] == "explainer" and e["status"] == "skipped"])
        self.assertEqual(last_statuses(evs)["explainer"], "completed")

    def test_research_agents_outside_the_plan_are_skipped_before_research_starts(self):
        rid, res, evs = run(Q)
        skipped = [e for e in evs if e["agent_id"] == "rules_research" and e["event_type"] == "skipped"]
        self.assertEqual(len(skipped), 1)
        self.assertLess(evs.index(skipped[0]), index_of(evs, "legislation_research", "started"))

    def test_compliance_says_whether_a_human_is_needed(self):
        rid, res, evs = run(Q)
        done = [e for e in evs if e["agent_id"] == "compliance" and e["event_type"] == "completed"]
        self.assertIs(done[0]["data"]["requires_human_review"], False)
        rid, res, evs = run(Q_OLD_LAW, explain=True)
        self.assertEqual(res["status"], "pending_human_review")
        done = [e for e in evs if e["agent_id"] == "compliance" and e["event_type"] == "completed"]
        self.assertIs(done[0]["data"]["requires_human_review"], True)

    def test_held_run_without_a_plain_language_request_keeps_the_explainer_skipped(self):
        rid, res, evs = run(Q_OLD_LAW, explain=False)
        self.assertEqual(res["status"], "pending_human_review")
        self.assertEqual(events.get_run(rid).status, "awaiting_review")
        last = last_statuses(evs)
        self.assertEqual(last["explainer"], "skipped")
        self.assertNotIn("working", last.values(), last)
        self.assertNotIn("waiting", last.values(), last)

    def test_final_validation_event_does_not_reopen_the_citation_checker(self):
        with mock.patch("app.agents.orchestrator.check_answer_text", side_effect=lambda answer, verified: (answer, ["removed a tag"])):
            rid, res, evs = run(Q)
        final = [e for e in evs if e["event_type"] == "verification_completed" and e["data"].get("stage") == "final"]
        self.assertEqual(len(final), 1)
        self.assertEqual(final[0]["status"], "completed")
        self.assertEqual(last_statuses(evs)["citation_checker"], "completed")
        self.assertEqual(evs[-1]["event_type"], "run_completed")


class EmitFailureTests(unittest.TestCase):
    def test_a_lost_event_is_logged_and_the_run_goes_on(self):
        ctx = RunContext(run_id=new_id(), llm_fn=llm)
        with mock.patch("app.agents.events.emit", side_effect=OSError("disk full")):
            with self.assertLogs("app.agents.llm", level="ERROR") as logs:
                ctx.emit("supervisor", "plan_started", "working", "x")          # must not raise
        self.assertIn(ctx.run_id, logs.output[0])
        self.assertIn("plan_started", logs.output[0])


def line(rid, seq, agent, etype, status, **data):
    return json.dumps({"run_id": rid, "event_id": f"{rid}:{seq}", "seq": seq, "agent_id": agent, "agent_name": agent,
                       "event_type": etype, "status": status, "timestamp": round(time.time(), 3), "task_summary": etype,
                       "message": etype, "data": data}) + "\n"


def dead_pid():
    p = subprocess.Popen([sys.executable, "-c", "pass"])
    p.wait()
    return p.pid


class StoredRunTests(unittest.TestCase):
    """F-04: a run this process did not execute is followed in its file and not declared failed while it may still run."""

    def write(self, rid, text, mode="a"):
        with open(events._path(rid), mode, encoding="utf-8", newline="") as fh:
            fh.write(text)

    def started(self, rid, **data):
        return (line(rid, 1, "supervisor", "run_started", "working", question="What is section 103 BNS?", **data)
                + line(rid, 2, "legal_analysis", "started", "working"))

    def test_a_grown_file_is_read_again_up_to_its_real_end(self):
        rid = new_id()
        self.write(rid, self.started(rid, pid=os.getpid()), "w")
        first = events.get_run(rid)
        self.assertEqual((first.status, len(first.events), first.finished), ("running", 2, False))
        self.assertEqual(first.question, "What is section 103 BNS?")
        whole = line(rid, 3, "legal_analysis", "completed", "completed")
        partial = line(rid, 4, "supervisor", "run_completed", "completed", run_status="completed")
        self.write(rid, whole + partial[:25])                   # the other process is in the middle of writing a line
        again = events.get_run(rid)
        self.assertIs(again, first)                             # an open SSE stream keeps reading the same object
        self.assertEqual([e["seq"] for e in again.events], [1, 2, 3])
        self.assertEqual(again.status, "running")
        self.assertEqual([e["seq"] for e in events.events_after(rid, 2)], [3])
        self.write(rid, partial[25:])
        done = events.get_run(rid)
        self.assertEqual([e["seq"] for e in done.events], [1, 2, 3, 4])
        self.assertEqual((done.status, done.finished), ("completed", True))
        self.assertEqual(done.last_status["legal_analysis"], "completed")
        self.assertEqual(len(events.get_run(rid).events), 4)    # a further read adds nothing

    def test_a_fresh_unfinished_file_is_not_marked_failed(self):
        for data in ({}, {"pid": os.getpid()}):                 # an older file without a writer id, and a live writer
            rid = new_id()
            self.write(rid, self.started(rid, **data), "w")
            self.assertEqual(events.get_run(rid).status, "running")
            self.assertEqual(next(r for r in events.list_runs(100, None) if r["run_id"] == rid)["status"], "running")

    def test_a_quiet_file_fails_after_the_staleness_rule_and_the_file_is_not_touched(self):
        rid = new_id()
        self.write(rid, self.started(rid), "w")
        f = events._path(rid)
        self.assertEqual(next(r for r in events.list_runs(100, None) if r["run_id"] == rid)["status"], "running")
        self.assertEqual(events.get_run(rid).status, "running")
        raw = f.read_bytes()
        old = time.time() - 1801
        os.utime(f, (old, old))
        self.assertTrue(events.run_is_stale(f, f.stat().st_mtime))
        self.assertEqual(events.get_run(rid).status, "failed")
        self.assertTrue(events.get_run(rid).finished)
        self.assertEqual(next(r for r in events.list_runs(100, None) if r["run_id"] == rid)["status"], "failed")
        self.assertEqual(f.read_bytes(), raw)                   # no synthetic failure is written
        # it was alive after all: the verdict is withdrawn and the real end is read
        self.write(rid, line(rid, 3, "supervisor", "run_completed", "completed", run_status="completed"))
        self.assertEqual(events.get_run(rid).status, "completed")

    def test_cached_list_summary_turns_failed_when_the_file_goes_quiet(self):
        rid = new_id()
        self.write(rid, self.started(rid), "w")
        f = events._path(rid)
        self.assertEqual(events._file_summary(f)["status"], "running")
        old = time.time() - 1801
        os.utime(f, (old, old))
        st = f.stat()
        events._file_cache[str(f)] = (st.st_mtime, st.st_size, {**events._file_cache[str(f)][2]}, None)   # same file, cached
        self.assertEqual(events._file_summary(f)["status"], "failed")

    def test_a_run_whose_writer_is_gone_fails_at_once(self):
        rid = new_id()
        self.write(rid, self.started(rid, pid=dead_pid()), "w")
        f = events._path(rid)
        raw = f.read_bytes()
        self.assertEqual(events._file_summary(f)["status"], "failed")
        loaded = events.get_run(rid)
        self.assertEqual((loaded.status, loaded.finished), ("failed", True))
        self.assertEqual(loaded.last_status["legal_analysis"], "working")      # history is reported as it was written
        self.assertEqual(f.read_bytes(), raw)

    def test_a_held_run_from_a_file_stays_held(self):
        rid = new_id()
        self.write(rid, self.started(rid, pid=dead_pid())
                   + line(rid, 3, "supervisor", "run_awaiting_review", "awaiting_review", run_status="awaiting_review"), "w")
        old = time.time() - 7200
        os.utime(events._path(rid), (old, old))
        self.assertEqual(events.get_run(rid).status, "awaiting_review")

    def test_events_written_here_to_a_stored_run_are_not_read_twice(self):
        rid, res, evs = run(Q_OLD_LAW, explain=True)             # held for review
        n = len(evs)
        events._runs.pop(rid)                                    # as after a restart: the run now comes from its file
        loaded = events.get_run(rid)
        self.assertEqual((loaded.status, len(loaded.events)), ("awaiting_review", n))
        events.emit(rid, "compliance", "review_decided", "completed", "Human review decision: approved")
        events.emit(rid, "supervisor", "run_completed", "completed", "done", run_status="completed")
        after = events.get_run(rid)
        self.assertEqual([e["seq"] for e in after.events], list(range(1, n + 3)))
        self.assertEqual(after.status, "completed")
        self.assertEqual(len(events._path(rid).read_text(encoding="utf-8").splitlines()), n + 2)

    def test_a_run_of_this_process_is_never_reread_from_disk(self):
        rid, res, evs = run(Q)
        with mock.patch("app.agents.events._read_new", side_effect=AssertionError("read from disk")):
            self.assertEqual(len(events.get_run(rid).events), len(evs))

    def test_pid_probe(self):
        self.assertTrue(events._pid_alive(os.getpid()))
        self.assertFalse(events._pid_alive(dead_pid()))


if __name__ == "__main__":
    unittest.main()
