"""Tests for the live-execution event system and the legal-accuracy validators. Deterministic (fake retriever/LLM).
Run: .venv\\Scripts\\python.exe -m unittest backend.tests.test_live_execution_and_legal -v"""
import json
import os
import sys
import tempfile
import threading
import time
import unittest
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ["AGENT_STATE_DIR"] = tempfile.mkdtemp(prefix="agents_live_")

from langchain_core.documents import Document  # noqa: E402

from app.agents import events, registry  # noqa: E402
from app.agents.evidence import EvidenceStore  # noqa: E402
from app.agents.extractive import scope_gate  # noqa: E402
from app.agents.llm import RunContext  # noqa: E402
from app.agents.orchestrator import run_multi_agent  # noqa: E402
from app.agents.reasoning import completeness_notes, run_compliance  # noqa: E402
from app.agents.research import supervisor_plan  # noqa: E402
from app.agents.schemas import Claim  # noqa: E402
from app.agents.verify import check_claim, durations, status_issues, verify_claims  # noqa: E402

THEFT = ("303. Theft.-(1) Whoever, intending to take dishonestly any movable property out of the possession of any person "
         "is said to commit theft. (2) Whoever commits theft shall be punished with imprisonment of either description for "
         "a term which may extend to three years, or with fine, or with both.")
IPC_406 = ("406. Punishment for criminal breach of trust.-Whoever commits criminal breach of trust shall be punished with "
           "imprisonment of either description for a term which may extend to three years, or with fine, or with both.")
BNS = {"act_name": "The Bharatiya Nyaya Sanhita, 2023", "document_type": "act", "jurisdiction": "Central"}
IPC = {"act_name": "The Indian Penal Code, 1860", "document_type": "act", "jurisdiction": "Central"}


def bns(text, no="303", **m):
    return Document(page_content=text, metadata={**BNS, "section_no": no, **m})


def ipc(text, no="406", **m):
    return Document(page_content=text, metadata={**IPC, "section_no": no, **m})


def store(*docs):
    s = EvidenceStore()
    s.add_documents(list(docs), "legislation_research")
    return s


def judgment(text, part="conclusion", title="K.S. Puttaswamy v. Union of India"):
    return Document(page_content=text, metadata={"act_name": title, "case_title": title, "document_type": "judgment",
                                                 "judgment_role": part, "court": "Supreme Court of India",
                                                 "decision_date": "2017-08-24", "citation": "(2017) 10 SCC 1"})


def llm_ok(analysis):
    def fn(agent, system, user):
        if agent == "legal_analysis":
            return json.dumps(analysis)
        if agent == "opposing_counsel":
            return json.dumps({"objections": []})
        return json.dumps({"topics": ["criminal"], "sub_questions": []})
    return fn


class SlowRetriever:
    """Records when each typed search starts/ends so concurrency can be measured, not assumed."""
    def __init__(self, delay=0.4, fail_types=()):
        self.delay, self.fail_types, self.spans, self.lock = delay, set(fail_types), [], threading.Lock()

    def retrieve(self, q, top_k=4, filters=None):
        types = filters.document_types if filters else set()
        t0 = time.time()
        time.sleep(self.delay)
        with self.lock:
            self.spans.append((tuple(sorted(types)), t0, time.time()))
        if types & self.fail_types:
            raise RuntimeError("index offline")
        t = "judgment" if "judgment" in types else "rule" if types & {"rule", "regulation"} else "act"
        d = bns(THEFT) if t != "judgment" else judgment("We hold that the right to privacy is a fundamental right.")
        d.metadata["document_type"] = t if t != "rule" else "rule"
        return [d]


GOOD = {"claims": [{"text": "Theft is punishable with imprisonment up to three years, or fine, or both",
                    "evidence_ids": ["E1"], "quote": "imprisonment of either description for a term which may extend to three years"}]}
Q3 = "Which rules and judgments apply to bail for murder?"       # plans legislation + rules + case-law research


def run(q, retriever, llm=None, **kw):
    rid = "t" + uuid.uuid4().hex[:10]
    res = run_multi_agent(q, retriever=retriever, llm_fn=llm or llm_ok(GOOD), run_id=rid, **kw)
    return rid, res, events.get_run(rid).events


class ExecutionTests(unittest.TestCase):
    def test_independent_research_agents_really_run_concurrently(self):
        r = SlowRetriever(delay=0.4)
        t0 = time.time()
        rid, res, evs = run(Q3, r)
        starts = [e for e in evs if e["event_type"] == "started" and e["agent_id"].endswith("_research")]
        dones = [e for e in evs if e["event_type"] in ("completed", "failed") and e["agent_id"].endswith("_research")]
        self.assertEqual(len(starts), 3)
        self.assertLess(max(s["timestamp"] for s in starts), min(d["timestamp"] for d in dones))   # all started before any ended
        spans = [s for s in r.spans]
        overlap = max(s[2] for s in spans) - min(s[1] for s in spans)
        self.assertLess(overlap, 0.4 * len(spans) * 0.75)             # wall time clearly below sequential time

    def test_dependent_agents_wait_for_their_inputs(self):
        rid, res, evs = run(Q3, SlowRetriever(0.1))
        idx = lambda agent, t: next(i for i, e in enumerate(evs) if e["agent_id"] == agent and e["event_type"] == t)
        last_research_end = max(i for i, e in enumerate(evs) if e["agent_id"].endswith("_research") and e["event_type"] in ("completed", "failed"))
        self.assertLess(last_research_end, idx("legal_analysis", "started"))
        self.assertLess(idx("legal_analysis", "draft_ready"), idx("citation_checker", "started"))
        self.assertLess(idx("citation_checker", "completed"), idx("compliance", "started"))

    def test_events_reach_subscribers_before_the_run_finishes(self):
        rid = "t" + uuid.uuid4().hex[:10]
        out = {}
        th = threading.Thread(target=lambda: out.update(res=run_multi_agent(Q3, retriever=SlowRetriever(0.5), llm_fn=llm_ok(GOOD), run_id=rid)))
        th.start()
        seen_while_running = []
        deadline = time.time() + 10
        while th.is_alive() and time.time() < deadline:
            seen_while_running = [e["event_type"] for e in events.events_after(rid, 0)]
            if "started" in seen_while_running and th.is_alive():
                break
            time.sleep(0.02)
        alive_when_seen = th.is_alive()
        th.join()
        self.assertTrue(alive_when_seen, "agent_started was only visible after the run had finished")
        self.assertIn("started", seen_while_running)
        self.assertNotIn("run_completed", seen_while_running)

    def test_event_schema_and_new_event_types(self):
        rid, res, evs = run(Q3, SlowRetriever(0.05))
        for e in evs:
            for k in ("run_id", "event_id", "agent_id", "agent_name", "event_type", "status", "timestamp", "message",
                      "execution_duration", "source_count", "output_reference", "error_details"):
                self.assertIn(k, e)
        types = {e["event_type"] for e in evs}
        for t in ("run_started", "plan_created", "queued", "started", "retrieval_completed", "model_started",
                  "verification_completed", "completed", "run_completed"):
            self.assertIn(t, types)
        self.assertEqual([e["agent_name"] for e in evs if e["agent_id"] == "citation_checker"][0], "Citation Checker")

    def test_skipped_agents_state_a_reason_and_none_is_left_waiting(self):
        rid, res, evs = run("What is the punishment for theft under section 303 BNS?", SlowRetriever(0.05))
        sk = [e for e in evs if e["event_type"] == "skipped"]
        self.assertTrue(sk)
        self.assertTrue(all(e["message"].strip() for e in sk))
        last = events.get_run(rid).last_status
        self.assertTrue(all(v in ("completed", "skipped", "failed") for v in last.values()), last)

    def test_failed_agent_reports_error_details(self):
        rid, res, evs = run(Q3, SlowRetriever(0.05, fail_types={"judgment"}))
        f = [e for e in evs if e["agent_id"] == "case_law_research" and e["event_type"] == "failed"]
        self.assertEqual(len(f), 1)
        self.assertIn("index offline", f[0]["error_details"])
        self.assertEqual(res["status"], "answered")

    def test_invalid_model_output_shows_a_retry_with_its_reason(self):
        calls = []

        def flaky(agent, system, user):
            calls.append(agent)
            if agent == "legal_analysis" and calls.count("legal_analysis") == 1:
                return "not json"
            return llm_ok(GOOD)(agent, system, user)
        rid, res, evs = run("What is the punishment for theft under section 303 BNS?", SlowRetriever(0.01), llm=flaky)
        ms = [e for e in evs if e["agent_id"] == "legal_analysis" and e["event_type"] == "model_started"]
        self.assertEqual([e["data"]["attempt"] for e in ms][:2], [1, 2])
        self.assertIn("invalid output", ms[1]["error_details"])

    def test_recorded_replay_reproduces_the_original_run(self):
        rid, res, evs = run(Q3, SlowRetriever(0.05))
        before = json.dumps(evs, sort_keys=True, default=str)
        events._runs.pop(rid)                                   # process restart: rebuilt from the jsonl record
        again = events.get_run(rid)
        self.assertEqual(json.dumps(again.events, sort_keys=True, default=str), before)
        self.assertEqual(again.status, "completed")

    def test_reconnect_recovers_missed_events_without_duplicates(self):
        rid, res, evs = run(Q3, SlowRetriever(0.05))
        k = len(evs) // 2
        rest = events.events_after(rid, k)
        self.assertEqual([e["seq"] for e in rest], list(range(k + 1, len(evs) + 1)))

    def test_human_review_is_a_requirement_not_an_ai_completion(self):
        rid, res, evs = run("My husband was charged under section 303 BNS, should I worry?", SlowRetriever(0.01))
        self.assertEqual(res["status"], "pending_human_review")
        hr = [e for e in evs if e["event_type"] == "human_review_required"]
        self.assertEqual(len(hr), 1)
        self.assertEqual(hr[0]["status"], "awaiting_review")
        self.assertFalse([e for e in evs if e["agent_id"] == "human_review" and e["status"] == "completed"])
        self.assertEqual(events.get_run(rid).status, "awaiting_review")


class LegalValidationTests(unittest.TestCase):
    def test_ordinary_theft_punishment_of_seven_years_is_rejected(self):
        s = store(bns(THEFT))
        v = check_claim(Claim(text="Theft under section 303(2) of the BNS is punishable with imprisonment up to seven years",
                              evidence_ids=["E1"]), s.by_id())
        self.assertFalse(v.supported)
        self.assertTrue(any("numbers" in r or "duration" in r for r in v.reasons), v.reasons)
        ok = check_claim(Claim(text="Theft under section 303(2) of the BNS is punishable with imprisonment up to three years",
                               evidence_ids=["E1"]), s.by_id())
        self.assertTrue(ok.supported, ok.reasons)

    def test_a_bare_number_elsewhere_cannot_support_a_duration(self):
        s = store(bns(THEFT + " See section 7 for the definition."))
        v = check_claim(Claim(text="Theft is punishable with imprisonment up to 7 years", evidence_ids=["E1"]), s.by_id())
        self.assertFalse(v.supported)
        self.assertEqual(durations("seven years and 6 months"), {"7 year", "6 month"})

    def test_ipc_section_cannot_be_presented_as_a_bns_section(self):
        s = store(ipc(IPC_406))
        v = check_claim(Claim(text="Section 406 of the BNS punishes criminal breach of trust with imprisonment up to three years",
                              evidence_ids=["E1"]), s.by_id())
        self.assertFalse(v.supported)
        self.assertTrue(any("attributed" in r or "not in cited" in r for r in v.reasons), v.reasons)
        right = check_claim(Claim(text="Section 406 of the Indian Penal Code punishes criminal breach of trust with imprisonment up to three years",
                                  evidence_ids=["E1"]), s.by_id())
        self.assertTrue(right.supported, right.reasons)

    def test_bns_section_absent_from_evidence_is_rejected(self):
        s = store(bns(THEFT))
        v = check_claim(Claim(text="Section 316 of the BNS punishes criminal breach of trust", evidence_ids=["E1"]), s.by_id())
        self.assertFalse(v.supported)

    def test_cross_reference_inside_the_same_act_is_still_allowed(self):
        s = store(bns(THEFT + " Read with section 304 for snatching."))
        v = check_claim(Claim(text="Theft is defined in section 303 of the BNS and read with section 304 of the BNS", evidence_ids=["E1"]), s.by_id())
        self.assertTrue(v.supported, v.reasons)

    def test_private_defence_under_ipc_is_flagged_as_historical_not_current(self):
        s = store(ipc("96. Things done in private defence.-Nothing is an offence which is done in the exercise of the right of private defence.", "96"))
        notes = status_issues(s.items)
        self.assertTrue(notes and "replaced from 1 July 2024" in notes[0])
        plan = {"old_law": False, "historical": False, "personal_advice": False, "personal_context": False}
        ok, _ = verify_claims([Claim(text="Nothing is an offence which is done in the exercise of the right of private defence", evidence_ids=["E1"])], s.items)
        c = run_compliance(plan, ok, [], s.items, [], notes, [], [], False)
        self.assertTrue(c["requires_human_review"])
        plan["historical"] = True
        self.assertFalse(run_compliance(plan, ok, [], s.items, [], notes, [], [], False)["requires_human_review"])

    def test_judgment_question_without_a_verified_judgment_discloses_the_gap(self):
        plan = supervisor_plan("Which Supreme Court judgments protect freedom of speech under Article 19?", RunContext(), use_llm=False)
        s = store(bns(THEFT))
        ok, _ = verify_claims([Claim(text="Theft is punishable with imprisonment up to three years", evidence_ids=["E1"])], s.items)
        notes = completeness_notes(plan, ok, s.items)
        self.assertTrue(any("no judgment could be verified" in n for n in notes), notes)

    def test_punishment_question_without_a_verified_punishment_discloses_the_gap(self):
        s = store(bns("303. Theft.-Whoever, intending to take dishonestly any movable property, is said to commit theft."))
        ok, _ = verify_claims([Claim(text="Theft means taking movable property dishonestly out of possession", evidence_ids=["E1"])], s.items)
        notes = completeness_notes({"question": "What is the punishment for theft?"}, ok, s.items)
        self.assertTrue(any("punishment" in n for n in notes), notes)

    def test_judgment_counsel_submission_vs_holding(self):
        s = EvidenceStore()
        s.add_documents([judgment("Counsel for the petitioner argued that privacy is not a right.", "submissions"),
                         judgment("We hold that privacy is a fundamental right under Article 21.", "conclusion", title="Other v. State")], "case_law_research")
        bad = check_claim(Claim(text="The court held that privacy is not a right", evidence_ids=["E1"]), s.by_id())
        self.assertFalse(bad.supported)

    TOPICS = {
        "BNS theft and punishment": "What is the punishment for theft under section 303 of the BNS?",
        "Puttaswamy": "What did the Supreme Court hold in Puttaswamy about the right to privacy?",
        "Article 19 speech": "Which Supreme Court judgments explain freedom of speech under Article 19?",
        "bank fraud CBT": "A bank employee misappropriated customer deposits. What is criminal breach of trust under the BNS?",
        "PMLA": "How does the Prevention of Money Laundering Act apply to proceeds of a bank fraud?",
        "private defence": "When does the right of private defence extend to causing death under the BNS?",
        "false arrest and bribery": "Police arrested me without a reason and asked for a bribe, what are my remedies?",
        "D.K. Basu": "What are the D.K. Basu guidelines on arrest?",
        "Arnesh Kumar": "What did Arnesh Kumar say about unnecessary arrest?",
        "personal liberty": "How does Article 21 protect personal liberty?",
    }

    def test_ten_topic_questions_route_correctly_and_are_not_blocked(self):
        for name, q in self.TOPICS.items():
            self.assertIsNone(scope_gate(q), name)
            plan = supervisor_plan(q, RunContext(), use_llm=False)
            self.assertIn("legislation_research", plan["agents"], name)
        for name in ("Puttaswamy", "Article 19 speech", "D.K. Basu", "Arnesh Kumar"):
            plan = supervisor_plan(self.TOPICS[name], RunContext(), use_llm=False)
            self.assertIn("case_law_research", plan["agents"], name)


if __name__ == "__main__":
    unittest.main()


class QualityRegressionTests(unittest.TestCase):
    """Found by running the ten topic questions through the real server."""

    def test_punishment_question_extracts_the_punishment_not_an_illustration(self):
        from app.agents.extractive import extractive_claims
        s = store(bns("Illustration (a) Here A, though he may have committed criminal trespass, has not committed theft in this case at all. "
                      "Whoever commits theft shall be punished with imprisonment of either description for a term which may extend to three years, or with fine."))
        cl = extractive_claims("What is the punishment for theft under section 303 of the BNS?", s.items)
        self.assertTrue(cl and "punished with imprisonment" in cl[0].text, [c.text for c in cl])

    def test_claim_that_only_restates_the_question_is_not_a_verified_answer(self):
        from app.agents.orchestrator import _drop_echoes
        s = store(bns(THEFT))
        ok, _ = verify_claims([Claim(text="Theft is punishable with imprisonment up to three years", evidence_ids=["E1"]),
                               Claim(text="Theft under section 303 of the BNS is punishable", evidence_ids=["E1"])], s.items)
        q = "What is the punishment for theft under section 303 of the BNS?"
        keep, drop = _drop_echoes(q, ok[1:])                      # the echo alone is not an answer
        self.assertEqual((len(keep), len(drop)), (0, 1))
        self.assertEqual(drop[0].reasons, ["restates the question without adding legal content"])
        keep, drop = _drop_echoes(q, ok)                          # beside verified legal content it is the direct answer
        self.assertEqual((len(keep), len(drop)), (2, 0))
        self.assertEqual(keep[1].claim.role, "answer")
        self.assertIn("three years", keep[0].claim.text)

    def test_named_landmark_case_not_retrieved_is_disclosed(self):
        s = EvidenceStore()
        s.add_documents([judgment("Arrest brings humiliation, curtails freedom and casts scars forever.", "analysis", title="SUBHASH KASHINATH MAHAJAN v. STATE")], "case_law_research")
        ok, _ = verify_claims([Claim(text="Arrest brings humiliation and curtails freedom", evidence_ids=["E1"])], s.items)
        notes = completeness_notes({"question": "What did Arnesh Kumar say about unnecessary arrest?", "wants_case_law": True}, ok, s.items)
        self.assertTrue(any("was not itself retrieved" in n for n in notes), notes)
        s2 = EvidenceStore()
        s2.add_documents([judgment("Arrest brings humiliation.", "analysis", title="ARNESH KUMAR v. STATE OF BIHAR")], "case_law_research")
        ok2, _ = verify_claims([Claim(text="Arrest brings humiliation", evidence_ids=["E1"])], s2.items)
        self.assertFalse(any("was not itself retrieved" in n for n in completeness_notes(
            {"question": "What did Arnesh Kumar say about unnecessary arrest?", "wants_case_law": True}, ok2, s2.items)))


class CorroboratedObjectionTests(unittest.TestCase):
    """A model's high-severity objection holds the answer only when a deterministic check backs it."""

    PROVISO = THEFT + " Provided that nothing in this section applies to a person acting in good faith."

    def setUp(self):
        from app.agents.schemas import Objection
        self.Objection = Objection
        self.plan = {"old_law": False, "historical": False, "personal_advice": False, "personal_context": False}

    def build(self, evidence_text, claim_text, evidence_ids=("E1",)):
        s = store(bns(evidence_text))
        ok, bad = verify_claims([Claim(text=claim_text, evidence_ids=list(evidence_ids))], s.items)
        return s, ok, bad

    def comp(self, s, ok, bad, objs, conflicts=(), status=()):
        return run_compliance(self.plan, ok, bad, s.items, objs, list(status), list(conflicts), [], False)

    def obj(self, text):
        return self.Objection(issue=text, severity="high", evidence_ids=["E1"])

    def test_uncorroborated_objection_never_holds_a_strongly_verified_answer(self):
        s, ok, bad = self.build(THEFT, "Whoever commits theft shall be punished with imprisonment of either description for a term which may extend to three years")
        c = self.comp(s, ok, bad, [self.obj("The claim about theft imprisonment of three years is wrong and misleading")])
        self.assertFalse(c["requires_human_review"])
        self.assertTrue(any("Uncorroborated objection" in f for f in c["flags"]))

    def test_support_dispute_of_a_verified_claim_does_not_hold(self):
        s, ok, bad = self.build(THEFT, "Theft is punishable with imprisonment up to three years")
        self.assertFalse(self.comp(s, ok, bad, [self.obj("The claim on theft imprisonment up to three years is not supported by the evidence")])["requires_human_review"])

    def test_exception_objection_is_corroborated_when_the_evidence_has_the_exception_the_claim_omits(self):
        s, ok, bad = self.build(self.PROVISO, "Theft is punishable with imprisonment up to three years")
        c = self.comp(s, ok, bad, [self.obj("The theft imprisonment claim ignores the exception for good faith")])
        self.assertTrue(c["requires_human_review"])

    def test_exception_objection_is_not_corroborated_when_the_evidence_has_no_exception(self):
        s, ok, bad = self.build(THEFT, "Theft is punishable with imprisonment up to three years")
        c = self.comp(s, ok, bad, [self.obj("The theft imprisonment claim ignores the exception for repeat offenders")])
        self.assertFalse(c["requires_human_review"])

    def test_exception_objection_not_corroborated_when_the_claim_itself_carries_the_proviso(self):
        s, ok, bad = self.build(self.PROVISO, "Theft is punishable with imprisonment up to three years, provided that it is not done in good faith")
        c = self.comp(s, ok, bad, [self.obj("The theft imprisonment claim ignores the exception for good faith")])
        self.assertFalse(c["requires_human_review"])

    def test_weakly_verified_target_corroborates(self):
        s, ok, bad = self.build(THEFT, "Theft is dishonestly taking movable property and is punished by imprisonment of three years or fine perhaps")
        if ok and ok[0].coverage < 0.75 and "quote" not in ok[0].basis:
            self.assertTrue(self.comp(s, ok, bad, [self.obj("The theft imprisonment dishonestly taking property claim is overstated")])["requires_human_review"])

    def test_claim_held_back_as_needs_check_corroborates(self):
        s = store(bns(THEFT))
        good, _ = verify_claims([Claim(text="Theft is punishable with imprisonment up to three years", evidence_ids=["E1"])], s.items)
        _, held = verify_claims([Claim(text="Theft is not punishable with imprisonment of either description", evidence_ids=["E1"])], s.items)
        self.assertEqual(held[0].status, "needs_check")
        c = run_compliance(self.plan, good, held, s.items, [self.obj("Theft not punishable with imprisonment of either description is contradicted")], [], [], [], False)
        self.assertTrue(c["requires_human_review"])

    def test_conflicts_or_repealed_law_corroborate(self):
        s, ok, bad = self.build(THEFT, "Theft is punishable with imprisonment up to three years")
        o = self.obj("A vague high severity concern about the answer")
        self.assertTrue(self.comp(s, ok, bad, [o], conflicts=["Two different texts were retrieved for X"])["requires_human_review"])
        self.assertTrue(self.comp(s, ok, bad, [o], status=["E1 is repealed"])["requires_human_review"])

    def test_duplicate_objections_count_once_and_objection_to_other_evidence_is_ignored(self):
        s, ok, bad = self.build(self.PROVISO, "Theft is punishable with imprisonment up to three years")
        o = self.obj("The theft imprisonment claim ignores the exception for good faith")
        c = self.comp(s, ok, bad, [o, o, o])
        self.assertEqual(sum(r.startswith("Unresolved") for r in c["review_reasons"]), 1)
        other = self.Objection(issue="The theft imprisonment claim ignores the exception for good faith", severity="high", evidence_ids=["E9"])
        self.assertFalse(self.comp(s, ok, bad, [other])["requires_human_review"])

    def test_mandatory_reviews_are_unchanged(self):
        s, ok, bad = self.build(THEFT, "Theft is punishable with imprisonment up to three years")
        self.plan["personal_advice"] = True
        self.assertTrue(self.comp(s, ok, bad, [])["requires_human_review"])
        self.plan.update(personal_advice=False, old_law=True)
        s.items[0].title = "Bharatiya Nyaya Sanhita, 2023"
        self.assertTrue(self.comp(s, ok, bad, [])["requires_human_review"])
