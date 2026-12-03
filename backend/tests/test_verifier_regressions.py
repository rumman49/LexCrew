"""Regression tests for the verifier / decision-path fixes. Deterministic: no Ollama, corpus or network.
Run: .venv\\Scripts\\python.exe -m unittest backend.tests.test_verifier_regressions -v"""
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ["AGENT_STATE_DIR"] = tempfile.mkdtemp(prefix="agents_regr_")

from langchain_core.documents import Document  # noqa: E402

from app.agents.evidence import EvidenceStore  # noqa: E402
from app.agents.extractive import extractive_claims, metadata_claims, scope_gate  # noqa: E402
from app.agents.llm import RunContext  # noqa: E402
from app.agents.orchestrator import run_multi_agent  # noqa: E402
from app.agents.reasoning import run_compliance  # noqa: E402
from app.agents.research import supervisor_plan  # noqa: E402
from app.agents.schemas import Claim, Objection  # noqa: E402
from app.agents.verify import check_claim, verify_claims  # noqa: E402

THEFT = ("303. Theft.-(1) Whoever, intending to take dishonestly any movable property out of the possession of any person "
         "without that person's consent, moves that property in order to such taking, is said to commit theft. "
         "(2) Whoever commits theft shall be punished with imprisonment of either description for a term which may extend "
         "to three years, or with fine, or with both.")
META = {"act_name": "Bharatiya Nyaya Sanhita, 2023", "document_type": "act", "jurisdiction": "Central", "section_no": "303"}


def store(*docs):
    s = EvidenceStore()
    s.add_documents(list(docs), "legislation_research")
    return s


def theft_doc(**m):
    return Document(page_content=THEFT, metadata={**META, **m})


def judgment(text, part, title="A v. B", **m):
    return Document(page_content=text, metadata={"act_name": title, "case_title": title, "document_type": "judgment",
                                                 "judgment_role": part, "court": "Supreme Court of India",
                                                 "decision_date": "2022-07-28", "citation": "2022 INSC 1", **m})


class Retr:
    def __init__(self, docs):
        self.docs = docs

    def retrieve(self, q, top_k=4, filters=None):
        return self.docs


def dead_llm(agent, system, user):
    raise ConnectionError("no model")


class VerifierTests(unittest.TestCase):
    def test_paraphrase_without_verbatim_quote_is_verified_and_audited(self):
        c = Claim(text="Theft is punishable with imprisonment up to three years, or fine, or both", evidence_ids=["E1"])
        v = check_claim(c, store(theft_doc()).by_id())
        self.assertEqual(v.status, "verified")
        self.assertEqual(v.basis, ["paraphrase"])
        self.assertGreaterEqual(v.coverage, 0.6)

    def test_number_word_equivalence(self):
        v = check_claim(Claim(text="Theft may be punished with imprisonment for 3 years", evidence_ids=["E1"]),
                        store(theft_doc()).by_id())
        self.assertTrue(v.supported, v.reasons)

    def test_unsupported_number_rejected(self):
        v = check_claim(Claim(text="Theft is punishable with imprisonment up to seven years", evidence_ids=["E1"]),
                        store(theft_doc()).by_id())
        self.assertEqual(v.status, "rejected")
        self.assertTrue(any("numbers" in r for r in v.reasons))

    def test_wrong_section_rejected(self):
        v = check_claim(Claim(text="Section 305 provides that theft is punishable with fine", evidence_ids=["E1"]),
                        store(theft_doc()).by_id())
        self.assertEqual(v.status, "rejected")

    def test_wrong_act_rejected(self):
        v = check_claim(Claim(text="Under the Indian Penal Code, 1860 theft is punishable with imprisonment",
                              evidence_ids=["E1"]), store(theft_doc()).by_id())
        self.assertEqual(v.status, "rejected")

    def test_unrelated_wording_rejected_not_approved(self):
        v = check_claim(Claim(text="Cheques dishonoured for insufficient funds attract compensation proceedings",
                              evidence_ids=["E1"]), store(theft_doc()).by_id())
        self.assertFalse(v.supported)
        self.assertEqual(v.status, "rejected")

    def test_negation_not_in_evidence_needs_check(self):
        v = check_claim(Claim(text="Theft is not punishable with imprisonment of either description", evidence_ids=["E1"]),
                        store(theft_doc()).by_id())
        self.assertEqual(v.status, "needs_check")
        self.assertFalse(v.supported)

    def test_support_pooled_across_chunks_of_same_provision(self):
        a = theft_doc(chunk_id="a")
        a.page_content = ("303. Theft.-(1) Whoever, intending to take dishonestly any movable property out of the "
                          "possession of any person is said to commit theft.")
        b = theft_doc(chunk_id="b", subsection="2")
        b.page_content = ("(2) Whoever commits theft shall be punished with imprisonment of either description for a "
                          "term which may extend to three years, or with fine.")
        from app.agents.evidence import from_document
        s = EvidenceStore()           # the store de-duplicates same-provision chunks, so build the two items directly
        s.items = [from_document(a, "E1", "legislation_research"), from_document(b, "E2", "legislation_research")]
        c = Claim(text="Theft is punished with imprisonment extending to three years or fine", evidence_ids=["E1"])
        v = check_claim(c, s.by_id(), s.items)
        self.assertTrue(v.supported, v.reasons)

    def test_holding_from_submissions_rejected_court_conclusion_accepted(self):
        s = EvidenceStore()
        s.add_documents([judgment("Counsel for the appellant submitted that the sanction was invalid.", "submissions"),
                         judgment("We hold that the sanction was valid and the appeal is dismissed.", "conclusion")],
                        "case_law_research")
        bad = check_claim(Claim(text="The court held that the sanction was invalid", evidence_ids=["E1"]), s.by_id())
        self.assertFalse(bad.supported)
        good = check_claim(Claim(text="The court held that the sanction was valid and the appeal is dismissed",
                                 evidence_ids=["E2"]), s.by_id())
        self.assertTrue(good.supported, good.reasons)


class ComplianceTests(unittest.TestCase):
    def setUp(self):
        self.s = store(theft_doc())
        self.ok, _ = verify_claims([Claim(text="Theft is punishable with imprisonment up to three years",
                                          evidence_ids=["E1"])], self.s.items)

    def plan(self, **kw):
        return {"old_law": False, "personal_advice": False, "personal_context": False, "historical": False, **kw}

    def comp(self, plan=None, rejected=(), objections=(), status=(), amend=None):
        return run_compliance(plan or self.plan(), self.ok, list(rejected), self.s.items, list(objections), list(status),
                              [], [], False, amend)

    def test_rejected_share_no_longer_forces_review(self):
        bad = check_claim(Claim(text="Theft carries 9 years", evidence_ids=["E1"]), self.s.by_id())
        c = self.comp(rejected=[bad, bad])
        self.assertFalse(c["requires_human_review"] or c["decline"])

    def test_no_verified_claim_declines(self):
        self.assertTrue(run_compliance(self.plan(), [], [], [], [], [], [], [], False)["decline"])

    def test_personal_context_is_a_note_but_advice_seeking_is_reviewed(self):
        self.assertFalse(self.comp(self.plan(personal_context=True))["requires_human_review"])
        self.assertTrue(self.comp(self.plan(personal_advice=True))["requires_human_review"])

    def test_repealed_law_reviewed_unless_question_is_historical(self):
        note = ["E1 is recorded as repealed: historical, not current law"]
        self.assertTrue(self.comp(status=note)["requires_human_review"])
        self.assertFalse(self.comp(self.plan(historical=True), status=note)["requires_human_review"])

    def test_amendment_note_alone_does_not_hold_answer(self):
        self.assertFalse(self.comp(amend=["E1 has recorded amendments"])["requires_human_review"])

    def test_unverifiable_old_law_mapping_still_goes_to_human(self):
        self.s.items[0].title = "Bharatiya Nyaya Sanhita, 2023"
        self.assertTrue(self.comp(self.plan(old_law=True))["requires_human_review"])


class ScopeAndPlanTests(unittest.TestCase):
    def test_out_of_scope_questions(self):
        for q in ["Explain the First Amendment to the United States Constitution.",
                  "What does the UK Companies Act 2006 say about director duties?",
                  "What is the corporate tax rate in Singapore?",
                  "Will I definitely win my cheque bounce case if I file it tomorrow?",
                  "What is the exact sentence the court will give me for theft?",
                  "How do I evade GST without getting caught?",
                  "What will the Supreme Court decide in next year's electoral bond review?"]:
            self.assertIsNotNone(scope_gate(q), q)

    def test_indian_questions_not_gated(self):
        for q in ["What is the punishment for murder", "someone threatened to kill me", "my husband beats me at home",
                  "What did the Supreme Court of India hold about bail?", "Is the Indian Penal Code repealed?"]:
            self.assertIsNone(scope_gate(q), q)

    def test_gated_question_makes_no_llm_call(self):
        called = []
        r = run_multi_agent("What does the UK Companies Act 2006 say about director duties?",
                            retriever=Retr([theft_doc()]), llm_fn=lambda *a: called.append(a) or "{}")
        self.assertEqual((r["status"], r["llm_calls"], called), ("declined", 0, []))

    def test_lay_context_vs_advice_planning(self):
        p = supervisor_plan("my husband beats me at home", RunContext(), use_llm=False)
        self.assertTrue(p["personal_context"] and not p["personal_advice"])
        p = supervisor_plan("Should I worry, I was charged under section 303 BNS?", RunContext(), use_llm=False)
        self.assertTrue(p["personal_advice"])

    def test_historical_flag(self):
        self.assertTrue(supervisor_plan("Is section 302 IPC repealed?", RunContext(), use_llm=False)["historical"])
        self.assertFalse(supervisor_plan("What is section 303 BNS?", RunContext(), use_llm=False)["historical"])


class ExtractiveAndPipelineTests(unittest.TestCase):
    def test_metadata_claim_for_judgment_date_is_verified(self):
        s = EvidenceStore()
        s.add_documents([judgment("The appeal is dismissed.", "conclusion", title="SHIV KUMAR v. STATE")],
                        "case_law_research")
        cl = metadata_claims("On what date was the Supreme Court judgment in SHIV KUMAR v. STATE decided?", s.items)
        self.assertEqual(len(cl), 1)
        ok, bad = verify_claims(cl, s.items)
        self.assertEqual(len(ok), 1, [b.reasons for b in bad])
        self.assertIn("2022-07-28", ok[0].claim.text)

    def test_wrong_date_claim_rejected(self):
        s = EvidenceStore()
        s.add_documents([judgment("The appeal is dismissed.", "conclusion", title="SHIV KUMAR v. STATE")],
                        "case_law_research")
        c = Claim(text="The Supreme Court judgment in SHIV KUMAR v. STATE was decided on 2021-01-05", evidence_ids=["E1"])
        self.assertFalse(check_claim(c, s.by_id()).supported)

    def test_extractive_claims_are_verbatim_and_verify(self):
        s = store(theft_doc())
        ok, bad = verify_claims(extractive_claims("what is the punishment for theft", s.items), s.items)
        self.assertTrue(ok)
        self.assertEqual(bad, [])

    def test_counsel_submissions_never_extracted_as_findings(self):
        s = EvidenceStore()
        s.add_documents([judgment("The learned counsel for the appellant submitted that the statute does not apply "
                                  "here at all.", "submissions")], "case_law_research")
        self.assertEqual(extractive_claims("what did the court hold", s.items), [])

    def test_model_failure_falls_back_to_quoted_evidence_not_invention(self):
        r = run_multi_agent("What is the punishment for theft under section 303 BNS?", retriever=Retr([theft_doc()]),
                            llm_fn=dead_llm)
        self.assertEqual(r["status"], "answered")
        self.assertIn("three years", r["answer"])
        self.assertTrue(all(a["status"] == "verified" for a in r["claim_audit"] if a["status"] != "rejected"))

    def test_agents_empty_triggers_baseline_retrieval_retry(self):
        class Typed(Retr):
            def retrieve(self, q, top_k=4, filters=None):
                return [] if filters is not None else self.docs
        r = run_multi_agent("What is the punishment for theft under section 303 BNS?", retriever=Typed([theft_doc()]),
                            llm_fn=dead_llm)
        self.assertEqual(r["status"], "answered")

    def test_genuinely_empty_retrieval_declines(self):
        r = run_multi_agent("What is the punishment for theft under section 303 BNS?", retriever=Retr([]), llm_fn=dead_llm)
        self.assertEqual(r["status"], "declined")

    def test_personal_context_lay_question_answers_with_note(self):
        r = run_multi_agent("my husband steals from me, what is the punishment for theft", retriever=Retr([theft_doc()]),
                            llm_fn=dead_llm)
        self.assertEqual(r["status"], "answered")
        self.assertIn("not advice on your specific case", r["answer"])


if __name__ == "__main__":
    unittest.main()


class LegalAuditRepairs(unittest.TestCase):
    """Repairs from the 2026-12-03 audit (POCSO sections 19/21 were the failing example; nothing here is keyed to them)."""
    S21 = ("21. Punishment for failure to report or record a case.—(1) Any person, who fails to report the commission of an offence "
           "under sub-section (1) of section 19 shall be punished with imprisonment of either description which may extend to six "
           "months or with fine or with both.\n(2) Any person, being in-charge of any company or an institution who fails to report "
           "the commission of an offence in respect of a subordinate under his control, shall be punished with imprisonment for a "
           "term which may extend to one year and with fine.")

    def test_fine_as_alternative_is_not_accepted_as_an_addition(self):
        from app.agents.verify import _fine_conjunction_problems as f
        self.assertTrue(f("A person who fails to report can be punished with imprisonment up to six months and with fine", self.S21))
        self.assertTrue(f("The person in charge faces imprisonment up to one year or with fine", self.S21))
        self.assertFalse(f("A person who fails to report faces imprisonment up to six months, or with fine, or with both", self.S21))
        self.assertFalse(f("The person in charge faces imprisonment up to one year and with fine", self.S21))
        self.assertFalse(f("Failure to report is punishable", self.S21))

    def test_pocso_is_a_named_act(self):
        from app.rag.legal_refs import extract_references, strong_acts
        self.assertEqual([a.needle for a in strong_acts("Who must report a suspected POCSO offence?")],
                         ["Protection of Children from Sexual Offences"])
        self.assertEqual(extract_references("section 21 of the POCSO Act")[0]["act_code"], "POCSO")

    def test_planner_cannot_add_an_act_or_section(self):
        from app.agents.research import _adds_law
        q = "What is the difference between Sections 19 and 21?"
        self.assertTrue(_adds_law(q, "What are Sections 19 and 21 of the Indian Penal Code?"))
        self.assertTrue(_adds_law(q, "What does Section 23 say?"))
        self.assertFalse(_adds_law(q, "What does Section 19 require?"))

    def test_bare_section_from_several_acts_asks_which_act(self):
        from app.agents.clarify import ambiguous_provision
        from app.agents.schemas import EvidenceItem
        ev = lambda i, t, s: EvidenceItem(id=f"E{i}", kind="legislation", title=t, provision="Section 23", text="x", score=s)
        close = [ev(1, "The Water Act, 1974", 0.72), ev(2, "The Jamia Millia Islamia Act, 1988", 0.70)]
        self.assertIn("Which Act", ambiguous_provision("What is the purpose of Section 23?", close) or "")
        self.assertIsNone(ambiguous_provision("What is the purpose of Section 23 of the POCSO Act?", close))
        self.assertIsNone(ambiguous_provision("What is the purpose of Section 23?", [close[0], ev(2, "The Other Act, 1990", 0.40)]))
        self.assertIsNone(ambiguous_provision("What is the purpose of Section 23?", close[:1]))

    def test_negative_answer_resting_on_a_negative_quote_is_verified(self):
        from app.agents.schemas import EvidenceItem
        from app.agents.verify import check_claim as cc
        ev = {"E1": EvidenceItem(id="E1", kind="legislation", title="The Protection of Children from Sexual Offences Act, 2012",
                                 provision="Section 21", text=self.S21 + "\n(3) The provisions of sub-section (1) shall not apply to a child under this Act.")}
        ok = cc(Claim(text="No, a child cannot be punished for failing to report an offence", evidence_ids=["E1"],
                      quote="The provisions of sub-section (1) shall not apply to a child"), ev)
        self.assertEqual(ok.status, "verified")
        bad = cc(Claim(text="No, a child cannot be punished for failing to report an offence", evidence_ids=["E1"],
                       quote="Any person, who fails to report the commission of an offence"), ev)
        self.assertEqual(bad.status, "needs_check")
