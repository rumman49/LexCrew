"""Regression tests: general-theft retrieval, IPC -> BNS mapping, offence-date applicability, clarification, answer layout.

Unit tests are offline (fake provision fetch). The `Live*` classes use the real corpus (backend/.env CORPUS_DIRECTORY) and are
skipped when it is not available. Run: backend\\.venv\\Scripts\\python.exe -m unittest tests.test_legal_transition  (from backend/).
No expected answer here is tuned against the retired 50-question set or the sealed set.
"""
import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from langchain_core.documents import Document  # noqa: E402

from app.agents.clarify import needs_clarification  # noqa: E402
from app.rag import legal_transition as lt  # noqa: E402
from app.rag import statute_mapping as sm  # noqa: E402

BNS, IPC, RAIL, ELEC = ("The Bharatiya Nyaya Sanhita, 2023", "The Indian Penal Code, 1860",
                        "The Railway Property (Unlawful Possession) Act, 1966", "The Electricity Act, 2003")


def D(act, sec, title="", text=""):
    return Document(page_content=text or f"{sec}. {title}", metadata={"act_name": act, "section_no": sec, "section_title": title,
                                                                      "chunk_type": "parent", "rerank_score": 0.9})


CORPUS = {("bharatiya nyaya sanhita", "303"): D(BNS, "303", "Theft"), ("bharatiya nyaya sanhita", "103"): D(BNS, "103", "Punishment for murder"),
          ("bharatiya nyaya sanhita", "317"): D(BNS, "317", "Stolen property"), ("bharatiya nyaya sanhita", "358"): D(BNS, "358", "Repeal and savings"),
          ("indian penal code", "302"): D(IPC, "302", "Punishment for murder")}


def fetch(needle, section):
    d = CORPUS.get((needle.lower().replace("the ", "").split(",")[0].strip(), str(section)))
    return [Document(page_content=d.page_content, metadata=dict(d.metadata))] if d else []


have_map = bool(sm.load())


class Temporal(unittest.TestCase):
    def test_signals(self):
        self.assertEqual(lt.temporal_signal("If an offence was committed before 1 July 2024, which law applies?"), "pre")
        self.assertEqual(lt.temporal_signal("If someone commits murder after 1 July 2024, what punishment applies?"), "post")
        self.assertEqual(lt.temporal_signal("It happened in 2025"), "post")
        self.assertEqual(lt.temporal_signal("It happened in 2021"), "pre")
        self.assertEqual(lt.temporal_signal("What is the punishment for theft?"), "unknown")
        self.assertEqual(lt.temporal_signal("in 2024"), "unknown")          # straddles the commencement date


@unittest.skipUnless(have_map, "statute mapping file not present")
class Mapping(unittest.TestCase):
    def test_ipc_302_maps_to_bns_103_as_same_offence_renumbered(self):          # Test 2
        r = lt.resolve_legacy("IPC", "302", fetch=fetch)
        self.assertIn(lt.Outcome.FOUND_LEGACY_PROVISION, r.outcomes)
        self.assertIn(lt.Outcome.FOUND_CURRENT_PROVISION, r.outcomes)
        self.assertTrue(any(c["act"] == "BNS" and c["section"] == "103" for c in r.current))
        rec = [x for x in sm.lookup("IPC", "302") if x["original_act"] == "IPC"][0]
        self.assertEqual(sm.tier(rec), sm.RESTRUCTURED)                          # NOT exact, NOT lawyer-verified
        self.assertIn(lt.Outcome.FOUND_PARTIAL_MAPPING, r.outcomes)
        self.assertNotIn(lt.Outcome.FOUND_VERIFIED_MAPPING, r.outcomes)
        self.assertFalse(rec["human_verified"])
        note = lt.transition_note("IPC", "302", r, "What is Section 302 IPC?")
        self.assertIn("BNS 103", note)
        self.assertIn("1 July 2024", note)
        self.assertIn("date of the offence", note)                                # date unknown -> asks for it
        self.assertIn("official comparison table records no change except", note)   # states what the evidence is
        self.assertNotIn("verified equivalent", note.lower())
        self.assertNotIn("FOUND_", note)                                          # diagnostics are never user text

    def test_missing_legacy_text_still_maps_instead_of_refusing(self):
        r = lt.resolve_legacy("IPC", "302", fetch=lambda n, s: [] if "penal" in n else fetch(n, s))
        self.assertEqual(r.outcomes[0], lt.Outcome.PROVISION_NOT_INDEXED)
        self.assertTrue(r.current)                                                # the mapping check ran before any refusal

    def test_unmapped_section_is_not_guessed(self):
        r = lt.resolve_legacy("IPC", "99999", fetch=fetch)
        self.assertIn(lt.Outcome.MAPPING_UNVERIFIED, r.outcomes)
        self.assertEqual(r.current, [])
        self.assertIn("none is asserted", lt.transition_note("IPC", "99999", r))

    def test_changed_penalty_is_partial_not_exact(self):
        rec = [x for x in sm.lookup("IPC", "379") if x["original_act"] == "IPC"][0]
        self.assertNotEqual(rec["relation"], "exact")
        self.assertEqual(sm.tier(rec), sm.PARTIAL)
        self.assertEqual(lt.resolve_legacy("IPC", "379", fetch=fetch).outcomes[-2], lt.Outcome.FOUND_PARTIAL_MAPPING)

    def test_no_silent_promotion(self):
        """Equal headings, unchanged figures or high text similarity never lift a record above `partial`: only the table's own
        renumbering-only wording does, and only a few rows have it."""
        rows = sm.load()
        promoted = [r for r in rows if r["relation"] != "exact" and sm.tier(r) == sm.RESTRUCTURED]
        self.assertTrue(promoted)
        for r in promoted:
            self.assertTrue(sm.RENUMBER_ONLY.match(r["table_change_summary"]), r["table_change_summary"])
            self.assertFalse(r["change"]["numbers_changed"])
        # a partial row with equal headings + unchanged figures but another recorded change stays partial (IPC 307 -> BNS 109)
        r307 = [r for r in rows if r["pair"] == "ipc-bns" and r["original_sections"] == ["307"]][0]
        self.assertGreaterEqual(r307["verification"]["statute_heading_similarity"], 0.8)
        self.assertEqual(sm.tier(r307), sm.PARTIAL)
        self.assertFalse(sm.old_law_refs_deliverable([("IPC", "307")]))
        self.assertTrue(sm.old_law_refs_deliverable([("IPC", "302")]))
        self.assertFalse(sm.old_law_refs_verified([("IPC", "302")])[0])           # "verified" stays exact-only

    def test_section_numbers_never_assumed_equal(self):
        self.assertTrue(all(r["current_act"] == "BNS" for r in sm.lookup("IPC", "302") if r["original_act"] == "IPC"))
        self.assertEqual([r for r in sm.lookup("BNS", "302") if r["original_act"] == "IPC" and r["original_sections"] == ["302"]], [])


@unittest.skipUnless(have_map, "statute mapping file not present")
class CurrentLawPriority(unittest.TestCase):
    CAT = [("The Bharatiya Nyaya Sanhita, 2023", "303")]

    def test_general_theft_pins_bns_303_and_drops_legacy_and_special_offences(self):     # Test 1
        docs = [D(IPC, "411", "Dishonestly receiving stolen property"), D(IPC, "379", "Punishment for theft"),
                D(ELEC, "137", "Punishment for receiving stolen property"),
                D(BNS, "328", "Punishment for intentionally running vessel aground with intent to commit theft"),
                D(RAIL, "3", "Penalty for theft of railway property")]
        out = lt.prefer_current_law("What is the punishment for theft?", docs, fetch, 4, catalog=self.CAT)
        keys = [(d.metadata["act_name"], d.metadata["section_no"]) for d in out]
        self.assertEqual(keys[0], (BNS, "303"))
        self.assertNotIn((BNS, "328"), keys)
        self.assertNotIn((RAIL, "3"), keys)
        self.assertNotIn((ELEC, "137"), keys)
        self.assertNotIn((IPC, "379"), keys)                                      # replaced by its current counterpart
        self.assertTrue(out[0].metadata["general_provision"])

    def test_special_offence_is_kept_when_the_question_names_the_circumstance(self):    # Test 6
        docs = [D(RAIL, "3", "Penalty for theft of railway property"), D(BNS, "328", "vessel aground to commit theft")]
        out = lt.prefer_current_law("What is the punishment for stealing railway property?", docs, fetch, 4, catalog=self.CAT)
        keys = [(d.metadata["act_name"], d.metadata["section_no"]) for d in out]
        self.assertEqual(keys[0], (BNS, "303"))                                   # the general offence stays, the special law follows
        self.assertIn((RAIL, "3"), keys)
        self.assertNotIn((BNS, "328"), keys)

    def test_pre_commencement_question_keeps_the_old_law(self):                    # Test 4 (retrieval side)
        docs = [D(IPC, "302", "Punishment for murder")]
        out = lt.prefer_current_law("murder committed in 2019, what is the punishment?", docs, fetch, 4,
                                    catalog=[("The Bharatiya Nyaya Sanhita, 2023", "103")])
        self.assertEqual([(d.metadata["act_name"], d.metadata["section_no"]) for d in out], [(IPC, "302")])

    def test_named_legacy_provision_keeps_legacy_first_then_current(self):          # Test 2 (retrieval side)
        out = lt.add_counterparts([D(IPC, "302", "Punishment for murder")], fetch)
        self.assertEqual([(d.metadata["act_name"], d.metadata["section_no"]) for d in out], [(IPC, "302"), (BNS, "103")])

    def test_transition_question_pins_repeal_and_savings(self):                     # Test 4
        out = lt.with_transition_provisions("If an offence was committed before 1 July 2024, which law applies?", [], fetch)
        self.assertEqual((out[0].metadata["act_name"], out[0].metadata["section_no"]), (BNS, "358"))
        self.assertEqual(lt.transition_pins("What is the punishment for theft?"), [])

    def test_date_note_only_when_date_unknown(self):                                # Test 3
        meta = [{"act_name": BNS, "section_no": "103"}]
        self.assertTrue(lt.transition_notes("What is the punishment for murder?", [], meta, fetch=fetch))
        dated = lt.transition_notes("If someone commits murder after 1 July 2024, what punishment applies?", [], meta, fetch=fetch)
        self.assertFalse([n for n in dated if "date of the offence" in n])        # the date is given: no "tell me the date" note


class Jurisdiction(unittest.TestCase):
    from app.rag import jurisdiction as J

    CASES = [("A", "I committed murder in Delhi and then fled to Dubai. Will I be punished?"),
             ("A", "Suppose if I kill a person and leave the country, do I have to be punished?"),
             ("B", "I am an Indian citizen and I stabbed someone in London. Can India prosecute me?"),
             ("C", "An American citizen assaulted someone in Dubai, can Indian courts try him?"),
             ("C", "A foreign national committed theft abroad. Is the BNS applicable?"),
             ("D", "A man killed another on an Air India flight over the ocean. Which law applies?"),
             (None, "What is the punishment for theft?"), (None, "I stabbed someone in Nagpur, what is the punishment?")]

    def test_four_situations_are_kept_apart(self):
        for want, q in self.CASES:
            self.assertEqual(self.J.scenario(q), want, q)

    def test_flight_abroad_does_not_trigger_extraterritorial_application(self):
        n = self.J.note("Suppose if I kill a person and leave the country, do I have to be punished?")
        self.assertIn("BNS 1(3)", n)
        self.assertNotIn("1(5)", n)
        self.assertIn("BNSS 356", n)
        self.assertIn("extradition", n)

    def test_foreigner_abroad_is_not_automatically_covered(self):
        n = self.J.note("An American citizen assaulted someone in Dubai, can Indian courts try him?")
        self.assertIn("not within the BNS merely because", n)
        self.assertNotIn("1(5)(a)", n)

    def test_citizen_abroad_and_indian_craft(self):
        self.assertIn("1(5)(a)", self.J.note("I am an Indian citizen and I stabbed someone in London"))
        self.assertIn("1(5)(b)", self.J.note("A man killed another on an Air India flight"))
        self.assertTrue(all("208" in str(self.J.pins(q)) for w, q in self.CASES if w in ("B", "C", "D")))
        self.assertTrue(any(sec == "356" for _, sec in self.J.pins(self.CASES[0][1])))

    def test_killing_note_distinguishes_murder_from_culpable_homicide(self):
        meta = [{"act_name": BNS, "section_no": s} for s in ("103", "101")]
        notes = lt.transition_notes("If I kill a person, will I be punished?", [], meta, fetch=fetch)
        self.assertTrue(any("Not every killing is murder" in n and "BNS 105" in n for n in notes))
        self.assertFalse(any("Not every killing" in n for n in lt.transition_notes("What is the punishment for theft?", [], meta, fetch=fetch)))


class Clarification(unittest.TestCase):
    def test_ambiguous_accusation_asks_one_question(self):                          # Test 5
        q = needs_clarification("Someone has accused me of robbing money and charging me more of it.")
        self.assertTrue(q)
        self.assertEqual(q.count("?"), 1)       # exactly one question
        self.assertNotIn("arrest", q.lower())

    def test_clear_questions_are_not_interrupted(self):
        for q in ("What is the punishment for robbery?", "I am accused of theft of a phone, what now?",
                  "He accused me of robbing him with a knife", "What is the punishment for theft?"):
            self.assertIsNone(needs_clarification(q), q)


class AnswerLayout(unittest.TestCase):
    def test_short_answer_is_not_a_fragment_and_names_its_source(self):             # Test 7
        from app.agents import answer_style as a
        from app.agents.schemas import Claim, ClaimVerdict
        def cv(text, eid):
            c = Claim(text=text, evidence_ids=[eid], quote=text[:60])
            return ClaimVerdict(claim=c, status="verified", supported=True, evidence_ids=[eid])
        verified = [cv("(2) Whoever commits theft shall be punished with imprisonment up to three years, or with fine, or both", "E1"),
                    cv("Whoever commits theft shall be punished with imprisonment for a term which may extend to three years", "E2")]
        self.assertFalse(a._lead_first(verified, "What is the punishment for theft?")[0].claim.text.startswith("("))

    def test_punishment_short_answer_carries_the_qualifications(self):
        from app.agents import answer_style as a
        from app.agents.schemas import Claim, ClaimVerdict, EvidenceItem
        ev = EvidenceItem(id="E1", kind="legislation", title=BNS, provision="Section 303", text="x")
        def cv(text):
            return ClaimVerdict(claim=Claim(text=text, evidence_ids=["E1"], quote=text[:60]), status="verified", supported=True, evidence_ids=["E1"])
        v = [cv("Theft is punishable with imprisonment of either description for up to three years, or with fine, or with both"),
             cv("For a second or subsequent conviction the punishment is rigorous imprisonment of not less than one year and up to five years, and fine"),
             cv("Theft is committed by moving movable property dishonestly out of a person's possession")]
        out = a.format_answer(v, [], "detailed", evidence={"E1": ev}, question="What is the punishment for theft?")
        short = out.split("## Relevant law")[0]
        self.assertIn("up to three years", short)
        self.assertIn("second or subsequent conviction", short)
        self.assertNotIn("moving movable property", short)

    def test_scribe_draft_with_a_bare_short_answer_is_rejected_for_punishment_questions(self):
        from app.agents import answer_style as a
        from app.agents.answer_plan import QuestionProfile
        from app.agents.schemas import Claim, ClaimVerdict
        def cv(text, eid="E1"):
            return ClaimVerdict(claim=Claim(text=text, evidence_ids=[eid], quote=text[:60]), status="verified", supported=True, evidence_ids=[eid])
        base = "Theft is punishable with imprisonment of either description for up to three years, or with fine, or with both."
        rep = "For a second or subsequent conviction the punishment is rigorous imprisonment of not less than one year and up to five years, and fine."
        v = [cv(base), cv(rep)]
        prof = QuestionProfile(intent="punishment")
        bare = "## Short answer\n" + base + " [E1]\n\n## Details\n- " + rep + " [E1]"
        ok, why = a.scribe_ok(bare, v, [], style="detailed", profile=prof)
        self.assertFalse(ok)
        self.assertIn("short answer leaves out a qualification", why)
        full = "## Short answer\n" + base + " " + rep + " [E1]\n\n## Details\n- Theft is punished under the section cited above. [E1]"
        ok2, why2 = a.scribe_ok(full, v, [], style="detailed", profile=prof)
        self.assertNotIn("short answer leaves out", why2)

    def test_clarification_is_not_relaid_out_by_the_chat_layer(self):
        from unittest import mock
        from app.api import routes
        out = []
        q = "Before I look up the law, I want to be sure what this is about. Which of these did you mean?"
        with mock.patch.object(routes, "_persist", return_value="s1"):
            routes._finish_chat(out.append, None, "run-x", {"status": "answered", "answer": q, "needs_clarification": True, "citations": []},
                                "someone accused me", "detailed", "ollama", None)
        self.assertEqual(out[-1]["answer"], q)                                    # no "## Short answer / Details / Important"
        self.assertTrue(out[-1]["needs_clarification"])

    def test_page_hides_follow_up_controls_for_a_clarification(self):
        html = (Path(__file__).resolve().parents[2] / "static" / "index.html").read_text(encoding="utf-8")
        self.assertIn("reply.q && !reply.clarify", html)

    def test_no_internal_ids_reach_the_page(self):
        js = (Path(__file__).resolve().parents[2] / "static" / "common.js").read_text(encoding="utf-8")
        self.assertIn('replace(/E/gi, "")', js)                                    # [E3] is drawn as the source number 3
        self.assertNotIn('el("span", "ref", piece.slice(1, -1))', js)


def _live():
    try:
        from app.rag.chroma_manager import get_vectorstore
        from app.rag.hybrid_retriever import LegalHybridRetriever
        from app.rag.corpus_store import get_corpus_store
        if not get_corpus_store().has_act("bharatiya nyaya sanhita"):
            return None
        return LegalHybridRetriever(get_vectorstore())
    except Exception:
        return None


R = _live()


def keys(docs):
    return [(re.sub(r"^The |, \d{4}$", "", d.metadata.get("act_name") or ""), str(d.metadata.get("section_no"))) for d in docs]


@unittest.skipIf(R is None or not have_map, "live corpus not available")
class LiveRetrieval(unittest.TestCase):
    def test_1_general_theft(self):
        k = keys(R.retrieve("What is the punishment for theft?", top_k=4))
        self.assertEqual(k[0], ("Bharatiya Nyaya Sanhita", "303"))
        self.assertNotIn(("Bharatiya Nyaya Sanhita", "328"), k)
        self.assertFalse([x for x in k if x[0].startswith("Railway Property")])

    def test_2_section_302_ipc(self):
        k = keys(R.retrieve("What is Section 302 IPC?", top_k=3))
        self.assertEqual(k[0], ("Indian Penal Code", "302"))
        self.assertIn(("Bharatiya Nyaya Sanhita", "103"), k)

    def test_3_murder_after_commencement(self):
        k = keys(R.retrieve("If someone commits murder after 1 July 2024, what punishment applies?", top_k=4))
        self.assertEqual(k[0], ("Bharatiya Nyaya Sanhita", "103"))
        self.assertNotIn(("Indian Penal Code", "302"), k)

    def test_4_historical_offence(self):
        k = keys(R.retrieve("If an offence was committed before 1 July 2024, which law applies?", top_k=4))
        self.assertEqual(k[0], ("Bharatiya Nyaya Sanhita", "358"))

    def test_6_railway_property(self):
        k = keys(R.retrieve("What is the punishment for stealing railway property?", top_k=4))
        self.assertEqual(k[0], ("Bharatiya Nyaya Sanhita", "303"))
        self.assertTrue([x for x in k if x[0].startswith("Railway Property")])

    def test_jurisdiction_scenarios_pull_the_right_provisions(self):
        a = keys(R.retrieve("I committed murder in Delhi and then fled to Dubai. Will I be punished?", top_k=6))
        self.assertIn(("Bharatiya Nagarik Suraksha Sanhita", "356"), a)
        self.assertIn(("Bharatiya Nagarik Suraksha Sanhita", "84"), a)
        b = keys(R.retrieve("I am an Indian citizen and I stabbed someone in London. Can India prosecute me?", top_k=6))
        self.assertIn(("Bharatiya Nagarik Suraksha Sanhita", "208"), b)
        self.assertNotIn(("Bharatiya Nagarik Suraksha Sanhita", "356"), b)
        d = keys(R.retrieve("A man killed another on an Air India flight over the ocean. Which law applies?", top_k=6))
        self.assertIn(("Bharatiya Nagarik Suraksha Sanhita", "208"), d)

    def test_kill_and_leave_country(self):
        k = keys(R.retrieve("Suppose if I kill a person and leave the country, do I have to be punished?", top_k=6))
        self.assertEqual(k[0], ("Bharatiya Nyaya Sanhita", "103"))
        self.assertIn(("Bharatiya Nyaya Sanhita", "101"), k)                       # when culpable homicide is murder
        self.assertIn(("Bharatiya Nyaya Sanhita", "1"), k)                         # territorial rule BNS 1(3)

class AuditRegressions(unittest.TestCase):
    """Defects found in the cross-pipeline audit; each fails on the pre-audit code."""

    def test_flight_note_is_conditional_not_automatic(self):
        from app.rag import jurisdiction as J
        n = J.note("I committed murder in Delhi and then fled to Dubai. Will I be punished?")
        self.assertIn("Trial in his absence is not automatic", n)
        self.assertIn("only after a warrant has been issued", n)
        self.assertIn("ten years or more", n)                       # BNSS 84(4): proclaimed offender only for serious offences
        self.assertIn("ninety days after the charge is framed", n)  # BNSS 356(1) proviso
        self.assertIn("extradition", n)
        self.assertIn("none of these follows automatically", n)
        for q in ("I am an Indian citizen and I stabbed someone in London", "A man killed another on an Air India flight",
                  "An American citizen assaulted someone in Dubai, can Indian courts try him?"):
            self.assertIn("separate", J.note(q))                     # arrest/extradition are kept apart from jurisdiction
            self.assertNotIn("356", J.note(q))                       # trial in absence is a scenario-A matter only

    def test_older_answer_paths_also_clarify_instead_of_guessing(self):
        from app.rag.rag_pipeline import run_legal_rag_chain
        r = run_legal_rag_chain("Someone has accused me of robbing money and charging me more of it.", retrieved_documents=[])
        self.assertTrue(r["needs_clarification"])
        self.assertIn("what this is about", r["answer"])
        self.assertEqual(r["citations"], [])

    def test_modality_not_in_the_text_is_rejected(self):
        from app.agents.verify import _modality_problems as m
        ev = "Provided that ... a person is convicted for the first time, shall upon return of the value of property, be punished with community service."
        self.assertTrue(m("The punishment may include community service in addition to or instead of imprisonment and fine.", ev))
        self.assertFalse(m("The person shall be punished with community service.", ev))

    def test_scribe_gate_finds_the_short_answer_in_the_issue_first_layout(self):
        from app.agents import answer_style as a
        from app.agents.answer_plan import QuestionProfile
        from app.agents.schemas import Claim, ClaimVerdict
        def cv(t): return ClaimVerdict(claim=Claim(text=t, evidence_ids=["E1"], quote=t[:60]), status="verified", supported=True, evidence_ids=["E1"])
        base = "Theft is punishable with imprisonment of either description for up to three years, or with fine, or with both."
        rep = "For a second or subsequent conviction the punishment is rigorous imprisonment of not less than one year and up to five years, and fine."
        text = ("## Issue\nWhat is the punishment for theft?\n\n## Short answer\n" + base + " " + rep + " [E1]\n\n## Relevant law\n- " + base + " [E1]\n\n"
                "## Application\n- " + rep + " [E1]\n\n## Conclusion\nTheft is punished as above. [E1]")
        ok, why = a.scribe_ok(text, [cv(base), cv(rep)], [], style="detailed", profile=QuestionProfile(intent="punishment"))
        self.assertNotIn("short answer leaves out", why)            # the Issue section is not mistaken for the short answer

    def test_old_pipeline_labels_the_mapping_tier(self):
        from app.rag.law_mapping_service import get_law_mapping_service
        svc = get_law_mapping_service()
        self.assertIn("partial", svc._transition_line("IPC", "379"))
        self.assertIn("NOT verified by a lawyer", svc._transition_line("IPC", "379"))
        self.assertIn("restructured", svc._transition_line("IPC", "302"))
        g = svc.get_transition_guidance("what is the punishment for murder", [])
        self.assertNotIn("STATUTORY TRANSITION MAPPING", g)
        self.assertIn("NOT VERIFIED BY A LAWYER", g)
        self.assertIn("358", g)                                      # savings provisions are named

    def test_catalogue_cheating_hurt_and_misappropriation_summaries(self):
        from app.rag.law_mapping_service import OFFENSE_KEYWORDS_CATALOG as C
        by = {c["name"].split(" /")[0].split(" (")[0]: c for c in C}
        ch = by["Cheating"]
        self.assertEqual(ch["new_sections"], ["318"])
        self.assertNotIn("defined under BNS Section 316", ch["summary"])
        self.assertIn("criminal breach of trust", ch["summary"])
        hurt = by["Voluntarily Causing Hurt"]
        self.assertIn("117", hurt["new_sections"])
        self.assertNotIn("grievous hurt is BNS Section 118", hurt["summary"])
        self.assertIn("not less than six months", by["Dishonest Misappropriation of Property"]["summary"])

    @unittest.skipIf(R is None, "live corpus not available")
    def test_every_catalogue_pin_exists_and_has_the_expected_heading(self):
        from app.rag.hybrid_retriever import query_exact_provisions
        from app.rag.law_mapping_service import OFFENSE_KEYWORDS_CATALOG as C
        expected = {"Murder": {"103": "murder", "101": "murder", "105": "culpable homicide"}, "Theft": {"303": "theft", "305": "theft"},
                    "Cheating": {"318": "cheating"}, "Voluntarily Causing Hurt": {"115": "hurt", "117": "grievous hurt", "118": "dangerous weapons"}}
        for c in C:
            for sec in c["new_sections"]:
                got = query_exact_provisions(section_no=sec, act_needle=c["new_act"], limit=1)
                self.assertTrue(got, f"{c['name']}: {c['new_act']} {sec} is not in the corpus")
                for key, words in expected.items():
                    if c["name"].startswith(key) and sec in words:
                        self.assertIn(words[sec], (got[0].metadata.get("section_title") or "").lower(), f"{c['name']} {sec}")
            for sec in c.get("pin", []):
                self.assertTrue(query_exact_provisions(section_no=sec, act_needle=c["new_act"], limit=1), f"pin {sec}")


if __name__ == "__main__":
    unittest.main()


class FinalAuditVerifier(unittest.TestCase):
    def test_foreigner_abroad_unconditional_claim_rejected(self):
        from app.agents.verify import _jurisdiction_problems
        q = "Is the BNS applicable to a foreign national who committed theft in Dubai?"
        self.assertTrue(_jurisdiction_problems("Yes, the BNS is applicable to the foreign national who committed theft abroad.", q))
        self.assertFalse(_jurisdiction_problems("The BNS reaches a foreign national abroad only if liable under another Indian law (BNS 1(4)).", q))
        self.assertFalse(_jurisdiction_problems("Yes, the BNS applies.", "What is the punishment for theft?"))

    def test_question_year_may_be_echoed_but_not_other_numbers(self):
        from app.agents.schemas import Claim
        from app.agents.verify import _identifier_problems
        ev = "(1) Whoever commits murder shall be punished with death or imprisonment for life."
        q = "If someone commits murder after 1 July 2024, what punishment applies?"
        c = Claim(text="Murder after 1 July 2024 is punished with death or imprisonment for life.", evidence_ids=["E1"], quote="")
        self.assertFalse([r for r in _identifier_problems(c, ev, q) if "numbers" in r])
        c2 = Claim(text="Murder is punished with imprisonment for 14 years.", evidence_ids=["E1"], quote="")
        self.assertTrue([r for r in _identifier_problems(c2, ev, "murder 14 years?") if "numbers" in r])
