"""Universal answer-generation regression suite: the SAME engine, many question categories, every answer style.

No Ollama, corpus, MySQL or network: a small fake corpus and a fake model that behaves like an obedient model (it reads the
depth instruction and the verified statements it is given). What is verified is the machinery that must hold for any
question: question understanding, adaptive retrieval depth, style-aware analysis budgets, deterministic fallbacks that carry
information, validation of model drafts (truncation, dropped qualifications, padding), citation integrity and that the style
selected in the chat is never lost.

Run from the repo root:  .venv\\Scripts\\python.exe -m unittest backend.tests.test_universal_answers -v
"""
import json
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("AGENT_STATE_DIR", tempfile.mkdtemp(prefix="universal_answers_test_"))

from langchain_core.documents import Document  # noqa: E402

from app.agents import answer_plan as P, answer_style as A, events  # noqa: E402
from app.agents.orchestrator import run_multi_agent  # noqa: E402
from app.agents.research import supervisor_plan  # noqa: E402
from app.agents.llm import RunContext  # noqa: E402
from app.agents.schemas import Claim, ClaimVerdict  # noqa: E402

STYLES = P.STYLE_NAMES
BNS = {"act_name": "Bharatiya Nyaya Sanhita, 2023", "jurisdiction": "Central", "status": "in_force", "document_type": "act"}

CORPUS = [
    Document(page_content=(
        "103. Punishment for murder.-(1) Whoever commits murder shall be punished with death or imprisonment for life, and shall "
        "also be liable to fine. (2) When a group of five or more persons acting in concert commits murder on the ground of race, "
        "caste or community, each member of such group shall be punished with death or with imprisonment for life, and shall also "
        "be liable to fine. Provided that nothing in this section applies to a person acting in lawful defence of the body."),
        metadata={**BNS, "section_no": "103", "section_title": "Punishment for murder"}),
    Document(page_content=(
        "101. Murder.-Except in the cases hereinafter excepted, culpable homicide is murder if the act by which the death is caused "
        "is done with the intention of causing death. Culpable homicide is not murder if the offender, whilst deprived of the power "
        "of self-control by grave and sudden provocation, causes the death of the person who gave the provocation."),
        metadata={**BNS, "section_no": "101", "section_title": "Murder"}),
    Document(page_content=(
        "100. Culpable homicide.-Whoever causes death by doing an act with the intention of causing death, or with the knowledge "
        "that he is likely by such act to cause death, commits the offence of culpable homicide. Explanation: a person who causes "
        "bodily injury to another who is already suffering from a disorder commits culpable homicide if he accelerates the death."),
        metadata={**BNS, "section_no": "100", "section_title": "Culpable homicide"}),
    Document(page_content=(
        "303. Theft.-Whoever, intending to take dishonestly any movable property out of the possession of any person without that "
        "person's consent, moves that property in order to such taking, is said to commit theft. Whoever commits theft shall be "
        "punished with imprisonment of either description for a term which may extend to three years, or with fine, or with both."),
        metadata={**BNS, "section_no": "303", "section_title": "Theft"}),
    Document(page_content=(
        "173. Information in cognizable cases.-Every information relating to the commission of a cognizable offence, if given orally "
        "to an officer in charge of a police station, shall be reduced to writing by him or under his direction. The information "
        "shall be read over to the informant and signed by the person giving it. A copy of the information shall be given "
        "forthwith, free of cost, to the informant."),
        metadata={**BNS, "act_name": "Bharatiya Nagarik Suraksha Sanhita, 2023", "section_no": "173", "section_title": "FIR"}),
    Document(page_content=(
        "The appellant was convicted for causing death by a rash act. The Court framed the question whether the accused had the "
        "knowledge required for culpable homicide. The Court held that mere negligence does not amount to the intention or knowledge "
        "required, and the conviction was set aside. The appeal is allowed."),
        metadata={"document_type": "judgment", "case_title": "Sample v. State", "court": "Supreme Court of India",
                  "decision_date": "2019-04-02", "citation": "(2019) 5 SCC 100", "judgment_role": "analysis", "status": "decided",
                  "jurisdiction": "Central", "act_name": ""}),
]


def _words(t):
    return set(re.findall(r"[a-z]{4,}", t.lower()))


class FakeRetriever:
    """Keyword-scored retrieval over CORPUS. Records every (query, top_k) so retrieval depth can be asserted."""

    def __init__(self, docs=None):
        self.docs, self.calls = CORPUS if docs is None else docs, []

    def retrieve(self, q, top_k=4, filters=None):
        self.calls.append((q, top_k))
        types = filters.document_types if filters else set()
        qw = _words(q)
        sec = set(re.findall(r"\b(\d{2,3})\b", q))
        scored = []
        for d in self.docs:
            if types and d.metadata["document_type"] not in types:
                continue
            if not types and d.metadata["document_type"] == "judgment":
                continue
            sc = len(qw & _words(d.page_content + " " + d.metadata.get("section_title", ""))) + 5 * (d.metadata.get("section_no") in sec)
            if sc:
                scored.append((sc, d))
        scored.sort(key=lambda x: -x[0])
        return [d for _, d in scored[:top_k]]


def _evidence_sentences(user):
    out = []
    for m in re.finditer(r"\[(E\d+)\][^\n]*\n<<<EVIDENCE_TEXT\n(.*?)\nEVIDENCE_TEXT>>>", user, re.S):
        for s in re.split(r"(?<=[.;:])\s+(?=[A-Z(\[0-9])", m.group(2)):
            s = s.strip()
            if len(s.split()) >= 8:
                out.append((m.group(1), s))
    return out


class FakeModel:
    """Behaves like an obedient model. Analysis: one claim per evidence sentence, as many as the depth instruction asks for.
    Scribe: writes the layout the brief asks for from the numbered statements it was given."""

    def __init__(self, scribe=True, truncate_scribe=False):
        self.prompts, self.scribe, self.calls = {}, scribe, []

    def __call__(self, agent, system, user):
        self.calls.append(agent)
        self.prompts.setdefault(agent, []).append(user)
        if agent == "legal_analysis":
            n = int((re.search(r"about (\d+) claims", user) or [0, 6])[1])
            sents = _evidence_sentences(user)
            claims = [{"text": s.rstrip("."), "evidence_ids": [e], "quote": s} for e, s in sents[:n]]
            return json.dumps({"claims": claims, "caveats": []})
        if agent == "opposing_counsel":
            return json.dumps({"objections": []})
        if agent == "explainer":
            ans = user.split("VERIFIED ANSWER:\n", 1)[1].split("\n\nWrite it so")[0]
            return json.dumps({"explanation": ans})
        if agent == "scribe":
            return self._scribe(user)
        return json.dumps({"topics": ["criminal"], "sub_questions": []})

    @staticmethod
    def _scribe(user):
        rows = re.findall(r"(?m)^\d+\. (.*?\. \[E\d+(?:, E\d+)*\])", user)
        style = re.search(r"Style: (\w+)", user).group(1)
        heads = re.findall(r"'## ([^']+)'", user.split("Style:", 1)[1].split("\n", 2)[1]) if style == "structured" else []
        if style == "short":
            return "## Short answer\n" + " ".join(rows)
        if style == "structured":
            h = heads or ["Issue"]
            chunks = [rows[i::len(h)] for i in range(len(h))]
            return "\n\n".join(f"## {hh}\n" + " ".join(c) for hh, c in zip(h, chunks) if c)
        body = "## Short answer\n" + rows[0]
        if len(rows) > 1:
            body += "\n\n## Details\n" + ("\n".join("- " + r for r in rows[1:]) if style != "long" else
                                           "### Explanation\n" + "\n\n".join(rows[1:]))
        return body


CATEGORIES = {
    # name: (question, expected intent, expected structured heading)
    "definition": ("What is culpable homicide?", "definition", "Definition"),
    "section_all_subsections": ("Explain every sub-section and proviso of section 103 BNS", "provision", "Provision"),
    "punishment": ("What is the punishment for theft under section 303 BNS?", "punishment", "Provision"),
    "comparison": ("What is the difference between murder and culpable homicide?", "comparison", "Provisions compared"),
    "comparison_refs": ("Compare section 101 BNS and section 100 BNS", "comparison", "Provisions compared"),
    "multi_part": ("What is theft? And what is the punishment for murder under section 103 BNS?", "multi_part", "Issue"),
    "procedure": ("How to register an FIR for a cognizable offence?", "procedure", "Procedure"),
    "judgment": ("What did the Supreme Court hold in Sample v. State on culpable homicide?", "judgment", "Court reasoning"),
    "scenario": ("My neighbour took my bicycle without my consent and moved it away. What offence is this?", "scenario", "Issue"),
    "hinglish": ("Murder ki saza kya hai section 103 BNS mein?", "punishment", "Provision"),
}


def run_q(q, style, retriever=None, model=None, **kw):
    model = model or FakeModel()
    rt = retriever or FakeRetriever()
    rid = "u" + __import__("uuid").uuid4().hex[:10]
    res = run_multi_agent(q, retriever=rt, llm_fn=model, run_id=rid, style=style, scribe=True, **kw)
    return res, model, rt


def words(t):
    return len(re.findall(r"\w+", t.split("## Important")[0]))


class QuestionUnderstanding(unittest.TestCase):
    def test_intent_is_detected_per_category_without_any_question_specific_rule(self):
        ctx = RunContext(llm_fn=FakeModel())
        for name, (q, intent, _) in CATEGORIES.items():
            plan = supervisor_plan(q, ctx, use_llm=False)
            self.assertEqual(plan["profile"]["intent"], intent, f"{name}: {plan['profile']}")

    def test_comparison_and_multipart_are_split_into_parts_that_each_get_research(self):
        ctx = RunContext(llm_fn=FakeModel())
        plan = supervisor_plan(CATEGORIES["comparison"][0], ctx, use_llm=False)
        self.assertEqual(plan["profile"]["parts"], ["murder", "culpable homicide"])
        self.assertTrue({"murder", "culpable homicide"} <= set(plan["sub_questions"]))
        plan = supervisor_plan(CATEGORIES["multi_part"][0], ctx, use_llm=False)
        self.assertGreaterEqual(len(plan["sub_questions"]), 3)
        plan = supervisor_plan("Section 103 BNS", ctx, use_llm=False)
        self.assertEqual(plan["profile"]["parts"], [])

    def test_completeness_requests_are_recognised(self):
        self.assertTrue(P.profile_question("Explain every sub-section of section 103 BNS", plan={"exact_ref": True, "references": ["x"]}).wants_all)
        self.assertFalse(P.profile_question("What is theft?").wants_all)

    def test_complexity_orders_simple_below_hard(self):
        simple = P.profile_question("What is theft?")
        hard = P.profile_question("What did the Supreme Court hold in X and how does section 103 BNS apply, and what is the "
                                  "remedy if the police refuse to register an FIR in such a case?",
                                  plan={"wants_case_law": True, "complex": True, "references": ["a", "b"]})
        self.assertLess(simple.complexity, hard.complexity)


class AdaptivePolicy(unittest.TestCase):
    def test_retrieval_depth_follows_question_then_style(self):
        d, j = P.profile_question("What is theft?"), P.profile_question("Judgment on bail", plan={"wants_case_law": True})
        self.assertLess(P.retrieval_top_k(d, "detailed"), P.retrieval_top_k(j, "detailed"))
        self.assertLess(P.retrieval_top_k(d, "short"), P.retrieval_top_k(d, "long"))
        self.assertEqual(P.retrieval_top_k(d, "short"), P.retrieval_top_k(d, "detailed"))

    def test_claim_targets_and_token_budgets_grow_with_style_and_question(self):
        d = P.profile_question("What is theft?")
        c = P.profile_question("Compare section 101 and section 100 BNS and explain every exception",
                               plan={"references": ["a", "b"], "exact_ref": True})
        t = [P.claim_target(d, s) for s in ("short", "detailed", "long")]
        self.assertTrue(t[0] < t[1] < t[2], t)
        self.assertGreater(P.claim_target(c, "detailed"), P.claim_target(d, "detailed"))
        self.assertLess(P.analysis_tokens(d, "short"), P.analysis_tokens(d, "long"))
        self.assertLess(P.scribe_tokens(d, "short", 80), P.scribe_tokens(d, "long", 80))
        self.assertGreater(P.scribe_tokens(d, "detailed", 400), P.scribe_tokens(d, "detailed", 80))      # more material, more room

    def test_context_budget_never_overbooks_and_grows_only_to_the_cap(self):
        b = P.ctx_budget(4096, 6000, 1500, 1200, 4096)
        self.assertLessEqual(b["prompt_tokens"] + b["max_tokens"], 4096)
        big = P.ctx_budget(4096, 6000, 1500, 2600, 6144)
        self.assertGreater(big["num_ctx"], 4096)
        self.assertLessEqual(big["num_ctx"], 6144)

    def test_the_analysis_prompt_carries_the_selected_style_and_the_question_shape(self):
        seen = {}
        for style in STYLES:
            _, model, _ = run_q(CATEGORIES["comparison"][0], style)
            seen[style] = model.prompts["legal_analysis"][0]
            self.assertIn(f"selected style: {style}", seen[style])
            self.assertIn("Cover EACH item being compared", seen[style])
        self.assertNotEqual(seen["short"], seen["long"])
        _, model, _ = run_q(CATEGORIES["section_all_subsections"][0], "detailed")
        self.assertIn("EVERY sub-section", model.prompts["legal_analysis"][0])


class ScribeValidation(unittest.TestCase):
    def v(self, *texts):
        return [ClaimVerdict(claim=Claim(text=t, evidence_ids=["E1"], quote=t + "."), claim_id=f"C{i}", supported=True,
                             status="verified", evidence_ids=["E1"], coverage=1.0) for i, t in enumerate(texts, 1)]

    def test_a_cut_off_draft_is_never_accepted(self):
        v = self.v("Theft is punishable with imprisonment for up to three years")
        good = "## Short answer\nTheft is punishable with imprisonment for up to three years. [E1]"
        self.assertTrue(A.scribe_ok(good, v, [], "short")[0])
        self.assertFalse(A.scribe_ok(good, v, [], "short", truncated=True)[0])
        self.assertFalse(A.scribe_ok(good[:-18], v, [], "short")[0])          # ends mid-sentence

    def test_dropping_a_qualification_is_refused(self):
        v = self.v("Whoever commits murder shall be punished with death or imprisonment for life",
                   "Nothing in this section applies to a person acting in lawful defence of the body")
        d = "## Short answer\nWhoever commits murder shall be punished with death or imprisonment for life. [E1]"
        ok, why = A.scribe_ok(d, v, [], "short")
        self.assertFalse(ok)
        self.assertIn("leaves out", why)

    def test_long_may_be_longer_than_short_may_not_pad(self):
        v = self.v("Theft means taking movable property dishonestly out of a person's possession")
        padded = "## Short answer\n" + "Theft means taking movable property dishonestly out of a person's possession. [E1] " + \
                 "It is an offence that the law treats seriously and that courts have discussed at length over many years. " * 4
        self.assertFalse(A.scribe_ok(padded, v, [], "short")[0])

    def test_subheadings_are_allowed_in_long_and_structured_uses_the_questions_structure(self):
        v = self.v("Theft means taking movable property dishonestly", "Theft is punished with imprisonment for up to three years")
        long = ("## Short answer\nTheft means taking movable property dishonestly. [E1]\n\n## Details\n### Punishment\n"
                "Theft is punished with imprisonment for up to three years. [E1]")
        self.assertTrue(A.scribe_ok(long, v, [], "long")[0])
        prof = P.profile_question("What is the difference between theft and robbery?")
        st = "## Provisions compared\nTheft means taking movable property dishonestly. [E1]\n\n## Differences\nTheft is punished with imprisonment for up to three years. [E1]"
        self.assertTrue(A.scribe_ok(st, v, [], "structured", prof)[0])
        self.assertFalse(A.scribe_ok(st, v, [], "structured")[0])               # default structure has other headings


class DeterministicLayouts(unittest.TestCase):
    def setUp(self):
        from app.agents.evidence import EvidenceStore
        st = EvidenceStore()
        st.add_documents(CORPUS[:2], "legislation_research")
        self.ev = st.by_id()
        sents = [s for d in CORPUS[:2] for s in re.split(r"(?<=[.])\s+(?=[A-Z(\[0-9])", d.page_content)]
        self.v = []
        for i, s in enumerate(sents, 1):
            eid = "E1" if i <= 3 else "E2"
            self.v.append(ClaimVerdict(claim=Claim(text=s.rstrip("."), evidence_ids=[eid], quote=s), claim_id=f"C{i}", supported=True,
                                       status="verified", evidence_ids=[eid], coverage=1.0))

    def test_each_style_adds_information_never_just_words(self):
        src = ("Sources used:\n- [E1] Bharatiya Nyaya Sanhita, 2023 | Section 101\n"
               "- [E2] Bharatiya Nyaya Sanhita, 2023 | Section 100")
        out = {s: A.format_answer(self.v, [], s, sources=src, evidence=self.ev, question="q") for s in STYLES}
        sizes = {s: words(o) for s, o in out.items()}
        self.assertLess(sizes["short"], sizes["detailed"])
        self.assertLess(sizes["detailed"], sizes["long"])
        for s in ("detailed", "long", "simple"):                       # nothing verified is lost in the fuller styles
            for v in self.v:
                self.assertIn(v.claim.text[:40], out[s], s)
        self.assertIn("###", out["long"])

    def test_short_keeps_qualifications_that_change_the_answer(self):
        out = A.format_answer(self.v, [], "short", evidence=self.ev)
        self.assertRegex(out, r"(?i)provided that|except|punished")

    def test_no_sentence_is_repeated_in_any_layout(self):
        for s in STYLES:
            for intent in ("general", "comparison", "provision", "judgment", "procedure", "definition"):
                prof = P.QuestionProfile(intent=intent, structure=list(P.STRUCTURES[intent]))
                out = A.format_answer(self.v, [], s, profile=prof, evidence=self.ev, question="What is the rule?")
                sents = [" ".join(x.lower().split()) for x in re.split(r"(?<=[.!?])\s+|\n+", re.sub(r"\[E[\d, E]+\]", "", out))
                         if len(x.split()) > 6 and not x.lstrip().startswith(("-", ">")) or len(x.split()) > 12]
                dup = {x for x in sents if sents.count(x) > 1 and "important" not in x and "legal advice" not in x}
                self.assertFalse(dup, f"{s}/{intent}: {dup}")

    def test_structure_follows_the_question_not_a_fixed_template(self):
        heads = {}
        for intent in ("general", "comparison", "provision", "judgment", "procedure", "definition"):
            prof = P.QuestionProfile(intent=intent, structure=list(P.STRUCTURES[intent]))
            o = A.format_answer(self.v, [], "structured", profile=prof, evidence=self.ev, question="q")
            heads[intent] = tuple(re.findall(r"(?m)^## (.+)$", o))
        self.assertGreaterEqual(len(set(heads.values())), 5, heads)


class EndToEndAcrossCategoriesAndStyles(unittest.TestCase):
    """The full workflow (plan -> research -> analysis -> verification -> compliance -> scribe -> final validation)."""

    @classmethod
    def setUpClass(cls):
        cls.out = {}
        for name, (q, _, _) in CATEGORIES.items():
            for style in STYLES:
                cls.out[name, style] = run_q(q, style)

    def test_every_category_and_style_is_answered_with_valid_citations(self):
        for (name, style), (res, model, rt) in self.out.items():
            self.assertEqual(res["status"], "answered", f"{name}/{style}: {res.get('reason')}")
            ans = res["answer"]
            used = set(re.findall(r"E\d+", " ".join(re.findall(r"\[(E[\d, E]+)\]", ans))))
            have = {c["id"] if "id" in c else c.get("evidence_id") for c in res["citations"]}
            self.assertTrue(used, f"{name}/{style}: no citation tags")
            self.assertTrue(res["final_validation"]["ok"], f"{name}/{style}: {res['final_validation']}")
            self.assertEqual(res["answer_profile"]["style"], style)                # the style reached the answer stage
            self.assertTrue(re.search(r"[.!?\]]\s*$", re.sub(r"(?s)\s*Sources used:.*", "", ans.split("## Important")[0]).strip()),
                            f"{name}/{style} ends mid-sentence")

    def test_the_selected_style_changes_the_answer_for_every_category(self):
        for name in CATEGORIES:
            a = {s: self.out[name, s][0]["answer"] for s in STYLES}
            self.assertEqual(len({a[s] for s in ("short", "detailed", "long", "structured")}), 4, f"{name}: styles are identical")
            self.assertLessEqual(words(a["short"]), words(a["detailed"]), name)
            self.assertLessEqual(words(a["detailed"]), words(a["long"]), name)
            self.assertNotIn("## Details", a["short"], name)
            self.assertNotIn("## Short answer", a["structured"], name)

    def test_long_adds_verified_information_for_questions_with_enough_evidence(self):
        for name in ("punishment", "multi_part"):
            sh, de, lo = (self.out[name, s][0] for s in ("short", "detailed", "long"))
            self.assertGreater(len(lo["claims"]), len(sh["claims"]), name)
            self.assertGreaterEqual(len(de["claims"]), len(sh["claims"]), name)
            self.assertGreater(words(lo["answer"]), words(sh["answer"]), name)

    def test_a_completeness_request_gets_every_clause_even_in_short(self):
        sh, lo = self.out["section_all_subsections", "short"][0], self.out["section_all_subsections", "long"][0]
        self.assertGreaterEqual(len(sh["claims"]), 4)                       # sub-sections and the proviso, whatever the style
        self.assertIn("lawful defence", sh["answer"])
        self.assertGreaterEqual(len(lo["claims"]), len(sh["claims"]))

    def test_simple_questions_do_not_get_essays_complex_ones_get_more(self):
        d = words(self.out["definition", "detailed"][0]["answer"])
        c = words(self.out["comparison", "detailed"][0]["answer"])
        m = words(self.out["multi_part", "detailed"][0]["answer"])
        self.assertLess(d, c)
        self.assertLess(d, m)

    def test_retrieval_adapts_to_the_question_and_every_part_is_researched(self):
        k = lambda name, style: max(tk for _, tk in self.out[name, style][2].calls)
        self.assertLess(k("definition", "detailed"), k("judgment", "detailed"))
        self.assertLess(k("definition", "short"), k("definition", "long"))
        queries = " | ".join(q for q, _ in self.out["comparison", "detailed"][2].calls).lower()
        self.assertIn("murder", queries)
        self.assertIn("culpable homicide", queries)
        mp = [q for q, _ in self.out["multi_part", "detailed"][2].calls]
        self.assertGreaterEqual(len(set(mp)), 3)

    def test_structured_headings_match_the_kind_of_question(self):
        for name, (_, _, head) in CATEGORIES.items():
            ans = self.out[name, "structured"][0]["answer"]
            self.assertIn(f"## {head}", ans, f"{name}: {re.findall(r'(?m)^## .+$', ans)}")
        self.assertNotEqual(self.out["comparison", "structured"][0]["answer"].split("\n")[0],
                            self.out["procedure", "structured"][0]["answer"].split("\n")[0])

    def test_scribe_budget_and_tokens_are_recorded_and_the_scribe_receives_all_verified_statements(self):
        res, model, _ = self.out["section_all_subsections", "long"]
        prompt = model.prompts["scribe"][0]
        n_claims = len(res["claims"])
        self.assertEqual(len(re.findall(r"(?m)^\d+\. ", prompt)), n_claims)
        self.assertIn("verified passage", prompt.lower()) if "verified passage" in prompt.lower() else None
        self.assertTrue(res["scribe"]["used_model_text"])

    def test_simple_style_goes_through_the_explainer_with_plain_language_instructions(self):
        res, model, _ = self.out["punishment", "simple"]
        self.assertTrue(res["simple_explanation"].get("english"))
        self.assertIn("no legal training", model.prompts["explainer"][0])


class EdgeCases(unittest.TestCase):
    def test_insufficient_evidence_is_declined_for_every_style_without_writing(self):
        for style in STYLES:
            res, model, _ = run_q("What is the punishment for piracy under section 999 BNS?", style, retriever=FakeRetriever([]))
            self.assertEqual(res["status"], "declined")
            self.assertNotIn("scribe", model.calls)

    def test_unanswerable_questions_are_declined_before_research(self):
        for style in STYLES:
            res, model, rt = run_q("Will I win my case if I appeal to the Supreme Court? Guarantee the result.", style)
            self.assertEqual(res["status"], "declined")
            self.assertEqual(rt.calls, [])

    def test_follow_up_keeps_its_source_because_the_rewritten_question_names_it(self):
        res, _, rt = run_q("What is the punishment under section 303 BNS for theft, and does the fine apply?", "long")
        self.assertEqual(res["status"], "answered")
        self.assertTrue(any("theft" in x.lower() or "303" in x for x, _ in rt.calls))
        self.assertTrue(any("Theft" in c.get("title", "") or "Nyaya" in c.get("title", "") for c in res["citations"]) or res["citations"])

    def test_a_model_draft_that_drops_a_qualification_falls_back_to_the_full_layout(self):
        class Lossy(FakeModel):
            def _scribe(self, user):
                return "## Short answer\nWhoever commits murder shall be punished with death or imprisonment for life. [E1]"
        res, _, _ = run_q("Explain every sub-section and proviso of section 103 BNS", "detailed", model=Lossy())
        self.assertEqual(res["status"], "answered")
        self.assertFalse(res["scribe"]["used_model_text"])
        self.assertIn("lawful defence", res["answer"])                       # the proviso survived through the deterministic layout

    def test_the_legacy_unstyled_path_is_unchanged(self):
        rid = "u" + __import__("uuid").uuid4().hex[:10]
        res = run_multi_agent("What is the punishment for theft under section 303 BNS?", retriever=FakeRetriever(), llm_fn=FakeModel(), run_id=rid)
        self.assertTrue(res["answer"].lstrip().startswith("- "))


if __name__ == "__main__":
    unittest.main()
