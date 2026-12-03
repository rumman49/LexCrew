"""Lenient JSON parsing and shape coercion for small-model output."""
import os, sys, tempfile, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("AGENT_STATE_DIR", tempfile.mkdtemp(prefix="agents_jf_"))
from app.agents.jsonfix import coerce, parse_lenient
from app.agents.schemas import AnalysisOutput, OpposingOutput, PlanOutput, ExplainerOutput


class ParseTests(unittest.TestCase):
    def test_plain_fenced_and_prose(self):
        self.assertEqual(parse_lenient('{"a": 1}'), {"a": 1})
        self.assertEqual(parse_lenient('```json\n{"a": 1}\n```'), {"a": 1})
        self.assertEqual(parse_lenient('Here you go: {"a": [1, 2,],} thanks'), {"a": [1, 2]})
        self.assertEqual(parse_lenient('<think>hmm {x}</think>{"a": 1}'), {"a": 1})

    def test_truncated_drops_unfinished_item_never_completes_it(self):
        raw = ('{"claims": [{"text": "Murder is punished with death", "evidence_ids": ["E1"], "quote": "punished with death"},'
               ' {"text": "Another claim that was cut o')
        d = parse_lenient(raw)
        self.assertEqual(len(d["claims"]), 1)
        self.assertEqual(d["claims"][0]["evidence_ids"], ["E1"])

    def test_truncated_inside_key_and_nested(self):
        d = parse_lenient('{"objections": [{"issue": "x", "severity": "high", "evidence_ids": ["E1"]}, {"issue": "y", "sever')
        self.assertEqual([o["issue"] for o in d["objections"]], ["x"])

    def test_garbage_raises(self):
        with self.assertRaises(ValueError):
            parse_lenient("I cannot answer that.")


class CoerceTests(unittest.TestCase):
    def test_claims_as_strings_and_string_ids(self):
        m = AnalysisOutput.model_validate(coerce({"claims": ["Plain string claim here",
                    {"claim": "Dict claim", "evidence": "e1, [E2]", "quote": ["a b", "c d"]}], "caveats": "one"}))
        self.assertEqual(m.claims[0].text, "Plain string claim here")
        self.assertEqual(m.claims[1].evidence_ids, ["E1", "E2"])
        self.assertEqual(m.claims[1].quote, "a b c d")
        self.assertEqual(m.caveats, ["one"])

    def test_bare_list_and_empty_items_dropped(self):
        m = AnalysisOutput.model_validate(coerce([{"text": "A real claim", "evidence_ids": ["E1"]}, {"text": ""}, None]))
        self.assertEqual(len(m.claims), 1)

    def test_objection_shapes(self):
        m = OpposingOutput.model_validate(coerce({"objections": ["just text", {"objection": "x", "severity": "CRITICAL", "evidence": 3}]}))
        self.assertEqual((m.objections[1].severity, m.objections[1].evidence_ids), ("low", ["E3"]))

    def test_plan_and_explainer(self):
        self.assertEqual(PlanOutput.model_validate(coerce({"topics": "criminal", "sub_questions": []})).topics, ["criminal"])
        self.assertEqual(ExplainerOutput.model_validate(coerce({"explanation": ["l1", "l2"]})).explanation, "l1\nl2")

    def test_coercion_does_not_create_support(self):
        # a claim with no evidence stays a claim with no evidence: the citation checker will reject it
        m = AnalysisOutput.model_validate(coerce({"claims": ["Murder is punishable by death"]}))
        self.assertEqual(m.claims[0].evidence_ids, [])


if __name__ == "__main__":
    unittest.main()
