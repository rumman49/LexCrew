"""Limitation-period anchors (rag/limitation.py): intent detection and result ordering. No corpus needed.

Run: backend\\.venv\\Scripts\\python.exe -m unittest backend.tests.test_limitation
"""
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langchain_core.documents import Document  # noqa: E402

from app.rag import limitation  # noqa: E402


def doc(act, section=None, via=None, path=None):
    meta = {"act_name": act, "section_no": section, "parent_id": path}
    if via:
        meta["retrieval_via"] = via
    return Document(page_content=f"{act} {section or path}", metadata={k: v for k, v in meta.items() if v})


class IntentTest(unittest.TestCase):
    def test_limitation_questions(self):
        for q in ("What is the limitation period for a suit under the Limitation Act?",
                  "limitation period to recover money lent",
                  "Within what time must I file a suit for specific performance of a contract?",
                  "how many years do I have to file a suit to recover possession of my property",
                  "is my claim time-barred",
                  "limitation for suit for compensation for malicious prosecution"):
            self.assertTrue(limitation.is_limitation_question(q), q)

    def test_other_questions(self):
        for q in ("What are the limitations on freedom of speech under Article 19?",
                  "What is section 103 BNS?",
                  "punishment for murder",
                  "limits of liability of a carrier"):
            self.assertFalse(limitation.is_limitation_question(q), q)


class OrderingTest(unittest.TestCase):
    def test_anchors_lead_and_duplicates_drop(self):
        anchors = [doc("The Limitation Act, 1963", path="Sch Para 10", via="limitation_schedule"),
                   doc("The Limitation Act, 1963", "3", via="limitation_section_3")]
        found = [doc("The Limitation Act, 1963", "30"), doc("The Limitation Act, 1963", "3"),
                 doc("The Limitation Act, 1963", "4"), doc("The Limitation Act, 1963", "13")]
        with mock.patch.object(limitation, "limitation_anchors", return_value=anchors):
            out = limitation.with_limitation_anchors("q", found, top_k=4)
        keys = [d.metadata.get("section_no") or d.metadata.get("parent_id") for d in out]
        self.assertEqual(keys[:2], ["Sch Para 10", "3"])
        self.assertEqual(keys.count("3"), 1)          # section 3 is not repeated
        self.assertEqual(keys[2:], ["30", "4"])        # the ordinary leaders follow (at least two kept)

    def test_no_anchors_leaves_results_unchanged(self):
        found = [doc("X Act", "1"), doc("X Act", "2")]
        with mock.patch.object(limitation, "limitation_anchors", return_value=[]):
            self.assertIs(limitation.with_limitation_anchors("q", found, top_k=4), found)

    def test_another_named_act_gets_no_anchors(self):
        # The question names the NI Act: its own period is the answer, not the Limitation Act's Schedule.
        with mock.patch("app.rag.corpus_store.get_corpus_store") as store:
            store.return_value.has_act.return_value = True
            self.assertEqual(limitation.limitation_anchors("limitation period under the NI Act for a complaint"), [])


if __name__ == "__main__":
    unittest.main()
