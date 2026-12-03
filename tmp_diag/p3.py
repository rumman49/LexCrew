p="backend/app/rag/rag_pipeline.py"
s=open(p,encoding="utf-8").read()
a='''    # If no relevant statutory context was retrieved from the database, decline directly without hallucinating'''
b='''    # An ambiguous accusation gets one clarifying question on every answer path (the multi-agent run has the same gate), so the
    # older /ask, /agent/ask and fallback paths never build a criminal case on a guess.
    try:
        from app.agents.clarify import needs_clarification
        ask = needs_clarification(clean_q)
    except Exception:
        ask = None
    if ask:
        return {"query": query, "answer": ask, "citations": [], "provider": provider or settings.DEFAULT_LLM_PROVIDER,
                "documents_count": 0, "needs_clarification": True}

    # If no relevant statutory context was retrieved from the database, decline directly without hallucinating'''
assert a in s; s=s.replace(a,b,1); open(p,"w",encoding="utf-8").write(s)

p="backend/tests/test_legal_transition.py"
s=open(p,encoding="utf-8").read()
a="    def test_modality_not_in_the_text_is_rejected(self):"
b='''    def test_older_answer_paths_also_clarify_instead_of_guessing(self):
        from app.rag.rag_pipeline import run_legal_rag_chain
        r = run_legal_rag_chain("Someone has accused me of robbing money and charging me more of it.", retrieved_documents=[])
        self.assertTrue(r["needs_clarification"])
        self.assertIn("what this is about", r["answer"])
        self.assertEqual(r["citations"], [])

    def test_modality_not_in_the_text_is_rejected(self):'''
assert a in s; s=s.replace(a,b,1); open(p,"w",encoding="utf-8").write(s)
