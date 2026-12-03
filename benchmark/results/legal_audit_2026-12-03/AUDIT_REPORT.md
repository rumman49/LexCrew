# Legal accuracy audit and repair, 2026-12-03

Scope: the multi-agent answer path (`POST /api/ask/stream` -> `agents/orchestrator.py`), local Ollama `qwen2.5:7b`, corpus `C:\agentic AI\library\acts`. The failing example was POCSO sections 19 and 21; no fix is keyed to them.

## Result

Benchmark: `benchmark/legal_regression_bench.py`, 21 questions (33 runs with the extra styles), gold read from the corpus text, deterministic scoring. One run each, before and after; a 7B model varies between runs, so treat differences of a few points as noise.

| Measure | Before | After |
|---|---|---|
| Overall score, Detailed (default) | 63.6% | 92.5% (91.5% after the pocso-7 correction below) |
| Fully correct (strict), Detailed | 14.3% | 76.2% |
| Overall score, all 33 runs | 67.2% | 91.2% |
| Retrieval recall / precision / MRR | 73.5 / 64.2 / 73.5 | 94.1 / 86.8 / 88.2 |
| Answer correctness | 65.6% | 89.3% |
| Citation completeness / precision | 86.5 / 92.3 | 91.1 / 100 |
| Irrelevant source cited | 3.8% | 0% |
| Unsupported durations or section numbers | 0% | 0% |
| Expected outcome (answer, clarify, decline) | 81.0% | 95.2% |
| Writer agent's text accepted | 8.3% | 36.0% |
| Simple English produced | 0% | 66.7% |
| By style: short / detailed / long / simple / structured | 82.6 / 63.6 / 75.2 / 68.3 / 67.3 | 79.8 / 92.5 / 96.7 / 90.2 / 88.9 |
| Seconds per answer | 19.0 | 27.1 |

Caveats on these numbers:
- The "before" format component (10% of a score) was checked against the new headings, so "before" is understated by up to 10 points on answered items.
- pocso-7 ("Who must report a suspected POCSO offence?") was scored 0.80 but is wrong: it answers from section 20 only (media, hotel, hospital staff) and never states the section 19 rule that any person must report. The gold regex `any person` matched "any personnel"; the regex is fixed in the question file. Corrected by hand, that item is about 0.60 and Detailed is about 91.5%.
- The set is small and 14 of 21 questions are POCSO. It is a regression set, not proof of 90% legal accuracy across the corpus.
- Unit tests: 286 pass (278 before; 3 updated for the new layout and echo rule, 5 added; `test_legal_transition` also grew by 3 tests during the session from an edit outside this work).

## Problems found, root causes, fixes

| # | Problem (evidence) | Root cause | Fix | Status |
|---|---|---|---|---|
| 1 | Scribe never wrote the answer; Simple English never produced | Scribe and Explainer shared the 3-call analysis budget, already spent by analysis, opposing counsel and revision | Each gets its own call (`orchestrator.py`) | Fixed, verified |
| 2 | "Who must report a suspected POCSO offence?" declined | "POCSO" was not an Act alias; candidates were drawn from the whole corpus and restricted to the Act afterwards; the 0.62 second-stage gate rejects correct sections of a named Act (section 19 scored 0.557) | POCSO alias; own candidate lists for a named Act; gate 0.55 when the Act is named (`legal_refs.py`, `hybrid_retriever.py`) | Fixed, verified. Off-topic questions that name an Act still decline (2 checked) |
| 3 | Section 19 missing for the school-staff question | Cross-references were followed from the first result only (section 23) | Followed from the three leading results of the lead's Act | Fixed, verified |
| 4 | "Sections 19 and 21" answered from the IPC | The planner model added "of the Indian Penal Code" to a sub-question | Sub-questions that add an Act or section number are dropped (`research._adds_law`) | Fixed, verified |
| 5 | "Purpose of Section 23?" answered from the Water Act | Bare section number, several Acts match, first one answered | One clarifying question (`clarify.ambiguous_provision`) | Fixed for Section 23. "Sections 19 and 21" now declines instead of clarifying: acceptable, not ideal |
| 6 | Direct answer ("Yes, school staff are liable") rejected as "restates the question" | Echo filter dropped it even with supporting claims | Kept as the direct answer when other verified claims exist | Fixed, verified |
| 7 | "six months and with fine" accepted (the Act says "or with fine or with both") | Word-overlap verification cannot see and/or | `verify._fine_conjunction_problems` | Fixed, unit-tested; not seen again in the after run |
| 8 | Correct "No, a child cannot be punished" held back | Negation check compared exact words ("cannot" vs "shall not") | Passes when the claim's own verified quote is negative | Fixed, unit-tested |
| 9 | Answers left out the penalty or the sub-section | The 7B analyst writes thin claims | Verbatim sentences of each cited provision are added under "Relevant law" (`orchestrator._statute_text`); analysis and opposing-counsel prompts rewritten (claim roles, general words cover unnamed persons, keep sub-sections apart) | Partly fixed: see limitations |
| 10 | Layout was Short answer / Details / Important | By design | Issue / Short answer / Relevant law / Application / Conclusion / Important; Structured = Issue / Rule / Application / Conclusion | Fixed, verified (format 92.9%) |
| 11 | Writer draft rejected for citing "2012" or the section number | Gate counted numbers from the source label as invented | Source labels count as allowed numbers | Fixed |

Working correctly and left unchanged: ingestion, chunking and metadata (POCSO section 19 is seven sub-section chunks merged at retrieval, section 21 is one chunk with all three sub-sections, page numbers present); the index and databases (nothing reindexed, nothing written); exact provision lookup; the decline gates; citation tag validation; human-review triage.

## Remaining limitations

1. **Lead claim can come from the wrong provision.** pocso-7 answered from section 20 instead of section 19, and the Short style still omits the penalty on two questions (79.8%, below before). The lead is whatever the analyst labels "answer"; nothing checks that it rests on the best-matching provision.
2. **A false paraphrase can still pass.** "School staff are specifically mentioned in section 20" was verified (they are not). Verification is quote and word overlap, not entailment. An entailment check needs a second model, which the Qwen-only rule currently rules out.
3. **Added statute sentences are sometimes off-point** (section 19(3) and 19(5) in the school-staff answer), which makes "Relevant law" longer than it should be and leans toward copied text.
4. **The writer agent's draft passes its gate in 36% of answers**; the rest use the deterministic layout, whose Conclusion is a fixed sentence.
5. **Named-Act gate is thin**: section 19 passed at 0.5502 against 0.55. Calibrated on a handful of queries.
6. **Simple English** failed validation in one of three runs and dropped "six months" in two; Flesch 29 to 51 is still hard reading.
7. No judgments are indexed, so "relevant judgments" in Long answers is not testable.
8. No independent LLM judge was run; scoring is deterministic gold only.

## Next steps

1. Choose the lead claim by the retrieval rank of its provision, and require a punishment question's short answer to carry a duration.
2. Rank the added statute sentences by sub-section relevance, or limit them to sub-sections a verified claim quotes.
3. Widen the regression set beyond POCSO (the existing `answer_questions.json` has 85 items) and run each question three times.
4. Run `benchmark/answer_bench.py` to confirm no regression on the older set (not run in this session).
