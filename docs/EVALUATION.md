# InsureFlow AI Evaluation Methodology & Results

## Evaluation Dataset

The manually authored evaluation dataset ([dataset_builder.py](file:///Users/tallurisandeep/InsureFlow%20AI/backend/app/evaluation/dataset_builder.py) / [evaluation_dataset.json](file:///Users/tallurisandeep/InsureFlow%20AI/backend/app/evaluation/evaluation_dataset.json)) contains **52 human-reviewable test cases** across 10 required dimensions:

1. Coverage identification (6 cases)
2. Exclusion identification (6 cases)
3. Policy eligibility (5 cases)
4. Waiting periods (5 cases)
5. Coverage limits (5 cases)
6. Missing information (5 cases)
7. Regulatory references (5 cases)
8. Conflicting clauses (5 cases)
9. Document version differences (5 cases)
10. Evidence retrieval (5 cases)

Every case specifies `question`, `expected_answer`, `expected_source_document`, `expected_page_or_section`, `expected_evidence`, `category`, and `human_reviewed_status`.

## Measured Evaluation Results (`all-MiniLM-L6-v2`, `top_k = 3`)

Executed against the live workspace ChromaDB store containing **6 real official documents (246 chunks)** and **5 controlled synthetic benchmark documents (14 structured records)**:

| Metric | Observed Value |
|---|---|
| Total Cases | 52 |
| Passed Cases | 45 |
| Failed Cases | 7 |
| Retrieval Precision@3 | 0.2949 |
| Retrieval Recall@3 | 0.8462 |
| Evidence Attribution Accuracy | 0.8846 |
| Structured Extraction / Keyword Grounding Accuracy | 0.8846 |
| Unsupported Claim Rate | 0.1154 |
| Missing Information Detection Rate | 1.0000 |
| Conflict Detection Rate | 1.0000 |

### Observations

- The 7 failed cases in the mixed-corpus run occur when short/specific synthetic benchmark queries retrieve dense real regulatory or policy wording chunks within `top_k=3` ahead of the synthetic target chunk, or when metadata-only questions (e.g., missing UIN/date on `synthetic_incomplete_draft_policy.pdf`) require querying the SQLite metadata gaps endpoint rather than semantic chunk matching alone.
- `Precision@3` is 0.2949 primarily because each benchmark question maps to 1–2 relevant chunks out of 3 returned (`1/3 = 0.333` ceiling for single-passage facts), whereas `Recall@3` reaches `0.8462`.

## Reproducing Evaluation Results

### Via API / Dashboard

```bash
.venv/bin/uvicorn backend.app.main:app --host 0.0.0.0 --port 8000
```

Open `http://localhost:8000/`, navigate to **Evaluation Dashboard**, and click **Run Evaluation Suite** (or `POST /api/evaluation/run`).

### Via Automated Tests

```bash
.venv/bin/pytest -v backend/tests/test_evaluation_and_quality.py
```

---

## Claim-Level Grounded Answer Evaluation Suite (32 Cases)

To evaluate factual grounding independently of retrieval keyword overlap and self-reported LLM confidence, [answer_eval_dataset.py](file:///Users/tallurisandeep/InsureFlow%20AI/backend/app/evaluation/answer_eval_dataset.py) / [answer_eval_dataset.json](file:///Users/tallurisandeep/InsureFlow%20AI/backend/app/evaluation/answer_eval_dataset.json) defines **32 human-reviewed question cases** (`ANS-001` through `ANS-032`) executed by [AnswerEvaluationService](file:///Users/tallurisandeep/InsureFlow%20AI/backend/app/services/answer_evaluation_service.py):

- **Grounded Policy Facts (`ANS-001`–`ANS-012`)**: Coverage limits, eligibility ages, waiting periods, exclusions, pre-authorization, and renewals on `synthetic_health_shield_wording_v1.pdf`.
- **Regulatory References (`ANS-013`–`ANS-016`)**: Free-look, grace period, and grievance SLAs on `synthetic_irdai_reference_benchmark.pdf`.
- **Conflicting Documents (`ANS-017`–`ANS-021`)**: Policy-vs-brochure contradictions (`include_brochures=True`) and `v1.0` vs `v2.0` differences.
- **Missing Info & Draft Policies (`ANS-022`–`ANS-025`)**: Unresolved placeholders (`TBD`, `pending clarification`) and boundary scenarios on `synthetic_incomplete_draft_policy.pdf`.
- **Insufficient Evidence (`ANS-026`–`ANS-030`)**: Out-of-corpus queries that must return `overall_status = "insufficient_evidence"`.
- **Real Official Unverified Extractions (`ANS-031`–`ANS-032`)**: Official HDFC ERGO documents (`verification_status = "unverified"`, `data_origin = "real_official"`) that must surface `unverified_evidence` warnings.

### Measured Claim-Level Results (Live `all-MiniLM-L6-v2` + Real SQLite/Chroma Store + Mock LLM)

Executed against a snapshot copy of `data/insureflow.db` and `data/chroma` (`evaluation_mode = "mock_llm"`, `GEMINI_API_KEY` unset):

| Metric | Observed Value |
|---|---|
| Evaluation Mode | `mock_llm` (`EvalGroundedMockLLM`) |
| Verification Method | `deterministic_provenance_numeric_polarity` (not semantic NLI entailment) |
| Total Cases | 32 |
| Total Factual Claims Checked | 37 |
| Claim Support Rate | 1.0000 |
| Evidence Attribution Accuracy | 1.0000 |
| Exact Citation Correctness (Doc + Canonical 1-Based Page) | 0.9459 (35/37) |
| Claim Verification Rejection Rate (`unsupported_claim_rate`) | 0.0000 |
| Conflict Reporting Accuracy | 1.0000 |
| Conflict Detection Precision | 1.0000 (TP=5, FP=0) |
| Conflict Detection Recall | 1.0000 (TP=5, FN=0) |
| Insufficient Evidence Accuracy | 1.0000 |
| Answer Completeness | 1.0000 |

### Known Limitations & Honest Notes

- **Mocked vs. Live Gemini Claim Evaluation**: Because `GEMINI_API_KEY` is not set in the local environment, both unit tests and the local `all-MiniLM-L6-v2` claim evaluation run used `EvalGroundedMockLLM` (`evaluation_mode = "mock_llm"`); live Gemini generative paraphrase accuracy requires running `GEMINI_API_KEY="your_key" .venv/bin/pytest -v backend/tests/test_integration_grounded_gemini.py`.
- **Verification Scope (No Semantic NLI Entailment)**: Independent claim verification checks cited `evidence_id` validity, product/version appropriateness, numeric figure consistency, polarity alignment, and propositional token overlap against source excerpts; it is deterministic provenance/lexical verification rather than neural NLI entailment.
- **Conflict Classification Distinctions**: Unrelated or complementary statutory documents (such as separate IRDAI regulations sharing generic legal vocabulary and sub-clause numbering) are surfaced in `related_documents` rather than `conflicting_evidence`. Ambiguous discrepancies are marked `potential_conflict` with `human_review_required = true`, explicit brochure precedence uses `precedence_rule`, and direct sentence-level opposing provisions use `confirmed_conflict`.
- **Remaining 2/37 Multi-Conflict Page Cross-Hits (`0.9459` Exact Citation Correctness)**: Both remaining cases occur on `ANS-017` and `ANS-018` where `synthetic_health_shield_wording_v1.pdf` contains conflicting clauses with the same brochure on both Page 1 (Ambulance Cover) and Page 2 (Dental Implants), so `CLM-002` reports the companion conflict passage from the adjacent wording page.

```bash
.venv/bin/pytest -v backend/tests/test_grounded_answers.py backend/tests/test_answer_evaluation.py
```
