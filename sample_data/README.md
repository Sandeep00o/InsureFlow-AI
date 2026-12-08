# Sample Synthetic Insurance Documents

This directory includes a generator script that creates synthetic PDF business requirement documents for testing and demonstrating **InsureFlow AI**.

## Generate Sample PDFs

Run from the repository root:

```bash
.venv/bin/python sample_data/generate_sample_pdfs.py
```

This creates two synthetic PDFs:
1. `commercial_auto_requirements.pdf`: A complete 2-page Commercial Auto policy administration requirements specification covering eligibility, coverage limits, premium calculation, telematics discounts, FNOL claims, exclusions, renewals, and compliance.
2. `health_benefits_draft_gaps.pdf`: A draft specification intentionally containing ambiguous (`TBD` / `pending clarification`) and conflicting requirements to demonstrate InsureFlow AI's deterministic validation and conditional LangGraph routing.
