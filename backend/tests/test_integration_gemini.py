"""Optional live integration test using a real GEMINI_API_KEY."""

import os
import pytest

from backend.app.config import Settings
from backend.app.services.llm_service import GeminiService


@pytest.mark.skipif(
    not os.getenv("GEMINI_API_KEY", "").strip(),
    reason="GEMINI_API_KEY not set; skipping live Gemini API integration test.",
)
def test_live_gemini_requirement_extraction():
    settings = Settings(
        GEMINI_API_KEY=os.environ["GEMINI_API_KEY"],
        GEMINI_MODEL=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
    )
    svc = GeminiService(settings=settings)
    sample_doc = (
        "[Page 1]\n"
        "REQ-001: Commercial auto policies require a minimum fleet of 2 vehicles "
        "and a Combined Single Limit liability coverage of $1,000,000 per occurrence."
    )
    batch = svc.extract_requirements(sample_doc, filename="live_test.pdf")
    assert len(batch.requirements) >= 1
    assert batch.requirements[0].source_page == 1
