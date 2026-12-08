"""Optional live integration test verifying real official regulatory and insurer PDF acquisition."""

import os
import pytest

from backend.app.config import Settings
from backend.app.database.database import init_db
from backend.app.services.source_service import SourceService


@pytest.mark.skipif(
    os.getenv("RUN_LIVE_SOURCE_TESTS", "") != "1",
    reason="Set RUN_LIVE_SOURCE_TESTS=1 to run live network retrieval against official regulatory/insurer sources.",
)
def test_live_official_source_acquisition(tmp_path):
    db_path = str(tmp_path / "live_sources.db")
    init_db(db_path)
    settings = Settings(
        DATABASE_URL=f"sqlite:///{db_path}",
        CHROMA_PATH=str(tmp_path / "chroma"),
        KNOWLEDGE_DIR=str(tmp_path / "knowledge"),
        SOURCE_RATE_LIMIT_SECONDS=0.5,
    )
    svc = SourceService(settings=settings, db_path=db_path)
    sources = svc.seed_official_sources()

    dfs = next(s for s in sources if "act-and-policies" in s["source_url"])
    hdfc = next(s for s in sources if "download/policy-wordings/health" in s["source_url"])

    dfs_sync = svc.sync_source(dfs["source_id"], max_documents=1)
    assert dfs_sync["acquired_count"] == 1

    hdfc_sync = svc.sync_source(hdfc["source_id"], max_documents=3)
    assert hdfc_sync["acquired_count"] >= 3
