"""Tests for synthetic dataset generation, 52-case evaluation metrics, and data quality dashboard."""

from backend.app.evaluation.dataset_builder import load_evaluation_dataset


def test_evaluation_dataset_has_50_plus_cases_across_required_categories():
    cases = load_evaluation_dataset()
    assert len(cases) >= 50
    categories = {c["category"] for c in cases}
    required = {
        "Coverage identification",
        "Exclusion identification",
        "Policy eligibility",
        "Waiting periods",
        "Coverage limits",
        "Missing information",
        "Regulatory references",
        "Conflicting clauses",
        "Document version differences",
        "Evidence retrieval",
    }
    assert required.issubset(categories)


def test_synthetic_seed_evaluation_run_and_data_quality_endpoints(test_env):
    client = test_env["client"]

    # Seed synthetic benchmark via API
    seed = client.post("/api/knowledge/synthetic/seed")
    assert seed.status_code == 200
    assert len(seed.json()["documents"]) == 5

    # Run evaluation via API
    run = client.post("/api/evaluation/run", json={"top_k": 3})
    assert run.status_code == 200
    metrics = run.json()["metrics"]
    assert metrics["total_cases"] == 52
    assert 0.0 <= metrics["retrieval_precision_at_k"] <= 1.0
    assert 0.0 <= metrics["retrieval_recall_at_k"] <= 1.0
    assert 0.0 <= metrics["unsupported_claim_rate"] <= 1.0
    assert metrics["conflict_detection_rate"] == 1.0
    assert metrics["missing_information_detection_rate"] == 1.0

    # Summary & paginated results
    summary = client.get("/api/evaluation/summary").json()
    assert summary["has_runs"] is True
    assert summary["dataset_cases"] == 52

    results = client.get("/api/evaluation/results?category=Conflicting+clauses").json()
    assert results["total"] == 5

    # Data quality summary reflects synthetic docs, missing dates on draft, and conflicts
    dq = client.get("/api/data-quality/summary").json()
    assert dq["synthetic_documents"] == 5
    assert dq["real_official_documents"] == 0
    assert dq["documents_without_identifiable_dates"] >= 1
    assert dq["total_conflicts"] >= 1
    assert dq["conflicting_policy_versions"] >= 1
