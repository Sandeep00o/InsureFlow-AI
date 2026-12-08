"""Tests for human approvals, duplicate prevention, SQLite persistence, and reports."""

from backend.app.services.approval_service import ApprovalService
from backend.app.services.report_service import ReportService
from backend.tests.conftest import make_pdf_bytes


def test_approval_rejection_duplicate_prevention_and_persistence(test_env):
    client = test_env["client"]
    db_path = test_env["db_path"]

    pdf_bytes = make_pdf_bytes(
        [
            "Commercial auto coverage is eligible only for registered businesses operating fleets "
            "between 2 and 150 commercial vehicles. Combined Single Limit (CSL) bodily injury and "
            "property damage liability coverage must default to $1,000,000 per occurrence."
        ]
    )
    up = client.post(
        "/api/documents/upload",
        files={"file": ("policy.pdf", pdf_bytes, "application/pdf")},
    )
    assert up.status_code == 201
    doc_id = up.json()["id"]

    run_resp = client.post(f"/api/analysis/{doc_id}/run")
    assert run_resp.status_code == 200
    analysis = run_resp.json()
    analysis_id = analysis["id"]
    assert analysis["status"] == "awaiting_approval"

    recs_resp = client.get(f"/api/analysis/{analysis_id}/recommendations")
    assert recs_resp.status_code == 200
    recs = recs_resp.json()
    assert len(recs) == 2
    assert all(r["approval_status"] == "pending" for r in recs)

    # Approve first recommendation
    rec1_id = recs[0]["id"]
    rec2_id = recs[1]["id"]
    appr = client.post(
        f"/api/recommendations/{rec1_id}/approve",
        json={"reviewer": "Alice Underwriter", "notes": "Matches filing rules."},
    )
    assert appr.status_code == 200
    assert appr.json()["approval_status"] == "approved"

    # Duplicate approval or rejection on rec1 must fail with 409 Conflict
    dup_appr = client.post(
        f"/api/recommendations/{rec1_id}/approve",
        json={"reviewer": "Bob", "notes": "Duplicate attempt"},
    )
    assert dup_appr.status_code == 409

    dup_rej = client.post(
        f"/api/recommendations/{rec1_id}/reject",
        json={"reviewer": "Bob", "notes": "Trying to flip"},
    )
    assert dup_rej.status_code == 409

    # Reject second recommendation -> completes workflow automatically via LangGraph final_report
    rej = client.post(
        f"/api/recommendations/{rec2_id}/reject",
        json={"reviewer": "Alice Underwriter", "notes": "Needs higher CSL tier."},
    )
    assert rej.status_code == 200
    assert rej.json()["approval_status"] == "rejected"

    # Verify fresh service instances (simulating server restart) read persisted state
    fresh_approvals = ApprovalService(db_path=db_path).list_recommendations()
    statuses = {r["id"]: r["approval_status"] for r in fresh_approvals}
    assert statuses[rec1_id] == "approved"
    assert statuses[rec2_id] == "rejected"

    fresh_report = ReportService(db_path=db_path).get_report(analysis_id)
    assert fresh_report["status"] == "completed"
    assert fresh_report["summary"]["approved_recommendations"] == 1
    assert fresh_report["summary"]["rejected_recommendations"] == 1
    assert len(fresh_report["test_cases"]) == 5
    assert len(fresh_report["approval_history"]) == 2

    # Verify HTTP report, dashboard summary, and audit endpoints
    http_rep = client.get(f"/api/reports/{analysis_id}")
    assert http_rep.status_code == 200
    dash = client.get("/api/dashboard/summary").json()
    assert dash["total_documents"] == 1
    assert dash["requirements_extracted"] == 2
    assert dash["pending_approvals"] == 0
    assert dash["completed_workflows"] == 1

    audit = client.get("/api/audit").json()
    event_types = {ev["event_type"] for ev in audit}
    assert "recommendation_approved" in event_types
    assert "recommendation_rejected" in event_types
    assert "analysis_completed" in event_types


def test_api_404_error_responses(test_env):
    client = test_env["client"]
    assert client.get("/api/documents/nonexistent").status_code == 404
    assert client.get("/api/analysis/nonexistent").status_code == 404
    assert client.get("/api/reports/nonexistent").status_code == 404
    assert client.post("/api/recommendations/nonexistent/approve").status_code == 404
