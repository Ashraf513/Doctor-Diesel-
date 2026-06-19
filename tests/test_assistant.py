"""Unit tests for the /assistant router & orchestration (src.integration.router)."""

from unittest.mock import MagicMock, patch

from src.integration import router

# ── Routing ─────────────────────────────────────────────────────────────────


def test_route_numeric_input_is_sensor_data():
    assert router.route_input("1, 2, 3, 4, 5") == "sensor_data"


def test_route_text_is_question():
    # Deterministic: non-numeric input is a question (no LLM call involved).
    assert router.route_input("how do I change the oil filter?") == "question"


# ── Sensor-data path (severity bands) ────────────────────────────────────────

_ARTIFACTS = {
    "pipeline": MagicMock(),
    "clf": MagicMock(),
    "reg": MagicMock(),
    "encoder": MagicMock(),
    "store": MagicMock(),
    "fault_map": {"Compression": ["Low Power"]},
}


def _patch_sensor(fault_type, severity, repair="**Inspection Steps**\n1. Check X [Low Power]."):
    """Patch the ML + RAG calls the sensor path makes."""
    return (
        patch.object(router, "normalize_features", return_value=[0.0] * 84),
        patch.object(
            router,
            "predict_fault",
            return_value={"fault_type": fault_type, "confidence": 0.9, "severity": severity},
        ),
        patch.object(router, "retrieve_for_fault", return_value=[{"section_title": "Low Power"}]),
        patch.object(
            router,
            "generate_repair_summary",
            return_value={"repair_summary": repair, "sources": ["Low Power"]},
        ),
    )


def test_sensor_normal_reports_no_severity():
    p1, p2, p3, p4 = _patch_sensor("Normal", 0.0)
    with p1, p2, p3, p4:
        out = router.handle_sensor_input("0 0 0", _ARTIFACTS)
    assert out["path"] == "sensor_data"
    assert out["severity_band"] == "normal"
    assert out["urgency"] == "NONE"
    assert "operating normally" in out["answer"].lower()
    assert "Sources Used:" in out["answer"]


def test_sensor_low_severity_uses_inspect_focus():
    p1, p2, p3, p4 = _patch_sensor("Compression", 12.5)
    with p1, p2, p3, p4 as gen:
        out = router.handle_sensor_input("...", _ARTIFACTS)
    assert out["severity_band"] == "low"
    assert out["fault_type"] == "Compression"
    assert "12.5%" in out["answer"]
    assert "Severity Status" in out["answer"] and "Sources Used:" in out["answer"]
    # Low severity must request the inspect/precautions focus.
    assert gen.call_args.kwargs.get("focus") == "inspect"
    # Two-axis: a Compression fault at 12.5% is display-band "low" but pages HIGH,
    # and the answer must surface that urgency.
    assert out["urgency"] == "HIGH"
    assert "**Urgency:** HIGH" in out["answer"]


def test_sensor_high_severity_uses_solve_focus():
    p1, p2, p3, p4 = _patch_sensor("Fuel", 35.0)
    with p1, p2, p3, p4 as gen:
        out = router.handle_sensor_input("...", _ARTIFACTS)
    assert out["severity_band"] == "high"
    assert gen.call_args.kwargs.get("focus") == "solve"
    assert "35%" in out["answer"]
    assert out["urgency"] == "HIGH"


def test_sensor_low_without_manual_degrades_gracefully():
    no_store = {**_ARTIFACTS, "store": None}
    p1, p2, _, _ = _patch_sensor("Compression", 10.0)
    with p1, p2:
        out = router.handle_sensor_input("...", no_store)
    assert out["severity_band"] == "low"
    assert "unavailable" in out["answer"].lower()
    assert out["sources"] == []


# ── Question path (RAG, web fallback) ────────────────────────────────────────


def test_question_covered_by_manual():
    chunks = [{"section_title": "Low Power", "score": 0.9, "text": "..."}]
    with (
        patch.object(router, "retrieve", return_value=chunks),
        patch.object(
            router,
            "generate_answer",
            return_value={"answer": "Check the fuel supply [Low Power].", "sources": ["Low Power"]},
        ),
        patch.object(router, "web_search_enabled", return_value=True),
        patch.object(router, "web_search_answer") as web_call,
    ):
        out = router.handle_question("why low power?", _ARTIFACTS)
    assert out["used_web_search"] is False
    assert out["sources"] == ["Low Power"]
    assert "Sources Used:" in out["answer"]
    web_call.assert_not_called()  # manual covered it → no web search


def test_question_uncovered_falls_back_to_web():
    with (
        patch.object(router, "retrieve", return_value=[]),  # nothing retrieved → uncovered
        patch.object(
            router, "generate_answer", return_value={"answer": "[General knowledge] ...", "sources": []}
        ),
        patch.object(router, "web_search_enabled", return_value=True),
        patch.object(
            router,
            "web_search_answer",
            return_value={"answer": "Per the spec sheet ...", "sources": ["https://example.com/spec"]},
        ),
    ):
        out = router.handle_question("what is the torque spec for a competitor engine?", _ARTIFACTS)
    assert out["used_web_search"] is True
    assert out["sources"] == ["https://example.com/spec"]
    assert "https://example.com/spec" in out["answer"]


def test_question_uncovered_web_disabled_keeps_general_knowledge():
    with (
        patch.object(router, "retrieve", return_value=[]),
        patch.object(
            router,
            "generate_answer",
            return_value={"answer": "[General knowledge] Some guidance.", "sources": []},
        ),
        patch.object(router, "web_search_enabled", return_value=False),
        patch.object(router, "web_search_answer") as web_call,
    ):
        out = router.handle_question("an obscure question", _ARTIFACTS)
    assert out["used_web_search"] is False
    assert out["sources"] == []
    assert "General knowledge" in out["answer"]
    web_call.assert_not_called()


def test_question_web_failure_degrades_to_manual_answer():
    with (
        patch.object(router, "retrieve", return_value=[]),
        patch.object(
            router, "generate_answer", return_value={"answer": "[General knowledge] X.", "sources": []}
        ),
        patch.object(router, "web_search_enabled", return_value=True),
        patch.object(router, "web_search_answer", side_effect=RuntimeError("search down")),
    ):
        out = router.handle_question("q", _ARTIFACTS)
    # Web is an enhancement; its failure must not fail the request.
    assert out["used_web_search"] is False
    assert "General knowledge" in out["answer"]
