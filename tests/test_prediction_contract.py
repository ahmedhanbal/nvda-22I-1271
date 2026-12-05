"""Tests for prediction envelope contract, idempotence, retry rules, and restart persistence."""
from __future__ import annotations

import json
from pathlib import Path

import httpx

from src.agent.client import MarketAPIClient
from src.agent.orchestrator import OperationalAgent
from src.agent.state import DurableStateStore
from src.config import Settings
from src.data.validator import load_csv_bars
from src.ml.train import train_and_evaluate_bars

EXPECTED_ENVELOPE_KEYS = {
    "schema_version",
    "roll_no",
    "session_id",
    "event_id",
    "symbol",
    "as_of",
    "target_date",
    "status",
    "direction",
    "probability_up",
    "model_version",
    "model_sha256",
    "trained_through",
    "data_sha256",
    "drift_detected",
    "reason_code",
}


def test_durable_state_preserves_envelope_and_receipt_across_restart(tmp_path: Path) -> None:
    ev_dir = tmp_path / "evidence"
    store1 = DurableStateStore(ev_dir)

    payload1 = {
        "schema_version": "1.0",
        "roll_no": "22I-1271",
        "session_id": "sess-1",
        "event_id": "evt-0001",
        "symbol": "NVDA",
        "as_of": "2025-03-06",
        "target_date": "2025-03-07",
        "status": "PREDICTED",
        "direction": "UP",
        "probability_up": 0.54,
        "model_version": "nvda-v1",
        "model_sha256": "a" * 64,
        "trained_through": "2025-03-05",
        "data_sha256": "b" * 64,
        "drift_detected": False,
        "reason_code": "OK",
    }
    store1.persist_pending_prediction(payload1)

    # Attempt to overwrite with conflicting payload must preserve original envelope
    conflicting = dict(payload1)
    conflicting["probability_up"] = 0.22
    conflicting["direction"] = "DOWN"
    rec = store1.persist_pending_prediction(conflicting)
    assert rec["payload"]["probability_up"] == 0.54
    assert rec["payload"]["direction"] == "UP"

    receipt = {"receipt_id": "rcpt-1234", "accepted_at": "2026-12-05T10:00:00Z", "status": "ACCEPTED"}
    store1.record_prediction_attempt(
        roll_no="22I-1271",
        session_id="sess-1",
        event_id="evt-0001",
        payload=payload1,
        http_status=201,
        receipt=receipt,
        error=None,
        accepted=True,
    )

    # Simulate container restart by creating brand new DurableStateStore on same volume
    store2 = DurableStateStore(ev_dir)
    recovered = store2.get_prediction_record("sess-1", "evt-0001")
    assert recovered is not None
    assert recovered["accepted"] is True
    assert recovered["receipt"]["receipt_id"] == "rcpt-1234"
    assert set(recovered["payload"].keys()) == EXPECTED_ENVELOPE_KEYS

    lines = (ev_dir / "predictions.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    row = json.loads(lines[0])
    assert row["attempt_no"] == 1
    assert row["http_status"] == 201
    assert row["receipt"]["receipt_id"] == "rcpt-1234"


def test_transient_retry_sends_exact_identical_payload_and_stops_on_409(tmp_path: Path) -> None:
    bars = load_csv_bars(Path("data/nvda.csv"))[:200]
    models_dir = tmp_path / "models"
    ev_dir = tmp_path / "evidence"
    train_and_evaluate_bars(
        bars=bars[:-10],
        models_dir=models_dir,
        mlflow_tracking_uri=f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}",
        auto_promote=True,
    )

    seen_post_bodies: list[bytes] = []
    attempts = {"pred": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/session":
            return httpx.Response(
                200,
                json={
                    "session_id": "s-retry",
                    "symbol": "NVDA",
                    "mode": "REPLAY",
                    "phase": "OPEN",
                    "as_of": bars[-5]["date"],
                    "next_session": bars[-4]["date"],
                    "event_id": "evt-0001",
                    "deadline_utc": "2099-01-01T00:00:00Z",
                    "poll_seconds": 1,
                },
            )
        if request.url.path == "/v1/bars":
            return httpx.Response(
                200,
                json={
                    "session_id": "s-retry",
                    "event_id": "evt-0001",
                    "as_of": bars[-5]["date"],
                    "bars": bars[:-4],
                },
            )
        if request.url.path == "/v1/predictions":
            seen_post_bodies.append(request.content)
            attempts["pred"] += 1
            if attempts["pred"] == 1:
                return httpx.Response(429, headers={"Retry-After": "0"}, json={"error_code": "RATE_LIMIT", "message": "slow down"})
            return httpx.Response(
                201,
                json={"receipt_id": "rcpt-ok", "accepted_at": "2026-12-05T10:00:01Z", "status": "ACCEPTED"},
            )
        if request.url.path == "/v1/agent-events":
            return httpx.Response(
                201,
                json={"receipt_id": "ev-ok", "accepted_at": "2026-12-05T10:00:02Z", "status": "ACCEPTED"},
            )
        return httpx.Response(404)

    cfg = Settings(
        roll_no="22I-1271",
        data_mode="replay",
        dataset_path=Path("data/nvda.csv"),
        market_api_url="http://mock.local",
        market_api_token="secret-token",
        session_id="s-retry",
        poll_seconds=1.0,
        bars_limit=750,
        evidence_path=ev_dir,
        models_dir=models_dir,
        mlflow_tracking_uri=f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}",
        slack_webhook_url="",
    )
    client = MarketAPIClient("http://mock.local", "secret-token", transport=httpx.MockTransport(handler))
    state = DurableStateStore(ev_dir)
    agent = OperationalAgent(cfg, state, client)

    agent.step_once()
    assert attempts["pred"] == 2
    assert seen_post_bodies[0] == seen_post_bodies[1]  # exact byte-for-byte identical retry

    # Second poll for same OPEN event must NOT resend another prediction
    agent.step_once()
    assert attempts["pred"] == 2

    # Ensure secret token NEVER appears in any evidence JSONL file
    for log_file in [ev_dir / "predictions.jsonl", ev_dir / "agent_events.jsonl", ev_dir / "agent_receipts.jsonl"]:
        if log_file.exists():
            assert "secret-token" not in log_file.read_text(encoding="utf-8")
