"""Tests for FastAPI endpoints, config validation, and full Mock Instructor Replay E2E."""
from __future__ import annotations

import json
import time
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from src.agent.client import MarketAPIClient
from src.agent.orchestrator import OperationalAgent
from src.agent.state import DurableStateStore
from src.api.app import create_app
from src.config import Settings
from src.data.validator import load_csv_bars
from src.ml.train import train_and_evaluate_bars
from src.mock_server.server import MockReplayEngine, create_mock_app


def test_config_validation_offline_vs_replay(tmp_path: Path) -> None:
    offline = Settings(
        roll_no="22I-1271",
        data_mode="offline",
        dataset_path=Path("data/nvda.csv"),
        market_api_url="",
        market_api_token="",
        session_id="",
        poll_seconds=5.0,
        bars_limit=750,
        evidence_path=tmp_path / "ev",
        models_dir=tmp_path / "models",
        mlflow_tracking_uri=f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}",
        slack_webhook_url="",
    )
    offline.validate_for_mode()  # must succeed without central credentials

    replay_missing = Settings(
        roll_no="22I-1271",
        data_mode="replay",
        dataset_path=Path("data/nvda.csv"),
        market_api_url="",
        market_api_token="",
        session_id="",
        poll_seconds=5.0,
        bars_limit=750,
        evidence_path=tmp_path / "ev",
        models_dir=tmp_path / "models",
        mlflow_tracking_uri=f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}",
        slack_webhook_url="",
    )
    with pytest.raises(ValueError, match="MARKET_API_URL"):
        replay_missing.validate_for_mode()


def test_student_fastapi_endpoints_and_prometheus_metrics(tmp_path: Path) -> None:
    bars = load_csv_bars(Path("data/nvda.csv"))[:250]
    models_dir = tmp_path / "models"
    ev_dir = tmp_path / "ev"
    mlflow_uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"

    train_and_evaluate_bars(
        bars=bars,
        models_dir=models_dir,
        mlflow_tracking_uri=mlflow_uri,
        auto_promote=True,
    )

    cfg = Settings(
        roll_no="22I-1271",
        data_mode="offline",
        dataset_path=Path("data/nvda.csv"),
        market_api_url="",
        market_api_token="",
        session_id="",
        poll_seconds=5.0,
        bars_limit=750,
        evidence_path=ev_dir,
        models_dir=models_dir,
        mlflow_tracking_uri=mlflow_uri,
        slack_webhook_url="",
    )
    app = create_app(settings=cfg, auto_start_agent=False)
    with TestClient(app) as client:
        r_health = client.get("/health")
        assert r_health.status_code == 200
        assert r_health.json() == {"status": "ok", "roll_no": "22I-1271"}

        r_ready = client.get("/ready")
        assert r_ready.status_code == 200
        assert r_ready.json()["ready"] is True
        assert r_ready.json()["model_version"] == "nvda-v1"

        r_latest = client.get("/prediction/latest")
        assert r_latest.status_code == 404

        r_status = client.get("/agent/status")
        assert r_status.status_code == 200
        body = r_status.json()
        for key in (
            "roll_no",
            "last_event_id",
            "state",
            "last_action",
            "model_version",
            "drift_detected",
            "last_receipt_id",
        ):
            assert key in body

        r_metrics = client.get("/metrics")
        assert r_metrics.status_code == 200
        text = r_metrics.text
        for metric_name in (
            "nvda_predictions_total",
            "nvda_data_validation_failures_total",
            "nvda_drift_detected",
            "nvda_model_retrains_total",
            "nvda_prediction_latency_seconds",
            "nvda_submission_failures_total",
        ):
            assert metric_name in text

        # Verify lightweight Web Control Panel & runtime replay config alternative to .env
        r_ui = client.get("/")
        assert r_ui.status_code == 200
        assert "NVDA Market Intelligence" in r_ui.text

        r_cfg0 = client.get("/config/runtime")
        assert r_cfg0.status_code == 200
        assert r_cfg0.json()["data_mode"] == "offline"
        assert r_cfg0.json()["token_configured"] is False

        r_bad = client.post(
            "/config/replay",
            json={
                "roll_no": "22I-1271",
                "market_api_url": "not-a-url",
                "market_api_token": "tok-secret-xyz",
                "session_id": "sess-ui",
            },
        )
        assert r_bad.status_code == 422

        r_set = client.post(
            "/config/replay",
            json={
                "roll_no": "22I-1271",
                "market_api_url": "https://mock-replay.local/v1",
                "market_api_token": "tok-secret-xyz",
                "session_id": "sess-ui",
                "poll_seconds": 3,
                "bars_limit": 500,
                "slack_webhook_url": "https://hooks.slack.com/services/TFAKE/BFAKE/SECRET",
            },
        )
        assert r_set.status_code == 200
        set_body = r_set.json()
        assert set_body["market_api_url"] == "https://mock-replay.local"
        assert set_body["session_id"] == "sess-ui"
        assert set_body["slack_configured"] is True
        assert "tok-secret-xyz" not in json.dumps(set_body)
        assert "BFAKE" not in json.dumps(set_body)

        r_cfg1 = client.get("/config/runtime")
        assert r_cfg1.status_code == 200
        assert r_cfg1.json()["data_mode"] == "replay"
        assert r_cfg1.json()["token_configured"] is True
        assert r_cfg1.json()["slack_configured"] is True
        assert "tok-secret-xyz" not in r_cfg1.text
        assert "BFAKE" not in r_cfg1.text

        r_stop = client.post("/config/stop")
        assert r_stop.status_code == 200
        assert r_stop.json()["status"] == "stopped"


def test_full_mock_replay_end_to_end(tmp_path: Path) -> None:
    """Exercise WAITING -> 503 retry -> INVALID_DATA abstain -> repair -> DRIFT+retrain+promote -> CLOSED -> FINISHED."""
    bars = load_csv_bars(Path("data/nvda.csv"))[:420]
    models_dir = tmp_path / "models"
    ev_dir = tmp_path / "evidence"
    mlflow_uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"

    # Offline initial training on historical prefix (before replay events)
    train_and_evaluate_bars(
        bars=bars[:-10],
        models_dir=models_dir,
        mlflow_tracking_uri=mlflow_uri,
        trigger_reason="offline_v1",
        auto_promote=True,
    )

    engine = MockReplayEngine(
        bars=bars,
        session_id="sim-e2e",
        expected_token="mock-secret",
        expected_roll_no="22I-1271",
        poll_seconds=1,
        auto_advance=True,
    )
    mock_app = create_mock_app(engine)

    transport = httpx.ASGITransport(app=mock_app)
    # Use TestClient adapter via httpx custom sync transport wrapping mock_app
    tc = TestClient(mock_app)

    class _SyncTestClientTransport(httpx.BaseTransport):
        def handle_request(self, request: httpx.Request) -> httpx.Response:
            resp = tc.request(
                method=request.method,
                url=str(request.url),
                headers=dict(request.headers),
                content=request.content,
            )
            return httpx.Response(
                status_code=resp.status_code,
                headers=dict(resp.headers),
                content=resp.content,
            )

    cfg = Settings(
        roll_no="22I-1271",
        data_mode="replay",
        dataset_path=Path("data/nvda.csv"),
        market_api_url="http://mockserver",
        market_api_token="mock-secret",
        session_id="sim-e2e",
        poll_seconds=1.0,
        bars_limit=750,
        evidence_path=ev_dir,
        models_dir=models_dir,
        mlflow_tracking_uri=mlflow_uri,
        slack_webhook_url="",
    )
    api_client = MarketAPIClient("http://mockserver", "mock-secret", transport=_SyncTestClientTransport())
    state = DurableStateStore(ev_dir)
    agent = OperationalAgent(cfg, state, api_client)

    # Drive replay until FINISHED and all evidence flushed
    for _ in range(30):
        _, should_stop = agent.step_once()
        if agent._retrain_thread is not None and agent._retrain_thread.is_alive():
            agent._retrain_thread.join(timeout=30.0)
            agent.flush_evidence_outbox()
        if should_stop:
            break
        time.sleep(0.05)

    # Verify all 5 events accepted on mock central server
    assert len(engine.predictions) == 5
    assert engine.predictions[("sim-e2e", "evt-0001")]["payload"]["status"] == "PREDICTED"
    assert engine.predictions[("sim-e2e", "evt-0002")]["payload"]["status"] == "ABSTAINED"
    assert engine.predictions[("sim-e2e", "evt-0002")]["payload"]["reason_code"] == "INVALID_DATA"
    assert engine.predictions[("sim-e2e", "evt-0003")]["payload"]["status"] == "PREDICTED"
    assert engine.predictions[("sim-e2e", "evt-0004")]["payload"]["drift_detected"] is True
    assert engine.predictions[("sim-e2e", "evt-0005")]["payload"]["status"] == "PREDICTED"

    # Verify raw malformed snapshot preserved immutably even after repair in evt-0003
    snap2 = json.loads((ev_dir / "snapshots" / "sim-e2e" / "evt-0002.json").read_text(encoding="utf-8"))
    assert snap2["bars"][-1]["close"] is None

    # Verify central operational evidence received (including DRIFT_CHECK, VALIDATE failure, RETRAIN lifecycle)
    ev_actions = {v["payload"]["action"] for v in engine.agent_events.values()}
    assert "DRIFT_CHECK" in ev_actions
    assert "VALIDATE" in ev_actions
    assert "RETRAIN_REQUESTED" in ev_actions
    assert "TRAIN" in ev_actions
    assert "QUALITY_CHECK" in ev_actions
    assert ("PROMOTE" in ev_actions) or ("REJECT" in ev_actions)

    # Verify all 3 local JSONL evidence files exist and are valid JSONL
    for fname in ("predictions.jsonl", "agent_events.jsonl", "agent_receipts.jsonl"):
        p = ev_dir / fname
        assert p.exists()
        lines = p.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) >= 1
        for line in lines:
            json.loads(line)
