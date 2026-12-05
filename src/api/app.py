"""FastAPI operational REST interface for NVDA Market Intelligence (port 8000)."""
from __future__ import annotations

import dataclasses
import logging
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

from src.agent.client import MarketAPIClient
from src.agent.orchestrator import OperationalAgent
from src.agent.state import DurableStateStore
from src.api.metrics import init_metrics, render_prometheus_metrics
from src.api.ui import CONTROL_PANEL_HTML
from src.config import Settings
from src.ml.train import train_from_csv

logger = logging.getLogger(__name__)


class ReplayConfigRequest(BaseModel):
    roll_no: str = Field(default="22I-1271", min_length=1, max_length=64)
    market_api_url: str = Field(..., min_length=1, max_length=512)
    market_api_token: str = Field(..., min_length=1, max_length=2048)
    session_id: str = Field(..., min_length=1, max_length=128)
    poll_seconds: float = Field(default=5.0, gt=0.0, le=300.0)
    bars_limit: int = Field(default=750, ge=1, le=1500)
    slack_webhook_url: str = Field(default="", max_length=1024)


def create_app(
    settings: Settings | None = None,
    client_override: MarketAPIClient | None = None,
    auto_start_agent: bool = True,
) -> FastAPI:
    initial_cfg = settings or Settings.from_env()
    config_lock = threading.RLock()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        init_metrics()
        initial_cfg.validate_for_mode()

        state = DurableStateStore(initial_cfg.evidence_path)
        client: MarketAPIClient | None = client_override
        if client is None and initial_cfg.data_mode == "replay":
            client = MarketAPIClient(
                base_url=initial_cfg.market_api_url,
                token=initial_cfg.market_api_token,
            )

        agent = OperationalAgent(settings=initial_cfg, state=state, client=client)

        # Ensure a trained versioned model is loaded on fresh deployment
        bootstrap_csv = initial_cfg.dataset_path
        if not bootstrap_csv.exists():
            alt_csv = Path("/app/data/nvda.csv")
            if alt_csv.exists():
                bootstrap_csv = alt_csv
        if agent.active_model is None and bootstrap_csv.exists():
            logger.info(
                "No active model found in %s; training initial model from %s",
                initial_cfg.models_dir,
                bootstrap_csv,
            )
            try:
                train_from_csv(
                    csv_path=bootstrap_csv,
                    models_dir=initial_cfg.models_dir,
                    mlflow_tracking_uri=initial_cfg.mlflow_tracking_uri,
                    trigger_reason="startup_bootstrap",
                    auto_promote=True,
                    manifest_path=initial_cfg.evidence_path / "model_manifest.json",
                )
                agent.reload_active_model()
            except Exception as exc:  # noqa: BLE001
                logger.exception("Startup bootstrap training failed: %s", exc)

        app.state.settings = initial_cfg
        app.state.durable_state = state
        app.state.agent = agent
        app.state.market_client = client
        app.state.owns_client = client_override is None

        if initial_cfg.data_mode == "replay" and auto_start_agent:
            logger.info("Starting autonomous replay agent for session %s", initial_cfg.session_id)
            agent.start_background()
        else:
            state.set_kv("agent_state", "IDLE")

        try:
            yield
        finally:
            cur_agent: OperationalAgent | None = getattr(app.state, "agent", None)
            if cur_agent is not None:
                cur_agent.stop_background()
            cur_client: MarketAPIClient | None = getattr(app.state, "market_client", None)
            if cur_client is not None and getattr(app.state, "owns_client", False):
                cur_client.close()

    app = FastAPI(
        title="NVDA Market Intelligence API",
        version="1.0.0",
        lifespan=lifespan,
    )

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def control_panel() -> HTMLResponse:
        return HTMLResponse(content=CONTROL_PANEL_HTML)

    @app.get("/health")
    def health() -> dict[str, Any]:
        cfg: Settings = getattr(app.state, "settings", initial_cfg)
        return {"status": "ok", "roll_no": cfg.roll_no}

    @app.get("/ready")
    def ready() -> Response:
        cfg: Settings = getattr(app.state, "settings", initial_cfg)
        agent: OperationalAgent | None = getattr(app.state, "agent", None)
        model = agent.active_model if agent is not None else None
        evidence_ok = cfg.evidence_path.exists() and cfg.evidence_path.is_dir()
        if model is not None and evidence_ok:
            return JSONResponse(
                status_code=200,
                content={"ready": True, "model_version": model.model_version},
            )
        return JSONResponse(
            status_code=503,
            content={"ready": False, "model_version": None},
        )

    @app.get("/prediction/latest")
    def prediction_latest() -> dict[str, Any]:
        state: DurableStateStore = app.state.durable_state
        latest = state.get_latest_prediction()
        if latest is None:
            raise HTTPException(status_code=404, detail="No prediction attempted yet.")
        return latest

    @app.get("/metrics")
    def metrics() -> Response:
        body, content_type = render_prometheus_metrics()
        return Response(content=body, media_type=content_type)

    @app.get("/agent/status")
    def agent_status() -> dict[str, Any]:
        agent: OperationalAgent = app.state.agent
        return agent.get_status()

    @app.get("/config/runtime")
    def get_runtime_config() -> dict[str, Any]:
        """Return non-secret runtime connection metadata (never exposes tokens or webhooks)."""
        cfg: Settings = app.state.settings
        agent: OperationalAgent = app.state.agent
        running = bool(agent._loop_thread is not None and agent._loop_thread.is_alive())
        return {
            "data_mode": cfg.data_mode,
            "roll_no": cfg.roll_no,
            "market_api_url": cfg.market_api_url,
            "session_id": cfg.session_id,
            "poll_seconds": cfg.poll_seconds,
            "bars_limit": cfg.bars_limit,
            "token_configured": bool(cfg.market_api_token),
            "slack_configured": bool(cfg.slack_webhook_url),
            "agent_running": running,
        }

    @app.post("/config/replay")
    def configure_and_start_replay(req: ReplayConfigRequest) -> dict[str, Any]:
        """Runtime UI/API alternative to .env for entering replay connection details.

        Only updates connection credentials/parameters and starts the replay agent;
        frozen drift and quality-gate criteria remain immutable.
        """
        raw_url = req.market_api_url.strip().rstrip("/")
        if raw_url.endswith("/v1"):
            raw_url = raw_url[:-3].rstrip("/")
        if not (raw_url.startswith("http://") or raw_url.startswith("https://")):
            raise HTTPException(
                status_code=422,
                detail="market_api_url must start with http:// or https://",
            )

        with config_lock:
            old_cfg: Settings = app.state.settings
            old_agent: OperationalAgent = app.state.agent
            old_client: MarketAPIClient | None = getattr(app.state, "market_client", None)
            state: DurableStateStore = app.state.durable_state

            slack_url = req.slack_webhook_url.strip() or old_cfg.slack_webhook_url
            if slack_url and not (
                slack_url.startswith("https://") or slack_url.startswith("http://")
            ):
                raise HTTPException(
                    status_code=422,
                    detail="slack_webhook_url must start with https:// or http://",
                )

            new_cfg = dataclasses.replace(
                old_cfg,
                roll_no=req.roll_no.strip() or old_cfg.roll_no,
                data_mode="replay",
                market_api_url=raw_url,
                market_api_token=req.market_api_token.strip(),
                session_id=req.session_id.strip(),
                poll_seconds=float(req.poll_seconds),
                bars_limit=int(req.bars_limit),
                slack_webhook_url=slack_url,
            )
            try:
                new_cfg.validate_for_mode()
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc

            old_agent.stop_background()
            if old_client is not None and getattr(app.state, "owns_client", False):
                old_client.close()

            new_client = client_override or MarketAPIClient(
                base_url=new_cfg.market_api_url,
                token=new_cfg.market_api_token,
            )
            new_agent = OperationalAgent(settings=new_cfg, state=state, client=new_client)

            app.state.settings = new_cfg
            app.state.market_client = new_client
            app.state.owns_client = client_override is None
            app.state.agent = new_agent

            if auto_start_agent:
                new_agent.start_background()

            return {
                "status": "started",
                "data_mode": new_cfg.data_mode,
                "roll_no": new_cfg.roll_no,
                "market_api_url": new_cfg.market_api_url,
                "session_id": new_cfg.session_id,
                "poll_seconds": new_cfg.poll_seconds,
                "bars_limit": new_cfg.bars_limit,
                "token_configured": True,
                "slack_configured": bool(new_cfg.slack_webhook_url),
            }

    @app.post("/config/stop")
    def stop_replay_agent() -> dict[str, Any]:
        with config_lock:
            agent: OperationalAgent = app.state.agent
            agent.stop_background()
            return {"status": "stopped", "state": agent.get_status()["state"]}

    return app


app = create_app()
