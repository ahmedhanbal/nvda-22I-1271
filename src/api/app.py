"""FastAPI operational REST interface for NVDA Market Intelligence (port 8000)."""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import JSONResponse

from src.agent.client import MarketAPIClient
from src.agent.orchestrator import OperationalAgent
from src.agent.state import DurableStateStore
from src.api.metrics import init_metrics, render_prometheus_metrics
from src.config import Settings
from src.ml.train import train_from_csv

logger = logging.getLogger(__name__)


def create_app(
    settings: Settings | None = None,
    client_override: MarketAPIClient | None = None,
    auto_start_agent: bool = True,
) -> FastAPI:
    cfg = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        init_metrics()
        cfg.validate_for_mode()

        state = DurableStateStore(cfg.evidence_path)
        client: MarketAPIClient | None = client_override
        if client is None and cfg.data_mode == "replay":
            client = MarketAPIClient(base_url=cfg.market_api_url, token=cfg.market_api_token)

        agent = OperationalAgent(settings=cfg, state=state, client=client)

        # Ensure a trained versioned model is loaded on fresh deployment
        if agent.active_model is None and cfg.dataset_path.exists():
            logger.info("No active model found in %s; training initial model from %s", cfg.models_dir, cfg.dataset_path)
            try:
                train_from_csv(
                    csv_path=cfg.dataset_path,
                    models_dir=cfg.models_dir,
                    mlflow_tracking_uri=cfg.mlflow_tracking_uri,
                    trigger_reason="startup_bootstrap",
                    auto_promote=True,
                    manifest_path=cfg.evidence_path / "model_manifest.json",
                )
                agent.reload_active_model()
            except Exception as exc:  # noqa: BLE001
                logger.exception("Startup bootstrap training failed: %s", exc)

        app.state.settings = cfg
        app.state.durable_state = state
        app.state.agent = agent
        app.state.market_client = client

        if cfg.data_mode == "replay" and auto_start_agent:
            logger.info("Starting autonomous replay agent for session %s", cfg.session_id)
            agent.start_background()
        else:
            state.set_kv("agent_state", "IDLE")

        try:
            yield
        finally:
            agent.stop_background()
            if client is not None and client_override is None:
                client.close()

    app = FastAPI(
        title="NVDA Market Intelligence API",
        version="1.0.0",
        lifespan=lifespan,
    )

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "roll_no": cfg.roll_no}

    @app.get("/ready")
    def ready() -> Response:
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

    return app


app = create_app()
