"""Faithful local mock of the Instructor Central Market & Evidence API (v1 + v2).

Used ONLY in development tests and local replay simulation — never calls any
external service. Supports:
  - WAITING -> OPEN (clean, transient 503/429, malformed, repaired, drift regime shift) -> CLOSED -> FINISHED
  - Strict Bearer token auth (401/403)
  - Idempotent 201/200 and conflicting 409 handling for POST /v1/predictions and POST /v1/agent-events
"""
from __future__ import annotations

import copy
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import JSONResponse

from src.data.validator import load_csv_bars


def _utc_plus(seconds: int) -> str:
    return (dt.datetime.now(dt.timezone.utc) + dt.timedelta(seconds=seconds)).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class MockReplayEngine:
    """Scripted multi-event replay engine exercising all contract edge cases."""

    def __init__(
        self,
        bars: list[dict[str, Any]],
        session_id: str = "sim-01",
        expected_token: str = "dev-mock-token",
        expected_roll_no: str = "22I-1271",
        poll_seconds: int = 1,
        auto_advance: bool = True,
    ) -> None:
        self.all_bars = list(bars)
        self.session_id = session_id
        self.expected_token = expected_token
        self.expected_roll_no = expected_roll_no
        self.poll_seconds = poll_seconds
        self.auto_advance = auto_advance

        # Split last 8 bars into replay events:
        #   step 0: WAITING (warm-up)
        #   step 1: OPEN evt-0001 (clean, triggers transient 503 on first POST attempt!)
        #   step 2: OPEN evt-0002 (malformed bar: null close -> ABSTAINED INVALID_DATA)
        #   step 3: OPEN evt-0003 (repaired evt-0002 bar + new valid bar -> PREDICTED)
        #   step 4: OPEN evt-0004 (synthetic volatility/return regime shift -> DRIFT_CHECK DETECTED -> RETRAIN!)
        #   step 5: OPEN evt-0005 (post-drift valid bar -> PREDICTED with promoted model)
        #   step 6: CLOSED (evt-0005 closed)
        #   step 7: FINISHED (final target-day bar exposed)
        base_end = len(self.all_bars) - 6
        self.base_end = base_end
        self.step = 0
        self._polls_in_waiting = 0
        self._polls_in_closed = 0
        self._injected_503_done = False

        self.predictions: dict[tuple[str, str], dict[str, Any]] = {}
        self.agent_events: dict[tuple[str, str], dict[str, Any]] = {}

    def _build_drift_bars(self, upto_idx: int) -> list[dict[str, Any]]:
        """Create valid OHLCV bars with an extreme volatility/return shift on the last 25 rows."""
        bars = copy.deepcopy(self.all_bars[:upto_idx])
        # Amplify recent 25-day swings dramatically while preserving strict OHLCV validity!
        start = max(1, len(bars) - 25)
        prev_close = float(bars[start - 1]["close"])
        for i in range(start, len(bars)):
            sign = 1.0 if (i % 2 == 0) else -1.0
            # Alternate +/- 12% daily swings (massive volatility & PSI shift vs normal ~2% daily vol)
            new_open = round(prev_close * (1.0 + 0.03 * sign), 4)
            new_close = round(prev_close * (1.0 + 0.12 * sign), 4)
            hi = round(max(new_open, new_close) * 1.04, 4)
            lo = round(max(0.01, min(new_open, new_close) * 0.96), 4)
            bars[i]["open"] = new_open
            bars[i]["high"] = hi
            bars[i]["low"] = lo
            bars[i]["close"] = new_close
            bars[i]["volume"] = int(bars[i]["volume"] * 4)
            prev_close = new_close
        return bars

    def current_session(self) -> dict[str, Any]:
        if self.step == 0:
            if self.auto_advance:
                self._polls_in_waiting += 1
                if self._polls_in_waiting >= 2:
                    self.step = 1
            return {
                "session_id": self.session_id,
                "symbol": "NVDA",
                "mode": "REPLAY",
                "phase": "WAITING",
                "as_of": None,
                "next_session": None,
                "event_id": None,
                "deadline_utc": None,
                "poll_seconds": self.poll_seconds,
                "evidence_deadline_utc": _utc_plus(600),
            }

        if 1 <= self.step <= 5:
            idx = self.base_end + self.step - 1
            as_of = self.all_bars[idx]["date"]
            next_session = self.all_bars[idx + 1]["date"]
            event_id = f"evt-{self.step:04d}"
            return {
                "session_id": self.session_id,
                "symbol": "NVDA",
                "mode": "REPLAY",
                "phase": "OPEN",
                "as_of": as_of,
                "next_session": next_session,
                "event_id": event_id,
                "deadline_utc": _utc_plus(90),
                "poll_seconds": self.poll_seconds,
                "evidence_deadline_utc": _utc_plus(600),
            }

        if self.step == 6:
            if self.auto_advance:
                self._polls_in_closed += 1
                if self._polls_in_closed >= 2:
                    self.step = 7
            idx = self.base_end + 4
            return {
                "session_id": self.session_id,
                "symbol": "NVDA",
                "mode": "REPLAY",
                "phase": "CLOSED",
                "as_of": self.all_bars[idx]["date"],
                "next_session": self.all_bars[idx + 1]["date"],
                "event_id": "evt-0005",
                "deadline_utc": None,
                "poll_seconds": self.poll_seconds,
                "evidence_deadline_utc": _utc_plus(600),
            }

        # FINISHED
        final_bar = self.all_bars[self.base_end + 5]
        return {
            "session_id": self.session_id,
            "symbol": "NVDA",
            "mode": "REPLAY",
            "phase": "FINISHED",
            "as_of": final_bar["date"],
            "next_session": None,
            "event_id": None,
            "deadline_utc": None,
            "poll_seconds": self.poll_seconds,
            "evidence_deadline_utc": _utc_plus(600),
        }

    def current_bars(self, limit: int = 750) -> dict[str, Any]:
        sess = self.current_session()
        if self.step == 0:
            bars = copy.deepcopy(self.all_bars[: self.base_end])[-limit:]
            return {
                "session_id": self.session_id,
                "event_id": None,
                "as_of": None,
                "bars": bars,
            }
        if 1 <= self.step <= 5:
            upto = self.base_end + self.step
            if self.step == 2:
                # Inject malformed latest bar (null close + negative volume)
                bars = copy.deepcopy(self.all_bars[:upto])[-limit:]
                bars[-1]["close"] = None
                bars[-1]["volume"] = -500
            elif self.step == 4:
                bars = self._build_drift_bars(upto)[-limit:]
            elif self.step == 5:
                # Keep valid bars through evt-0005
                bars = copy.deepcopy(self.all_bars[:upto])[-limit:]
            else:
                bars = copy.deepcopy(self.all_bars[:upto])[-limit:]
            return {
                "session_id": self.session_id,
                "event_id": sess["event_id"],
                "as_of": sess["as_of"],
                "bars": bars,
            }
        # CLOSED or FINISHED
        upto = self.base_end + 6
        bars = copy.deepcopy(self.all_bars[:upto])[-limit:]
        return {
            "session_id": self.session_id,
            "event_id": sess["event_id"],
            "as_of": sess["as_of"],
            "bars": bars,
        }

    def handle_prediction(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        event_id = str(payload.get("event_id", ""))
        # Inject one transient 503 on very first attempt for evt-0001 to verify retry idempotence
        if event_id == "evt-0001" and not self._injected_503_done:
            self._injected_503_done = True
            return 503, {"error_code": "TEMPORARY_UNAVAILABLE", "message": "Simulated transient 503"}

        if payload.get("roll_no") != self.expected_roll_no:
            return 403, {"error_code": "IDENTITY_MISMATCH", "message": "roll_no mismatch"}
        if payload.get("session_id") != self.session_id:
            return 409, {"error_code": "SESSION_MISMATCH", "message": "session_id mismatch"}

        key = (self.session_id, event_id)
        canonical_new = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        if key in self.predictions:
            stored = self.predictions[key]
            if stored["canonical"] == canonical_new:
                return 200, stored["receipt"]
            return 409, {"error_code": "CONFLICTING_DUPLICATE", "message": "payload differs from accepted record"}

        if self.step == 6 or self.step >= 7:
            return 409, {"error_code": "EVENT_CLOSED", "message": "event is closed"}

        receipt_id = hashlib.sha256(f"pred:{key}:{canonical_new}".encode("utf-8")).hexdigest()[:32]
        receipt = {
            "receipt_id": receipt_id,
            "accepted_at": _utc_now(),
            "status": "ACCEPTED",
        }
        self.predictions[key] = {"canonical": canonical_new, "payload": payload, "receipt": receipt}

        if self.auto_advance and 1 <= self.step <= 5:
            self.step += 1

        return 201, receipt

    def handle_agent_event(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        if payload.get("roll_no") != self.expected_roll_no:
            return 403, {"error_code": "IDENTITY_MISMATCH", "message": "roll_no mismatch"}
        if payload.get("session_id") != self.session_id:
            return 409, {"error_code": "SESSION_MISMATCH", "message": "session_id mismatch"}

        ev_id = str(payload.get("evidence_id", ""))
        if not ev_id or len(ev_id) > 128:
            return 422, {"error_code": "INVALID_EVIDENCE_ID", "message": "invalid evidence_id"}

        key = (self.session_id, ev_id)
        canonical_new = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        if key in self.agent_events:
            stored = self.agent_events[key]
            if stored["canonical"] == canonical_new:
                return 200, stored["receipt"]
            return 409, {"error_code": "CONFLICTING_EVIDENCE", "message": "evidence_id reused with different body"}

        receipt_id = hashlib.sha256(f"ev:{key}:{canonical_new}".encode("utf-8")).hexdigest()[:32]
        receipt = {
            "receipt_id": receipt_id,
            "accepted_at": _utc_now(),
            "status": "ACCEPTED",
        }
        self.agent_events[key] = {"canonical": canonical_new, "payload": payload, "receipt": receipt}
        return 201, receipt


def create_mock_app(engine: MockReplayEngine | None = None) -> FastAPI:
    if engine is None:
        csv_path = Path(os.getenv("DATASET_PATH", "/data/nvda.csv"))
        bars = load_csv_bars(csv_path)
        engine = MockReplayEngine(
            bars=bars,
            session_id=os.getenv("MOCK_SESSION_ID", "sim-01"),
            expected_token=os.getenv("MOCK_API_TOKEN", "dev-mock-token"),
            expected_roll_no=os.getenv("MOCK_ROLL_NO", "22I-1271"),
            poll_seconds=int(os.getenv("MOCK_POLL_SECONDS", "1")),
            auto_advance=True,
        )

    app = FastAPI(title="Mock Instructor Market API (Dev Only)")
    app.state.engine = engine

    def _require_auth(authorization: str | None) -> None:
        if not authorization or not authorization.startswith("Bearer "):
            raise HTTPException(status_code=401, detail={"error_code": "UNAUTHORIZED", "message": "missing bearer"})
        token = authorization.split(" ", 1)[1].strip()
        if token != engine.expected_token:
            raise HTTPException(status_code=401, detail={"error_code": "UNAUTHORIZED", "message": "invalid token"})

    @app.get("/v1/session")
    def get_session(authorization: str | None = Header(default=None)) -> dict[str, Any]:
        _require_auth(authorization)
        return engine.current_session()

    @app.get("/v1/bars")
    def get_bars(
        limit: int = Query(default=750, ge=1, le=1500),
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _require_auth(authorization)
        return engine.current_bars(limit=limit)

    @app.post("/v1/predictions")
    async def post_predictions(
        request: Request,
        authorization: str | None = Header(default=None),
    ) -> JSONResponse:
        _require_auth(authorization)
        payload = await request.json()
        code, body = engine.handle_prediction(payload)
        return JSONResponse(status_code=code, content=body)

    @app.post("/v1/agent-events")
    async def post_agent_events(
        request: Request,
        authorization: str | None = Header(default=None),
    ) -> JSONResponse:
        _require_auth(authorization)
        raw = await request.body()
        if len(raw) > 65536:
            return JSONResponse(status_code=413, content={"error_code": "PAYLOAD_TOO_LARGE", "message": ">64KiB"})
        payload = json.loads(raw.decode("utf-8"))
        code, body = engine.handle_agent_event(payload)
        return JSONResponse(status_code=code, content=body)

    @app.get("/mock/summary")
    def mock_summary() -> dict[str, Any]:
        return {
            "step": engine.step,
            "predictions_accepted": len(engine.predictions),
            "agent_events_accepted": len(engine.agent_events),
            "prediction_events": [k[1] for k in engine.predictions.keys()],
            "evidence_ids": [k[1] for k in engine.agent_events.keys()],
        }

    return app


app = create_mock_app() if Path(os.getenv("DATASET_PATH", "/data/nvda.csv")).exists() else None
