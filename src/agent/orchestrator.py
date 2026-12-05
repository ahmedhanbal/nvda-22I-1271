"""Autonomous Operational AI Agent orchestrating polling, decisions, submissions, and retraining."""
from __future__ import annotations

import datetime as dt
import logging
import math
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import httpx
import pandas as pd

from src.agent.client import APIResponse, MarketAPIClient
from src.agent.state import DurableStateStore
from src.api.metrics import (
    NVDA_DATA_VALIDATION_FAILURES_TOTAL,
    NVDA_DRIFT_DETECTED,
    NVDA_DRIFT_MAX_PSI,
    NVDA_DRIFT_VOL_RATIO,
    NVDA_EVIDENCE_QUEUE_PENDING,
    NVDA_LAST_POLL_TIMESTAMP,
    NVDA_MATURED_BRIER_SCORE,
    NVDA_MODEL_RETRAINS_TOTAL,
    NVDA_PREDICTION_LATENCY_SECONDS,
    NVDA_PREDICTIONS_TOTAL,
    NVDA_SUBMISSION_FAILURES_TOTAL,
)
from src.config import FROZEN_POLICY, Settings
from src.data.features import build_latest_feature_row
from src.data.validator import (
    canonical_bars_sha256,
    load_csv_bars,
    merge_authoritative_snapshot,
    validate_bars,
)
from src.drift.detector import DriftReport, evaluate_drift
from src.ml.registry import LoadedModel, load_active_model
from src.ml.train import train_and_evaluate_bars

logger = logging.getLogger(__name__)


def _parse_utc_iso(ts: str | None) -> dt.datetime | None:
    if not ts:
        return None
    try:
        return dt.datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except ValueError:
        return None


def _seconds_until(deadline_utc: str | None, default_sec: float = 45.0) -> float:
    parsed = _parse_utc_iso(deadline_utc)
    if parsed is None:
        return default_sec
    now = dt.datetime.now(dt.timezone.utc)
    return (parsed - now).total_seconds()


class OperationalAgent:
    """Tool-calling Operational AI Agent for unattended NVDA market intelligence.

    Documented states:
      IDLE, WAITING, POLLING, PROCESSING_EVENT, CLOSED_WAIT, FINISHED, ERROR, STOPPED
    Documented actions (matching contract enum):
      FETCH, VALIDATE, DRIFT_CHECK, RETRAIN_REQUESTED, TRAIN, QUALITY_CHECK,
      PROMOTE, REJECT, PREDICT, SUBMIT, ABSTAIN, ERROR
    """

    def __init__(
        self,
        settings: Settings,
        state: DurableStateStore,
        client: MarketAPIClient | None = None,
    ) -> None:
        self.settings = settings
        self.state = state
        self.client = client

        self._model_lock = threading.RLock()
        self._active_model: LoadedModel | None = load_active_model(settings.models_dir)

        self._retrain_lock = threading.Lock()
        self._retrain_thread: threading.Thread | None = None

        self._stop_event = threading.Event()
        self._loop_thread: threading.Thread | None = None
        self._warmup_done = False
        self._finished_settled = False

        # Seed clean history from durable state or offline CSV so replay has full feature lookback
        self._seed_clean_history()

    def _seed_clean_history(self) -> None:
        saved = self.state.get_kv("clean_history_bars", None)
        if saved:
            return
        if self.settings.dataset_path.exists():
            try:
                bars = load_csv_bars(self.settings.dataset_path)
                vr = validate_bars(bars)
                if vr.valid and vr.dataframe is not None:
                    self.state.set_kv("clean_history_bars", vr.dataframe.to_dict(orient="records"))
            except Exception as exc:  # noqa: BLE001
                logger.warning("Could not seed clean history from %s: %s", self.settings.dataset_path, exc)

    # ---------- Model access & atomic hot-reload ----------

    @property
    def active_model(self) -> LoadedModel | None:
        with self._model_lock:
            return self._active_model

    def reload_active_model(self) -> LoadedModel | None:
        loaded = load_active_model(self.settings.models_dir)
        with self._model_lock:
            self._active_model = loaded
        return loaded

    def get_status(self) -> dict[str, Any]:
        model = self.active_model
        return self.state.get_agent_status_snapshot(
            roll_no=self.settings.roll_no,
            model_version=model.model_version if model else None,
        )

    # ---------- Lifecycle control ----------

    def start_background(self) -> None:
        if self._loop_thread is not None and self._loop_thread.is_alive():
            return
        self._stop_event.clear()
        self.state.set_kv("agent_state", "POLLING")
        self._loop_thread = threading.Thread(
            target=self._run_loop,
            name="nvda-replay-agent",
            daemon=True,
        )
        self._loop_thread.start()

    def stop_background(self, timeout: float = 5.0) -> None:
        self._stop_event.set()
        if self._loop_thread is not None and self._loop_thread.is_alive():
            self._loop_thread.join(timeout=timeout)
        if self._retrain_thread is not None and self._retrain_thread.is_alive():
            self._retrain_thread.join(timeout=timeout)
        self.state.set_kv("agent_state", "STOPPED")

    def _run_loop(self) -> None:
        assert self.client is not None, "Replay loop started without MarketAPIClient"
        while not self._stop_event.is_set():
            poll_wait = self.settings.poll_seconds
            try:
                poll_wait, should_stop = self.step_once()
                if should_stop:
                    break
            except Exception as exc:  # noqa: BLE001
                logger.exception("Unhandled error in replay agent loop: %s", exc)
                self.state.set_kv("agent_state", "ERROR")
                self.state.log_agent_event(
                    roll_no=self.settings.roll_no,
                    session_id=self.settings.session_id,
                    event_id=self.state.get_kv("last_event_id", None),
                    action="ERROR",
                    outcome="LOOP_EXCEPTION",
                    model_version=self.active_model.model_version if self.active_model else None,
                    details={"error": str(exc)[:400]},
                    enqueue_central=False,
                )
            self._stop_event.wait(timeout=max(0.2, float(poll_wait)))

    # ---------- Single polling iteration (also directly testable!) ----------

    def step_once(self) -> tuple[float, bool]:
        """Execute one deterministic observe-decide-act cycle.

        Returns:
            (next_poll_seconds, should_stop_loop)
        """
        assert self.client is not None
        NVDA_LAST_POLL_TIMESTAMP.set(time.time())

        sess_resp = self.client.get_session()
        if sess_resp.status_code != 200 or not sess_resp.body:
            if sess_resp.status_code in (401, 403):
                self.state.set_kv("agent_state", "ERROR")
                self._emit_event(
                    event_id=None,
                    action="ERROR",
                    outcome="AUTH_FAILURE",
                    details={"endpoint": "/v1/session", "http_status": sess_resp.status_code},
                    enqueue_central=False,
                )
                return self.settings.poll_seconds, False
            wait = sess_resp.retry_after if sess_resp.retry_after is not None else self.settings.poll_seconds
            return wait, False

        session = sess_resp.body
        phase = str(session.get("phase", "")).upper()
        server_session_id = str(session.get("session_id") or self.settings.session_id)
        poll_sec = float(session.get("poll_seconds") or self.settings.poll_seconds)
        evidence_deadline = session.get("evidence_deadline_utc")

        if server_session_id != self.settings.session_id:
            self.state.set_kv("agent_state", "ERROR")
            self._emit_event(
                event_id=None,
                action="ERROR",
                outcome="SESSION_MISMATCH",
                details={"expected": self.settings.session_id, "received": server_session_id},
                enqueue_central=False,
            )
            return poll_sec, False

        if phase == "WAITING":
            self.state.set_kv("agent_state", "WAITING")
            self._handle_waiting(session)
            self.flush_evidence_outbox()
            return poll_sec, False

        if phase == "OPEN":
            self.state.set_kv("agent_state", "PROCESSING_EVENT")
            self._handle_open(session)
            self.flush_evidence_outbox()
            return poll_sec, False

        if phase == "CLOSED":
            self.state.set_kv("agent_state", "CLOSED_WAIT")
            self._handle_closed(session)
            self.flush_evidence_outbox()
            return poll_sec, False

        if phase == "FINISHED":
            self.state.set_kv("agent_state", "FINISHED")
            self._handle_finished(session)
            self.flush_evidence_outbox()
            retrain_busy = self._retrain_thread is not None and self._retrain_thread.is_alive()
            pending_ev = self.state.count_pending_evidence()
            NVDA_EVIDENCE_QUEUE_PENDING.set(pending_ev)
            if not retrain_busy and pending_ev == 0:
                return poll_sec, True
            if evidence_deadline and _seconds_until(evidence_deadline, default_sec=60.0) <= 0:
                return poll_sec, True
            return min(poll_sec, 2.0), False

        return poll_sec, False

    # ---------- Phase handlers ----------

    def _handle_waiting(self, session: dict[str, Any]) -> None:
        if self._warmup_done:
            return
        assert self.client is not None
        resp = self.client.get_bars(limit=self.settings.bars_limit)
        if resp.status_code == 200 and resp.body and isinstance(resp.body.get("bars"), list):
            self.state.archive_raw_snapshot(self.settings.session_id, "warmup", resp.body)
            vr = validate_bars(resp.body["bars"])
            if vr.valid and vr.dataframe is not None:
                existing = self.state.get_kv("clean_history_bars", []) or []
                merged = merge_authoritative_snapshot(existing, vr.dataframe.to_dict(orient="records"))
                self.state.set_kv("clean_history_bars", merged)
            self._emit_event(
                event_id=None,
                action="FETCH",
                outcome="WARMUP_OK" if vr.valid else "WARMUP_INVALID",
                details={"rows": len(resp.body["bars"]), "valid": vr.valid},
                enqueue_central=False,
            )
            self._warmup_done = True

    def _handle_closed(self, session: dict[str, Any]) -> None:
        """If an event closed before receipt was saved, retry identical payload once to recover receipt."""
        event_id = session.get("event_id")
        if not event_id:
            return
        rec = self.state.get_prediction_record(self.settings.session_id, str(event_id))
        if rec and not rec["accepted"]:
            self._submit_persisted_envelope(rec["payload"], deadline_utc=None, recovery_only=True)

    def _handle_finished(self, session: dict[str, Any]) -> None:
        if self._finished_settled:
            return
        assert self.client is not None
        resp = self.client.get_bars(limit=self.settings.bars_limit)
        if resp.status_code == 200 and resp.body and isinstance(resp.body.get("bars"), list):
            self.state.archive_raw_snapshot(self.settings.session_id, "finished", resp.body)
            vr = validate_bars(resp.body["bars"])
            if vr.valid and vr.dataframe is not None:
                settled = self.state.settle_matured_forecasts(vr.dataframe.to_dict(orient="records"))
                self._update_matured_brier_metric()
                self._emit_event(
                    event_id=None,
                    action="FETCH",
                    outcome="FINISHED_SETTLED",
                    details={"final_as_of": session.get("as_of"), "settled_count": len(settled)},
                    enqueue_central=False,
                )
            self._finished_settled = True

    def _handle_open(self, session: dict[str, Any]) -> None:
        assert self.client is not None
        event_id = str(session.get("event_id") or "")
        as_of = str(session.get("as_of") or "")
        next_session = str(session.get("next_session") or "")
        deadline_utc = session.get("deadline_utc")
        if not event_id or not as_of or not next_session:
            return

        # Check existing durable decision for this (session_id, event_id)
        existing = self.state.get_prediction_record(self.settings.session_id, event_id)
        if existing is not None:
            if existing["accepted"]:
                return
            # Pending envelope survived restart or prior transient failure -> resend IDENTICAL payload
            self._submit_persisted_envelope(existing["payload"], deadline_utc=deadline_utc)
            return

        t0 = time.perf_counter()
        self.state.set_kv("last_event_id", event_id)

        # Tool 1: FETCH authoritative visible snapshot
        bars_resp = self.client.get_bars(limit=self.settings.bars_limit)
        if bars_resp.status_code != 200 or not bars_resp.body:
            self._emit_event(
                event_id=event_id,
                action="FETCH",
                outcome="FAILED",
                details={"http_status": bars_resp.status_code, "error": bars_resp.error},
                enqueue_central=False,
            )
            return

        body = bars_resp.body
        # Verify event identity consistency between /v1/session and /v1/bars
        if (
            str(body.get("session_id")) != self.settings.session_id
            or str(body.get("event_id")) != event_id
            or str(body.get("as_of")) != as_of
        ):
            self._emit_event(
                event_id=event_id,
                action="FETCH",
                outcome="MISMATCH_DISCARDED",
                details={
                    "expected": {"session_id": self.settings.session_id, "event_id": event_id, "as_of": as_of},
                    "received": {
                        "session_id": body.get("session_id"),
                        "event_id": body.get("event_id"),
                        "as_of": body.get("as_of"),
                    },
                },
                enqueue_central=False,
            )
            return

        # Archive raw original snapshot immutably
        snap_path = self.state.archive_raw_snapshot(self.settings.session_id, event_id, body)
        raw_bars = body.get("bars")
        self._emit_event(
            event_id=event_id,
            action="FETCH",
            outcome="OK",
            details={
                "rows": len(raw_bars) if isinstance(raw_bars, list) else 0,
                "as_of": as_of,
                "snapshot_ref": str(snap_path),
            },
            enqueue_central=False,
        )

        # Tool 2: VALIDATE OHLCV data
        vr = validate_bars(raw_bars, expected_as_of=as_of)
        current_drift_flag = bool(self.state.get_kv("drift_detected", False))

        if not vr.valid or vr.dataframe is None:
            NVDA_DATA_VALIDATION_FAILURES_TOTAL.inc()
            self._notify_slack_async(
                f"[NVDA {self.settings.roll_no}] DATA VALIDATION FAILED | session={self.settings.session_id} event={event_id} as_of={as_of}\n"
                f"Action: ABSTAINED (INVALID_DATA) | Cause: {vr.errors[0] if vr.errors else 'malformed OHLCV'}"
            )
            self._emit_event(
                event_id=event_id,
                action="VALIDATE",
                outcome="FAILED",
                details={
                    "errors": vr.errors[:10],
                    "row_count": vr.row_count,
                    "data_sha256": vr.data_sha256,
                    "snapshot_ref": str(snap_path),
                },
                enqueue_central=True,
                evidence_id=f"{event_id}-validate-fail",
            )
            # Emit DRIFT_CHECK noting malformed data is excluded from statistical drift
            self._emit_event(
                event_id=event_id,
                action="DRIFT_CHECK",
                outcome="SKIPPED_INVALID_DATA",
                details={
                    "reason": "malformed_input_is_data_quality_failure_not_drift",
                    "drift_detected": current_drift_flag,
                    "validation_errors": vr.errors[:5],
                },
                enqueue_central=True,
                evidence_id=f"{event_id}-drift-01",
            )
            payload = self._build_abstention_payload(
                event_id=event_id,
                as_of=as_of,
                target_date=next_session,
                data_sha256=vr.data_sha256,
                drift_detected=current_drift_flag,
                reason_code="INVALID_DATA",
            )
            self._emit_event(
                event_id=event_id,
                action="ABSTAIN",
                outcome="INVALID_DATA",
                details={"reason_code": "INVALID_DATA", "errors": vr.errors[:5]},
                enqueue_central=False,
            )
            self.state.persist_pending_prediction(payload)
            self._submit_persisted_envelope(payload, deadline_utc=deadline_utc)
            NVDA_PREDICTION_LATENCY_SECONDS.observe(time.perf_counter() - t0)
            return

        # Valid snapshot -> merge authoritative snapshot with earlier clean history
        clean_snapshot_records = vr.dataframe.to_dict(orient="records")
        prev_history = self.state.get_kv("clean_history_bars", []) or []
        merged_bars = merge_authoritative_snapshot(prev_history, clean_snapshot_records)
        merged_vr = validate_bars(merged_bars)
        effective_bars = (
            merged_vr.dataframe.to_dict(orient="records")
            if merged_vr.valid and merged_vr.dataframe is not None
            else clean_snapshot_records
        )
        effective_df = pd.DataFrame(effective_bars)
        self.state.set_kv("clean_history_bars", effective_bars)

        self._emit_event(
            event_id=event_id,
            action="VALIDATE",
            outcome="OK",
            details={
                "snapshot_rows": len(clean_snapshot_records),
                "merged_rows": len(effective_bars),
                "data_sha256": vr.data_sha256,
            },
            enqueue_central=False,
        )

        # Settle matured delayed-label outcomes where valid
        self.state.settle_matured_forecasts(effective_bars)
        self._update_matured_brier_metric()

        # Tool 3: DRIFT_CHECK (with multi-event persistence for single moderate warnings & post-promotion cooldown)
        model = self.active_model
        matured = self.state.get_matured_outcomes()
        drift_report: DriftReport = evaluate_drift(
            valid_df=effective_df,
            reference_stats=model.reference_stats if model else {},
            matured_outcomes=matured,
        )

        # Persistence tracking: 2 consecutive moderate warnings escalate to actionable drift
        prev_streak = int(self.state.get_kv("moderate_drift_streak", 0) or 0)
        if drift_report.drift_detected:
            new_streak = prev_streak + 1
            actionable_drift = True
        elif drift_report.moderate_warning:
            new_streak = prev_streak + 1
            actionable_drift = new_streak >= FROZEN_POLICY.drift_persistence_events
            if actionable_drift:
                drift_report.drift_detected = True
                drift_report.status_reason = "persistent_moderate_drift"
                drift_report.reasons.append(
                    f"persistence_escalated:streak={new_streak}>={FROZEN_POLICY.drift_persistence_events}"
                )
        else:
            new_streak = 0
            actionable_drift = False
        self.state.set_kv("moderate_drift_streak", new_streak)

        # Track events elapsed since last promotion for cooldown gating
        events_since_promo = int(self.state.get_kv("events_since_promotion", 999) or 0) + 1
        self.state.set_kv("events_since_promotion", events_since_promo)
        in_cooldown = (events_since_promo <= FROZEN_POLICY.retrain_cooldown_events) and (not drift_report.severe)
        effective_actionable = actionable_drift and (not in_cooldown)

        NVDA_DRIFT_DETECTED.set(1 if effective_actionable else 0)
        NVDA_DRIFT_MAX_PSI.set(drift_report.max_psi)
        NVDA_DRIFT_VOL_RATIO.set(drift_report.vol_ratio)
        self.state.set_kv("drift_detected", effective_actionable)

        drift_evidence_id = f"{event_id}-drift-01"
        drift_details = drift_report.to_details()
        drift_details["moderate_drift_streak"] = new_streak
        drift_details["events_since_promotion"] = events_since_promo
        drift_details["summary"] = drift_report.format_concise_summary()

        if effective_actionable:
            drift_outcome = "DETECTED"
        elif actionable_drift and in_cooldown:
            drift_outcome = "COOLDOWN_SUPPRESSED"
        elif drift_report.moderate_warning:
            drift_outcome = "WARNING"
        else:
            drift_outcome = "OK"

        self._emit_event(
            event_id=event_id,
            action="DRIFT_CHECK",
            outcome=drift_outcome,
            details=drift_details,
            enqueue_central=True,
            evidence_id=drift_evidence_id,
        )

        # Tool 4: Mandatory autonomous retraining trigger on every new actionable drift alert
        pending_trigger = self.state.get_kv("pending_retrain_trigger", None)
        last_retrain_data_sha = self.state.get_kv("last_retrain_data_sha", None)
        should_trigger_retrain = (
            (effective_actionable and vr.data_sha256 != last_retrain_data_sha)
            or (pending_trigger is not None)
        )
        if should_trigger_retrain:
            if effective_actionable:
                cur_mv = model.model_version if model else "none"
                self._notify_slack_async(
                    f"[NVDA {self.settings.roll_no}] DRIFT DETECTED ({drift_report.drift_type}) | "
                    f"session={self.settings.session_id} event={event_id} as_of={as_of}\n"
                    f"{drift_report.format_concise_summary()} | Model={cur_mv} -> Retrain initiated"
                )
            trigger_ev_id = drift_evidence_id if effective_actionable else str(pending_trigger)
            self._trigger_retrain_async(
                event_id=event_id,
                trigger_evidence_id=trigger_ev_id,
                bars=effective_bars,
                data_sha256=vr.data_sha256 or canonical_bars_sha256(effective_bars) or "unknown",
                drift_reasons=drift_report.reasons or ["resumed_after_insufficient_data"],
            )

        # Tool 5: PREDICT or ABSTAIN (never blocked by background retrain!)
        payload = self._decide_prediction(
            event_id=event_id,
            as_of=as_of,
            target_date=next_session,
            effective_df=effective_df,
            received_data_sha256=vr.data_sha256,
            drift_detected=effective_actionable,
        )
        self.state.persist_pending_prediction(payload)
        accepted = self._submit_persisted_envelope(payload, deadline_utc=deadline_utc)

        if accepted and payload["status"] == "PREDICTED":
            as_of_close = float(effective_df["close"].iloc[-1])
            self.state.track_forecast_for_settlement(
                session_id=self.settings.session_id,
                event_id=event_id,
                as_of=as_of,
                target_date=next_session,
                probability_up=float(payload["probability_up"]),
                as_of_close=as_of_close,
            )

        NVDA_PREDICTION_LATENCY_SECONDS.observe(time.perf_counter() - t0)

    # ---------- Decision & submission tools ----------

    def _decide_prediction(
        self,
        event_id: str,
        as_of: str,
        target_date: str,
        effective_df: pd.DataFrame,
        received_data_sha256: str | None,
        drift_detected: bool,
    ) -> dict[str, Any]:
        model = self.active_model
        if model is None:
            self._emit_event(
                event_id=event_id,
                action="ABSTAIN",
                outcome="MODEL_UNAVAILABLE",
                details={"reason_code": "MODEL_UNAVAILABLE"},
                enqueue_central=False,
            )
            return self._build_abstention_payload(
                event_id=event_id,
                as_of=as_of,
                target_date=target_date,
                data_sha256=received_data_sha256,
                drift_detected=drift_detected,
                reason_code="MODEL_UNAVAILABLE",
            )

        if len(effective_df) < FROZEN_POLICY.min_bars_for_prediction:
            self._emit_event(
                event_id=event_id,
                action="ABSTAIN",
                outcome="INSUFFICIENT_DATA",
                details={
                    "reason_code": "INSUFFICIENT_DATA",
                    "rows": len(effective_df),
                    "required": FROZEN_POLICY.min_bars_for_prediction,
                },
                enqueue_central=False,
            )
            return self._build_abstention_payload(
                event_id=event_id,
                as_of=as_of,
                target_date=target_date,
                data_sha256=received_data_sha256,
                drift_detected=drift_detected,
                reason_code="INSUFFICIENT_DATA",
            )

        try:
            X_latest = build_latest_feature_row(effective_df)
            prob_up = float(model.model.predict_proba_up(X_latest)[0])
            if not math.isfinite(prob_up) or not (0.0 <= prob_up <= 1.0):
                raise ValueError(f"Non-finite or out-of-range probability: {prob_up}")
        except Exception as exc:  # noqa: BLE001
            self._emit_event(
                event_id=event_id,
                action="ABSTAIN",
                outcome="INSUFFICIENT_DATA",
                details={"error": str(exc)},
                enqueue_central=False,
            )
            return self._build_abstention_payload(
                event_id=event_id,
                as_of=as_of,
                target_date=target_date,
                data_sha256=received_data_sha256,
                drift_detected=drift_detected,
                reason_code="INSUFFICIENT_DATA",
            )

        prob_rounded = round(prob_up, 6)
        direction = "UP" if prob_rounded > 0.5 else "DOWN"
        trained_through = min(model.trained_through, as_of)

        payload = {
            "schema_version": "1.0",
            "roll_no": self.settings.roll_no,
            "session_id": self.settings.session_id,
            "event_id": event_id,
            "symbol": "NVDA",
            "as_of": as_of,
            "target_date": target_date,
            "status": "PREDICTED",
            "direction": direction,
            "probability_up": prob_rounded,
            "model_version": model.model_version,
            "model_sha256": model.model_sha256,
            "trained_through": trained_through,
            "data_sha256": received_data_sha256,
            "drift_detected": bool(drift_detected),
            "reason_code": "OK",
        }
        self._emit_event(
            event_id=event_id,
            action="PREDICT",
            outcome=direction,
            details={
                "probability_up": prob_rounded,
                "direction": direction,
                "model_version": model.model_version,
                "trained_through": trained_through,
                "drift_detected": drift_detected,
            },
            enqueue_central=False,
        )
        return payload

    def _build_abstention_payload(
        self,
        event_id: str,
        as_of: str,
        target_date: str,
        data_sha256: str | None,
        drift_detected: bool,
        reason_code: str,
    ) -> dict[str, Any]:
        model = self.active_model
        return {
            "schema_version": "1.0",
            "roll_no": self.settings.roll_no,
            "session_id": self.settings.session_id,
            "event_id": event_id,
            "symbol": "NVDA",
            "as_of": as_of,
            "target_date": target_date,
            "status": "ABSTAINED",
            "direction": None,
            "probability_up": None,
            "model_version": model.model_version if model else None,
            "model_sha256": model.model_sha256 if model else None,
            "trained_through": min(model.trained_through, as_of) if model else None,
            "data_sha256": data_sha256,
            "drift_detected": bool(drift_detected),
            "reason_code": reason_code,
        }

    def _submit_persisted_envelope(
        self,
        payload: dict[str, Any],
        deadline_utc: str | None,
        recovery_only: bool = False,
    ) -> bool:
        """Submit exact persisted envelope with bounded transient retries within deadline."""
        assert self.client is not None
        event_id = str(payload["event_id"])
        max_attempts = 1 if recovery_only else 5
        backoff = 1.0

        for attempt in range(max_attempts):
            if not recovery_only and deadline_utc and _seconds_until(deadline_utc) <= 1.0:
                break

            resp: APIResponse = self.client.post_prediction(payload)
            accepted = resp.status_code in (200, 201) and resp.body is not None and bool(
                resp.body.get("receipt_id")
            )
            receipt = resp.body if accepted else None

            prior = self.state.get_prediction_record(self.settings.session_id, event_id)
            was_accepted = bool(prior["accepted"]) if prior else False

            self.state.record_prediction_attempt(
                roll_no=self.settings.roll_no,
                session_id=self.settings.session_id,
                event_id=event_id,
                payload=payload,
                http_status=resp.status_code,
                receipt=receipt,
                error=resp.error,
                accepted=accepted,
            )

            if accepted:
                if not was_accepted:
                    NVDA_PREDICTIONS_TOTAL.labels(status=str(payload["status"])).inc()
                self._emit_event(
                    event_id=event_id,
                    action="SUBMIT",
                    outcome="ACCEPTED",
                    details={
                        "http_status": resp.status_code,
                        "receipt_id": receipt.get("receipt_id") if receipt else None,
                        "status": payload["status"],
                    },
                    enqueue_central=False,
                )
                return True

            # Non-retryable client/contract/state errors
            if resp.status_code in (401, 403, 409, 422):
                NVDA_SUBMISSION_FAILURES_TOTAL.inc()
                self._emit_event(
                    event_id=event_id,
                    action="SUBMIT",
                    outcome=f"NON_RETRYABLE_{resp.status_code}",
                    details={"http_status": resp.status_code, "error": resp.error},
                    enqueue_central=False,
                )
                return False

            # Transient transport / 429 / 503 failure -> retry within deadline
            NVDA_SUBMISSION_FAILURES_TOTAL.inc()
            if attempt + 1 < max_attempts:
                sleep_s = resp.retry_after if resp.retry_after is not None else backoff
                remaining = _seconds_until(deadline_utc, default_sec=30.0) - 2.0
                if remaining <= 0:
                    break
                time.sleep(min(sleep_s, remaining, 10.0))
                backoff = min(backoff * 2.0, 8.0)

        return False

    # ---------- Autonomous non-blocking retraining ----------

    def _trigger_retrain_async(
        self,
        event_id: str,
        trigger_evidence_id: str,
        bars: list[dict[str, Any]],
        data_sha256: str,
        drift_reasons: list[str],
    ) -> None:
        # Check labeled transition count (rows - 20 warm-up - 1 final unlabeled row)
        est_labeled = max(0, len(bars) - 21)
        if est_labeled < FROZEN_POLICY.min_labeled_rows_for_retrain:
            self.state.set_kv("pending_retrain_trigger", trigger_evidence_id)
            self._emit_event(
                event_id=event_id,
                action="RETRAIN_REQUESTED",
                outcome="BLOCKED_INSUFFICIENT_DATA",
                details={
                    "trigger_evidence_id": trigger_evidence_id,
                    "available_labeled_rows": est_labeled,
                    "required_labeled_rows": FROZEN_POLICY.min_labeled_rows_for_retrain,
                    "data_sha256": data_sha256,
                    "drift_reasons": drift_reasons,
                },
                enqueue_central=True,
                evidence_id=f"{event_id}-retrain-blocked",
            )
            return

        with self._retrain_lock:
            if self._retrain_thread is not None and self._retrain_thread.is_alive():
                return
            self.state.set_kv("pending_retrain_trigger", None)
            self.state.set_kv("last_retrain_data_sha", data_sha256)
            self._emit_event(
                event_id=event_id,
                action="RETRAIN_REQUESTED",
                outcome="INITIATED",
                details={
                    "trigger_evidence_id": trigger_evidence_id,
                    "available_labeled_rows": est_labeled,
                    "data_sha256": data_sha256,
                    "label_cutoff": str(bars[-1]["date"]),
                    "drift_reasons": drift_reasons,
                },
                enqueue_central=True,
                evidence_id=f"{event_id}-retrain-req",
            )
            self._retrain_thread = threading.Thread(
                target=self._run_retrain_job,
                args=(event_id, trigger_evidence_id, list(bars), data_sha256),
                name=f"nvda-retrain-{event_id}",
                daemon=True,
            )
            self._retrain_thread.start()

    def _run_retrain_job(
        self,
        event_id: str,
        trigger_evidence_id: str,
        bars: list[dict[str, Any]],
        data_sha256: str,
    ) -> None:
        run_tag = uuid.uuid4().hex[:6]
        old_model = self.active_model
        old_version = old_model.model_version if old_model else None
        old_sha = old_model.model_sha256 if old_model else None

        try:
            outcome = train_and_evaluate_bars(
                bars=bars,
                models_dir=self.settings.models_dir,
                mlflow_tracking_uri=self.settings.mlflow_tracking_uri,
                trigger_reason=f"drift:{event_id}",
                auto_promote=True,
                manifest_path=self.settings.evidence_path / "model_manifest.json",
            )
            self._emit_event(
                event_id=event_id,
                action="TRAIN",
                outcome="COMPLETED",
                model_version_override=outcome.model_version,
                details={
                    "trigger_evidence_id": trigger_evidence_id,
                    "candidate_version": outcome.model_version,
                    "candidate_sha256": outcome.model_sha256,
                    "model_family": outcome.model_family,
                    "trained_through": outcome.trained_through,
                    "data_sha256": outcome.data_sha256,
                    "dvc_revision": outcome.dvc_revision,
                    "mlflow_run_id": outcome.mlflow_run_id,
                    "validation_metrics": outcome.validation_metrics,
                },
                enqueue_central=True,
                evidence_id=f"{event_id}-train-{run_tag}",
            )

            gate = outcome.gate_decision
            self._emit_event(
                event_id=event_id,
                action="QUALITY_CHECK",
                outcome="PASSED" if gate.passed else "FAILED",
                model_version_override=outcome.model_version,
                details=gate.to_dict(),
                enqueue_central=True,
                evidence_id=f"{event_id}-qcheck-{run_tag}",
            )

            if outcome.promoted:
                reloaded = self.reload_active_model()
                self.state.set_kv("events_since_promotion", 0)
                self.state.set_kv("moderate_drift_streak", 0)
                NVDA_MODEL_RETRAINS_TOTAL.labels(outcome="promoted").inc()
                self._emit_event(
                    event_id=event_id,
                    action="PROMOTE",
                    outcome="DEPLOYED",
                    model_version_override=outcome.model_version,
                    details={
                        "old_model_version": old_version,
                        "old_model_sha256": old_sha,
                        "new_model_version": outcome.model_version,
                        "new_model_sha256": outcome.model_sha256,
                        "serving_confirmed": bool(
                            reloaded is not None and reloaded.model_version == outcome.model_version
                        ),
                        "mlflow_run_id": outcome.mlflow_run_id,
                        "trained_through": outcome.trained_through,
                    },
                    enqueue_central=True,
                    evidence_id=f"{event_id}-promote-{run_tag}",
                )
                self._notify_slack_async(
                    f"[NVDA {self.settings.roll_no}] MODEL PROMOTED | {old_version} -> {outcome.model_version} "
                    f"(Brier={outcome.validation_metrics.get('brier_score')}, trained_through={outcome.trained_through})"
                )
            else:
                NVDA_MODEL_RETRAINS_TOTAL.labels(outcome="rejected").inc()
                self._emit_event(
                    event_id=event_id,
                    action="REJECT",
                    outcome="INCUMBENT_RETAINED",
                    model_version_override=old_version,
                    details={
                        "rejected_candidate_version": outcome.model_version,
                        "rejected_candidate_sha256": outcome.model_sha256,
                        "incumbent_version": old_version,
                        "reasons": gate.reasons,
                        "candidate_metrics": gate.candidate_metrics,
                        "incumbent_metrics": gate.incumbent_metrics,
                    },
                    enqueue_central=True,
                    evidence_id=f"{event_id}-reject-{run_tag}",
                )
                self._notify_slack_async(
                    f"[NVDA {self.settings.roll_no}] CANDIDATE REJECTED | {outcome.model_version} failed gate "
                    f"(incumbent {old_version} retained) | {gate.reasons[0] if gate.reasons else ''}"
                )
        except Exception as exc:  # noqa: BLE001
            logger.exception("Background retraining failed: %s", exc)
            NVDA_MODEL_RETRAINS_TOTAL.labels(outcome="failed").inc()
            self._emit_event(
                event_id=event_id,
                action="TRAIN",
                outcome="FAILED",
                details={"trigger_evidence_id": trigger_evidence_id, "error": str(exc)[:400]},
                enqueue_central=True,
                evidence_id=f"{event_id}-train-fail-{run_tag}",
            )

    # ---------- Central operational evidence outbox flusher ----------

    def flush_evidence_outbox(self) -> int:
        if self.client is None or self.settings.data_mode != "replay":
            return 0
        pending = self.state.list_pending_evidence(limit=25)
        sent_count = 0
        for item in pending:
            payload = item["payload"]
            resp = self.client.post_agent_event(payload)
            ok = resp.status_code in (200, 201)
            permanent_reject = resp.status_code in (401, 403, 409, 413, 422)
            self.state.record_evidence_attempt(
                session_id=item["session_id"],
                evidence_id=item["evidence_id"],
                payload=payload,
                http_status=resp.status_code,
                receipt=resp.body if ok else None,
                error=resp.error,
                mark_done=(ok or permanent_reject),
            )
            if ok:
                sent_count += 1
            elif resp.status_code == 429 and resp.retry_after:
                time.sleep(min(resp.retry_after, 3.0))
                break
            elif resp.status_code is None or resp.status_code == 503:
                break
        NVDA_EVIDENCE_QUEUE_PENDING.set(self.state.count_pending_evidence())
        return sent_count

    # ---------- Helpers ----------

    def _emit_event(
        self,
        event_id: str | None,
        action: str,
        outcome: str,
        details: dict[str, Any],
        enqueue_central: bool,
        evidence_id: str | None = None,
        model_version_override: str | None = None,
    ) -> None:
        mv = (
            model_version_override
            if model_version_override is not None
            else (self.active_model.model_version if self.active_model else None)
        )
        self.state.log_agent_event(
            roll_no=self.settings.roll_no,
            session_id=self.settings.session_id or "offline",
            event_id=event_id,
            action=action,
            outcome=outcome,
            model_version=mv,
            details=details,
            enqueue_central=(enqueue_central and self.settings.data_mode == "replay"),
            evidence_id=evidence_id,
        )
        NVDA_EVIDENCE_QUEUE_PENDING.set(self.state.count_pending_evidence())

    def _notify_slack_async(self, text: str) -> None:
        """Best-effort non-blocking Slack notification when runtime SLACK_WEBHOOK_URL is set."""
        url = self.settings.slack_webhook_url
        if not url or self.settings.data_mode != "replay":
            return

        def _send() -> None:
            try:
                httpx.post(url, json={"text": text}, timeout=5.0)
            except Exception:  # noqa: BLE001
                logger.warning("Runtime Slack notification failed (webhook redacted)")

        threading.Thread(target=_send, name="nvda-slack-notify", daemon=True).start()

    def _update_matured_brier_metric(self) -> None:
        matured = self.state.get_matured_outcomes()
        if matured:
            tail = matured[-FROZEN_POLICY.bias_min_matured :]
            brier = sum((p - float(y)) ** 2 for p, y in tail) / len(tail)
            NVDA_MATURED_BRIER_SCORE.set(brier)
