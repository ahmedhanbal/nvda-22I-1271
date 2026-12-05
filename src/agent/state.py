"""Durable SQLite state store and append-only JSONL evidence writers."""
from __future__ import annotations

import contextlib
import datetime as dt
import json
import sqlite3
import threading
from pathlib import Path
from typing import Any, Iterator


def utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class DurableStateStore:
    """Thread-safe persistent store surviving container restarts."""

    def __init__(self, evidence_dir: Path) -> None:
        self.evidence_dir = evidence_dir
        self.evidence_dir.mkdir(parents=True, exist_ok=True)
        (self.evidence_dir / "snapshots").mkdir(parents=True, exist_ok=True)

        self.db_path = self.evidence_dir / "state.db"
        self.predictions_jsonl = self.evidence_dir / "predictions.jsonl"
        self.agent_events_jsonl = self.evidence_dir / "agent_events.jsonl"
        self.agent_receipts_jsonl = self.evidence_dir / "agent_receipts.jsonl"

        self._lock = threading.RLock()
        self._init_db()

    @contextlib.contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS predictions (
                    session_id TEXT NOT NULL,
                    event_id TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    accepted INTEGER NOT NULL DEFAULT 0,
                    receipt_json TEXT,
                    attempt_count INTEGER NOT NULL DEFAULT 0,
                    created_at_utc TEXT NOT NULL,
                    updated_at_utc TEXT NOT NULL,
                    PRIMARY KEY (session_id, event_id)
                );

                CREATE TABLE IF NOT EXISTS matured_predictions (
                    session_id TEXT NOT NULL,
                    event_id TEXT NOT NULL,
                    as_of TEXT NOT NULL,
                    target_date TEXT NOT NULL,
                    probability_up REAL NOT NULL,
                    as_of_close REAL NOT NULL,
                    settled INTEGER NOT NULL DEFAULT 0,
                    actual_up INTEGER,
                    brier_loss REAL,
                    PRIMARY KEY (session_id, event_id)
                );

                CREATE TABLE IF NOT EXISTS evidence_outbox (
                    session_id TEXT NOT NULL,
                    evidence_id TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    sent INTEGER NOT NULL DEFAULT 0,
                    receipt_json TEXT,
                    attempts INTEGER NOT NULL DEFAULT 0,
                    last_error TEXT,
                    created_at_utc TEXT NOT NULL,
                    PRIMARY KEY (session_id, evidence_id)
                );

                CREATE TABLE IF NOT EXISTS kv_state (
                    key TEXT PRIMARY KEY,
                    value_json TEXT NOT NULL
                );
                """
            )

    def _append_jsonl(self, path: Path, record: dict[str, Any]) -> None:
        line = json.dumps(record, ensure_ascii=False, separators=(",", ":"))
        with path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
            f.flush()

    # ---------- Raw immutable snapshots ----------

    def archive_raw_snapshot(
        self,
        session_id: str,
        event_id: str | None,
        raw_payload: dict[str, Any],
    ) -> Path:
        """Archive the original raw snapshot once; never overwrite if repaired later."""
        safe_session = "".join(c if c.isalnum() or c in "-_" else "_" for c in (session_id or "offline"))
        safe_event = "".join(c if c.isalnum() or c in "-_" else "_" for c in (event_id or "warmup"))
        snap_dir = self.evidence_dir / "snapshots" / safe_session
        snap_dir.mkdir(parents=True, exist_ok=True)
        snap_path = snap_dir / f"{safe_event}.json"
        with self._lock:
            if not snap_path.exists():
                snap_path.write_text(
                    json.dumps(raw_payload, indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
        return snap_path

    # ---------- Predictions & idempotence ----------

    def get_prediction_record(self, session_id: str, event_id: str) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM predictions WHERE session_id=? AND event_id=?",
                (session_id, event_id),
            ).fetchone()
            if row is None:
                return None
            return {
                "session_id": row["session_id"],
                "event_id": row["event_id"],
                "payload": json.loads(row["payload_json"]),
                "accepted": bool(row["accepted"]),
                "receipt": json.loads(row["receipt_json"]) if row["receipt_json"] else None,
                "attempt_count": int(row["attempt_count"]),
            }

    def persist_pending_prediction(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Persist exact prediction envelope BEFORE first POST.

        If an envelope already exists for (session_id, event_id), returns the
        existing envelope unchanged to enforce strict retry idempotence.
        """
        session_id = str(payload["session_id"])
        event_id = str(payload["event_id"])
        now = utc_now_iso()
        with self._lock, self._connect() as conn:
            existing = conn.execute(
                "SELECT * FROM predictions WHERE session_id=? AND event_id=?",
                (session_id, event_id),
            ).fetchone()
            if existing is not None:
                return {
                    "session_id": existing["session_id"],
                    "event_id": existing["event_id"],
                    "payload": json.loads(existing["payload_json"]),
                    "accepted": bool(existing["accepted"]),
                    "receipt": (
                        json.loads(existing["receipt_json"]) if existing["receipt_json"] else None
                    ),
                    "attempt_count": int(existing["attempt_count"]),
                }
            payload_json = json.dumps(payload, sort_keys=True, ensure_ascii=False)
            conn.execute(
                """
                INSERT INTO predictions
                (session_id, event_id, payload_json, accepted, receipt_json, attempt_count, created_at_utc, updated_at_utc)
                VALUES (?, ?, ?, 0, NULL, 0, ?, ?)
                """,
                (session_id, event_id, payload_json, now, now),
            )
            self._set_kv_conn(conn, "latest_prediction_payload", payload)
            return {
                "session_id": session_id,
                "event_id": event_id,
                "payload": payload,
                "accepted": False,
                "receipt": None,
                "attempt_count": 0,
            }

    def record_prediction_attempt(
        self,
        roll_no: str,
        session_id: str,
        event_id: str,
        payload: dict[str, Any],
        http_status: int | None,
        receipt: dict[str, Any] | None,
        error: str | None,
        accepted: bool,
    ) -> int:
        """Record every POST /v1/predictions attempt to SQLite and predictions.jsonl."""
        now = utc_now_iso()
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT attempt_count, accepted, receipt_json FROM predictions WHERE session_id=? AND event_id=?",
                (session_id, event_id),
            ).fetchone()
            attempt_no = (int(row["attempt_count"]) if row else 0) + 1
            new_accepted = 1 if (accepted or (row and row["accepted"])) else 0
            receipt_json = (
                json.dumps(receipt, ensure_ascii=False)
                if receipt is not None
                else (row["receipt_json"] if row else None)
            )
            conn.execute(
                """
                UPDATE predictions
                SET attempt_count=?, accepted=?, receipt_json=?, updated_at_utc=?
                WHERE session_id=? AND event_id=?
                """,
                (attempt_no, new_accepted, receipt_json, now, session_id, event_id),
            )

            log_record = {
                "timestamp_utc": now,
                "roll_no": roll_no,
                "session_id": session_id,
                "event_id": event_id,
                "attempt_no": attempt_no,
                "payload": payload,
                "http_status": http_status,
                "receipt": receipt,
                "error": error,
            }
            self._append_jsonl(self.predictions_jsonl, log_record)
            self._set_kv_conn(conn, "latest_prediction_payload", payload)
            if receipt and receipt.get("receipt_id"):
                self._set_kv_conn(conn, "last_receipt_id", str(receipt["receipt_id"]))
            return attempt_no

    # ---------- Delayed-label settlement ----------

    def track_forecast_for_settlement(
        self,
        session_id: str,
        event_id: str,
        as_of: str,
        target_date: str,
        probability_up: float,
        as_of_close: float,
    ) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO matured_predictions
                (session_id, event_id, as_of, target_date, probability_up, as_of_close, settled)
                VALUES (?, ?, ?, ?, ?, ?, 0)
                """,
                (session_id, event_id, as_of, target_date, float(probability_up), float(as_of_close)),
            )

    def settle_matured_forecasts(self, valid_bars: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Settle open forecasts whose target_date bar is now present and valid."""
        close_by_date = {str(b["date"]): float(b["close"]) for b in valid_bars}
        settled_now: list[dict[str, Any]] = []
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM matured_predictions WHERE settled=0"
            ).fetchall()
            for r in rows:
                tdate = str(r["target_date"])
                if tdate in close_by_date:
                    next_close = close_by_date[tdate]
                    actual_up = 1 if next_close > float(r["as_of_close"]) else 0
                    prob = float(r["probability_up"])
                    brier = (prob - float(actual_up)) ** 2
                    conn.execute(
                        """
                        UPDATE matured_predictions
                        SET settled=1, actual_up=?, brier_loss=?
                        WHERE session_id=? AND event_id=?
                        """,
                        (actual_up, brier, r["session_id"], r["event_id"]),
                    )
                    settled_now.append(
                        {
                            "event_id": r["event_id"],
                            "as_of": r["as_of"],
                            "target_date": tdate,
                            "probability_up": prob,
                            "actual_up": actual_up,
                            "brier_loss": round(brier, 6),
                        }
                    )
        return settled_now

    def get_matured_outcomes(self) -> list[tuple[float, int]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT probability_up, actual_up
                FROM matured_predictions
                WHERE settled=1 AND actual_up IS NOT NULL
                ORDER BY target_date ASC
                """
            ).fetchall()
            return [(float(r["probability_up"]), int(r["actual_up"])) for r in rows]

    # ---------- Agent events & central evidence outbox ----------

    def log_agent_event(
        self,
        roll_no: str,
        session_id: str,
        event_id: str | None,
        action: str,
        outcome: str,
        model_version: str | None,
        details: dict[str, Any],
        enqueue_central: bool = False,
        evidence_id: str | None = None,
    ) -> dict[str, Any]:
        now = utc_now_iso()
        local_record = {
            "timestamp_utc": now,
            "roll_no": roll_no,
            "session_id": session_id,
            "event_id": event_id,
            "action": action,
            "outcome": outcome,
            "model_version": model_version,
            "details": details,
        }
        with self._lock:
            self._append_jsonl(self.agent_events_jsonl, local_record)
            self.set_kv("last_action", action)
            if enqueue_central and evidence_id:
                central_payload = {
                    "schema_version": "1.0",
                    "roll_no": roll_no,
                    "session_id": session_id,
                    "event_id": event_id,
                    "evidence_id": evidence_id[:128],
                    "timestamp_utc": now,
                    "action": action,
                    "outcome": outcome,
                    "model_version": model_version,
                    "details": details,
                }
                with self._connect() as conn:
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO evidence_outbox
                        (session_id, evidence_id, payload_json, sent, receipt_json, attempts, last_error, created_at_utc)
                        VALUES (?, ?, ?, 0, NULL, 0, NULL, ?)
                        """,
                        (
                            session_id,
                            central_payload["evidence_id"],
                            json.dumps(central_payload, sort_keys=True, ensure_ascii=False),
                            now,
                        ),
                    )
        return local_record

    def list_pending_evidence(self, limit: int = 25) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT session_id, evidence_id, payload_json, attempts
                FROM evidence_outbox
                WHERE sent=0
                ORDER BY created_at_utc ASC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            return [
                {
                    "session_id": r["session_id"],
                    "evidence_id": r["evidence_id"],
                    "payload": json.loads(r["payload_json"]),
                    "attempts": int(r["attempts"]),
                }
                for r in rows
            ]

    def count_pending_evidence(self) -> int:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS c FROM evidence_outbox WHERE sent=0").fetchone()
            return int(row["c"]) if row else 0

    def record_evidence_attempt(
        self,
        session_id: str,
        evidence_id: str,
        payload: dict[str, Any],
        http_status: int | None,
        receipt: dict[str, Any] | None,
        error: str | None,
        mark_done: bool,
    ) -> None:
        now = utc_now_iso()
        receipt_str = json.dumps(receipt, ensure_ascii=False) if receipt is not None else None
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                UPDATE evidence_outbox
                SET attempts=attempts+1,
                    sent=CASE WHEN ? THEN 1 ELSE sent END,
                    receipt_json=CASE WHEN ? IS NOT NULL THEN ? ELSE receipt_json END,
                    last_error=?
                WHERE session_id=? AND evidence_id=?
                """,
                (
                    1 if mark_done else 0,
                    receipt_str,
                    receipt_str,
                    error,
                    session_id,
                    evidence_id,
                ),
            )
            receipt_record = {
                "timestamp_utc": now,
                "payload": payload,
                "http_status": http_status,
                "receipt": receipt,
                "error": error,
            }
            self._append_jsonl(self.agent_receipts_jsonl, receipt_record)

    # ---------- Key-value state ----------

    @staticmethod
    def _set_kv_conn(conn: sqlite3.Connection, key: str, value: Any) -> None:
        conn.execute(
            """
            INSERT INTO kv_state (key, value_json) VALUES (?, ?)
            ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json
            """,
            (key, json.dumps(value, ensure_ascii=False)),
        )

    def set_kv(self, key: str, value: Any) -> None:
        with self._lock, self._connect() as conn:
            self._set_kv_conn(conn, key, value)

    def get_kv(self, key: str, default: Any = None) -> Any:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT value_json FROM kv_state WHERE key=?", (key,)).fetchone()
            if row is None:
                return default
            return json.loads(row["value_json"])

    def get_latest_prediction(self) -> dict[str, Any] | None:
        return self.get_kv("latest_prediction_payload", None)

    def get_agent_status_snapshot(self, roll_no: str, model_version: str | None) -> dict[str, Any]:
        return {
            "roll_no": roll_no,
            "last_event_id": self.get_kv("last_event_id", None),
            "state": self.get_kv("agent_state", "IDLE"),
            "last_action": self.get_kv("last_action", None),
            "model_version": model_version,
            "drift_detected": bool(self.get_kv("drift_detected", False)),
            "last_receipt_id": self.get_kv("last_receipt_id", None),
        }
