# Architectural & Policy Decisions (`DECISIONS.md`)

**Roll Number:** `22I-1271`  
**Service:** NVDA Market Intelligence API

---

## 1. Service Boundaries & Architecture
- **Decision:** Monolithic Python/FastAPI service (`api`) hosting the 5 required REST endpoints on port `8000` alongside an internal background Operational AI Agent loop (`asyncio`/threaded polling + non-blocking background retraining thread), paired in Docker Compose with `mlflow`, `prometheus`, `grafana`, and `alertmanager`.
- **Alternatives Considered:** Separate Airflow/Celery orchestrator container + Redis broker. Rejected because Airflow is explicitly optional, increases memory/startup latency under 4-hour time constraints, and adds cross-container failure modes for atomic model hot-reloading.
- **Benefit:** Single container owns the serving model pointer and durable SQLite state (`state.db`), enabling atomic, thread-safe hot-reload on promotion and strict persistence across `docker compose down` / `up`.

## 2. Data Ingestion, Normalization & Validation Rules
- **Schema:** Exact 6-column OHLCV contract (`date,open,high,low,close,volume`). During initial development ingestion from `all_stocks_5yr.csv`, only `Name == "NVDA"` rows are extracted and normalized into `data/nvda.csv` (dropping `Name`, enforcing ISO `YYYY-MM-DD`, finite positive floats, non-negative integer volume).
- **Validation Rules (Strict):**
  - Required columns present; no NaN/null/Inf values in any OHLCV field.
  - `date` matches strict `YYYY-MM-DD` valid calendar date, strictly ascending, zero duplicates.
  - `open > 0`, `high > 0`, `low > 0`, `close > 0`.
  - `low <= open <= high`, `low <= close <= high`, `low <= high`.
  - `volume` is a non-negative integer (`>= 0`, no fractional floats, no booleans).
- **Malformed Data Handling:** Malformed bars during replay are **never repaired by fabrication or dropped silently** for prediction; they increment `nvda_data_validation_failures_total`, emit `VALIDATE` (`outcome="FAILED"`) to local and central evidence, preserve the raw received snapshot immutably under `EVIDENCE_PATH/snapshots/`, and submit `status="ABSTAINED"` with `reason_code="INVALID_DATA"`. Malformed data is explicitly separated from statistical drift.
- **Canonical Snapshot Hashing:** `data_sha256` uses lowercase hex SHA-256 of `json.dumps(sorted_bars, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False)` with stable sort by `date`. Returns `None` only when serialization fails on an `INVALID_DATA` abstention (e.g., `NaN`/`Infinity`).

## 3. Feature Engineering & Leakage Prevention
- **Strict Causality:** Every feature at session `t` uses only OHLCV bars `<= t` (expanding/rolling windows shifted with zero lookahead).
  - Multi-horizon log returns: `ret_1d`, `ret_3d`, `ret_5d`, `ret_10d`, `ret_20d`.
  - Realized volatility: rolling `5d`, `10d`, `20d` std of 1-day log returns + vol ratio (`vol_5d / vol_20d`).
  - Candle structure: intraday range `(high - low) / close`, body `(close - open) / open`, close position in range `(close - low) / (high - low + 1e-9)`, overnight gap `(open_t - close_{t-1}) / close_{t-1}`.
  - Momentum/trend: EMA(5)/EMA(20) - 1, 14-day Wilder/rolling RSI (normalized to `[-1, 1]`), price vs 20-day SMA.
  - Volume regime: `log1p(volume)` z-score over 20-day rolling window, 5d/20d volume ratio.
- **Label & Cutoff Rule:** Label `y_t = 1` iff `close_{t+1} > close_t` (ties = `0`). The final visible bar has no next-session close and is strictly excluded from training/evaluation. `trained_through` records the date of the latest label observation (`t+1`), guaranteed `<= as_of`.

## 4. Model Family, Calibration & Evaluation
- **Decision:** CPU-friendly calibrated ensemble blending L2-regularized `LogisticRegression` (with `StandardScaler`) and shallow regularized `HistGradientBoostingClassifier`, calibrated using out-of-fold chronological Platt scaling / probability shrinkage toward the causal base rate.
- **Rationale:** Live replay predictive skill is scored via **Brier score** relative to a 60-day causal UP-fraction baseline clipped to `[0.05, 0.95]`. Daily equity direction has low signal-to-noise ratio; uncalibrated tree models produce extreme probabilities (`0.15`/`0.85`) that suffer severe quadratic Brier penalties. Heavy regularization + probability calibration keeps predictions well-calibrated while capturing genuine momentum/volatility signals.
- **Evaluation:** Expanding-window walk-forward time-series cross-validation (5 chronological folds, minimum 250 training rows). Reports Brier score, 60-day baseline Brier score, Brier skill `clamp(1 - model_brier / baseline_brier, 0, 1)`, raw accuracy, balanced accuracy, log-loss, and coverage.

## 5. Frozen Drift & Bias Detection Policy
*(Fixed in `src/config.py`; runtime `.env` cannot override these policy constants during replay. Thresholds were empirically calibrated by sliding over clean historical NVDA data to prevent small-window false alarms.)*
- **Data / Regime Drift:** Evaluated on the latest **40 valid bars** against the active model's training reference distribution (explicitly returning `evaluated: false` with `insufficient_window` or `invalid_reference_stats` instead of silently returning no drift):
  - Feature Population Stability Index (PSI) across 3 non-overlapping stationary daily features (`ret_1d`, `vol_log_z20`, `hl_range`) using **5 quantile bins**, **Laplace smoothing (`alpha=1.0`)**, and out-of-range value clipping so extreme shifts count in outer bins rather than being dropped: moderate `max_psi >= 0.85` (~95th pct on clean NVDA history), severe `>= 1.25`.
  - Volatility regime shift: 5-day rolling median of `vol_20d` vs training median `vol_20d` (damps single-bar spikes): moderate `>= 2.5x` or `<= 0.35x`, severe `>= 3.2x` or `<= 0.25x`.
  - Return mean shift: 40-day mean return z-score vs reference (calibrated for equity fat tails): moderate `|z| >= 3.2`, severe `|z| >= 4.0`.
- **Concept / Prediction Bias Drift:** Evaluated once `>= 20` valid matured outcomes exist (so `2 SE ≈ 0.224` on binary labels):
  - Rolling 20-event Brier score `>= max(0.275, ref_brier + 0.03)` (severe), OR
  - Absolute calibration bias `|mean(probability_up) - mean(realized_up)| >= 0.25` (> 2.2 SE, severe).
- **Multi-Signal Gating, Persistence & Cooldown:**
  - Fires immediately on any **severe** breach or `>= 2` independent moderate signals.
  - A single moderate warning escalates to actionable drift only after **2 consecutive events** (`drift_persistence_events=2`).
  - Post-promotion cooldown (`retrain_cooldown_events=3`) suppresses non-severe retrain storms immediately after a promotion while still reacting immediately to severe shocks.
  - `to_details()` always populates `triggered_by`, `statistic`, and `threshold` from the actual primary triggering signal so central evidence payloads are internally consistent.

## 6. Frozen Retraining, Quality Gate & Fallback Policy
- **Minimum Safe Labeled Data:** `>= 120` valid labeled transitions required to train a candidate. If drift triggers when fewer valid labeled transitions exist, the agent logs `RETRAIN_REQUESTED` (`outcome="BLOCKED_INSUFFICIENT_DATA"`) locally and centrally, retains the incumbent model, and automatically resumes retraining as soon as valid bars accumulate to `>= 120`.
- **Non-Blocking Execution:** Retraining executes in a dedicated background worker thread so `OPEN` event polling and deadline-critical `POST /v1/predictions` submissions are never delayed.
- **Frozen Quality Gate Criteria:** Candidate passes iff ALL hold:
  1. Walk-forward validation has `>= 40` evaluated transitions.
  2. All predicted probabilities are finite and strictly within `[0.0, 1.0]`.
  3. Predictions are non-degenerate (`std(p) >= 0.002` and `0.02 <= mean(p) <= 0.98`).
  4. Walk-forward Brier score `<= 0.255` AND `<= incumbent_brier + 0.005` (or improves on the recent 60-day validation slice when triggered by concept drift).
- **Promotion & Rollback:** Passing candidate is saved immutably as `models/nvda-v{N}/`, SHA-256 hashed, logged to MLflow, written atomically to `models/active_pointer.json` (preserving `previous_version` for instant rollback), and hot-reloaded into the live predictor. Failing candidate is logged as `REJECT` and the incumbent continues serving uninterrupted.

## 7. Failure Handling & Idempotence
- **Envelope-Before-Send:** Before calling `POST /v1/predictions`, the exact 16-field JSON payload is committed to SQLite (`pending_predictions`). Any retry due to network timeout, HTTP `429` (honoring `Retry-After`), or HTTP `503` resends the exact persisted bytes.
- **No Blind Retries on Client/State Errors:** HTTP `401`/`403` (auth/identity), `422` (schema), and `409` (closed/conflicting) stop retries immediately and log structured error evidence.
- **Central Operational Evidence (`POST /v1/agent-events`):** Queued in SQLite (`evidence_outbox`) and flushed asynchronously so evidence delivery never delays predictions. After `FINISHED`, prediction polling stops while evidence flushing continues until `evidence_deadline_utc`.

## 8. Secret Hygiene & Alerting
- `MARKET_API_TOKEN` and `SLACK_WEBHOOK_URL` are supplied strictly via runtime `.env` (gitignored).
- Alertmanager uses a template (`monitoring/alertmanager.yml.tmpl`) rendered into `/tmp/alertmanager.yml` at container startup via `alertmanager-entrypoint.sh`, ensuring zero webhook URLs exist in Git or baked images.
- All logs and JSONL traces strip `Authorization` headers and never serialize tokens or webhook URLs.

## 9. Risks & Mitigations
| Risk | Mitigation |
|---|---|
| Overconfident probabilities penalized heavily by Brier score | L2 regularization + calibrated probability blending + direct walk-forward comparison vs 60-day causal baseline |
| Retraining stalls `OPEN` event submission past 90s deadline | Dedicated background retrain worker; serving predictor uses thread-safe lock for instant inference |
| Container restart mid-replay causes duplicate conflicting submission | SQLite persistent volume stores exact payload & receipt keyed by `(session_id, event_id)` |
| Malformed bar accidentally triggers false drift alert or poisons history | Validation runs before drift check; malformed snapshots abstain (`INVALID_DATA`), keep raw archive, never overwrite clean history |
| Docker/GHCR rejects uppercase repository name (`nvda-22I-1271`) | CI workflow lowercases `GITHUB_REPOSITORY` before tagging `ghcr.io/ahmedhanbal/nvda-22i-1271` |

## 10. Debugging & Verification Log
- **2026-12-05 (CI/GHCR):** Caught GHCR uppercase tag incompatibility (`nvda-22I-1271` -> must lowercase to `nvda-22i-1271` in Docker image reference) while reviewing course CD notes; added explicit lowercase normalization in `.github/workflows/ci.yml`.
- **2026-12-05 (MLflow backend):** Initial benchmark under MLflow 3.x rejected `file:///` tracking store; switched default/fallback tracking URI to `sqlite:///` so both Docker (MLflow 2.19) and host Python (MLflow 3.x) log runs and artifacts reliably.
- **2026-12-05 (DVC revision lookup):** `_read_dvc_revision()` initially only checked `/app/data/nvda.csv.dvc`; expanded search order (`Path.cwd()`, repo root, `/app`) so DVC MD5 hashes are recorded identically inside and outside Docker.
- **2026-12-05 (Windows -> Linux entrypoint LF):** Enforced LF line endings via `.gitattributes` on `monitoring/alertmanager-entrypoint.sh` so `/bin/sh` executes cleanly inside `prom/alertmanager` on Windows hosts.
- **2026-12-05 (SQLite persistence concurrency):** First `pytest` run caught two SQLite bugs in `src/agent/state.py`: (1) nested `self.set_kv()` opening a second connection inside an open write transaction caused a database lock on Windows; (2) `record_evidence_attempt` passed a raw `dict` instead of serialized JSON string into `CASE WHEN ? IS NOT NULL`. Fixed via shared-connection `_set_kv_conn`, explicit connection closing context manager, and serialized `receipt_str`; all 16/16 `pytest` cases then passed cleanly.
- **2026-12-05 (CI DVC `pathspec` & MLflow `sqlalchemy` incompatibilities):** First CI run (`47488529878`) failed on `dvc pull` (`pathspec>=1.0` removed `_DIR_MARK` needed by `dvc==3.58.0`); second CI run (`47488808713`) and local `nvda-mlflow` container failed with `ImportError: cannot import name 'FallbackAsyncAdaptedQueuePool' from 'sqlalchemy.pool'` because `SQLAlchemy 2.1` broke `mlflow==2.19.0`. Pinned `"pathspec<1.0" "sqlalchemy<2.1"` in `Dockerfile` and `.github/workflows/ci.yml`; both local Compose `nvda-mlflow` and CI `pytest`+GHCR (`47489014400`) passed cleanly.
- **2026-12-05 (Drift detector statistical calibration):** Empirical sliding-window audit of our initial `src/drift/detector.py` (10 bins, 20-bar window, `1e-6` smoothing, single-signal OR) confirmed severe upward PSI bias (`(10-1)/20 = 0.45 > 0.25` plus empty-bin log blowups) that caused false-alarm retrains on clean mock replay events (`evt-0001`, `evt-0003`, `evt-0005`). Upgraded to 5 quantile bins, 40-bar window, Laplace `alpha=1.0`, out-of-range clipping, 5-day median `vol_20d`, `n=20` matured bias (> 2 SE) with relative Brier margin, explicit `evaluated` flag, consistent `triggered_by`/`statistic`/`threshold`, 2-event moderate persistence, and 3-event post-promotion cooldown.
- **2026-12-05 (Kubernetes / Kind image loading):** `kind load docker-image` failed on `kindest/node:v1.36.1` with `unknown containerd config version: 4` due to host Kind CLI version mismatch. Imported the local OCI image archive directly into Kind's `k8s.io` containerd namespace via `docker save` + `docker cp` + `ctr --namespace=k8s.io images import`, after which all 3 scaled pods passed startup/readiness/liveness probes cleanly.




