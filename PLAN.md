# NVDA Market Intelligence (`nvda-22I-1271`) — Engineering Plan

**Roll Number:** `22I-1271`  
**Repository:** `https://github.com/ahmedhanbal/nvda-22I-1271`  
**Scope:** End-to-end self-operating MLOps system predicting next-session NVDA close direction (`UP`/`DOWN`) and calibrated `probability_up` via Docker Compose, DVC, MLflow, FastAPI, Operational AI Agent, Prometheus/Grafana/Alertmanager (Slack), pytest, and GitHub Actions (GHCR).

## Initial Plan (Commit 1)

### Milestone 1: Repo Setup, Planning & DVC Snapshots
- Initialize `nvda-22I-1271` Git repository with `.gitignore`, `.env.example`, `PLAN.md`, `DECISIONS.md`, `prompts.jsonl`, and `challenge.md` placeholder.
- Ingest instructor-provided historical dataset, extract and normalize NVDA OHLCV (`date,open,high,low,close,volume`) with strict validation.
- Version two dataset snapshots with DVC backed by a self-contained local DVC remote (`dvc_store/`):
  - **Snapshot v1:** `2013-02-08` through `2016-12-30` (initial training snapshot).
  - **Snapshot v2:** `2013-02-08` through `2018-02-07` (updated full training snapshot).
- Record dataset hashes and reproduction commands in `evidence/data_versions.json`.

### Milestone 2: Data Validation, Causal Features, ML & MLflow Lifecycle
- Build strict OHLCV validator (`src/data/validator.py`) catching missing/NaN/Inf values, invalid OHLC ordering, negative/fractional volume, duplicate/unsorted dates, plus exact canonical `data_sha256` hashing.
- Build strictly causal past-only feature pipeline (`src/data/features.py`) and next-session binary target (`close_{t+1} > close_t`, ties -> `0`), explicitly tracking `trained_through` as the latest label close date (`<= as_of`).
- Train CPU-friendly calibrated classifiers via expanding-window walk-forward CV (`src/ml/train.py`), benchmarking directly against the 60-day causal UP-fraction baseline clipped to `[0.05, 0.95]` on Brier score, raw accuracy, balanced accuracy, and coverage.
- Log initial (v1) and subsequent (v2) training runs to MLflow with parameters, metrics, data hashes, DVC revision, and serialized artifacts; build versioned model registry (`src/ml/registry.py`) and frozen quality gate (`src/ml/gate.py`) with atomic promotion, rejection, and rollback.

### Milestone 3: Drift Detection & Autonomous Operational AI Agent
- Build statistical data/regime drift detector (PSI, volatility ratio, return shift) and matured-label prediction bias detector (`src/drift/detector.py`), strictly separating malformed data (`INVALID_DATA`) from statistical drift.
- Build durable SQLite + JSONL persistence (`src/agent/state.py`) preserving raw snapshots, pending/accepted prediction envelopes (`predictions.jsonl`), local agent traces (`agent_events.jsonl`), and central operational evidence outbox/receipts (`agent_receipts.jsonl`).
- Build authenticated instructor API client (`src/agent/client.py`) respecting `Retry-After`, transient backoff, 201/200 idempotence, and exact contract error codes.
- Build Operational AI Agent (`src/agent/tools.py`, `src/agent/orchestrator.py`) handling `WAITING`, `OPEN`, `CLOSED`, `FINISHED`, non-blocking background retraining on drift, insufficient-data blocking & automatic resumption, quality-gated hot-reload or rejection, and post-`FINISHED` evidence flushing until `evidence_deadline_utc`.

### Milestone 4: FastAPI Service, Docker Compose & Slack Monitoring
- Implement FastAPI service on port `8000` exposing `/health`, `/ready`, `/prediction/latest`, `/metrics`, and `/agent/status` with all required Prometheus metrics pre-initialized.
- Build `Dockerfile`, `compose.yaml` (`api`, `mlflow`, `prometheus`, `grafana`, `alertmanager`, plus optional dev `mock-market`), and `Makefile` (`make test`, `make train`).
- Configure Prometheus alert rules, auto-provisioned Grafana operational dashboard, and Alertmanager Slack routing with runtime secret injection (`SLACK_WEBHOOK_URL` from `.env`).
- Trigger and archive redacted Alertmanager-to-Slack delivery proof.

### Milestone 5: Testing, Local Mock Replay E2E & Evidence
- Implement local Mock Instructor Replay Server (`src/mock_server/server.py`) simulating `WAITING`, clean `OPEN`, malformed `OPEN`, repaired `OPEN`, transient 503/429 retries, drift-inducing regime shift, `CLOSED`, and `FINISHED`.
- Implement comprehensive `pytest` suite covering data quality, chronological leakage, prediction contract/idempotence, drift-triggered promotion & rejection/fallback, and API/E2E replay.
- Run `make test`, `make train`, and mock replay E2E inside Docker; verify persistence across `docker compose down` + `docker compose up -d`; export run evidence into `evidence/`.

### Milestone 6: GitHub Actions CI/CD, GHCR Publish & `challenge.md`
- Implement `.github/workflows/ci.yml` running `pytest`, building the Docker image, and publishing versioned tags to GHCR (`ghcr.io/ahmedhanbal/nvda-22i-1271`) via `GITHUB_TOKEN`.
- Complete `challenge.md` once the individualized lab exercise is issued.

### Milestone 7: Final Verification & Submission
- Finalize `README.md`, `PLAN.md`, `DECISIONS.md`, `prompts.jsonl`, and `submission.json`.
- Run clean secret hygiene audit, fresh Compose build/test verification, and push final commit to `https://github.com/ahmedhanbal/nvda-22I-1271`.

---

## Plan Evolution Log
- **2026-12-05 10:45 (+05:00) — Initial Plan Created:** Established full 7-milestone roadmap mapped to all 100 rubric marks, strict integration contract v1/v2 requirements, and 3.5-hour execution budget.
- **2026-12-05 10:55 (+05:00) — Dataset & Venv Adaptation:** Extracted 1,259 clean NVDA OHLCV rows from `all_stocks_5yr.csv` (`2013-02-08..2018-02-07`), created DVC Snapshot v1 (`ebb054e`) and v2 (`5b17dfb`) in self-contained `dvc_store/`, and leveraged host `.venv_home` for fast local iteration alongside Docker Compose.
- **2026-12-05 11:28 (+05:00) — CI/Container Dependency Hardening:** Resolved `pathspec>=1.0` (DVC) and `sqlalchemy>=2.1` (MLflow 2.19) breaking changes caught in live CI runs and container startup; verified green GitHub Actions CI + GHCR publish (`47489014400`), live Compose endpoints, volume persistence across `docker compose down/up`, and live Alertmanager-to-Slack delivery (`alertmanager_notifications_total{integration="slack"} = 1`).
- **2026-12-05 11:35 (+05:00) — Drift Detector Statistical Calibration:** Conducted a critical review and empirical clean-history calibration of `src/drift/detector.py`; eliminated small-window PSI false alarms via 5-bin Laplace-smoothed 40-bar PSI, clipping, `evaluated` status flag, triggering-signal evidence consistency, 2-event moderate persistence, and post-promotion cooldown.
- **2026-12-05 12:03 (+05:00) — Bonus Kubernetes Deployment & Scaling Completed:** Created `k8s/` manifests (Namespace, ConfigMap, Secret template, Deployment with Startup/Readiness/Liveness probes, NodePort Service, HPA), deployed on local Kind v1.36.1 cluster, verified `/health` and `/ready` across all pods + ClusterIP Service, and demonstrated live scaling `1 -> 3 -> 2` replicas in `evidence/k8s_evidence.md`.
- **2026-12-05 13:05 (+05:00) — Runtime Web Control Panel, Drift Classification & Live End-to-End Verification:** Added optional Web Control Panel at `GET /` (ports `8000` and `8271`) as a runtime alternative to `.env`, added `drift_type` classification (`DATA_DRIFT` / `CONCEPT_BIAS_DRIFT` / `DATA_AND_CONCEPT_DRIFT`) with concise Slack/evidence summaries and strict `COOLDOWN_SUPPRESSED` vs `DETECTED` semantics, and verified full live mock replay (`5/5` predictions, `10/10` central `/v1/agent-events`, autonomous `nvda-v2 -> nvda-v3` promotion, and organic Prometheus -> Alertmanager -> Slack `[FIRING]`/`[RESOLVED]` delivery).



