# NVDA Market Intelligence (`nvda-22I-1271`)

Self-operating MLOps service delivering daily calibrated next-session direction signals (`UP` / `DOWN` and `probability_up`) for NVIDIA (`NVDA`), built for the MLOps Open Lab Challenge.

- **Roll Number:** `22I-1271`
- **Repository:** `https://github.com/ahmedhanbal/nvda-22I-1271`
- **Container Registry Image:** `ghcr.io/ahmedhanbal/nvda-22i-1271`
- **Live Deployed Service (Railway):** `https://nvda-22i-1271-production.up.railway.app/`

---

## 1. Architecture Overview

```text
                ┌────────────────────────────────────────────────────┐
                │            Docker Compose (nvda_net)               │
                │                                                    │
Instructor API  │  ┌──────────────────────────────────────────────┐  │
/v1/session ────┼─►│ api (FastAPI :8000 + Operational AI Agent)   │  │
/v1/bars        │  │  • OHLCV Validator & Canonical SHA-256       │  │
/v1/predictions ◄──┤  • Causal Feature Pipeline & Calibrated ML   │  │
/v1/agent-events◄──┤  • Drift/Bias Detector & Async Retrain Gate  │  │
                │  │  • Durable SQLite + JSONL Evidence (/evidence)│  │
                │  └────────┬───────────────────────┬─────────────┘  │
                │           │ MLflow Runs           │ /metrics       │
                │           ▼                       ▼                │
                │   ┌──────────────┐        ┌───────────────┐        │
                │   │ mlflow :5000 │        │ prometheus    │        │
                │   └──────────────┘        │ :9090         │        │
                │                           └───┬───────┬───┘        │
                │                               │       │            │
                │                  ┌────────────┘       ▼            │
                │                  ▼            ┌───────────────┐    │
                │           ┌─────────────┐     │ alertmanager  │────┼──► Slack Webhook
                │           │ grafana     │     │ :9093         │    │    (Runtime .env)
                │           │ :3000       │     └───────────────┘    │
                │           └─────────────┘                          │
                └────────────────────────────────────────────────────┘
```

### Services & Ports
| Service | Host Port | Persistent Volume | Purpose |
|---|---:|---|---|
| `api` | `8000` | `evidence_data`, `models_data`, `mlflow_data` | FastAPI endpoints + autonomous replay agent |
| `mlflow` | `5000` | `mlflow_data` | SQLite-backed MLflow experiment & artifact tracking |
| `prometheus` | `9090` | `prometheus_data` | Scrapes `api:8000/metrics` and evaluates alert rules |
| `grafana` | `3000` | `grafana_data` | Auto-provisioned operational dashboard (`admin`/`admin`, viewer enabled) |
| `alertmanager` | `9093` | — | Routes firing Prometheus alerts to Slack via `$SLACK_WEBHOOK_URL` |
| `mock-market` (`--profile sim`) | `8080` | — | Optional local mock of instructor v1/v2 API for dev verification |

---

## 2. Quickstart (Offline & Replay Modes)

### 2.1 Offline Mode (Development / Default)
Starts cleanly without any central API credentials and never contacts the instructor API:
```bash
cp .env.example .env
docker compose up --build -d
```

### 2.2 Replay Mode (Configuration-Only Switch — No Source Changes)
Update `.env` with instructor-provided replay credentials:
```env
ROLL_NO=22I-1271
DATA_MODE=replay
DATASET_PATH=/data/nvda.csv
MARKET_API_URL=https://<instructor-host>
MARKET_API_TOKEN=<individual-token>
SESSION_ID=<instructor-session-id>
POLL_SECONDS=5
BARS_LIMIT=750
EVIDENCE_PATH=/evidence
SLACK_WEBHOOK_URL=<approved-slack-webhook-url>
```
Then boot with the exact same command:
```bash
docker compose up --build -d
```
The replay Operational AI Agent starts automatically on container boot, polls `/v1/session`, validates `/v1/bars`, submits idempotent decisions to `/v1/predictions`, autonomously retrains/promotes or rejects candidates on drift, and flushes operational evidence to `/v1/agent-events` through `evidence_deadline_utc`.

### 2.3 Alternative to `.env`: Web Control Panel (`http://localhost:8000/`, `http://localhost:8271/`, or Live Railway URL)
Host port **`8000`** is preserved per the integration contract, roll-number port **`8271`** is additionally mapped in `compose.yaml`, and a live hosted instance is available at **`https://nvda-22i-1271-production.up.railway.app/`**. If started in `offline` mode (without replay credentials in `.env`), open the Web Control Panel to enter `MARKET_API_URL`, `MARKET_API_TOKEN`, `SESSION_ID`, `POLL_SECONDS` (default `5`), `BARS_LIMIT` (default `750`), and optional `SLACK_WEBHOOK_URL` (`ROLL_NO` pre-filled as `22I-1271`) and click **Start Replay Agent** (`POST /config/replay`). Secrets remain in process memory only and frozen drift/quality-gate thresholds remain immutable.

---

## 3. Single-Command Test, Train & DVC Reproduction

| Task | Make Command | Direct Docker Compose Equivalent |
|---|---|---|
| Run full test suite | `make test` | `docker compose run --rm --no-deps -e DATA_MODE=offline api pytest -v` |
| Train & evaluate model | `make train` | `docker compose run --rm api python -m src.cli train --reason make_train` |
| Inspect running services | `make status` | `docker compose ps` |
| Stop preserving volumes | `make down` | `docker compose down` |
| Reproduce DVC dataset | — | `dvc pull && dvc checkout` |

---

## 4. Student REST Endpoints (`http://localhost:8000`)

- `GET /health` → `200 {"status": "ok", "roll_no": "22I-1271"}`
- `GET /ready` → `200 {"ready": true, "model_version": "nvda-v1"}` (or `503` if model/dependencies unavailable)
- `GET /prediction/latest` → Last attempted 16-field prediction envelope (or `404` before first attempt; never exposes secrets)
- `GET /metrics` → Prometheus exposition including `nvda_predictions_total`, `nvda_data_validation_failures_total`, `nvda_drift_detected`, `nvda_model_retrains_total`, `nvda_prediction_latency_seconds`, `nvda_submission_failures_total`
- `GET /agent/status` → `{"roll_no", "last_event_id", "state", "last_action", "model_version", "drift_detected", "last_receipt_id"}`

### Documented Agent States & Actions
- **States:** `IDLE`, `WAITING`, `POLLING`, `PROCESSING_EVENT`, `CLOSED_WAIT`, `FINISHED`, `ERROR`, `STOPPED`
- **Actions:** `FETCH`, `VALIDATE`, `DRIFT_CHECK`, `RETRAIN_REQUESTED`, `TRAIN`, `QUALITY_CHECK`, `PROMOTE`, `REJECT`, `PREDICT`, `SUBMIT`, `ABSTAIN`, `ERROR`

---

## 5. Evidence & Lineage Map

- [PLAN.md](PLAN.md) — Initial plan (Commit 1) and timestamped evolution log
- [DECISIONS.md](DECISIONS.md) — Feature/model rationale, frozen drift & quality-gate thresholds, risk analysis, debugging log
- [evidence/data_versions.json](evidence/data_versions.json) — DVC Snapshot v1 & v2 hashes + reproduction commands (`dvc_store/` included in repo)
- [evidence/model_manifest.json](evidence/model_manifest.json) — Active model version, SHA-256, `trained_through`, data hash, DVC revision, MLflow run ID, validation metrics
- [evidence/mlflow_runs.json](evidence/mlflow_runs.json) — Exported initial and subsequent MLflow training runs
- [evidence/promotion_and_rejection_proof.json](evidence/promotion_and_rejection_proof.json) — Verified promotion, candidate rejection, and rollback lineage
- [evidence/replay_sim/](evidence/replay_sim/) — Verified mock replay `predictions.jsonl`, `agent_events.jsonl`, `agent_receipts.jsonl`
- [evidence/slack_alert_evidence.md](evidence/slack_alert_evidence.md) — Redacted Alertmanager-to-Slack alert delivery verification
- [evidence/k8s_evidence.md](evidence/k8s_evidence.md) — Kubernetes (Kind) deployment, health probes, and live scaling (`1 -> 3 -> 2`) proof
- [prompts.jsonl](prompts.jsonl) — Structured AI prompt, verification, and reflection log
- [submission.json](submission.json) — Submission manifest

---

## 6. Kubernetes Deployment & Scaling (Optional Bonus)

Kubernetes manifests live under [k8s/](k8s/) with **Startup (`/health`)**, **Readiness (`/ready`)**, and **Liveness (`/health`)** probes, `NodePort` Service, and an `HorizontalPodAutoscaler` (`minReplicas: 1`, `maxReplicas: 4`):

```bash
kubectl apply -f k8s/namespace.yaml -f k8s/configmap.yaml -f k8s/deployment.yaml -f k8s/service.yaml -f k8s/hpa.yaml
kubectl -n nvda-22i-1271 rollout status deployment/nvda-api
kubectl -n nvda-22i-1271 scale deployment/nvda-api --replicas=3
kubectl -n nvda-22i-1271 get pods,svc,endpoints,hpa -o wide
```

Full verified Kind cluster probe and scaling outputs are archived in [evidence/k8s_evidence.md](evidence/k8s_evidence.md).

---

## 7. Commercial & Analytical Limitations

1. **Inherent Market Uncertainty:** Daily single-stock close-to-close direction is high-noise and non-stationary. Probabilities are regularized and calibrated toward the causal base rate to minimize Brier loss rather than claiming high certainty.
2. **Data Availability & Scope:** Signals rely exclusively on split/dividend-adjusted daily OHLCV bars for NVDA. Earnings releases, macro announcements, order-book liquidity, and intraday news are outside the model's information set.
3. **Regime Shifts & Drift Lag:** Statistical drift detection requires a rolling window (40 sessions) and matured-label bias requires delayed outcomes (20 sessions), meaning abrupt overnight regime shifts can degrade short-term accuracy before adaptation completes.
4. **Research Simulation Only — No Guarantee of Returns:** This service is a simulated equity-research signal API, not investment advice or an automated trade execution system; historical out-of-sample Brier skill provides no guarantee of future profitability.
