"""Generate reproducible MLflow, model lifecycle, and mock replay E2E evidence."""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import httpx
import numpy as np
from fastapi.testclient import TestClient

from src.agent.client import MarketAPIClient
from src.agent.orchestrator import OperationalAgent
from src.agent.state import DurableStateStore
from src.config import Settings
from src.data.validator import load_csv_bars
from src.ml.gate import evaluate_quality_gate
from src.ml.registry import load_active_model, rollback_active_model
from src.ml.train import train_and_evaluate_bars
from src.mock_server.server import MockReplayEngine, create_mock_app


def main() -> None:
    repo = Path(__file__).resolve().parents[1]
    ev_root = repo / "evidence"
    sim_dir = ev_root / "replay_sim"
    if sim_dir.exists():
        shutil.rmtree(sim_dir)
    sim_dir.mkdir(parents=True, exist_ok=True)

    work_models = ev_root / "models"
    if work_models.exists():
        shutil.rmtree(work_models)
    import tempfile
    mlflow_db = Path(tempfile.gettempdir()) / "nvda_evidence_mlflow.db"
    if mlflow_db.exists():
        try:
            mlflow_db.unlink()
        except PermissionError:
            pass
    mlflow_uri = f"sqlite:///{mlflow_db.as_posix()}"

    all_bars = load_csv_bars(repo / "data" / "nvda.csv")
    v1_bars = [b for b in all_bars if b["date"] <= "2016-12-30"]
    v2_bars = all_bars

    # 1. Genuine initial run on DVC snapshot v1 (2013-02-08..2016-12-30) -> nvda-v1
    out_v1 = train_and_evaluate_bars(
        bars=v1_bars,
        models_dir=work_models,
        mlflow_tracking_uri=mlflow_uri,
        trigger_reason="dvc_snapshot_v1_initial",
        auto_promote=True,
        manifest_path=ev_root / "model_manifest.json",
        dvc_revision="fff034de8dd6e988811681b7c199d596",
    )

    # 2. Genuine subsequent run on DVC snapshot v2 (2013-02-08..2018-02-07) -> nvda-v2
    out_v2 = train_and_evaluate_bars(
        bars=v2_bars,
        models_dir=work_models,
        mlflow_tracking_uri=mlflow_uri,
        trigger_reason="dvc_snapshot_v2_update",
        auto_promote=True,
        manifest_path=ev_root / "model_manifest.json",
        dvc_revision="42b763422347afac23e5491c4f9b03a7",
    )

    # 3. Demonstrate candidate rejection (incumbent stays serving!)
    rejected_gate = evaluate_quality_gate(
        candidate_metrics={"brier_score": 0.295, "n_val_samples": 120},
        candidate_oof_probs=np.full(120, 0.5),
        incumbent_metrics=out_v2.validation_metrics,
        trigger_reason="simulated_degraded_candidate",
    )
    active_after_reject = load_active_model(work_models)

    # 4. Run full Mock Instructor Replay E2E (WAITING -> 503 retry -> INVALID_DATA -> repair -> DRIFT+retrain -> CLOSED -> FINISHED)
    replay_models = sim_dir / "_replay_models"
    train_and_evaluate_bars(
        bars=all_bars[:-10],
        models_dir=replay_models,
        mlflow_tracking_uri=mlflow_uri,
        trigger_reason="replay_baseline_v1",
        auto_promote=True,
        dvc_revision="42b763422347afac23e5491c4f9b03a7",
    )

    engine = MockReplayEngine(
        bars=all_bars,
        session_id="sim-local-01",
        expected_token="dev-mock-token",
        expected_roll_no="22I-1271",
        poll_seconds=1,
        auto_advance=True,
    )
    mock_app = create_mock_app(engine)
    tc = TestClient(mock_app)

    class _SyncTransport(httpx.BaseTransport):
        def handle_request(self, request: httpx.Request) -> httpx.Response:
            resp = tc.request(
                method=request.method,
                url=str(request.url),
                headers=dict(request.headers),
                content=request.content,
            )
            return httpx.Response(status_code=resp.status_code, headers=dict(resp.headers), content=resp.content)

    cfg = Settings(
        roll_no="22I-1271",
        data_mode="replay",
        dataset_path=repo / "data" / "nvda.csv",
        market_api_url="http://mock-market:8080",
        market_api_token="dev-mock-token",
        session_id="sim-local-01",
        poll_seconds=1.0,
        bars_limit=750,
        evidence_path=sim_dir,
        models_dir=replay_models,
        mlflow_tracking_uri=mlflow_uri,
        slack_webhook_url="",
    )
    client = MarketAPIClient("http://mock-market:8080", "dev-mock-token", transport=_SyncTransport())
    state = DurableStateStore(sim_dir)
    agent = OperationalAgent(cfg, state, client)

    for _ in range(30):
        _, should_stop = agent.step_once()
        if agent._retrain_thread is not None and agent._retrain_thread.is_alive():
            agent._retrain_thread.join(timeout=30.0)
            agent.flush_evidence_outbox()
        if should_stop:
            break
        time.sleep(0.05)

    # 5. Export MLflow runs summary
    import mlflow

    mlflow.set_tracking_uri(mlflow_uri)
    runs_df = mlflow.search_runs(experiment_names=["nvda-market-intelligence"])
    exported_runs = []
    for _, row in runs_df.iterrows():
        exported_runs.append(
            {
                "run_id": row.get("run_id"),
                "status": row.get("status"),
                "run_name": row.get("tags.mlflow.runName"),
                "model_version": row.get("params.model_version"),
                "model_family": row.get("params.model_family"),
                "trained_through": row.get("params.trained_through"),
                "data_sha256": row.get("params.data_sha256"),
                "dvc_revision": row.get("params.dvc_revision"),
                "trigger_reason": row.get("params.trigger_reason"),
                "gate_passed": row.get("tags.gate_passed"),
                "promoted": row.get("tags.promoted"),
                "brier_score": row.get("metrics.brier_score"),
                "baseline_brier_score": row.get("metrics.baseline_brier_score"),
                "brier_skill": row.get("metrics.brier_skill"),
                "raw_accuracy": row.get("metrics.raw_accuracy"),
                "balanced_accuracy": row.get("metrics.balanced_accuracy"),
                "coverage": row.get("metrics.coverage"),
            }
        )
    (ev_root / "mlflow_runs.json").write_text(json.dumps(exported_runs, indent=2), encoding="utf-8")

    # 6. Export promotion + rejection + rollback summary
    rb_ptr = rollback_active_model(work_models, reason="rollback_capability_verification")
    lifecycle_proof = {
        "initial_run_v1": {
            "model_version": out_v1.model_version,
            "model_sha256": out_v1.model_sha256,
            "trained_through": out_v1.trained_through,
            "dvc_revision": out_v1.dvc_revision,
            "mlflow_run_id": out_v1.mlflow_run_id,
            "validation_metrics": out_v1.validation_metrics,
            "promoted": out_v1.promoted,
        },
        "subsequent_run_v2": {
            "model_version": out_v2.model_version,
            "model_sha256": out_v2.model_sha256,
            "trained_through": out_v2.trained_through,
            "dvc_revision": out_v2.dvc_revision,
            "mlflow_run_id": out_v2.mlflow_run_id,
            "validation_metrics": out_v2.validation_metrics,
            "promoted": out_v2.promoted,
            "previous_version": out_v2.previous_version,
        },
        "candidate_rejection_proof": {
            "gate_decision": rejected_gate.to_dict(),
            "active_model_retained": active_after_reject.model_version if active_after_reject else None,
        },
        "rollback_proof": {
            "rolled_back_to": rb_ptr["active_version"],
            "previous_version": rb_ptr["previous_version"],
        },
        "mock_replay_summary": {
            "session_id": engine.session_id,
            "predictions_accepted": len(engine.predictions),
            "agent_events_accepted": len(engine.agent_events),
            "final_serving_model_in_replay": agent.active_model.model_version if agent.active_model else None,
            "matured_outcomes_settled": len(state.get_matured_outcomes()),
        },
    }
    (ev_root / "promotion_and_rejection_proof.json").write_text(
        json.dumps(lifecycle_proof, indent=2), encoding="utf-8"
    )

    # Normalize model_path in evidence/model_manifest.json to portable repo-relative POSIX path
    manifest_file = ev_root / "model_manifest.json"
    if manifest_file.exists():
        m = json.loads(manifest_file.read_text(encoding="utf-8"))
        m["model_path"] = f"evidence/models/{m['model_version']}/model.joblib"
        manifest_file.write_text(json.dumps(m, indent=2, sort_keys=True), encoding="utf-8")

    # Remove transient replay working dirs (keep evidence/models/ verifiable!)
    shutil.rmtree(replay_models, ignore_errors=True)
    for p in sim_dir.glob("state.db*"):
        try:
            p.unlink(missing_ok=True)
        except PermissionError:
            pass
    shutil.rmtree(sim_dir / "snapshots", ignore_errors=True)

    print(json.dumps(lifecycle_proof, indent=2))


if __name__ == "__main__":
    main()
