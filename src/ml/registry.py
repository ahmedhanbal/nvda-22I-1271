"""Versioned model artifact storage, atomic promotion pointer, rollback, and manifest."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib


VERSION_RE = re.compile(r"^nvda-v(\d+)$")


@dataclass
class LoadedModel:
    model: Any
    metadata: dict[str, Any]
    model_version: str
    model_sha256: str
    model_path: Path
    trained_through: str
    reference_stats: dict[str, Any]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp_path, path)


def next_version_name(models_dir: Path) -> str:
    models_dir.mkdir(parents=True, exist_ok=True)
    max_v = 0
    for item in models_dir.iterdir():
        if item.is_dir():
            m = VERSION_RE.match(item.name)
            if m:
                max_v = max(max_v, int(m.group(1)))
    return f"nvda-v{max_v + 1}"


def save_model_artifact(
    models_dir: Path,
    version: str,
    model: Any,
    metadata: dict[str, Any],
) -> tuple[Path, str]:
    version_dir = models_dir / version
    version_dir.mkdir(parents=True, exist_ok=True)
    model_path = version_dir / "model.joblib"
    joblib.dump(model, model_path)
    model_sha = sha256_file(model_path)

    full_meta = dict(metadata)
    full_meta["model_version"] = version
    full_meta["model_sha256"] = model_sha
    full_meta["model_path"] = str(model_path)
    full_meta["saved_at_utc"] = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    _atomic_write_json(version_dir / "metadata.json", full_meta)
    return model_path, model_sha


def read_active_pointer(models_dir: Path) -> dict[str, Any] | None:
    ptr = models_dir / "active_pointer.json"
    if not ptr.exists():
        return None
    return json.loads(ptr.read_text(encoding="utf-8"))


def promote_model_version(
    models_dir: Path,
    new_version: str,
    reason: str,
    manifest_path: Path | None = None,
) -> dict[str, Any]:
    version_dir = models_dir / new_version
    meta_path = version_dir / "metadata.json"
    model_path = version_dir / "model.joblib"
    if not meta_path.exists() or not model_path.exists():
        raise FileNotFoundError(f"Cannot promote {new_version}: artifact or metadata missing")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    current = read_active_pointer(models_dir) or {}
    old_version = current.get("active_version")
    history = list(current.get("history", []))
    now_utc = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    history.append(
        {
            "timestamp_utc": now_utc,
            "action": "PROMOTE",
            "from_version": old_version,
            "to_version": new_version,
            "model_sha256": meta["model_sha256"],
            "mlflow_run_id": meta.get("mlflow_run_id"),
            "reason": reason,
        }
    )

    pointer = {
        "active_version": new_version,
        "previous_version": old_version if old_version != new_version else current.get("previous_version"),
        "updated_at_utc": now_utc,
        "history": history,
    }
    _atomic_write_json(models_dir / "active_pointer.json", pointer)

    if manifest_path is not None:
        write_model_manifest(models_dir, manifest_path)

    return pointer


def rollback_active_model(
    models_dir: Path,
    reason: str = "explicit_rollback",
    manifest_path: Path | None = None,
) -> dict[str, Any]:
    current = read_active_pointer(models_dir)
    if not current or not current.get("previous_version"):
        raise ValueError("No previous model version available for rollback.")

    prev_ver = current["previous_version"]
    curr_ver = current["active_version"]
    meta_path = models_dir / prev_ver / "metadata.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"Previous version {prev_ver} metadata missing.")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    now_utc = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    history = list(current.get("history", []))
    history.append(
        {
            "timestamp_utc": now_utc,
            "action": "ROLLBACK",
            "from_version": curr_ver,
            "to_version": prev_ver,
            "model_sha256": meta["model_sha256"],
            "mlflow_run_id": meta.get("mlflow_run_id"),
            "reason": reason,
        }
    )

    pointer = {
        "active_version": prev_ver,
        "previous_version": curr_ver,
        "updated_at_utc": now_utc,
        "history": history,
    }
    _atomic_write_json(models_dir / "active_pointer.json", pointer)

    if manifest_path is not None:
        write_model_manifest(models_dir, manifest_path)

    return pointer


def load_model_by_version(models_dir: Path, version: str) -> LoadedModel:
    version_dir = models_dir / version
    model_path = version_dir / "model.joblib"
    meta_path = version_dir / "metadata.json"
    if not model_path.exists() or not meta_path.exists():
        raise FileNotFoundError(f"Model version {version} not found in {models_dir}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    model = joblib.load(model_path)
    actual_sha = sha256_file(model_path)
    return LoadedModel(
        model=model,
        metadata=meta,
        model_version=version,
        model_sha256=actual_sha,
        model_path=model_path,
        trained_through=str(meta["trained_through"]),
        reference_stats=dict(meta.get("reference_stats", {})),
    )


def load_active_model(models_dir: Path) -> LoadedModel | None:
    pointer = read_active_pointer(models_dir)
    if not pointer or not pointer.get("active_version"):
        return None
    return load_model_by_version(models_dir, str(pointer["active_version"]))


def write_model_manifest(models_dir: Path, manifest_path: Path) -> dict[str, Any]:
    pointer = read_active_pointer(models_dir)
    if not pointer or not pointer.get("active_version"):
        raise ValueError("Cannot write model manifest: no active model version.")
    loaded = load_model_by_version(models_dir, str(pointer["active_version"]))
    meta = loaded.metadata
    manifest = {
        "model_version": loaded.model_version,
        "model_path": str(loaded.model_path),
        "model_sha256": loaded.model_sha256,
        "model_family": meta.get("model_family"),
        "trained_through": loaded.trained_through,
        "data_sha256": meta.get("data_sha256"),
        "dvc_revision": meta.get("dvc_revision"),
        "mlflow_run_id": meta.get("mlflow_run_id"),
        "mlflow_experiment": meta.get("mlflow_experiment"),
        "validation_metrics": meta.get("validation_metrics", {}),
        "previous_version": pointer.get("previous_version"),
        "promoted_at_utc": pointer.get("updated_at_utc"),
        "promotion_history": pointer.get("history", []),
    }
    _atomic_write_json(manifest_path, manifest)
    return manifest
