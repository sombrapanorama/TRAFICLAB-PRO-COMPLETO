"""
Almacén opcional de jobs (pipeline, conteo, entrenamiento) en data/unified_database/jobs.json.
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
JOBS_JSON = PROJECT_ROOT / "data" / "unified_database" / "jobs.json"
MAX_JOBS = 100


def _ensure_dir() -> None:
    JOBS_JSON.parent.mkdir(parents=True, exist_ok=True)


def append_job(job_id: str, tipo: str, estado: str = "started", **extra: Any) -> None:
    """Añade un job al final de jobs.json (opcional)."""
    try:
        _ensure_dir()
        data = {"jobs": []}
        if JOBS_JSON.exists():
            try:
                with open(JOBS_JSON, encoding="utf-8") as f:
                    data = json.load(f)
            except Exception:
                pass
        job = {"id": job_id, "tipo": tipo, "estado": estado, "started_at": datetime.now().isoformat(), **extra}
        data.setdefault("jobs", []).append(job)
        data["jobs"] = data["jobs"][-MAX_JOBS:]
        with open(JOBS_JSON, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
    except Exception:
        pass


def update_job(job_id: str, estado: str, **extra: Any) -> None:
    """Actualiza el estado de un job por id (opcional)."""
    try:
        if not JOBS_JSON.exists():
            return
        with open(JOBS_JSON, encoding="utf-8") as f:
            data = json.load(f)
        for j in data.get("jobs", []):
            if j.get("id") == job_id:
                j["estado"] = estado
                j["finished_at"] = datetime.now().isoformat()
                j.update(extra)
                break
        with open(JOBS_JSON, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
    except Exception:
        pass


def get_jobs(limit: int = 20) -> list[dict[str, Any]]:
    """Devuelve los últimos jobs (más recientes primero)."""
    try:
        if not JOBS_JSON.exists():
            return []
        with open(JOBS_JSON, encoding="utf-8") as f:
            data = json.load(f)
        jobs = data.get("jobs", [])
        jobs = sorted(jobs, key=lambda x: x.get("started_at", ""), reverse=True)
        return jobs[:limit]
    except Exception:
        return []
