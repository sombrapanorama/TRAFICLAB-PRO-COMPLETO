"""
API: entrenamiento YOLO desde la web.
Estado y lanzar entrenamiento en segundo plano (continuar_entrenamiento.py).
"""

import subprocess
import sys
import uuid
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel

from fastapi import APIRouter, BackgroundTasks, HTTPException

from web.jobs_store import append_job, update_job

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
SCRIPTS_DIR = PROJECT_ROOT / "scripts"


def _python_executable() -> str:
    if sys.platform == "win32":
        venv_py = PROJECT_ROOT / "venv" / "Scripts" / "python.exe"
    else:
        venv_py = PROJECT_ROOT / "venv" / "bin" / "python"
    if venv_py.exists():
        return str(venv_py)
    return sys.executable


router = APIRouter()
_entrenamiento_jobs: dict[str, dict[str, Any]] = {}
_entrenamiento_last_id: Optional[str] = None


class EntrenamientoRunBody(BaseModel):
    checkpoint: str = ""
    epochs: Optional[int] = None
    data_yaml: Optional[str] = None


@router.get("/entrenamiento/status")
def get_entrenamiento_status() -> dict[str, Any]:
    """Estado del último entrenamiento (no_iniciado, en_curso, terminado)."""
    if not _entrenamiento_last_id or _entrenamiento_last_id not in _entrenamiento_jobs:
        return {"estado": "no_iniciado", "job_id": None}
    job = _entrenamiento_jobs[_entrenamiento_last_id]
    return {"estado": job.get("status", "unknown"), "job_id": _entrenamiento_last_id, "checkpoint": job.get("checkpoint")}


@router.post("/entrenamiento/run")
def run_entrenamiento(background_tasks: BackgroundTasks, body: EntrenamientoRunBody) -> dict[str, Any]:
    """
    Lanza entrenamiento en segundo plano (continuar_entrenamiento.py).
    body.checkpoint: ruta al checkpoint (last.pt o best.pt).
    body.epochs: opcional.
    body.data_yaml: opcional.
    """
    checkpoint = (body.checkpoint or "").strip()
    if not checkpoint:
        raise HTTPException(status_code=400, detail="checkpoint requerido")
    path = Path(checkpoint)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Checkpoint no encontrado: {checkpoint}")
    script = SCRIPTS_DIR / "continuar_entrenamiento.py"
    if not script.exists():
        raise HTTPException(status_code=500, detail="Script continuar_entrenamiento.py no encontrado")
    job_id = str(uuid.uuid4())[:8]
    py = _python_executable()
    cmd = [py, str(script), "--checkpoint", str(path)]
    if body.epochs is not None:
        cmd.extend(["--epochs", str(body.epochs)])
    if body.data_yaml:
        cmd.extend(["--data-yaml", body.data_yaml])

    def _task():
        r = subprocess.run(cmd, cwd=str(PROJECT_ROOT), capture_output=False, text=True, encoding="utf-8", errors="replace")
        status = "terminado" if r.returncode == 0 else "error"
        _entrenamiento_jobs[job_id]["status"] = status
        update_job(job_id, status)

    _entrenamiento_jobs[job_id] = {"job_id": job_id, "checkpoint": checkpoint, "status": "en_curso"}
    append_job(job_id, "entrenamiento", "en_curso", checkpoint=checkpoint)
    global _entrenamiento_last_id
    _entrenamiento_last_id = job_id
    background_tasks.add_task(_task)
    return {"job_id": job_id, "status": "en_curso", "checkpoint": checkpoint}
