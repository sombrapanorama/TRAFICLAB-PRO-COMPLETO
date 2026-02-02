"""
API: conteo de vehículos en video (headless).
Lista videos disponibles, lanza conteo en segundo plano y consulta estado/resultado.
"""

import json
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel

from fastapi import APIRouter, BackgroundTasks, HTTPException

from web.jobs_store import append_job

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
RESULTS_DIR = PROJECT_ROOT / "data" / "resultados_conteo"
VIDEOS_DIR = PROJECT_ROOT / "data" / "videos_entrenamiento"
SCRIPTS_DIR = PROJECT_ROOT / "scripts"


def _python_executable() -> str:
    if sys.platform == "win32":
        venv_py = PROJECT_ROOT / "venv" / "Scripts" / "python.exe"
    else:
        venv_py = PROJECT_ROOT / "venv" / "bin" / "python"
    if venv_py.exists():
        return str(venv_py)
    return sys.executable


def _find_best_pt() -> Optional[Path]:
    runs = PROJECT_ROOT / "runs"
    if not runs.exists():
        return None
    best_files = list(runs.rglob("weights/best.pt"))
    if not best_files:
        return None
    best_files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return best_files[0]


router = APIRouter()

# Jobs en memoria (opcional: persistir en data/unified_database/jobs.json)
_jobs: dict[str, dict[str, Any]] = {}


class ConteoRunBody(BaseModel):
    video_path: str = ""
    modelo: Optional[str] = None


@router.get("/conteo/videos")
def list_videos() -> dict[str, Any]:
    """Lista videos en data/videos_entrenamiento (o rutas conocidas) para elegir en el formulario."""
    videos = []
    if VIDEOS_DIR.exists():
        for f in VIDEOS_DIR.iterdir():
            if f.is_file() and f.suffix.lower() in (".mp4", ".avi", ".mov", ".mkv", ".webm"):
                try:
                    rel = str(f.relative_to(PROJECT_ROOT))
                except ValueError:
                    rel = str(f)
                videos.append({"name": f.name, "path": rel})
    return {"videos": videos}


@router.post("/conteo/run")
def run_conteo(background_tasks: BackgroundTasks, body: ConteoRunBody) -> dict[str, Any]:
    """
    Lanza conteo headless en segundo plano.
    body.video_path: ruta relativa al proyecto o absoluta.
    body.modelo: ruta al .pt (opcional).
    """
    video_path = (body.video_path or "").strip()
    modelo = body.modelo
    if not video_path:
        raise HTTPException(status_code=400, detail="video_path requerido")
    path = Path(video_path.strip())
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    # Si es solo un stem (sin extensión), buscar en videos_entrenamiento o resultados_conteo
    if not path.suffix and not path.exists():
        for ext in (".mp4", ".avi", ".mov", ".mkv"):
            candidate = VIDEOS_DIR / (path.name + ext)
            if candidate.exists():
                path = candidate
                break
        else:
            raise HTTPException(status_code=404, detail=f"Video no encontrado: {video_path}")
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Video no encontrado: {path}")
    model_path = Path(modelo) if modelo else _find_best_pt()
    if not model_path or not model_path.exists():
        raise HTTPException(status_code=400, detail="No se encontró modelo YOLO (best.pt). Indica --modelo o entrena uno.")
    job_id = str(uuid.uuid4())[:8] + "_" + path.stem
    progress_file = RESULTS_DIR / f"progreso_{path.stem}.txt"
    result_pattern = f"{path.stem}_resultado_*.json"

    def _task():
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        py = _python_executable()
        script = SCRIPTS_DIR / "contar_vehiculos_video.py"
        if not script.exists():
            return
        cmd = [
            py,
            str(script),
            "--video", str(path),
            "--modelo", str(model_path),
            "--headless",
            "--output", "auto",
            "--report-dir", str(RESULTS_DIR),
        ]
        subprocess.run(cmd, cwd=str(PROJECT_ROOT), capture_output=False, text=True, encoding="utf-8", errors="replace")
        _jobs[job_id] = {"job_id": job_id, "video_stem": path.stem, "status": "done", "progress_file": str(progress_file)}

    _jobs[job_id] = {"job_id": job_id, "video_stem": path.stem, "status": "started", "progress_file": str(progress_file)}
    append_job(job_id, "conteo", "started", video_stem=path.stem)
    background_tasks.add_task(_task)
    return {"job_id": job_id, "video_stem": path.stem, "status": "started", "progress_file": str(progress_file)}


@router.get("/conteo/status/{job_id}")
def get_conteo_status(job_id: str) -> dict[str, Any]:
    """Devuelve progreso y resultado del job de conteo (por job_id o video_stem)."""
    stem = job_id.split("_", 1)[-1] if "_" in job_id else job_id
    progress_file = RESULTS_DIR / f"progreso_{stem}.txt"
    out = {"job_id": job_id, "video_stem": stem, "status": "unknown", "progress": [], "result": None}
    if job_id in _jobs:
        out["status"] = _jobs[job_id].get("status", "unknown")
    if progress_file.exists():
        try:
            with open(progress_file, encoding="utf-8") as f:
                out["progress"] = f.readlines()[-30:]
            out["status"] = "running"
        except Exception:
            pass
    # Buscar resultado JSON más reciente para este stem
    for f in sorted(RESULTS_DIR.glob(f"{stem}_resultado_*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            with open(f, encoding="utf-8") as fp:
                out["result"] = json.load(fp)
            out["status"] = "done"
            break
        except Exception:
            continue
    if out["status"] == "unknown" and out["result"]:
        out["status"] = "done"
    return out
