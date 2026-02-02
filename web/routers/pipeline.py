"""
API: pipeline de entrenamiento y estado del sistema.
Ejecuta scripts del proyecto (actualizar índice, auditar, estado, entrenar) y devuelve estado.
"""

import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Optional

from fastapi import APIRouter, BackgroundTasks, HTTPException

from web.jobs_store import append_job, get_jobs

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
ESTADO_JSON = PROJECT_ROOT / "data" / "unified_database" / "estado_sistema_entrenamiento.json"
LINKS_DIR = PROJECT_ROOT / "data" / "unified_database" / "links"
INDICE_JSON = LINKS_DIR / "videos_indice.json"


def _python_executable() -> str:
    if sys.platform == "win32":
        venv_py = PROJECT_ROOT / "venv" / "Scripts" / "python.exe"
    else:
        venv_py = PROJECT_ROOT / "venv" / "bin" / "python"
    if venv_py.exists():
        return str(venv_py)
    return sys.executable


def _run_script(script_name: str, args: Optional[list[str]] = None) -> int:
    script_path = PROJECT_ROOT / "scripts" / script_name
    if not script_path.exists():
        raise FileNotFoundError(f"No encontrado: {script_path}")
    py = _python_executable()
    cmd = [py, str(script_path)] + (args or [])
    r = subprocess.run(cmd, cwd=str(PROJECT_ROOT), capture_output=True, text=True, encoding="utf-8", errors="replace")
    return r.returncode


def _run_estado_json() -> None:
    """Ejecuta estado_sistema_entrenamiento.py --json para actualizar ESTADO_JSON."""
    _run_script("estado_sistema_entrenamiento.py", ["--json"])


router = APIRouter()


@router.get("/estado")
def get_estado(refresh: bool = False) -> dict[str, Any]:
    """
    Devuelve el estado del sistema de entrenamiento (índice, auditoría, resúmenes).
    Si refresh=true, ejecuta antes estado_sistema_entrenamiento.py --json.
    """
    if refresh:
        _run_estado_json()
    if not ESTADO_JSON.exists():
        return {
            "timestamp": None,
            "indice": "no_existe",
            "resumen_indice": {},
            "resumen_auditoria": {},
            "message": "Ejecute pipeline Fase 1 (actualizar índice) y Fase 2 (auditar), luego Fase 3 (estado).",
        }
    with open(ESTADO_JSON, "r", encoding="utf-8") as f:
        return json.load(f)


@router.post("/pipeline/run")
def run_pipeline(
    background_tasks: BackgroundTasks,
    fases: str = "1,2,3,4",
    entrenamiento: str = "rf",
    sin_entrenamiento: bool = False,
    usar_conteos_existentes: bool = False,
) -> dict[str, Any]:
    """
    Ejecuta el pipeline de entrenamiento en segundo plano.
    fases: "1,2,3,4" o "1,2,3,4,5" (5 = Factor K).
    entrenamiento: "rf" o "lstm" (solo si Fase 4 está incluida).
    sin_entrenamiento: si True, no ejecuta Fase 4.
    usar_conteos_existentes: si True y Fase 5 incluida, usa conteos de data/resultados_conteo para Factor K.
    """
    script_path = PROJECT_ROOT / "scripts" / "ejecutar_fases_entrenamiento.py"
    if not script_path.exists():
        raise HTTPException(status_code=500, detail="Script ejecutar_fases_entrenamiento.py no encontrado")
    py = _python_executable()
    args = ["--fases", fases, "--entrenamiento", entrenamiento]
    if sin_entrenamiento:
        args.append("--sin-entrenamiento")
    if usar_conteos_existentes:
        args.append("--usar-conteos-existentes")

    job_id = f"pipeline_{fases.replace(',', '-')}"
    append_job(job_id, "pipeline", "started", fases=fases, entrenamiento=entrenamiento, usar_conteos_existentes=usar_conteos_existentes)

    def _task():
        subprocess.run(
            [py, str(script_path)] + args,
            cwd=str(PROJECT_ROOT),
            capture_output=False,
            text=True,
            encoding="utf-8",
            errors="replace",
        )

    background_tasks.add_task(_task)
    return {"status": "started", "job_id": job_id, "fases": fases, "entrenamiento": entrenamiento, "sin_entrenamiento": sin_entrenamiento, "usar_conteos_existentes": usar_conteos_existentes}


@router.get("/jobs")
def list_jobs(limit: int = 20) -> dict[str, Any]:
    """Lista los últimos jobs (pipeline, conteo, entrenamiento) desde data/unified_database/jobs.json."""
    return {"jobs": get_jobs(limit=limit)}
