"""
TrafficLab Pro - Aplicación web
===============================
Backend FastAPI con plantillas Jinja2. Sirve la interfaz web y expone API para
pipeline de entrenamiento, estado del sistema y (futuro) conteo/entrenamiento.
"""

import sys
import traceback
from pathlib import Path

# Raíz del proyecto para imports
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles
from fastapi.responses import PlainTextResponse, HTMLResponse

from web.routers import pages, pipeline, modelos, conteo, entrenamiento, trayectorias, aforos

app = FastAPI(
    title="TrafficLab Pro",
    description="Plataforma de análisis de video y entrenamiento de modelos",
    version="1.0.0",
)

STATIC_DIR = PROJECT_ROOT / "web" / "static"
STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# Routers
app.include_router(pages.router, tags=["pages"])
app.include_router(pipeline.router, prefix="/api", tags=["pipeline"])
app.include_router(modelos.router, prefix="/api", tags=["modelos"])
app.include_router(conteo.router, prefix="/api", tags=["conteo"])
app.include_router(entrenamiento.router, prefix="/api", tags=["entrenamiento"])
app.include_router(trayectorias.router, prefix="/api", tags=["trayectorias"])
app.include_router(aforos.router, prefix="/api", tags=["aforos"])


@app.get("/health")
def health():
    """Comprobación de que el servidor responde."""
    return {"status": "ok", "app": "TrafficLab Pro"}


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """En desarrollo: mostrar traceback del Internal Server Error."""
    if exc.__traceback__ is not None:
        tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    else:
        tb = f"{type(exc).__name__}: {exc}\n"
    return PlainTextResponse(
        f"Internal Server Error\n\n{tb}",
        status_code=500,
        media_type="text/plain; charset=utf-8",
    )
