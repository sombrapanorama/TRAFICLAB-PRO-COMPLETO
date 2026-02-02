"""
Páginas HTML: índice, pipeline, estado.
Usa Jinja2 (Starlette) para renderizar plantillas.
"""

from pathlib import Path

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse
from starlette.templating import Jinja2Templates

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
TEMPLATES_DIR = (PROJECT_ROOT / "web" / "templates").resolve()
if not TEMPLATES_DIR.is_dir():
    raise FileNotFoundError(f"Directorio de plantillas no encontrado: {TEMPLATES_DIR}")
templates = Jinja2Templates(directory=TEMPLATES_DIR.as_posix())

router = APIRouter()


@router.get("/", response_class=HTMLResponse)
def index(request: Request):
    """Página de inicio con enlaces a Pipeline y Estado."""
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={"title": "TrafficLab Pro"},
    )


@router.get("/pipeline", response_class=HTMLResponse)
def pipeline_page(request: Request):
    """Página del pipeline de entrenamiento (ejecutar fases, ver estado)."""
    return templates.TemplateResponse(
        request=request,
        name="pipeline.html",
        context={"title": "Pipeline de entrenamiento"},
    )


@router.get("/estado", response_class=HTMLResponse)
def estado_page(request: Request):
    """Página de estado del sistema (índice, auditoría, resúmenes)."""
    return templates.TemplateResponse(
        request=request,
        name="estado.html",
        context={"title": "Estado del sistema"},
    )


@router.get("/modelos", response_class=HTMLResponse)
def modelos_page(request: Request):
    """Página de listado de modelos YOLO y de comportamiento."""
    return templates.TemplateResponse(
        request=request,
        name="modelos.html",
        context={"title": "Modelos"},
    )


@router.get("/conteo", response_class=HTMLResponse)
def conteo_page(request: Request):
    """Página de conteo (elegir video, lanzar job, ver resultado)."""
    return templates.TemplateResponse(
        request=request,
        name="conteo.html",
        context={"title": "Conteo"},
    )


@router.get("/entrenamiento", response_class=HTMLResponse)
def entrenamiento_page(request: Request):
    """Página de entrenamiento YOLO (lanzar y ver estado)."""
    return templates.TemplateResponse(
        request=request,
        name="entrenamiento.html",
        context={"title": "Entrenamiento YOLO"},
    )


@router.get("/trayectorias", response_class=HTMLResponse)
def trayectorias_page(request: Request):
    """Explorador de videos indexados (lista desde índice, enlace a viewer)."""
    return templates.TemplateResponse(
        request=request,
        name="trayectorias.html",
        context={"title": "Trayectorias"},
    )


@router.get("/trayectorias/viewer", response_class=HTMLResponse)
def trayectorias_viewer_page(request: Request):
    """Viewer de trayectorias para un video (metadata, tracks, canvas 2D, inspector). Requiere ?video_id=."""
    return templates.TemplateResponse(
        request=request,
        name="trayectorias_viewer.html",
        context={"title": "Viewer de trayectorias"},
    )


@router.get("/aforos", response_class=HTMLResponse)
def aforos_page(request: Request):
    """Comparación de aforos (conteo IA vs aforo manual). Tabla y exportar informe CSV/JSON."""
    return templates.TemplateResponse(
        request=request,
        name="aforos.html",
        context={"title": "Comparación de aforos"},
    )
