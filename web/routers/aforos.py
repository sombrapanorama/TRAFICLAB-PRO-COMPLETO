"""
API: comparación de aforos (conteo IA vs aforo manual).
Lista videos con aforo manual y, cuando hay resultado, total_conteo, diferencia y %.
Permite exportar informe CSV/JSON para comparar uno por uno.
"""

import csv
import io
import json
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Query
from fastapi.responses import StreamingResponse, JSONResponse

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
LINKS_DIR = PROJECT_ROOT / "data" / "unified_database" / "links"
INDICE_JSON = LINKS_DIR / "videos_indice.json"

router = APIRouter()


def _load_indice() -> dict[str, Any]:
    if not INDICE_JSON.exists():
        return {"version": "1.0", "videos": [], "ultima_actualizacion": None}
    with open(INDICE_JSON, "r", encoding="utf-8") as f:
        return json.load(f)


def _build_comparacion() -> list[dict[str, Any]]:
    """Construye lista de comparación: solo videos con aforo_manual; añade total_conteo, diferencia, %."""
    indice = _load_indice()
    out = []
    for v in indice.get("videos", []):
        aforo_valor = v.get("aforo_valor")
        if aforo_valor is None:
            continue
        total_conteo = v.get("total_conteo")
        aforo_manual = int(aforo_valor) if isinstance(aforo_valor, (int, float)) else None
        comparable = total_conteo is not None and aforo_manual is not None
        diferencia = None
        diferencia_pct = None
        if comparable and aforo_manual is not None:
            diferencia = (total_conteo or 0) - aforo_manual
            diferencia_pct = round((diferencia / aforo_manual) * 100, 2) if aforo_manual else None
        out.append({
            "video_id": v.get("video_id"),
            "total_conteo": total_conteo,
            "aforo_manual": aforo_manual,
            "diferencia": diferencia,
            "diferencia_pct": diferencia_pct,
            "comparable": comparable,
            "pkl_readable": v.get("pkl_readable", False),
            "updated_at": v.get("updated_at"),
        })
    return out


@router.get("/aforos/comparacion")
def get_comparacion() -> dict[str, Any]:
    """
    Lista de videos con aforo manual y, si hay resultado de conteo, total_conteo, diferencia y %.
    comparable=true cuando hay ambos valores para poder comparar uno por uno.
    """
    rows = _build_comparacion()
    comparable_count = sum(1 for r in rows if r.get("comparable"))
    return {
        "total_con_aforo": len(rows),
        "comparables": comparable_count,
        "sin_conteo": len(rows) - comparable_count,
        "items": rows,
    }


@router.get("/aforos/comparacion/export")
def export_comparacion(
    format: str = Query("csv", description="csv | json"),
):
    """
    Exporta informe de comparación para descargar y comparar uno por uno.
    CSV: video_id, total_conteo, aforo_manual, diferencia, diferencia_pct, comparable
    JSON: mismo contenido en formato JSON.
    """
    rows = _build_comparacion()
    if format.lower() == "json":
        body = json.dumps(
            {"comparacion": rows, "total": len(rows)},
            indent=2,
            ensure_ascii=False,
        )
        return StreamingResponse(
            io.BytesIO(body.encode("utf-8")),
            media_type="application/json",
            headers={"Content-Disposition": "attachment; filename=comparacion_aforos.json"},
        )
    # CSV
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["video_id", "total_conteo", "aforo_manual", "diferencia", "diferencia_pct", "comparable", "pkl_readable", "updated_at"])
    for r in rows:
        writer.writerow([
            r.get("video_id"),
            r.get("total_conteo") if r.get("total_conteo") is not None else "",
            r.get("aforo_manual"),
            r.get("diferencia") if r.get("diferencia") is not None else "",
            r.get("diferencia_pct") if r.get("diferencia_pct") is not None else "",
            "Sí" if r.get("comparable") else "No",
            "Sí" if r.get("pkl_readable") else "No",
            r.get("updated_at") or "",
        ])
    buffer.seek(0)
    return StreamingResponse(
        io.BytesIO(buffer.getvalue().encode("utf-8-sig")),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=comparacion_aforos.csv"},
    )
