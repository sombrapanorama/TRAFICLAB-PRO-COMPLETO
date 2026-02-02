"""
API: exploración de videos y trayectorias (índice → metadata → tracks → points).
Lista videos desde el índice; metadata, tracks y puntos se sirven on-demand desde PKL.
Regla: pkl_path preferido; pkl_alterno solo fallback. Respuestas incluyen aggregate_source.
Coordenadas: (x, y) en píxeles, origen top-left (0,0), eje Y hacia abajo.
"""

import json
import pickle
from pathlib import Path
from typing import Any, Optional

from fastapi import APIRouter, HTTPException, Query

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
LINKS_DIR = PROJECT_ROOT / "data" / "unified_database" / "links"
INDICE_JSON = LINKS_DIR / "videos_indice.json"

# Preview: máximo puntos por track (decimación)
PREVIEW_MAX_POINTS = 2000

router = APIRouter()


def _load_indice() -> dict[str, Any]:
    """Carga el índice desde JSON. Única fuente para listado."""
    if not INDICE_JSON.exists():
        return {"version": "1.0", "videos": [], "ultima_actualizacion": None}
    with open(INDICE_JSON, "r", encoding="utf-8") as f:
        return json.load(f)


def _video_by_id(video_id: str) -> Optional[dict[str, Any]]:
    """Devuelve la entrada del índice para video_id o None."""
    indice = _load_indice()
    for v in indice.get("videos", []):
        if v.get("video_id") == video_id:
            return v
    return None


def _pkl_path_for_video(entry: dict[str, Any]) -> Optional[Path]:
    """Resuelve ruta al PKL a usar: pkl_path preferido, pkl_alterno fallback."""
    p = entry.get("pkl_path")
    if p:
        path = Path(p)
        if path.exists():
            return path
    p = entry.get("pkl_alterno")
    if p:
        path = Path(p)
        if path.exists():
            return path
    return None


def _load_pkl(pkl_path: Path) -> dict[str, Any]:
    """Carga un archivo PKL. Lanza si no se puede leer."""
    try:
        with open(pkl_path, "rb") as f:
            return pickle.load(f)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"PKL no readable: {pkl_path}: {e}")


def _decimate_points(points: list[dict], max_points: int = PREVIEW_MAX_POINTS) -> list[dict]:
    """Devuelve hasta max_points puntos decimando uniformemente."""
    if not points or len(points) <= max_points:
        return points
    n = len(points)
    step = (n - 1) / (max_points - 1) if max_points > 1 else 0
    indices = [int(i * step) for i in range(max_points)]
    return [points[i] for i in indices]


def _points_to_api(points: list, resolution: str) -> list[dict]:
    """Convierte puntos del PKL a lista {x, y, frame, timestamp?}. resolution=preview aplica decimación."""
    out = []
    for p in points:
        if isinstance(p, dict):
            out.append({
                "x": float(p.get("x", 0)),
                "y": float(p.get("y", 0)),
                "frame": int(p.get("frame", 0)),
                "timestamp": float(p.get("timestamp", 0)),
            })
        else:
            out.append({"x": float(p[0]), "y": float(p[1]), "frame": int(p[2]) if len(p) > 2 else 0, "timestamp": 0.0})
    if resolution == "preview":
        out = _decimate_points(out, PREVIEW_MAX_POINTS)
    return out


# ----- Endpoints -----


@router.get("/videos")
def list_videos(
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
    tiene_pkl: Optional[bool] = Query(None, description="Filtrar solo con PKL readable"),
) -> dict[str, Any]:
    """
    Lista videos desde el índice. No abre PKLs.
    Incluye aggregate_source por video (pkl | json) y estado pkl_readable.
    """
    indice = _load_indice()
    videos = indice.get("videos", [])
    if tiene_pkl is True:
        videos = [v for v in videos if v.get("pkl_readable")]
    elif tiene_pkl is False:
        videos = [v for v in videos if not v.get("pkl_readable")]
    total = len(videos)
    page = videos[offset : offset + limit]
    # Campos ligeros para listado; incluir aggregate_source y pkl_readable
    items = []
    for v in page:
        item = {
            "video_id": v.get("video_id"),
            "source_key": v.get("source_key"),
            "updated_at": v.get("updated_at"),
            "total_trayectorias": v.get("total_trayectorias"),
            "total_conteo": v.get("total_conteo"),
            "conteo_por_clase": v.get("conteo_por_clase"),
            "fps": v.get("fps"),
            "pkl_readable": v.get("pkl_readable", False),
            "tiene_behavior": v.get("tiene_behavior", False),
            "tiene_features": v.get("tiene_features", False),
            "en_behavior_samples": v.get("en_behavior_samples", False),
        }
        item["aggregate_source"] = "pkl" if v.get("pkl_readable") else "json"
        if v.get("num_tracks_por_clase") is not None:
            item["num_tracks_por_clase"] = v["num_tracks_por_clase"]
        if v.get("top_tracks") is not None:
            item["top_tracks"] = v["top_tracks"]
        items.append(item)
    return {"total": total, "limit": limit, "offset": offset, "videos": items}


@router.get("/videos/{video_id}")
def get_video_metadata(video_id: str) -> dict[str, Any]:
    """
    Metadata de un video (índice + datos extra del PKL sin puntos).
    Incluye aggregate_source = pkl | json.
    """
    entry = _video_by_id(video_id)
    if not entry:
        raise HTTPException(status_code=404, detail=f"Video no encontrado: {video_id}")
    pkl_path = _pkl_path_for_video(entry)
    out = dict(entry)
    out["aggregate_source"] = "pkl" if entry.get("pkl_readable") else "json"
    if pkl_path and entry.get("pkl_readable"):
        try:
            data = _load_pkl(pkl_path)
            out["track_events_count"] = len(data.get("track_events", []))
            out["metadata_extra"] = data.get("metadata", {})
        except Exception:
            pass
    return out


@router.get("/videos/{video_id}/tracks")
def list_tracks(
    video_id: str,
    limit: int = Query(100, ge=1, le=2000),
    offset: int = Query(0, ge=0),
    class_id: Optional[str] = Query(None),
    class_name: Optional[str] = Query(None),
    order: str = Query("track_id_asc", description="track_id_asc | trajectory_length_desc"),
) -> dict[str, Any]:
    """
    Lista tracks del video (track_id, class_id, class_name, trajectory_length).
    trajectory_length = número de puntos. No devuelve puntos.
    Orden por defecto: track_id asc. Paginación estable.
    """
    entry = _video_by_id(video_id)
    if not entry:
        raise HTTPException(status_code=404, detail=f"Video no encontrado: {video_id}")
    pkl_path = _pkl_path_for_video(entry)
    if not pkl_path:
        raise HTTPException(status_code=404, detail=f"Sin PKL disponible para video: {video_id}")
    data = _load_pkl(pkl_path)
    track_info = data.get("track_info") or {}
    rows = []
    for tid, info in track_info.items():
        cid = info.get("class_id", -1)
        cname = info.get("class_name", f"clase_{cid}")
        length = info.get("trajectory_length", 0)
        if class_id is not None and str(cid) != str(class_id):
            continue
        if class_name is not None and (cname or "").lower() != (class_name or "").lower():
            continue
        rows.append({
            "track_id": tid,
            "class_id": cid,
            "class_name": cname,
            "trajectory_length": length,
        })
    if order == "trajectory_length_desc":
        rows.sort(key=lambda x: x["trajectory_length"], reverse=True)
    else:
        rows.sort(key=lambda x: x["track_id"])
    total = len(rows)
    page = rows[offset : offset + limit]
    return {"total": total, "limit": limit, "offset": offset, "order": order, "tracks": page}


@router.get("/videos/{video_id}/tracks/points")
def get_tracks_points_batch(
    video_id: str,
    tracks: str = Query(..., description="IDs separados por coma, ej. 1,2,3"),
    resolution: str = Query("preview", description="preview (máx 2k puntos/track) | full"),
) -> dict[str, Any]:
    """
    Puntos de varios tracks. Respuesta: tracks: [{ track_id, class_id, class_name, points }].
    Coordenadas: (x,y) píxeles, origen top-left, Y hacia abajo.
    """
    entry = _video_by_id(video_id)
    if not entry:
        raise HTTPException(status_code=404, detail=f"Video no encontrado: {video_id}")
    pkl_path = _pkl_path_for_video(entry)
    if not pkl_path:
        raise HTTPException(status_code=404, detail=f"Sin PKL disponible para video: {video_id}")
    data = _load_pkl(pkl_path)
    trayectorias = data.get("trayectorias") or {}
    track_info = data.get("track_info") or {}
    try:
        track_ids = [int(x.strip()) for x in tracks.split(",") if x.strip()]
    except ValueError:
        raise HTTPException(status_code=400, detail="tracks debe ser IDs numéricos separados por coma")
    result = []
    for tid in track_ids:
        if tid not in trayectorias:
            continue
        info = track_info.get(tid, {})
        points_raw = trayectorias[tid]
        points = _points_to_api(points_raw, resolution)
        result.append({
            "track_id": tid,
            "class_id": info.get("class_id", -1),
            "class_name": info.get("class_name", ""),
            "points": points,
        })
    return {
        "video_id": video_id,
        "resolution": resolution,
        "coordinates": "pixels, origin top-left (0,0), Y down",
        "tracks": result,
    }


@router.get("/videos/{video_id}/tracks/{track_id}/points")
def get_track_points(
    video_id: str,
    track_id: int,
    resolution: str = Query("preview", description="preview | full"),
) -> dict[str, Any]:
    """
    Puntos de un track. Respuesta: track_id, class_id, class_name, points.
    Coordenadas: (x,y) píxeles, origen top-left, Y hacia abajo.
    """
    entry = _video_by_id(video_id)
    if not entry:
        raise HTTPException(status_code=404, detail=f"Video no encontrado: {video_id}")
    pkl_path = _pkl_path_for_video(entry)
    if not pkl_path:
        raise HTTPException(status_code=404, detail=f"Sin PKL disponible para video: {video_id}")
    data = _load_pkl(pkl_path)
    trayectorias = data.get("trayectorias") or {}
    track_info = data.get("track_info") or {}
    if track_id not in trayectorias:
        raise HTTPException(status_code=404, detail=f"Track no encontrado: {track_id}")
    info = track_info.get(track_id, {})
    points_raw = trayectorias[track_id]
    points = _points_to_api(points_raw, resolution)
    return {
        "video_id": video_id,
        "track_id": track_id,
        "class_id": info.get("class_id", -1),
        "class_name": info.get("class_name", ""),
        "resolution": resolution,
        "coordinates": "pixels, origin top-left (0,0), Y down",
        "points": points,
    }
