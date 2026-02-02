#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Actualizar índice unificado de videos
=====================================
Construye/actualiza data/unified_database/links/videos_indice.json a partir de:
- data/resultados_conteo (*_resultado_*.json, *_trayectorias.pkl)
- results/pkl (*_resultados.pkl) como pkl_alterno opcional
- data/validation/aforos_manuales_simples.json
- data/unified_database/links/videos_procesados_lote.json
- data/unified_database/behavior_training/datasets/behavior_samples.parquet (columna video_id)

Esquema índice (core): video_id, source_key, ruta_origen, pkl_path?, pkl_alterno?,
updated_at, content_signature?, pkl_exists, pkl_readable, flags, agregados,
num_tracks_por_clase?, top_tracks?.

Uso:
    python scripts/actualizar_indice_videos.py
"""

import hashlib
import json
import pickle
import re
import sys
from datetime import datetime
from pathlib import Path

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "data" / "resultados_conteo"
RESULTS_PKL_DIR = PROJECT_ROOT / "results" / "pkl"  # familia _resultados.pkl (alterno)
VALIDATION_DIR = PROJECT_ROOT / "data" / "validation"
LINKS_DIR = PROJECT_ROOT / "data" / "unified_database" / "links"
BEHAVIOR_PARQUET = PROJECT_ROOT / "data" / "unified_database" / "behavior_training" / "datasets" / "behavior_samples.parquet"
AFOROS_SIMPLES = VALIDATION_DIR / "aforos_manuales_simples.json"
AFOROS_REFERENCIA = VALIDATION_DIR / "aforos_manuales_referencia.json"
LOTE_JSON = LINKS_DIR / "videos_procesados_lote.json"
INDICE_JSON = LINKS_DIR / "videos_indice.json"

# Top N tracks por longitud para precomputo en índice
TOP_TRACKS_N = 20


def _normalize_stem_for_aforo(stem: str) -> str:
    """Quita prefijo tipo '01. ' para comparar con claves de aforos (ej. GX010319)."""
    m = re.match(r"^\d+\.\s*(.+)$", stem.strip())
    return m.group(1) if m else stem.strip()


def _load_aforos() -> dict:
    """Retorna dict video_id -> valor aforo (de simples y referencia)."""
    out = {}
    for path in (AFOROS_SIMPLES, AFOROS_REFERENCIA):
        if not path.exists():
            continue
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            # aforos_manuales_simples: {"aforos_manuales": {"GX010319": 1209, ...}}
            if "aforos_manuales" in data:
                for k, v in data["aforos_manuales"].items():
                    if k not in out and isinstance(v, (int, float)):
                        out[k] = v
            # aforos_manuales_referencia: {"aforos_manuales_auditados": {"GX010319": {"aforo_manual_auditado": 1209}, ...}}
            elif "aforos_manuales_auditados" in data:
                for k, obj in data["aforos_manuales_auditados"].items():
                    if k not in out and isinstance(obj, dict):
                        v = obj.get("aforo_manual_auditado")
                        if v is not None and isinstance(v, (int, float)):
                            out[k] = v
            # dict plano
            elif isinstance(data, dict) and "aforos_manuales" not in data and "aforos_manuales_auditados" not in data:
                for k, v in data.items():
                    if isinstance(v, (int, float)) and k not in out:
                        out[k] = v
        except Exception:
            pass
    return out


def _load_lote_registro() -> dict:
    """Retorna dict video_id -> {ruta_origen, procesado_ok, fecha_proceso}."""
    out = {}
    if not LOTE_JSON.exists():
        return out
    try:
        with open(LOTE_JSON, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return out
    if not isinstance(data, list):
        return out
    for row in data:
        vid = row.get("video_id")
        if not vid:
            continue
        out[vid] = {
            "ruta_origen": row.get("ruta_origen", ""),
            "procesado_ok": row.get("procesado_ok", False),
            "fecha_proceso": row.get("fecha_proceso", ""),
        }
    return out


def _behavior_video_ids() -> set:
    """Retorna set de video_id presentes en behavior_samples.parquet."""
    if not BEHAVIOR_PARQUET.exists():
        return set()
    try:
        import pandas as pd
        df = pd.read_parquet(BEHAVIOR_PARQUET)
        if "video_id" not in df.columns:
            return set()
        return set(df["video_id"].dropna().astype(str).unique())
    except Exception:
        return set()


def _source_key(ruta_origen: str, video_id: str) -> str:
    """Clave estable para unicidad interna: hash de ruta_origen o de video_id."""
    raw = (ruta_origen or "").strip() or video_id
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _read_pkl_aggregates(pkl_path: Path) -> dict:
    """
    Lee PKL y retorna agregados + flags. No carga puntos pesados en memoria
    más allá de lo que pickle.load trae (track_info es ligero).
    Retorna: {
        "pkl_readable": bool,
        "updated_at": str iso o None,
        "content_signature": str "size_mtime" o None,
        "total_trayectorias": int,
        "total_conteo": int,
        "conteo_por_clase": dict,
        "fps": float,
        "tiene_behavior": bool,
        "tiene_features": bool,
        "num_tracks_por_clase": dict class_id -> count,
        "top_tracks": list [{ "track_id", "trajectory_length" }, ...],
    }
    """
    out = {
        "pkl_readable": False,
        "updated_at": None,
        "content_signature": None,
        "total_trayectorias": None,
        "total_conteo": None,
        "conteo_por_clase": None,
        "fps": None,
        "tiene_behavior": False,
        "tiene_features": False,
        "num_tracks_por_clase": None,
        "top_tracks": None,
    }
    if not pkl_path or not pkl_path.exists():
        return out
    try:
        stat = pkl_path.stat()
        out["updated_at"] = datetime.fromtimestamp(stat.st_mtime).isoformat()
        out["content_signature"] = f"{stat.st_size}_{int(stat.st_mtime)}"
    except Exception:
        pass
    try:
        with open(pkl_path, "rb") as f:
            data = pickle.load(f)
    except Exception:
        return out
    out["pkl_readable"] = True
    out["total_trayectorias"] = data.get("total_trayectorias")
    out["total_conteo"] = data.get("total_conteo")
    out["conteo_por_clase"] = data.get("conteo_por_clase")
    out["fps"] = data.get("fps")
    out["tiene_behavior"] = bool(data.get("behavior_patterns"))
    out["tiene_features"] = bool(data.get("trajectory_features"))
    track_info = data.get("track_info") or {}
    # num_tracks_por_clase: class_id -> count
    by_class = {}
    for info in track_info.values():
        cid = info.get("class_id", -1)
        by_class[cid] = by_class.get(cid, 0) + 1
    out["num_tracks_por_clase"] = by_class if by_class else None
    # top_tracks: top N por trajectory_length
    items = [
        {"track_id": tid, "trajectory_length": info.get("trajectory_length", 0)}
        for tid, info in track_info.items()
    ]
    items.sort(key=lambda x: x["trajectory_length"], reverse=True)
    out["top_tracks"] = items[:TOP_TRACKS_N] if items else None
    return out


def _read_json_aggregates(json_path: Path) -> dict:
    """Extrae agregados desde JSON de resultado (total_vehiculos, por_tipo)."""
    out = {
        "total_trayectorias": None,
        "total_conteo": None,
        "conteo_por_clase": None,
        "fps": None,
    }
    if not json_path or not json_path.exists():
        return out
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        out["total_conteo"] = data.get("total_vehiculos")
        out["conteo_por_clase"] = data.get("por_tipo")
        out["fps"] = None  # JSON de resultado no suele traer fps
        return out
    except Exception:
        return out


def main():
    LINKS_DIR.mkdir(parents=True, exist_ok=True)

    # 1) Stems desde resultados_conteo
    stems = set()
    ultimo_resultado = {}  # stem -> (path, fecha_str)
    if RESULTS_DIR.exists():
        for p in RESULTS_DIR.glob("*_resultado_*.json"):
            stem = p.stem
            # stem es "GX010326_resultado_20260130_130936" -> video_id = "GX010326"
            if "_resultado_" in stem:
                video_id = stem.split("_resultado_")[0]
            else:
                video_id = stem
            stems.add(video_id)
            try:
                with open(p, "r", encoding="utf-8") as f:
                    obj = json.load(f)
                fecha = obj.get("fecha", "")
                if video_id not in ultimo_resultado or (fecha and fecha > ultimo_resultado[video_id][1]):
                    ultimo_resultado[video_id] = (str(p), fecha or "")
            except Exception:
                pass
        for p in RESULTS_DIR.glob("*_trayectorias.pkl"):
            stem = p.stem
            video_id = stem.replace("_trayectorias", "")
            stems.add(video_id)

    # 2) Aforos
    aforos = _load_aforos()
    for k in aforos:
        stems.add(k)
    lote = _load_lote_registro()
    for k in lote:
        stems.add(k)
    behavior_ids = _behavior_video_ids()
    stems |= behavior_ids

    # Mapa video_id -> ruta pkl_alterno (results/pkl/*_resultados.pkl)
    pkl_alterno_map = {}
    if RESULTS_PKL_DIR.exists():
        for p in RESULTS_PKL_DIR.glob("*_resultados.pkl"):
            vid = p.stem.replace("_resultados", "")
            pkl_alterno_map[vid] = str(p)

    # 3) Construir entrada por video_id (esquema core + compatibilidad)
    videos = []
    for video_id in sorted(stems):
        tiene_resultado = video_id in ultimo_resultado
        ultimo_json, ultima_fecha = ultimo_resultado.get(video_id, ("", ""))
        pkl_path_obj = RESULTS_DIR / f"{video_id}_trayectorias.pkl"
        tiene_pkl = pkl_path_obj.exists()
        pkl_path_str = str(pkl_path_obj) if tiene_pkl else None
        pkl_alterno_str = pkl_alterno_map.get(video_id)

        # source_key estable (ruta_origen o video_id)
        ruta_origen = lote.get(video_id, {}).get("ruta_origen", "")
        source_key = _source_key(ruta_origen, video_id)

        # Agregados: preferir PKL (pkl_path), si no readable usar JSON
        agregados_pkl = _read_pkl_aggregates(pkl_path_obj) if tiene_pkl else {}
        if agregados_pkl.get("pkl_readable"):
            total_trayectorias = agregados_pkl.get("total_trayectorias")
            total_conteo = agregados_pkl.get("total_conteo")
            conteo_por_clase = agregados_pkl.get("conteo_por_clase")
            fps = agregados_pkl.get("fps")
            updated_at = agregados_pkl.get("updated_at")
            content_signature = agregados_pkl.get("content_signature")
            pkl_exists = True
            pkl_readable = True
            tiene_behavior = agregados_pkl.get("tiene_behavior", False)
            tiene_features = agregados_pkl.get("tiene_features", False)
            num_tracks_por_clase = agregados_pkl.get("num_tracks_por_clase")
            top_tracks = agregados_pkl.get("top_tracks")
        else:
            json_path = Path(ultimo_json) if ultimo_json else None
            json_agg = _read_json_aggregates(json_path) if json_path else {}
            total_trayectorias = json_agg.get("total_trayectorias")
            total_conteo = json_agg.get("total_conteo")
            conteo_por_clase = json_agg.get("conteo_por_clase")
            fps = json_agg.get("fps")
            try:
                updated_at = datetime.fromtimestamp(Path(ultimo_json).stat().st_mtime).isoformat() if ultimo_json and Path(ultimo_json).exists() else None
                content_signature = f"{Path(ultimo_json).stat().st_size}_{int(Path(ultimo_json).stat().st_mtime)}" if ultimo_json and Path(ultimo_json).exists() else None
            except Exception:
                updated_at = ultima_fecha or None
                content_signature = None
            pkl_exists = tiene_pkl
            pkl_readable = False
            tiene_behavior = False
            tiene_features = False
            num_tracks_por_clase = None
            top_tracks = None

        # Fecha: resultado JSON o lote (para compatibilidad)
        if ultima_fecha:
            pass
        elif video_id in lote and lote[video_id].get("fecha_proceso"):
            ultima_fecha = lote[video_id]["fecha_proceso"]
        else:
            ultima_fecha = ""

        # Aforo: clave exacta o normalizada
        tiene_aforo = video_id in aforos
        aforo_valor = aforos.get(video_id)
        if not tiene_aforo and aforos:
            norm = _normalize_stem_for_aforo(video_id)
            if norm in aforos:
                tiene_aforo = True
                aforo_valor = aforos[norm]

        en_behavior = video_id in behavior_ids
        procesado_ok = lote.get(video_id, {}).get("procesado_ok")
        if procesado_ok is None:
            procesado_ok = True if tiene_resultado else None

        entry = {
            "video_id": video_id,
            "source_key": source_key,
            "tiene_resultado_conteo": tiene_resultado,
            "tiene_pkl": tiene_pkl,
            "ultima_fecha_proceso": ultima_fecha or None,
            "tiene_aforo_manual": tiene_aforo,
            "en_behavior_samples": en_behavior,
            "procesado_ok": procesado_ok,
            # Core índice (plan API/UI)
            "pkl_path": pkl_path_str,
            "pkl_alterno": pkl_alterno_str,
            "updated_at": updated_at,
            "content_signature": content_signature,
            "pkl_exists": pkl_exists,
            "pkl_readable": pkl_readable,
            "tiene_behavior": tiene_behavior,
            "tiene_features": tiene_features,
            "total_trayectorias": total_trayectorias,
            "total_conteo": total_conteo,
            "conteo_por_clase": conteo_por_clase,
            "fps": fps,
        }
        if num_tracks_por_clase is not None:
            entry["num_tracks_por_clase"] = num_tracks_por_clase
        if top_tracks is not None:
            entry["top_tracks"] = top_tracks
        if ultimo_json:
            entry["ultimo_resultado_json"] = ultimo_json
        if aforo_valor is not None:
            entry["aforo_valor"] = aforo_valor
        if ruta_origen:
            entry["ruta_origen"] = ruta_origen
        videos.append(entry)

    out = {
        "version": "1.0",
        "ultima_actualizacion": datetime.now().isoformat(),
        "videos": videos,
    }
    with open(INDICE_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"Indice actualizado: {INDICE_JSON} ({len(videos)} videos)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
