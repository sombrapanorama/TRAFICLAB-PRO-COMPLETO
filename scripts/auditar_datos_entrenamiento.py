#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Auditar datos de entrenamiento
==============================
Comprueba coherencia entre índice, resultados_conteo, aforos y behavior.
Genera reporte de incidencias en data/unified_database/auditoria_entrenamiento.json.

Comprobaciones:
1. Conteo vs PKL: stems con resultado JSON pero sin PKL
2. Aforos sin resultado reciente: videos con aforo manual sin resultado o muy antiguo
3. Resultados sin aforo (informativo)
4. Behavior: videos con PKL pero no en behavior_samples
5. Duplicados por stem: varios *_resultado_*.json por stem (informativo)
6. Registro de lote vs índice: coherencia procesado_ok/fechas

Uso:
    python scripts/auditar_datos_entrenamiento.py
    python scripts/auditar_datos_entrenamiento.py --dias-antiguedad 90
"""

import argparse
import json
import sys
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "data" / "resultados_conteo"
LINKS_DIR = PROJECT_ROOT / "data" / "unified_database" / "links"
INDICE_JSON = LINKS_DIR / "videos_indice.json"
AFOROS_SIMPLES = PROJECT_ROOT / "data" / "validation" / "aforos_manuales_simples.json"
LOTE_JSON = LINKS_DIR / "videos_procesados_lote.json"
AUDITORIA_JSON = PROJECT_ROOT / "data" / "unified_database" / "auditoria_entrenamiento.json"


def _parse_fecha(s: str):
    if not s:
        return None
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00"))
    except Exception:
        return None


def main():
    parser = argparse.ArgumentParser(description="Auditar datos de entrenamiento")
    parser.add_argument(
        "--dias-antiguedad",
        type=int,
        default=365,
        help="Dias para considerar resultado 'reciente' respecto a aforos (default: 365)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Ruta del reporte JSON (default: data/unified_database/auditoria_entrenamiento.json)",
    )
    args = parser.parse_args()
    out_path = args.output or AUDITORIA_JSON
    umbral_fecha = datetime.now() - timedelta(days=args.dias_antiguedad)

    if not INDICE_JSON.exists():
        print("No existe el indice. Ejecuta: python scripts/actualizar_indice_videos.py")
        return 1

    with open(INDICE_JSON, "r", encoding="utf-8") as f:
        indice = json.load(f)
    videos_list = indice.get("videos", [])
    by_id = {v["video_id"]: v for v in videos_list}

    # Cargar aforos para lista de video_ids con aforo
    aforos_ids = set()
    if AFOROS_SIMPLES.exists():
        try:
            with open(AFOROS_SIMPLES, "r", encoding="utf-8") as f:
                data = json.load(f)
            aforos_ids = set(data.get("aforos_manuales", {}).keys())
        except Exception:
            pass

    # Duplicados por stem en resultados_conteo
    stem_resultados = defaultdict(list)
    if RESULTS_DIR.exists():
        for p in RESULTS_DIR.glob("*_resultado_*.json"):
            stem = p.stem
            if "_resultado_" in stem:
                video_id = stem.split("_resultado_")[0]
            else:
                video_id = stem
            stem_resultados[video_id].append(p.name)

    incidencias = {
        "conteo_sin_pkl": [],
        "aforos_sin_resultado_reciente": [],
        "resultados_sin_aforo": [],
        "pkl_sin_behavior": [],
        "duplicados_resultado_por_stem": [],
        "lote_vs_indice_incoherente": [],
    }

    # 1) Conteo sin PKL
    for v in videos_list:
        if v.get("tiene_resultado_conteo") and not v.get("tiene_pkl"):
            incidencias["conteo_sin_pkl"].append(v["video_id"])

    # 2) Aforos sin resultado reciente
    for vid in aforos_ids:
        entry = by_id.get(vid)
        if not entry:
            incidencias["aforos_sin_resultado_reciente"].append({"video_id": vid, "motivo": "no_en_indice"})
            continue
        if not entry.get("tiene_resultado_conteo"):
            incidencias["aforos_sin_resultado_reciente"].append({"video_id": vid, "motivo": "sin_resultado_conteo"})
            continue
        f = _parse_fecha(entry.get("ultima_fecha_proceso") or "")
        if f and f.replace(tzinfo=None) < umbral_fecha:
            incidencias["aforos_sin_resultado_reciente"].append({
                "video_id": vid,
                "motivo": "resultado_antiguo",
                "ultima_fecha": entry.get("ultima_fecha_proceso"),
            })

    # 3) Resultados sin aforo (informativo)
    for v in videos_list:
        if v.get("tiene_resultado_conteo") and not v.get("tiene_aforo_manual"):
            incidencias["resultados_sin_aforo"].append(v["video_id"])

    # 4) PKL sin behavior
    for v in videos_list:
        if v.get("tiene_pkl") and not v.get("en_behavior_samples"):
            incidencias["pkl_sin_behavior"].append(v["video_id"])

    # 5) Duplicados por stem
    for video_id, nombres in stem_resultados.items():
        if len(nombres) > 1:
            incidencias["duplicados_resultado_por_stem"].append({"video_id": video_id, "archivos": nombres})

    # 6) Lote vs índice
    if LOTE_JSON.exists():
        try:
            with open(LOTE_JSON, "r", encoding="utf-8") as f:
                lote_list = json.load(f)
        except Exception:
            lote_list = []
        for row in lote_list:
            vid = row.get("video_id")
            if not vid:
                continue
            entry = by_id.get(vid)
            if not entry:
                continue
            ok_lote = row.get("procesado_ok")
            ok_indice = entry.get("procesado_ok")
            if ok_lote is not None and ok_indice is not None and ok_lote != ok_indice:
                incidencias["lote_vs_indice_incoherente"].append({
                    "video_id": vid,
                    "lote_procesado_ok": ok_lote,
                    "indice_procesado_ok": ok_indice,
                })
    else:
        incidencias["lote_vs_indice_incoherente"] = []

    # Resumen
    resumen = {
        "fecha_auditoria": datetime.now().isoformat(),
        "dias_antiguedad_umbral": args.dias_antiguedad,
        "total_videos_indice": len(videos_list),
        "conteo_sin_pkl": len(incidencias["conteo_sin_pkl"]),
        "aforos_sin_resultado_reciente": len(incidencias["aforos_sin_resultado_reciente"]),
        "resultados_sin_aforo": len(incidencias["resultados_sin_aforo"]),
        "pkl_sin_behavior": len(incidencias["pkl_sin_behavior"]),
        "duplicados_resultado_por_stem": len(incidencias["duplicados_resultado_por_stem"]),
        "lote_vs_indice_incoherente": len(incidencias["lote_vs_indice_incoherente"]),
    }

    reporte = {"resumen": resumen, "incidencias": incidencias}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(reporte, f, indent=2, ensure_ascii=False)

    print("Auditoria completada.")
    print(f"  Reporte: {out_path}")
    print("  Resumen:")
    for k, v in resumen.items():
        if k not in ("fecha_auditoria", "dias_antiguedad_umbral"):
            print(f"    {k}: {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
