#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Estado del sistema de entrenamiento
===================================
Muestra resumen: índice de videos, conteos, aforos, behavior, auditoría y últimos errores.

Uso:
    python scripts/estado_sistema_entrenamiento.py
    python scripts/estado_sistema_entrenamiento.py --json
"""

import argparse
import json
import sys
from pathlib import Path

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LINKS_DIR = PROJECT_ROOT / "data" / "unified_database" / "links"
RESULTS_DIR = PROJECT_ROOT / "data" / "resultados_conteo"
INDICE_JSON = LINKS_DIR / "videos_indice.json"
AUDITORIA_JSON = PROJECT_ROOT / "data" / "unified_database" / "auditoria_entrenamiento.json"
LOG_LOTE = RESULTS_DIR / "procesar_lote_log.txt"
ERRORES_LOTE = RESULTS_DIR / "procesar_lote_errores.txt"
ESTADO_JSON = PROJECT_ROOT / "data" / "unified_database" / "estado_sistema_entrenamiento.json"
ULTIMAS_LINEAS = 20


def main():
    parser = argparse.ArgumentParser(description="Estado del sistema de entrenamiento")
    parser.add_argument(
        "--json",
        action="store_true",
        help="Escribir además estado en data/unified_database/estado_sistema_entrenamiento.json",
    )
    args = parser.parse_args()

    from datetime import datetime
    estado = {
        "timestamp": datetime.now().isoformat(),
        "indice": None,
        "resumen_indice": {},
        "auditoria": None,
        "resumen_auditoria": {},
        "ultimos_errores": [],
        "ultimas_lineas_log": [],
    }

    # 1) Índice
    if not INDICE_JSON.exists():
        print("--- Estado del sistema (entrenamiento) ---")
        print("Indice: NO EXISTE. Ejecute: python scripts/actualizar_indice_videos.py")
        estado["indice"] = "no_existe"
        if args.json:
            LINKS_DIR.mkdir(parents=True, exist_ok=True)
            with open(ESTADO_JSON, "w", encoding="utf-8") as f:
                json.dump(estado, f, indent=2, ensure_ascii=False)
        return 0

    with open(INDICE_JSON, "r", encoding="utf-8") as f:
        indice = json.load(f)
    videos_list = indice.get("videos", [])
    estado["indice"] = str(INDICE_JSON)

    con_resultado = sum(1 for v in videos_list if v.get("tiene_resultado_conteo"))
    con_pkl = sum(1 for v in videos_list if v.get("tiene_pkl"))
    con_aforo = sum(1 for v in videos_list if v.get("tiene_aforo_manual"))
    en_behavior = sum(1 for v in videos_list if v.get("en_behavior_samples"))
    ok_lote = sum(1 for v in videos_list if v.get("procesado_ok") is True)
    fail_lote = sum(1 for v in videos_list if v.get("procesado_ok") is False)

    resumen_indice = {
        "total_videos": len(videos_list),
        "con_resultado_conteo": con_resultado,
        "con_pkl": con_pkl,
        "con_aforo_manual": con_aforo,
        "en_behavior_samples": en_behavior,
        "procesado_ok_lote": ok_lote,
        "procesado_fallido_lote": fail_lote,
    }
    estado["resumen_indice"] = resumen_indice

    # 2) Auditoría
    if AUDITORIA_JSON.exists():
        try:
            with open(AUDITORIA_JSON, "r", encoding="utf-8") as f:
                aud = json.load(f)
            estado["auditoria"] = str(AUDITORIA_JSON)
            estado["resumen_auditoria"] = aud.get("resumen", {})
        except Exception:
            estado["auditoria"] = str(AUDITORIA_JSON)
            estado["resumen_auditoria"] = {}
    else:
        estado["auditoria"] = "no_existe"

    # 3) Últimos errores
    if ERRORES_LOTE.exists():
        try:
            with open(ERRORES_LOTE, "r", encoding="utf-8") as f:
                lineas = f.readlines()
            estado["ultimos_errores"] = lineas[-ULTIMAS_LINEAS:] if len(lineas) > ULTIMAS_LINEAS else lineas
        except Exception:
            pass
    if LOG_LOTE.exists() and not estado["ultimos_errores"]:
        try:
            with open(LOG_LOTE, "r", encoding="utf-8") as f:
                lineas = f.readlines()
            estado["ultimas_lineas_log"] = lineas[-ULTIMAS_LINEAS:] if len(lineas) > ULTIMAS_LINEAS else lineas
        except Exception:
            pass

    # Salida consola
    print("--- Estado del sistema (entrenamiento) ---")
    print(f"Indice: {INDICE_JSON} ({resumen_indice['total_videos']} videos)")
    print(f"  Con resultado conteo: {resumen_indice['con_resultado_conteo']}")
    print(f"  Con PKL: {resumen_indice['con_pkl']}")
    print(f"  Con aforo manual: {resumen_indice['con_aforo_manual']}")
    print(f"  En behavior_samples: {resumen_indice['en_behavior_samples']}")
    print(f"  Procesados OK (lote): {resumen_indice['procesado_ok_lote']} | Fallidos: {resumen_indice['procesado_fallido_lote']}")
    print(f"Auditoria: {AUDITORIA_JSON}")
    if estado["resumen_auditoria"]:
        print("  Aforos sin resultado reciente:", estado["resumen_auditoria"].get("aforos_sin_resultado_reciente", "?"))
        print("  Con PKL sin behavior:", estado["resumen_auditoria"].get("pkl_sin_behavior", "?"))
    else:
        print("  (no existe o no se pudo leer)")
    if estado["ultimos_errores"]:
        print("Ultimos errores (procesar_lote_errores.txt):")
        for ln in estado["ultimos_errores"][-10:]:
            print(" ", ln.rstrip())
    print("-----------------------------------------")

    if args.json:
        # No guardar lineas completas en JSON si son muchas; solo ultimas 5
        e2 = dict(estado)
        e2["ultimos_errores"] = estado["ultimos_errores"][-5:] if estado["ultimos_errores"] else []
        e2["ultimas_lineas_log"] = estado["ultimas_lineas_log"][-5:] if estado.get("ultimas_lineas_log") else []
        ESTADO_JSON.parent.mkdir(parents=True, exist_ok=True)
        with open(ESTADO_JSON, "w", encoding="utf-8") as f:
            json.dump(e2, f, indent=2, ensure_ascii=False)
        print(f"Estado guardado: {ESTADO_JSON}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
