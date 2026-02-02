#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Procesar los videos con aforo manual que aún no tienen resultado de conteo.
Lee la auditoría, resuelve rutas desde videos_validacion (o D:\\VIDEOS_AFORO_ORGANIZADOS),
genera una lista y ejecuta procesar_lote_videos_entrenamiento.py --lista.

Uso:
    python scripts/procesar_videos_aforo_sin_conteo.py
    python scripts/procesar_videos_aforo_sin_conteo.py --solo-lista   # solo genera la lista, no ejecuta
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def main():
    parser = argparse.ArgumentParser(description="Procesar videos con aforo sin resultado de conteo")
    parser.add_argument("--solo-lista", action="store_true", help="Solo generar lista, no ejecutar lote")
    args = parser.parse_args()

    auditoria_path = PROJECT_ROOT / "data" / "unified_database" / "auditoria_entrenamiento.json"
    validacion_path = PROJECT_ROOT / "data" / "validation" / "videos_validacion.json"

    if not auditoria_path.exists():
        print(f"Error: No encontrado: {auditoria_path}")
        return 1

    with open(auditoria_path, "r", encoding="utf-8") as f:
        auditoria = json.load(f)

    incidencias = auditoria.get("incidencias", {})
    sin_resultado = incidencias.get("aforos_sin_resultado_reciente", [])
    if not sin_resultado:
        print("No hay videos con aforo sin resultado de conteo.")
        return 0

    video_ids = [x["video_id"] for x in sin_resultado if isinstance(x, dict)] or sin_resultado
    if not all(isinstance(v, str) for v in video_ids):
        video_ids = [x.get("video_id", x) for x in sin_resultado]

    # Mapa video_id -> ruta (desde validación: stem exacto o stem que empiece por video_id + "-")
    id_a_ruta = {}
    if validacion_path.exists():
        with open(validacion_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        for v in data.get("videos", []):
            nombre = v.get("nombre", "")
            ruta = v.get("ruta", "")
            if not ruta:
                continue
            stem = Path(nombre).stem
            # Exact match
            if stem not in id_a_ruta:
                id_a_ruta[stem] = ruta
            # También guardar por prefijo para GX010334 -> GX010334-004
            if "-" in stem:
                prefijo = stem.split("-")[0]
                if prefijo not in id_a_ruta:
                    id_a_ruta[prefijo] = ruta  # primera variante con ese prefijo

    base_d = Path("D:/VIDEOS_AFORO_ORGANIZADOS")
    rutas = []
    for vid in video_ids:
        ruta = id_a_ruta.get(vid)
        if not ruta:
            for ext in (".MP4", ".mp4", ".MP4.mp4"):
                p = base_d / f"{vid}{ext}"
                ruta = str(p)
                break  # usar primera extensión como candidato
        if ruta:
            rutas.append(ruta)
            if not Path(ruta).exists():
                print(f"  [AVISO] Ruta no accesible (¿D: montado?): {ruta}")
        else:
            print(f"  [AVISO] Sin ruta para: {vid}")

    if not rutas:
        print("Error: No se resolvió ninguna ruta para los videos.")
        return 1

    list_path = PROJECT_ROOT / "data" / "unified_database" / "links" / "lista_videos_aforo_sin_conteo.txt"
    list_path.parent.mkdir(parents=True, exist_ok=True)
    list_path.write_text("\n".join(rutas), encoding="utf-8")
    print(f"Lista guardada: {list_path} ({len(rutas)} videos)")

    if args.solo_lista:
        return 0

    script_lote = PROJECT_ROOT / "scripts" / "procesar_lote_videos_entrenamiento.py"
    venv_py = PROJECT_ROOT / "venv" / "Scripts" / "python.exe"
    if not venv_py.exists():
        venv_py = PROJECT_ROOT / "venv" / "bin" / "python"
    py = str(venv_py) if venv_py.exists() else sys.executable

    print("\nEjecutando lote de procesamiento...")
    r = subprocess.run(
        [py, str(script_lote), "--lista", str(list_path), "--no-symlinks"],
        cwd=str(PROJECT_ROOT),
    )
    return r.returncode


if __name__ == "__main__":
    sys.exit(main())
