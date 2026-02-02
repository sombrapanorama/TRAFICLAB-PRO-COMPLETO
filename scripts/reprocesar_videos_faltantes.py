#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Reprocesar videos que faltaron (extraídos del log del lote)
============================================================
Lee el log procesar_lote_log.txt, obtiene la lista de videos que fueron
"Movido a no_procesados" por error, y los vuelve a procesar con
contar_vehiculos_video.py usando el Python del venv (torch disponible).

Los videos se buscan en:
  1. data/videos_no_procesados/
  2. Si se pasa --carpeta, también en esa carpeta (ej. carpeta origen del lote)

Requisito: tener torch instalado en el venv del proyecto (pip install torch).
Si antes falló por "No module named 'torch'", activa el venv y ejecuta este script.

Uso:
    python scripts/reprocesar_videos_faltantes.py
    python scripts/reprocesar_videos_faltantes.py --log data/resultados_conteo/procesar_lote_log.txt
    python scripts/reprocesar_videos_faltantes.py --carpeta "C:\Users\david\Downloads\VIDEOS PARA ENTRENAR"
    python scripts/reprocesar_videos_faltantes.py --solo-listar   # solo imprime la lista, no procesa
"""

import argparse
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Rutas por defecto
DEFAULT_REPORT_DIR = PROJECT_ROOT / "data" / "resultados_conteo"
DEFAULT_LOG = DEFAULT_REPORT_DIR / "procesar_lote_log.txt"
DIR_NO_PROCESADOS = PROJECT_ROOT / "data" / "videos_no_procesados"
DEFAULT_CARPETA_ORIGEN = Path(r"C:\Users\david\Downloads\VIDEOS PARA ENTRENAR")


def _python_executable() -> str:
    """Usa el Python del venv del proyecto si existe; si no, sys.executable."""
    if sys.platform == "win32":
        venv_py = PROJECT_ROOT / "venv" / "Scripts" / "python.exe"
    else:
        venv_py = PROJECT_ROOT / "venv" / "bin" / "python"
    if venv_py.exists():
        return str(venv_py)
    return sys.executable


def extraer_videos_del_log(log_path: Path) -> list[str]:
    """
    Lee el archivo de log y extrae los nombres de archivo de las líneas
    '  Movido a no_procesados: NOMBRE.MP4 -> ...'
    Retorna lista de nombres (ej. '01. GX010639-085.MP4') sin rutas.
    """
    if not log_path.exists():
        return []
    pattern = re.compile(r"^\s*Movido a no_procesados:\s*(.+?)\s*->", re.IGNORECASE)
    nombres = []
    with open(log_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            m = pattern.match(line.strip())
            if m:
                name = m.group(1).strip()
                if name and name not in nombres:
                    nombres.append(name)
    return nombres


def buscar_video(nombre: str, dir_no_procesados: Path, carpetas_extra: list[Path]) -> Path | None:
    """
    Busca un archivo por nombre: primero en dir_no_procesados, luego en carpetas_extra.
    Acepta también nombres con _2, _3 (ej. stem_2.MP4) buscando por stem.
    """
    # Busqueda exacta por nombre
    candidatos = [dir_no_procesados / nombre]
    for carpeta in carpetas_extra:
        if carpeta.is_dir():
            candidatos.append(carpeta / nombre)
    for p in candidatos:
        if p.exists() and p.is_file():
            return p
    # Busqueda por stem (por si el archivo está como stem_2.MP4)
    stem = Path(nombre).stem
    suffix = Path(nombre).suffix
    for d in [dir_no_procesados] + carpetas_extra:
        if not d.is_dir():
            continue
        for f in d.iterdir():
            if f.is_file() and f.suffix.lower() == suffix.lower():
                if f.stem == stem or f.stem.startswith(stem + "_"):
                    return f
    return None


def procesar_un_video(
    video_path: Path,
    report_dir: Path,
    model_path: Path,
    script_contar: Path,
    python_exe: str,
    indice: int,
    total: int,
    errores_file: Path,
) -> bool:
    """Ejecuta contar_vehiculos_video.py para un video. Retorna True si éxito."""
    cmd = [
        python_exe,
        str(script_contar),
        "--video", str(video_path),
        "--modelo", str(model_path),
        "--report-dir", str(report_dir),
        "--export-pkl",
        "--export-behavior-dataset",
    ]
    print(f"\n[{indice}/{total}] Procesando: {video_path.name}", flush=True)
    print("-" * 60, flush=True)
    proc = subprocess.Popen(
        cmd,
        cwd=str(PROJECT_ROOT),
        stdout=sys.stdout,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    _, stderr_out = proc.communicate()
    ok = proc.returncode == 0
    if not ok and stderr_out:
        try:
            with open(errores_file, "a", encoding="utf-8") as f:
                f.write(f"[{datetime.now().isoformat()}] Video: {video_path.name}\n")
                f.write(stderr_out)
                f.write("\n")
        except Exception:
            pass
    return ok


def main():
    parser = argparse.ArgumentParser(
        description="Reprocesar videos que fallaron (extraídos del log del lote)"
    )
    parser.add_argument(
        "--log",
        type=Path,
        default=DEFAULT_LOG,
        help=f"Archivo de log del lote (default: {DEFAULT_LOG})",
    )
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=DEFAULT_REPORT_DIR,
        help="Carpeta de resultados (default: data/resultados_conteo)",
    )
    parser.add_argument(
        "--carpeta",
        type=Path,
        default=None,
        help="Carpeta adicional donde buscar videos (ej. carpeta origen del lote)",
    )
    parser.add_argument(
        "--solo-listar",
        action="store_true",
        help="Solo imprimir la lista de videos extraídos del log y dónde se encuentran; no procesar",
    )
    args = parser.parse_args()

    log_path = args.log.resolve() if args.log else DEFAULT_LOG
    report_dir = args.report_dir.resolve() if args.report_dir else DEFAULT_REPORT_DIR
    report_dir.mkdir(parents=True, exist_ok=True)

    # Lista de videos que hicieron falta (del log)
    nombres = extraer_videos_del_log(log_path)
    if not nombres:
        print(f"No se encontraron entradas 'Movido a no_procesados' en: {log_path}")
        print("  (O el archivo no existe.)")
        return 0

    print(f"Videos extraídos del log: {len(nombres)}")
    if args.solo_listar:
        carpetas_extra = [args.carpeta] if args.carpeta and args.carpeta.is_dir() else [DEFAULT_CARPETA_ORIGEN]
        for nombre in nombres:
            ruta = buscar_video(nombre, DIR_NO_PROCESADOS, carpetas_extra)
            print(f"  {nombre} -> {'OK: ' + str(ruta) if ruta else 'NO ENCONTRADO'}")
        return 0

    # Dónde buscar los archivos
    carpetas_extra = []
    if args.carpeta and args.carpeta.is_dir():
        carpetas_extra.append(args.carpeta.resolve())
    if DEFAULT_CARPETA_ORIGEN.is_dir() and DEFAULT_CARPETA_ORIGEN not in carpetas_extra:
        carpetas_extra.append(DEFAULT_CARPETA_ORIGEN)

    # Resolver rutas de cada video
    videos_a_procesar: list[tuple[str, Path]] = []
    no_encontrados = []
    for nombre in nombres:
        ruta = buscar_video(nombre, DIR_NO_PROCESADOS, carpetas_extra)
        if ruta:
            videos_a_procesar.append((nombre, ruta))
        else:
            no_encontrados.append(nombre)

    if no_encontrados:
        print(f"\nNo encontrados ({len(no_encontrados)}):")
        for n in no_encontrados[:20]:
            print(f"  - {n}")
        if len(no_encontrados) > 20:
            print(f"  ... y {len(no_encontrados) - 20} más.")
        print("\nPuedes pasar --carpeta con la ruta donde están los videos.")
    if not videos_a_procesar:
        print("No hay videos que procesar (ninguno encontrado en disco).")
        return 0

    # Modelo y script
    script_contar = PROJECT_ROOT / "scripts" / "contar_vehiculos_video.py"
    if not script_contar.exists():
        print(f"No encontrado: {script_contar}")
        return 1
    runs = PROJECT_ROOT / "runs"
    best_files = list(runs.rglob("weights/best.pt")) if runs.exists() else []
    model_path = max(best_files, key=lambda p: p.stat().st_mtime) if best_files else None
    if not model_path or not model_path.exists():
        print("No se encontró best.pt. Entrena primero: python scripts/entrenar_con_coco.py")
        return 1

    python_exe = _python_executable()
    errores_file = report_dir / "procesar_lote_errores.txt"
    print(f"\nPython: {python_exe}")
    print(f"Videos a reprocesar: {len(videos_a_procesar)}")
    print("=" * 60)

    ok_count = 0
    fail_count = 0
    for idx, (nombre, video_path) in enumerate(videos_a_procesar, start=1):
        if procesar_un_video(
            video_path, report_dir, model_path, script_contar,
            python_exe, idx, len(videos_a_procesar), errores_file,
        ):
            ok_count += 1
            print(f"  OK: {video_path.name}", flush=True)
        else:
            fail_count += 1
            print(f"  ERROR: {video_path.name}", flush=True)

    print()
    print("=" * 60)
    print("RESUMEN REPROCESO")
    print("=" * 60)
    print(f"  Procesados OK:   {ok_count}")
    print(f"  Fallidos:        {fail_count}")
    print(f"  No encontrados:  {len(no_encontrados)}")
    print("=" * 60)
    return 0 if fail_count == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
