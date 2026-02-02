#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Procesar lote de videos para entrenamiento de comportamientos
==============================================================
Recorre todos los videos en una carpeta (por defecto Downloads/VIDEOS PARA ENTRENAR),
omite los ya procesados (por nombre único), procesa con YOLO+ByteTrack exportando
PKL y dataset de comportamiento, y mueve los que fallen a data/videos_no_procesados/.

- Carpeta origen por defecto: C:\\Users\\david\\Downloads\\VIDEOS PARA ENTRENAR
- Los aforos manuales se integrarán después.
- Videos "que no sirvan" (no abren o error de procesamiento) quedan en data/videos_no_procesados/

Uso:
    python scripts/procesar_lote_videos_entrenamiento.py
    python scripts/procesar_lote_videos_entrenamiento.py --carpeta "D:/Mis Videos"
    python scripts/procesar_lote_videos_entrenamiento.py --no-symlinks
"""

import argparse
import os
import shutil
import subprocess
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Extensiones de video soportadas por OpenCV
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mkv", ".mov", ".MP4", ".AVI", ".MKV", ".MOV"}

# Carpeta origen por defecto
DEFAULT_CARPETA = Path(r"C:\Users\david\Downloads\VIDEOS PARA ENTRENAR")


def listar_videos(carpeta: Path) -> list[Path]:
    """Lista archivos con extensión de video en carpeta y subcarpetas; rutas absolutas."""
    if not carpeta.is_dir():
        return []
    out = []
    for ext in VIDEO_EXTENSIONS:
        out.extend(carpeta.rglob(f"*{ext}"))
    out = [f.resolve() for f in out if f.is_file()]
    return sorted(out)


def ya_procesado(stem: str, report_dir: Path) -> bool:
    """True si existe {stem}_resultado_*.json o {stem}_trayectorias.pkl en report_dir."""
    if not report_dir.exists():
        return False
    if (report_dir / f"{stem}_trayectorias.pkl").exists():
        return True
    for p in report_dir.glob(f"{stem}_resultado_*.json"):
        return True
    return False


def elegir_por_stem(archivos: list[Path]) -> dict[str, Path]:
    """
    Por cada stem único devuelve un solo Path (el primero por orden alfabético de nombre).
    Los demás se consideran duplicados por nombre.
    """
    por_stem = defaultdict(list)
    for p in archivos:
        por_stem[p.stem].append(p)
    return {stem: sorted(paths, key=lambda x: x.name)[0] for stem, paths in por_stem.items()}


def crear_symlink(origen: Path, destino: Path) -> bool:
    """Crea symlink destino -> origen. Retorna True si se creó, False si falló (ej. Windows sin permisos)."""
    if destino.exists():
        return True
    try:
        destino.parent.mkdir(parents=True, exist_ok=True)
        origen_str = str(origen)
        dest_str = str(destino)
        if sys.platform == "win32":
            # Windows: os.symlink requiere privilegios o modo desarrollador
            os.symlink(origen_str, dest_str, target_is_directory=False)
        else:
            os.symlink(origen_str, dest_str)
        return True
    except OSError:
        return False


def video_abre(ruta: Path) -> bool:
    """Comprueba si el video se puede abrir con OpenCV."""
    import cv2
    cap = cv2.VideoCapture(str(ruta))
    ok = cap.isOpened()
    if ok:
        cap.release()
    return ok


def mover_a_no_procesados(origen: Path, dir_no_procesados: Path, log_lines: list) -> Path:
    """Mueve el archivo a dir_no_procesados. Si ya existe el nombre, añade _2, _3... Retorna ruta destino."""
    dir_no_procesados.mkdir(parents=True, exist_ok=True)
    dest = dir_no_procesados / origen.name
    n = 1
    while dest.exists():
        n += 1
        dest = dir_no_procesados / f"{origen.stem}_{n}{origen.suffix}"
    try:
        shutil.move(str(origen), str(dest))
        log_lines.append(f"  Movido a no_procesados: {origen.name} -> {dest}")
        return dest
    except Exception as e:
        log_lines.append(f"  Error al mover {origen.name}: {e}")
        return origen


def _python_executable() -> str:
    """Usa el Python del venv del proyecto si existe; si no, sys.executable."""
    if sys.platform == "win32":
        venv_py = PROJECT_ROOT / "venv" / "Scripts" / "python.exe"
    else:
        venv_py = PROJECT_ROOT / "venv" / "bin" / "python"
    if venv_py.exists():
        return str(venv_py)
    return sys.executable


def procesar_un_video(
    video_path: Path,
    report_dir: Path,
    model_path: Path,
    script_contar: Path,
    indice: int,
    total: int,
    log_lines: list,
    errores_file: Path,
    python_exe: str,
) -> bool:
    """
    Ejecuta contar_vehiculos_video.py para un video.
    Muestra progreso en tiempo real (stdout/stderr a terminal).
    Si falla, captura stderr y lo anota en log_lines y en errores_file.
    Retorna True si éxito (exit 0).
    """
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
        err_bloque = f"[{datetime.now().isoformat()}] Video: {video_path.name}\n{stderr_out.strip()}\n"
        log_lines.append(f"  stderr (fragmento): {stderr_out.strip()[:500]}")
        try:
            with open(errores_file, "a", encoding="utf-8") as f:
                f.write(err_bloque)
                f.write("\n")
        except Exception:
            pass
    return ok


def actualizar_registro(
    registro_path: Path,
    video_id: str,
    ruta_origen: str,
    ruta_proyecto: str,
    procesado_ok: bool,
    fecha: str,
):
    """Añade o actualiza una entrada en el registro JSON de videos procesados."""
    import json
    datos = []
    if registro_path.exists():
        try:
            with open(registro_path, "r", encoding="utf-8") as f:
                datos = json.load(f)
        except Exception:
            datos = []
    # Buscar si ya existe video_id y actualizar; si no, append
    found = False
    for i, row in enumerate(datos):
        if row.get("video_id") == video_id:
            datos[i] = {
                "video_id": video_id,
                "ruta_origen": ruta_origen,
                "ruta_proyecto": ruta_proyecto,
                "procesado_ok": procesado_ok,
                "fecha_proceso": fecha,
            }
            found = True
            break
    if not found:
        datos.append({
            "video_id": video_id,
            "ruta_origen": ruta_origen,
            "ruta_proyecto": ruta_proyecto,
            "procesado_ok": procesado_ok,
            "fecha_proceso": fecha,
        })
    registro_path.parent.mkdir(parents=True, exist_ok=True)
    with open(registro_path, "w", encoding="utf-8") as f:
        json.dump(datos, f, indent=2, ensure_ascii=False)


def main():
    parser = argparse.ArgumentParser(
        description="Procesar lote de videos para entrenamiento de comportamientos"
    )
    parser.add_argument(
        "--carpeta",
        type=Path,
        default=DEFAULT_CARPETA,
        help=f"Carpeta con videos (default: {DEFAULT_CARPETA})",
    )
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=None,
        help="Carpeta de resultados (default: data/resultados_conteo)",
    )
    parser.add_argument(
        "--no-symlinks",
        action="store_true",
        help="No crear symlinks en el proyecto; procesar desde la carpeta origen",
    )
    parser.add_argument(
        "--lista",
        type=Path,
        default=None,
        help="Archivo con una ruta de video por línea (procesar solo esos videos)",
    )
    args = parser.parse_args()

    carpeta = args.carpeta.resolve() if args.carpeta else DEFAULT_CARPETA
    report_dir = args.report_dir or (PROJECT_ROOT / "data" / "resultados_conteo")
    report_dir = report_dir.resolve() if args.report_dir else report_dir
    report_dir.mkdir(parents=True, exist_ok=True)

    dir_videos_entrenamiento = PROJECT_ROOT / "data" / "videos_entrenamiento"
    dir_no_procesados = PROJECT_ROOT / "data" / "videos_no_procesados"
    dir_no_procesados.mkdir(parents=True, exist_ok=True)
    if not args.no_symlinks:
        dir_videos_entrenamiento.mkdir(parents=True, exist_ok=True)

    script_contar = PROJECT_ROOT / "scripts" / "contar_vehiculos_video.py"
    if not script_contar.exists():
        print(f"❌ No encontrado: {script_contar}")
        return 1

    # Modelo best.pt
    runs = PROJECT_ROOT / "runs"
    best_files = list(runs.rglob("weights/best.pt")) if runs.exists() else []
    model_path = max(best_files, key=lambda p: p.stat().st_mtime) if best_files else None
    if not model_path or not model_path.exists():
        print("❌ No se encontró best.pt. Entrena primero: python scripts/entrenar_con_coco.py")
        return 1

    # Listar videos: por lista de rutas o por carpeta
    if args.lista and args.lista.exists():
        rutas_lineas = [ln.strip() for ln in args.lista.read_text(encoding="utf-8").splitlines() if ln.strip()]
        todos = [Path(p).resolve() for p in rutas_lineas if Path(p).exists()]
        omitidos_no_existen = len(rutas_lineas) - len(todos)
        stem_a_path = {p.stem: p for p in todos}
        omitidos_duplicado_stem = 0
    else:
        if args.lista:
            print(f"⚠️ No existe el archivo lista: {args.lista}")
        todos = listar_videos(carpeta)
        omitidos_no_existen = 0
        stem_a_path = elegir_por_stem(todos)
        omitidos_duplicado_stem = len(todos) - len(stem_a_path)

    pendientes = []
    omitidos_ya_procesados = 0
    for stem, path in stem_a_path.items():
        if ya_procesado(stem, report_dir):
            omitidos_ya_procesados += 1
            continue
        pendientes.append((stem, path))

    if not pendientes:
        print(f"⚠️ No hay videos pendientes de procesar.")
        if omitidos_no_existen:
            print(f"   Rutas en lista que no existen: {omitidos_no_existen}")
        print(f"   Omitidos (ya procesados): {omitidos_ya_procesados}")
        return 0

    if not todos and not args.lista:
        print(f"⚠️ No hay archivos de video en: {carpeta}")
        print(f"   Extensiones: {', '.join(sorted(VIDEO_EXTENSIONS))}")
        return 0

    log_lines = []
    log_lines.append(f"Lote iniciado: {datetime.now().isoformat()}")
    log_lines.append(f"Carpeta/Lista: {args.lista or carpeta}")
    log_lines.append(f"Report dir: {report_dir}")
    log_lines.append(f"Videos en entrada: {len(todos)}")
    log_lines.append(f"Stems únicos: {len(stem_a_path)}")
    log_lines.append(f"Omitidos (ya procesados): {omitidos_ya_procesados}")
    if args.lista:
        log_lines.append(f"Omitidos (ruta no existe): {omitidos_no_existen}")
    else:
        log_lines.append(f"Omitidos (nombre duplicado en carpeta): {omitidos_duplicado_stem}")
    log_lines.append(f"Pendientes de procesar: {len(pendientes)}")
    log_lines.append("")

    procesados_ok = 0
    movidos_no_abren = 0
    movidos_error_proceso = 0

    registro_path = PROJECT_ROOT / "data" / "unified_database" / "links" / "videos_procesados_lote.json"
    errores_file = report_dir / "procesar_lote_errores.txt"
    python_exe = _python_executable()
    print(f"  Python:          {python_exe}", flush=True)
    with open(errores_file, "a", encoding="utf-8") as f:
        f.write(f"\n--- Ejecución {datetime.now().isoformat()} ---\n")

    total_pendientes = len(pendientes)
    print()
    print("=" * 60)
    print("INICIO PROCESAMIENTO LOTE")
    print("=" * 60)
    print(f"  Carpeta:        {carpeta}")
    print(f"  Videos a procesar: {total_pendientes}")
    print(f"  Log:            {report_dir / 'procesar_lote_log.txt'}")
    print(f"  Errores:        {errores_file}")
    print("=" * 60)
    print(flush=True)

    for idx, (stem, video_path) in enumerate(pendientes, start=1):
        log_lines.append(f"Procesando: {video_path.name} (stem={stem})")
        print(f"\n[{idx}/{total_pendientes}] Inicio: {video_path.name}", flush=True)
        # Ruta a usar para procesar: symlink o original
        ruta_proceso = video_path
        ruta_proyecto = ""

        if not args.no_symlinks:
            link_dest = dir_videos_entrenamiento / video_path.name
            if crear_symlink(video_path, link_dest):
                ruta_proceso = link_dest
                ruta_proyecto = str(link_dest)
            else:
                ruta_proyecto = str(video_path)
                log_lines.append("  Symlink no creado (fallback a ruta origen)")
                print("  (Symlink no creado, usando ruta origen)", flush=True)

        # Comprobar que el video abre
        if not video_abre(ruta_proceso):
            print(f"  ERROR: No se pudo abrir el video -> mover a {dir_no_procesados}", flush=True)
            log_lines.append("  No se pudo abrir el video -> mover a no_procesados")
            try:
                with open(errores_file, "a", encoding="utf-8") as f:
                    f.write(f"[{datetime.now().isoformat()}] Video (no abre): {video_path.name}\n")
            except Exception:
                pass
            mover_a_no_procesados(video_path, dir_no_procesados, log_lines)
            if not args.no_symlinks and ruta_proceso != video_path and ruta_proceso.exists():
                try:
                    ruta_proceso.unlink()
                except OSError:
                    pass
            movidos_no_abren += 1
            actualizar_registro(
                registro_path, stem, str(video_path), ruta_proyecto or str(video_path), False, datetime.now().isoformat()
            )
            log_lines.append("")
            continue

        # Procesar con contar_vehiculos_video (progreso en tiempo real; errores a archivo)
        if procesar_un_video(
            ruta_proceso, report_dir, model_path, script_contar,
            idx, total_pendientes, log_lines, errores_file,
            python_exe,
        ):
            procesados_ok += 1
            actualizar_registro(
                registro_path, stem, str(video_path), ruta_proyecto or str(video_path), True, datetime.now().isoformat()
            )
            log_lines.append("  OK")
            print(f"  OK: {video_path.name}", flush=True)
        else:
            print(f"  ERROR: Procesamiento falló -> mover a {dir_no_procesados}", flush=True)
            log_lines.append("  Error en procesamiento -> mover a no_procesados")
            mover_a_no_procesados(video_path, dir_no_procesados, log_lines)
            if not args.no_symlinks and ruta_proceso != video_path and ruta_proceso.exists():
                try:
                    ruta_proceso.unlink()
                except OSError:
                    pass
            movidos_error_proceso += 1
            actualizar_registro(
                registro_path, stem, str(video_path), ruta_proyecto or str(video_path), False, datetime.now().isoformat()
            )
        log_lines.append("")

    # Resumen
    log_lines.append("--- RESUMEN ---")
    log_lines.append(f"Procesados OK: {procesados_ok}")
    log_lines.append(f"Movidos (no abren): {movidos_no_abren}")
    log_lines.append(f"Movidos (error proceso): {movidos_error_proceso}")
    log_lines.append(f"Omitidos ya procesados: {omitidos_ya_procesados}")
    log_lines.append(f"Omitidos nombre duplicado: {omitidos_duplicado_stem}")
    log_lines.append(f"Fin: {datetime.now().isoformat()}")

    log_file = report_dir / "procesar_lote_log.txt"
    with open(log_file, "a", encoding="utf-8") as f:
        f.write("\n".join(log_lines) + "\n\n")

    # Actualizar indice unificado de videos al final del lote
    script_indice = PROJECT_ROOT / "scripts" / "actualizar_indice_videos.py"
    if script_indice.exists():
        try:
            py_exe = _python_executable()
            r = subprocess.run(
                [py_exe, str(script_indice)],
                cwd=str(PROJECT_ROOT),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=60,
            )
            if r.returncode == 0 and r.stdout:
                log_lines.append(f"Indice actualizado: {r.stdout.strip()}")
            elif r.returncode != 0:
                log_lines.append(f"Actualizar indice fallo: {r.stderr[:200] if r.stderr else ''}")
        except Exception as e:
            log_lines.append(f"Actualizar indice error: {e}")
        with open(log_file, "a", encoding="utf-8") as f:
            f.write("\n".join(log_lines[-3:]) + "\n")

    print()
    print("=" * 60)
    print("RESUMEN LOTE")
    print("=" * 60)
    print(f"  Procesados OK:            {procesados_ok}")
    print(f"  Movidos (no abren):       {movidos_no_abren}")
    print(f"  Movidos (error proceso):  {movidos_error_proceso}")
    print(f"  Omitidos (ya procesados): {omitidos_ya_procesados}")
    print(f"  Omitidos (nombre duplicado): {omitidos_duplicado_stem}")
    print(f"  Log:    {log_file}")
    print(f"  Errores: {errores_file}")
    print("=" * 60)

    return 0


if __name__ == "__main__":
    sys.exit(main())
