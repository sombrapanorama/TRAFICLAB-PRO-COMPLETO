#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Ejecutar fases del pipeline de entrenamiento (1-5)
==================================================
Ejecuta en secuencia: actualizar indice -> auditar -> estado -> (opcional) entrenar modelo de comportamiento -> (opcional) validación Factor K.

Fase 5: comparar conteos con aforos manuales (Factor K). Requiere aforos en data/validation y videos en data/validation/videos_validacion.json.

Uso:
    python scripts/ejecutar_fases_entrenamiento.py
    python scripts/ejecutar_fases_entrenamiento.py --fases 1,2,3,4,5
    python scripts/ejecutar_fases_entrenamiento.py --fases 1,2,3,4,5 --usar-conteos-existentes  # Fase 5 usa conteos ya guardados
    python scripts/ejecutar_fases_entrenamiento.py --fases 1,2,3 --sin-entrenamiento
    python scripts/ejecutar_fases_entrenamiento.py --log
"""

import argparse
import subprocess
import sys
from datetime import datetime
from pathlib import Path

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _python_executable() -> str:
    """Usa el Python del venv del proyecto si existe; si no, sys.executable."""
    if sys.platform == "win32":
        venv_py = PROJECT_ROOT / "venv" / "Scripts" / "python.exe"
    else:
        venv_py = PROJECT_ROOT / "venv" / "bin" / "python"
    if venv_py.exists():
        return str(venv_py)
    return sys.executable


def run_script(script_name: str, args: list[str] | None = None, cwd: Path | None = None) -> int:
    """Ejecuta un script de scripts/ con el venv. Retorna exit code."""
    script_path = PROJECT_ROOT / "scripts" / script_name
    if not script_path.exists():
        print(f"  [ERROR] No encontrado: {script_path}")
        return 1
    py = _python_executable()
    cmd = [py, str(script_path)] + (args or [])
    r = subprocess.run(cmd, cwd=str(cwd or PROJECT_ROOT))
    return r.returncode


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Ejecutar fases del pipeline de entrenamiento (1-4). Fase 5 (aforos) se ejecuta aparte."
    )
    parser.add_argument(
        "--fases",
        type=str,
        default="1,2,3,4",
        help="Fases a ejecutar separadas por coma (default: 1,2,3,4). Ej: 1,2,3,4 o 1,2,3,4,5",
    )
    parser.add_argument(
        "--usar-conteos-existentes",
        action="store_true",
        help="Para Fase 5: usar conteos ya guardados en data/resultados_conteo (no ejecutar modelo)",
    )
    parser.add_argument(
        "--entrenamiento",
        type=str,
        choices=["rf", "lstm"],
        default="rf",
        help="Para Fase 4: 'rf' = train_behavior_model.py, 'lstm' = train_behavior_lstm.py (default: rf)",
    )
    parser.add_argument(
        "--sin-entrenamiento",
        action="store_true",
        help="No ejecutar Fase 4 (entrenamiento); solo 1,2,3 segun --fases",
    )
    parser.add_argument(
        "--log",
        action="store_true",
        help="Escribir log en data/unified_database/ejecutar_fases_YYYYMMDD_HHMMSS.log",
    )
    args = parser.parse_args()

    try:
        fases_set = {int(x.strip()) for x in args.fases.split(",") if x.strip()}
    except ValueError:
        print("--fases debe ser numeros separados por coma (ej: 1,2,3,4)")
        return 1

    log_lines = []
    log_lines.append(f"Ejecutar fases: {datetime.now().isoformat()}")
    log_lines.append(f"Fases solicitadas: {sorted(fases_set)}")
    log_lines.append("")

    py = _python_executable()
    print(f"Python: {py}")
    print(f"Fases: {sorted(fases_set)}")
    print()

    failed = False

    # Fase 1
    if 1 in fases_set:
        print("=" * 50)
        print("Fase 1: Actualizar indice")
        print("=" * 50)
        log_lines.append("Fase 1: actualizar_indice_videos.py")
        code = run_script("actualizar_indice_videos.py")
        log_lines.append(f"  Exit code: {code}")
        if code != 0:
            failed = True
            log_lines.append("  FALLO")
        print()

    # Fase 2
    if 2 in fases_set:
        print("=" * 50)
        print("Fase 2: Auditar datos")
        print("=" * 50)
        log_lines.append("Fase 2: auditar_datos_entrenamiento.py")
        code = run_script("auditar_datos_entrenamiento.py")
        log_lines.append(f"  Exit code: {code}")
        if code != 0:
            failed = True
            log_lines.append("  FALLO")
        print()

    # Fase 3
    if 3 in fases_set:
        print("=" * 50)
        print("Fase 3: Estado del sistema")
        print("=" * 50)
        log_lines.append("Fase 3: estado_sistema_entrenamiento.py --json")
        code = run_script("estado_sistema_entrenamiento.py", ["--json"])
        log_lines.append(f"  Exit code: {code}")
        if code != 0:
            failed = True
            log_lines.append("  FALLO")
        print()

    # Fase 4
    if 4 in fases_set and not args.sin_entrenamiento:
        print("=" * 50)
        print("Fase 4: Entrenar modelo de comportamiento")
        print("=" * 50)
        if args.entrenamiento == "lstm":
            log_lines.append("Fase 4: train_behavior_lstm.py")
            code = run_script("train_behavior_lstm.py")
        else:
            log_lines.append("Fase 4: train_behavior_model.py")
            code = run_script("train_behavior_model.py")
        log_lines.append(f"  Exit code: {code}")
        if code != 0:
            failed = True
            log_lines.append("  FALLO")
        print()
    elif 4 in fases_set and args.sin_entrenamiento:
        log_lines.append("Fase 4: omitida (--sin-entrenamiento)")

    # Fase 5: Aforos y validación Factor K (comparar conteos con aforos manuales)
    if 5 in fases_set:
        print("=" * 50)
        print("Fase 5: Aforos y validación Factor K")
        print("=" * 50)
        log_lines.append("Fase 5: actualizar_indice_videos.py + auditar + validar_modelo_factor_k.py")
        code = run_script("actualizar_indice_videos.py")
        log_lines.append(f"  Fase 5 paso 1 (indice): {code}")
        if code != 0:
            failed = True
            log_lines.append("  FALLO")
        else:
            code = run_script("auditar_datos_entrenamiento.py")
            log_lines.append(f"  Fase 5 paso 2 (auditar): {code}")
            if code != 0:
                failed = True
                log_lines.append("  FALLO")
            else:
                f5_args = ["--usar-conteos-existentes"] if getattr(args, "usar_conteos_existentes", False) else []
                code = run_script("validar_modelo_factor_k.py", f5_args)
                log_lines.append(f"  Fase 5 paso 3 (validar_modelo_factor_k): {code}")
                if code != 0:
                    failed = True
                    log_lines.append("  FALLO")
        print()

    log_lines.append("")
    log_lines.append(f"Fin: {datetime.now().isoformat()}")
    log_lines.append(f"Resultado: {'FALLO' if failed else 'OK'}")

    if args.log:
        log_dir = PROJECT_ROOT / "data" / "unified_database"
        log_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_file = log_dir / f"ejecutar_fases_{stamp}.log"
        log_file.write_text("\n".join(log_lines), encoding="utf-8")
        print(f"Log guardado: {log_file}")

    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
