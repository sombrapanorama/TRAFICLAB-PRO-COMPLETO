#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Procesar video con best.pt o modelo base
========================================

Ejecuta inferencia YOLO sobre un video y guarda el video anotado en runs/detect/predict/.
Si no hay best.pt entrenado, usa modelo base (yolo11n.pt o el de config) para poder probar.

Uso:
    # Probar con video (usa best.pt si existe, si no modelo base):
    python scripts/procesar_video_con_best.py --video ruta/al/video.mp4

    # Forzar solo best.pt (falla si no existe):
    python scripts/procesar_video_con_best.py --video video.mp4 --solo-best

    # Usar un modelo concreto:
    python scripts/procesar_video_con_best.py --video video.mp4 --modelo runs/experimento/weights/best.pt
"""

import sys
import argparse
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def encontrar_best_pt():
    """Busca el best.pt más reciente en runs/."""
    runs_dir = PROJECT_ROOT / "runs"
    if not runs_dir.exists():
        return None
    best_models = list(runs_dir.glob("*/weights/best.pt"))
    if not best_models:
        return None
    return max(best_models, key=lambda p: p.stat().st_mtime)


def encontrar_modelo_base():
    """Si no hay best.pt, usa modelo base para poder probar con video."""
    # 1) Config default
    try:
        from utils.config_manager import get_config_manager
        config = get_config_manager()
        default = config.get("model_management.default_model", "")
        if default:
            p = Path(default)
            if p.exists():
                return str(p)
    except Exception:
        pass
    # 2) models/*.pt
    models_dir = PROJECT_ROOT / "models"
    if models_dir.exists():
        pts = list(models_dir.glob("*.pt"))
        if pts:
            return str(max(pts, key=lambda x: x.stat().st_mtime))
    # 3) Ultralytics base (yolo11n.pt se descarga solo)
    return "yolo11n.pt"


def main():
    parser = argparse.ArgumentParser(description="Procesar video con best.pt o modelo base")
    parser.add_argument("--video", type=str, required=True, help="Ruta al video")
    parser.add_argument("--modelo", type=str, default=None, help="Ruta al modelo (default: best.pt o modelo base)")
    parser.add_argument("--device", type=int, default=0, help="Dispositivo GPU (0) o CPU (-1)")
    parser.add_argument("--solo-best", action="store_true", help="Usar solo best.pt; fallar si no existe")
    args = parser.parse_args()

    video_path = Path(args.video)
    if not video_path.exists():
        print(f"Error: Video no encontrado: {video_path}")
        return 1

    if args.modelo:
        model_path = Path(args.modelo)
        if not model_path.exists():
            print(f"Error: Modelo no encontrado: {model_path}")
            return 1
        model_path = str(model_path)
        using_base = False
    else:
        best = encontrar_best_pt()
        if best and best.exists():
            model_path = str(best)
            using_base = False
        elif args.solo_best:
            print("Error: No se encontró best.pt. Entrena primero: python scripts/entrenar_con_coco.py")
            return 1
        else:
            model_path = encontrar_modelo_base()
            using_base = True

    if using_base:
        print("(No hay best.pt; usando modelo base para probar)")
    print(f"Modelo: {model_path}")
    print(f"Video:  {video_path}")
    print("Ejecutando inferencia (GPU)...")
    print()

    from ultralytics import YOLO
    model = YOLO(model_path)
    results = model.predict(
        source=str(video_path),
        save=True,
        device=args.device,
        verbose=True,
    )
    print()
    print("Video anotado guardado en: runs/detect/predict/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
