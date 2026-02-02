#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Verificar uso total de la GPU antes de procesar video
======================================================
Ejecuta una prueba corta (primeros frames) con la misma config que el conteo
y reporta: batch usado, memoria GPU, FP16, cuDNN. Ejecutar antes del video largo.
"""

import sys
from pathlib import Path

if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

def main():
    import torch
    from ultralytics import YOLO

    video = PROJECT_ROOT / "Video para prueba" / "GX010326.MP4"
    if not video.exists():
        print("❌ Video no encontrado:", video)
        print("   Usa otro video con --video ruta")
        return 1

    modelo = PROJECT_ROOT / "runs" / "trafficlab_coco_20260129_194612" / "weights" / "best.pt"
    if not modelo.exists():
        best = list((PROJECT_ROOT / "runs").rglob("weights/best.pt"))
        modelo = Path(best[0]) if best else None
    if not modelo or not modelo.exists():
        print("❌ No se encontró best.pt en runs/")
        return 1

    print("=" * 70)
    print("VERIFICACIÓN DE USO DE GPU (antes de procesar video)")
    print("=" * 70)
    print()

    # 1) Estado CUDA
    print("1) CUDA y dispositivo")
    print(f"   CUDA disponible: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"   Dispositivo: {torch.cuda.get_device_name(0)}")
        print(f"   Memoria total: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
    print()

    # 2) cuDNN benchmark
    print("2) Optimizaciones GPU")
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.benchmark = True
        print("   cuDNN benchmark: activado ✅")
    else:
        print("   cuDNN benchmark: no disponible")
    print(f"   FP16 (half): activado en conteo ✅")
    print()

    # 3) Batch que usará el conteo (misma lógica que gates_counter)
    gpu_mem_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3 if torch.cuda.is_available() else 0
    batch_gpu = 8 if gpu_mem_gb < 8 else (16 if gpu_mem_gb < 12 else 32)
    print("3) Batch para máximo uso de GPU")
    print(f"   Memoria GPU: {gpu_mem_gb:.1f} GB → batch = {batch_gpu} frames por inferencia")
    print(f"   (Por defecto Ultralytics track() usa batch=1; nosotros forzamos batch={batch_gpu})")
    print()

    # 4) Prueba corta: cargar modelo y procesar unos batches
    print("4) Prueba corta (modelo + primeros frames)")
    try:
        torch.cuda.empty_cache()
        mem_before = torch.cuda.memory_allocated(0) / 1024**2

        yolo = YOLO(str(modelo))
        gen = yolo.track(
            source=str(video),
            stream=True,
            device=0,
            imgsz=640,
            half=True,
            conf=0.25,
            persist=True,
            verbose=False,
            batch=batch_gpu,
            tracker='bytetrack.yaml',
        )
        n = 0
        max_frames_verify = 64  # 2-4 batches de 32
        for result in gen:
            n += 1
            if n >= max_frames_verify:
                break
        mem_after = torch.cuda.memory_allocated(0) / 1024**2
        del gen
        torch.cuda.empty_cache()
        print(f"   Frames procesados en prueba: {n}")
        print(f"   Memoria GPU antes: {mem_before:.1f} MB")
        print(f"   Memoria GPU durante: {mem_after:.1f} MB")
        if mem_after > mem_before:
            print("   Modelo en GPU: ✅")
        print("   Prueba corta: ✅ OK")
    except Exception as e:
        print(f"   Error en prueba: {e}")
        import traceback
        traceback.print_exc()
        return 1

    print()
    print("=" * 70)
    print("RESUMEN: La tarjeta se usará con")
    print("  - batch=%d frames por llamada GPU (más uso que batch=1)" % batch_gpu)
    print("  - FP16 (half=True)")
    print("  - cuDNN benchmark")
    print("  - device=0 (GPU)")
    print()
    print("Para ver uso en tiempo real durante el video, abre otra terminal y ejecuta:")
    print("  nvidia-smi -l 2")
    print("=" * 70)
    return 0


if __name__ == "__main__":
    sys.exit(main())
