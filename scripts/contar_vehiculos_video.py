#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Contar vehículos en un video
============================
Procesa el video con el modelo YOLO + ByteTrack y muestra cuántos vehículos
(por clase) pasaron. Todo controlado: progreso en archivo + resultado en JSON.
"""

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from PyQt6.QtCore import QCoreApplication
from PyQt6.QtWidgets import QApplication
from core.gates_counter import GatesCounter


def _config_use_stitching():
    """Lee tracking.enable_stitching desde trafficlab_config.json (default True)."""
    try:
        from utils.config_manager import get_config_manager
        config = get_config_manager()
        return config.get("tracking.enable_stitching", True)
    except Exception:
        return True


def encontrar_best_pt():
    """Busca el best.pt más reciente en runs/."""
    runs = PROJECT_ROOT / "runs"
    if not runs.exists():
        return None
    best_files = list(runs.rglob("weights/best.pt"))
    if not best_files:
        return None
    best_files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return best_files[0]


def main():
    parser = argparse.ArgumentParser(description="Contar vehículos en un video (tracking único)")
    parser.add_argument("--video", "-v", required=True, help="Ruta al video (ej: 'Video para prueba/GX010326.MP4')")
    parser.add_argument("--modelo", "-m", default=None, help="Ruta al modelo .pt (default: best.pt más reciente)")
    parser.add_argument("--conf", type=float, default=0.25, help="Umbral de confianza (default: 0.25)")
    parser.add_argument("--output", "-o", default="auto", help="Guardar resultado: 'auto' (default), ruta, o 'no'")
    parser.add_argument("--report-dir", default=None, help="Carpeta para progreso y resultado (default: data/resultados_conteo)")
    parser.add_argument("--fallback-ids", action="store_true", help="Usar IDs de respaldo para detecciones sin track (puede inflar Ciclista)")
    parser.add_argument("--no-stitching", action="store_true", help="No unir trayectorias rotas (conteo sin post-producción)")
    parser.add_argument("--export-pkl", action="store_true", help="Guardar trayectorias en PKL para visualizar después (scripts/visualizar_trayectorias.py)")
    parser.add_argument("--behavior-learning", action="store_true",
                        help="Activar aprendizaje de trayectorias/comportamiento (guarda patrones en data/behavior_patterns.json)")
    parser.add_argument("--export-behavior-dataset", action="store_true",
                        help="Extraer ventanas de trayectorias + features y guardar en data/unified_database/behavior_training/datasets/behavior_samples.parquet")
    parser.add_argument("--headless", action="store_true",
                        help="Modo sin GUI (QCoreApplication). Para servidor web o entorno sin display.")
    args = parser.parse_args()

    video_path = Path(args.video)
    if not video_path.is_absolute():
        video_path = PROJECT_ROOT / video_path
    if not video_path.exists():
        print(f"❌ Video no encontrado: {video_path}")
        return 1

    model_path = Path(args.modelo) if args.modelo else encontrar_best_pt()
    if not model_path or not model_path.exists():
        print("❌ No se encontró modelo. Usa --modelo ruta/a/best.pt")
        return 1

    report_dir = Path(args.report_dir) if args.report_dir else PROJECT_ROOT / "data" / "resultados_conteo"
    report_dir.mkdir(parents=True, exist_ok=True)
    progress_file = report_dir / f"progreso_{video_path.stem}.txt"

    print("=" * 70)
    print("CONTEO DE VEHÍCULOS EN VIDEO (controlado + reporte)")
    print("=" * 70)
    print(f"📹 Video:      {video_path}")
    print(f"🤖 Modelo:     {model_path.name}")
    print(f"🎚️  Conf:      {args.conf}")
    print(f"📁 Reporte:    {report_dir}")
    print(f"📄 Progreso:   {progress_file}")
    print()
    print("   Archivo de progreso: se actualiza cada ~1%.")
    print("   Terminal: líneas cada 500 frames (ej. 15.5% — 17500/109623 frames).")
    print()
    print("🔄 Procesando (GPU al máximo, ByteTrack)...")
    print()

    if getattr(args, "headless", False):
        app = QCoreApplication(sys.argv)
    else:
        app = QApplication(sys.argv)

    last_pct_logged = [-1]

    def write_progress(frame_idx, total_frames, msg):
        try:
            pct = (frame_idx / total_frames * 100) if total_frames and total_frames > 0 else 0
            # Escribir a archivo solo cada ~1% para no frenar con I/O
            if int(pct) > last_pct_logged[0] or frame_idx >= max(1, (total_frames or 1) - 1):
                last_pct_logged[0] = int(pct)
                line = f"{datetime.now().isoformat()} | {frame_idx}/{total_frames} | {pct:.1f}% | {msg}\n"
                with open(progress_file, "a", encoding="utf-8") as f:
                    f.write(line)
            if frame_idx % 500 == 0 or frame_idx >= max(1, (total_frames or 1) - 1):
                print(f"   {pct:.1f}% — {frame_idx}/{total_frames} frames", flush=True)
        except Exception:
            pass

    # Iniciar archivo de progreso (se actualiza cada ~1%; terminal cada 500 frames)
    with open(progress_file, "w", encoding="utf-8") as f:
        f.write(f"Inicio: {datetime.now().isoformat()}\nVideo: {video_path}\nModelo: {model_path}\n")
        f.write("Progreso: este archivo se actualiza cada ~1%. Al terminar verás resumen y comando para visualizar.\n\n")

    behavior_patterns_path = str(PROJECT_ROOT / "data" / "behavior_patterns.json") if getattr(args, "behavior_learning", False) else None
    # --no-stitching fuerza False; si no, se usa tracking.enable_stitching de config (default True)
    use_stitching = not args.no_stitching and _config_use_stitching()
    counter = GatesCounter(
        str(video_path),
        str(model_path),
        lines_config=[],
        confidence_threshold=args.conf,
        imgsz=640,
        half=True,
        enable_behavior_learning=getattr(args, "behavior_learning", False),
        behavior_patterns_path=behavior_patterns_path,
        use_fallback_ids=args.fallback_ids,  # False = solo tracks estables (Ciclista más realista)
        use_stitching=use_stitching,  # Config o --no-stitching
    )

    result_counts = {}
    result_duration = 0.0
    result_track_events = []
    result_model_classes = {}
    error_msg = [None]

    def on_finished(obj_counts, line_counts, duration, entrance_counts, exit_counts, track_events, model_classes):
        nonlocal result_counts, result_duration, result_track_events, result_model_classes
        result_counts = obj_counts
        result_duration = duration
        result_track_events = track_events
        result_model_classes = model_classes

    def on_error(msg):
        error_msg[0] = msg

    counter.progress_updated.connect(write_progress)
    counter.counting_finished.connect(on_finished)
    counter.error_occurred.connect(on_error)

    try:
        counter.start()
        # Esperar procesando eventos para ver progreso en tiempo real y recibir resultados
        while counter.isRunning():
            app.processEvents()
            time.sleep(0.2)
        for _ in range(50):
            app.processEvents()
            if result_counts or error_msg[0]:
                break
            time.sleep(0.1)
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        with open(progress_file, "a", encoding="utf-8") as f:
            f.write(f"ERROR: {e}\n")
        return 1

    if error_msg[0]:
        print(f"❌ {error_msg[0]}")
        with open(progress_file, "a", encoding="utf-8") as f:
            f.write(f"ERROR: {error_msg[0]}\n")
        return 1

    object_counts = result_counts
    video_duration = result_duration
    track_events = result_track_events
    model_classes = result_model_classes

    total = sum(object_counts.values())
    por_tipo = {
        (model_classes or {}).get(cid, f"clase_{cid}"): object_counts[cid]
        for cid in sorted(object_counts.keys())
    }

    print()
    print("=" * 70)
    print("RESULTADOS")
    print("=" * 70)
    print(f"⏱️  Duración: {video_duration:.2f} s ({video_duration/60:.2f} min)")
    print(f"🚗 Total vehículos (tracks únicos): {total}")
    print()
    print("Por tipo:")
    for name, count in por_tipo.items():
        print(f"   {name}: {count}")
    print("=" * 70)

    with open(progress_file, "a", encoding="utf-8") as f:
        f.write(f"\nFin: {datetime.now().isoformat()}\n")
        f.write(f"Duración: {video_duration:.2f} s ({video_duration/60:.2f} min)\n")
        f.write(f"Total vehículos: {total}\n")
        f.write("Por tipo:\n")
        for name, count in por_tipo.items():
            f.write(f"   {name}: {count}\n")

    if getattr(args, "export_pkl", False):
        pkl_path = report_dir / f"{video_path.stem}_trayectorias.pkl"
        try:
            counter.exportar_resultados_pkl(str(video_path), str(pkl_path))
            print(f"💾 Trayectorias guardadas en PKL: {pkl_path}")
            viz_cmd = f'python scripts/visualizar_trayectorias.py "{pkl_path}"'
            print(f"   Visualizar: {viz_cmd}")
            with open(progress_file, "a", encoding="utf-8") as f:
                f.write(f"\nPKL: {pkl_path}\n")
                f.write(f"Visualizar: {viz_cmd}\n")
        except Exception as e:
            print(f"⚠️ No se pudo exportar PKL: {e}")

    if getattr(args, "export_behavior_dataset", False):
        try:
            import cv2
            from core.behavior_learner import BehaviorLearner
            cap = cv2.VideoCapture(str(video_path))
            fps = float(cap.get(cv2.CAP_PROP_FPS)) if cap.isOpened() else 30.0
            cap.release()
            trajectories = {}
            for tid, hist in counter.track_history.items():
                cid = counter.track_info_final.get(tid, {}).get("class_id", -1)
                trajectories[tid] = [{**p, "class_id": cid} for p in hist]
            learner = BehaviorLearner(project_root=PROJECT_ROOT)
            learner.fps = fps
            samples = learner.collect_reliable_trajectories(trajectories, video_id=video_path.stem)
            if samples:
                learner.add_samples_to_database(samples)
                parquet_path = learner.db_manager.datasets_dir / "behavior_samples.parquet"
                print(f"💾 Dataset de comportamiento: {len(samples)} muestras guardadas en {parquet_path}")
                with open(progress_file, "a", encoding="utf-8") as f:
                    f.write(f"\nComportamiento: {len(samples)} muestras en {parquet_path}\n")
            else:
                print("⚠️ No se generaron muestras de comportamiento (trayectorias cortas o sin ventanas válidas)")
        except Exception as e:
            print(f"⚠️ No se pudo exportar dataset de comportamiento: {e}")
            import traceback
            traceback.print_exc()

    if args.output and args.output.lower() != "no":
        resultado = {
            "video": str(video_path),
            "modelo": str(model_path),
            "fecha": datetime.now().isoformat(),
            "duracion_seg": round(video_duration, 2),
            "total_vehiculos": total,
            "por_tipo": por_tipo,
            "eventos_tracking": len(track_events),
        }
        if args.output == "auto" or args.output == "":
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            out_path = report_dir / f"{video_path.stem}_resultado_{ts}.json"
        else:
            out_path = Path(args.output)
            out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(resultado, f, indent=2, ensure_ascii=False)
        print(f"💾 Resultado guardado: {out_path}")
        print(f"📄 Progreso: {progress_file}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
