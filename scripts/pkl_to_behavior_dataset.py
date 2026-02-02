#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generar dataset de comportamiento (Parquet) desde un PKL de trayectorias
=======================================================================
Lee un PKL exportado por contar_vehiculos_video.py --export-pkl y genera
behavior_samples.parquet en data/unified_database/behavior_training/datasets/
sin necesidad de reprocesar el video.
"""

import pickle
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def main():
    if len(sys.argv) < 2:
        pkl_default = PROJECT_ROOT / "data" / "resultados_conteo" / "GX010326_trayectorias.pkl"
        print("Uso: python scripts/pkl_to_behavior_dataset.py <ruta.pkl>")
        print(f"Ejemplo: python scripts/pkl_to_behavior_dataset.py \"{pkl_default}\"")
        return 1

    pkl_path = Path(sys.argv[1])
    if not pkl_path.is_absolute():
        pkl_path = PROJECT_ROOT / pkl_path
    if not pkl_path.exists():
        print(f"Error: No encontrado: {pkl_path}")
        return 1

    print(f"Cargando PKL: {pkl_path}")
    with open(pkl_path, "rb") as f:
        data = pickle.load(f)

    trayectorias = data.get("trayectorias", {})
    track_info = data.get("track_info", {})
    fps = float(data.get("fps", 30.0))
    video_path = data.get("video_path", "")
    video_id = Path(video_path).stem if video_path else pkl_path.stem.replace("_trayectorias", "")

    if not trayectorias:
        print("Error: El PKL no contiene 'trayectorias'.")
        return 1

    # Construir trajectories con class_id en cada punto (requerido por BehaviorLearner)
    trajectories = {}
    for tid, points in trayectorias.items():
        info = track_info.get(tid, {})
        class_id = info.get("class_id", -1)
        trajectories[tid] = [{**p, "class_id": class_id} for p in points]

    print(f"   Trayectorias: {len(trajectories)}, FPS: {fps}, video_id: {video_id}")

    from core.behavior_learner import BehaviorLearner

    learner = BehaviorLearner(project_root=PROJECT_ROOT)
    learner.fps = fps
    samples = learner.collect_reliable_trajectories(trajectories, video_id=video_id)

    if not samples:
        print("No se generaron muestras (trayectorias cortas o sin ventanas validas).")
        return 0

    learner.add_samples_to_database(samples)
    parquet_path = learner.db_manager.datasets_dir / "behavior_samples.parquet"
    print(f"Dataset de comportamiento: {len(samples)} muestras en {parquet_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
