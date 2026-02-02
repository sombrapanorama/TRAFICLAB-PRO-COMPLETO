#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Post-producción: unir trayectorias rotas y recalcular conteo
============================================================
Lee un PKL con trayectorias, aplica TrajectoryStitcher y guarda
un JSON con el conteo corregido (menos IDs = mismo objeto unido).
"""

import argparse
import json
import pickle
import sys
from collections import defaultdict
from pathlib import Path
from datetime import datetime

if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def main():
    parser = argparse.ArgumentParser(description="Post-producción: unir trayectorias y recalcular conteo")
    parser.add_argument("pkl", help="Ruta al archivo .pkl con trayectorias (ej. de exportar_resultados_pkl)")
    parser.add_argument("-o", "--output", default=None, help="JSON de salida (default: mismo nombre con _stitched.json)")
    parser.add_argument("--max-gap", type=int, default=30, help="Máximo gap en frames para unir (default: 30)")
    parser.add_argument("--distance", type=float, default=100.0, help="Distancia máx. en px para unir (default: 100)")
    args = parser.parse_args()

    pkl_path = Path(args.pkl)
    if not pkl_path.is_absolute():
        pkl_path = PROJECT_ROOT / pkl_path
    if not pkl_path.exists():
        print(f"❌ No encontrado: {pkl_path}")
        return 1

    print("Cargando PKL...")
    with open(pkl_path, "rb") as f:
        data = pickle.load(f)

    trayectorias_raw = data.get("trayectorias", {})
    track_info_raw = data.get("track_info", {})
    if not trayectorias_raw:
        print("❌ El PKL no tiene 'trayectorias'")
        return 1

    # Convertir al formato del stitcher: track_id -> [(x, y, frame), ...]
    trajectories = {}
    for tid, points in trayectorias_raw.items():
        if isinstance(points[0], dict):
            trajectories[tid] = [(float(p["x"]), float(p["y"]), int(p.get("frame", 0))) for p in points]
        else:
            trajectories[tid] = [(float(p[0]), float(p[1]), int(p[2])) for p in points]

    track_info = {}
    for tid, info in track_info_raw.items():
        track_info[tid] = {
            "class_id": info.get("class_id", -1),
            "class_name": info.get("class_name", f"clase_{info.get('class_id', -1)}"),
        }

    n_antes = len(trajectories)
    print(f"Tracks antes del stitching: {n_antes}")

    from core.trajectory_stitcher import TrajectoryStitcher

    stitcher = TrajectoryStitcher(max_gap_frames=args.max_gap, distance_threshold=args.distance)
    stitched_trajectories, stitched_track_info = stitcher.stitch_trajectories(trajectories, track_info)
    n_despues = len(stitched_trajectories)
    print(f"Tracks después del stitching: {n_despues}")

    # Conteo por clase
    unique_by_class = defaultdict(set)
    for tid in stitched_trajectories.keys():
        cid = stitched_track_info.get(tid, {}).get("class_id", -1)
        unique_by_class[cid].add(tid)
    class_names = {tid: stitched_track_info.get(tid, {}).get("class_name", f"clase_{cid}")
                   for cid in unique_by_class for tid in unique_by_class[cid]}
    por_tipo = {}
    for cid in sorted(unique_by_class.keys()):
        name = next((class_names[tid] for tid in unique_by_class[cid]), f"clase_{cid}")
        por_tipo[name] = len(unique_by_class[cid])
    total = sum(por_tipo.values())

    resultado = {
        "origen_pkl": str(pkl_path),
        "fecha_postproduccion": datetime.now().isoformat(),
        "tracks_antes": n_antes,
        "tracks_despues": n_despues,
        "total_vehiculos": total,
        "por_tipo": por_tipo,
        "max_gap_frames": args.max_gap,
        "distance_threshold": args.distance,
    }

    out_path = Path(args.output) if args.output else pkl_path.with_suffix(".stitched.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(resultado, f, indent=2, ensure_ascii=False)
    print(f"💾 Guardado: {out_path}")
    print(f"   Total vehículos (corregido): {total}")
    for name, count in por_tipo.items():
        print(f"   {name}: {count}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
