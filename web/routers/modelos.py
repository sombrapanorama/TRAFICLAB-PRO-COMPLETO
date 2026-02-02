"""
API: listar modelos YOLO y de comportamiento.
Escanea runs/*/weights/best.pt y data/unified_database/behavior_training/models/.
"""

import csv
import json
from pathlib import Path
from typing import Any

from fastapi import APIRouter

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
RUNS_DIR = PROJECT_ROOT / "runs"
BEHAVIOR_MODELS_DIR = PROJECT_ROOT / "data" / "unified_database" / "behavior_training" / "models"
BEHAVIOR_STATS_DIR = PROJECT_ROOT / "data" / "unified_database" / "behavior_training" / "stats"

router = APIRouter()


def _list_yolo_models() -> list[dict[str, Any]]:
    """Lista best.pt en runs/*/weights/ y lee results.csv si existe."""
    if not RUNS_DIR.exists():
        return []
    models = []
    seen = set()
    for best_pt in RUNS_DIR.glob("*/weights/best.pt"):
        try:
            rel = best_pt.resolve().relative_to(PROJECT_ROOT.resolve())
        except ValueError:
            continue
        exp_dir = best_pt.parent.parent
        name = exp_dir.name
        if name in seen:
            continue
        seen.add(name)
        mtime = best_pt.stat().st_mtime if best_pt.exists() else None
        row = {
            "tipo": "yolo",
            "nombre": name,
            "ruta": str(best_pt.relative_to(PROJECT_ROOT)),
            "ruta_absoluta": str(best_pt),
            "modificado": mtime,
        }
        csv_path = exp_dir / "results.csv"
        if csv_path.exists():
            try:
                with open(csv_path, newline="", encoding="utf-8") as f:
                    reader = csv.DictReader(f)
                    rows = list(reader)
                    if rows:
                        last = rows[-1]
                        row["map50"] = last.get("metrics/mAP50(B)", last.get("mAP50", ""))
                        row["epochs"] = last.get("epoch", last.get("epochs", ""))
            except Exception:
                pass
        models.append(row)
    models.sort(key=lambda x: (x.get("modificado") or 0), reverse=True)
    return models


def _list_behavior_models() -> list[dict[str, Any]]:
    """Lista versiones en behavior_training/models/ y lee stats si existe."""
    if not BEHAVIOR_MODELS_DIR.exists():
        return []
    versions = []
    for d in BEHAVIOR_MODELS_DIR.iterdir():
        if not d.is_dir():
            continue
        if not list(d.glob("behavior_model_*.joblib")):
            continue
        v = d.name
        row = {"tipo": "comportamiento", "version": v, "ruta": str(d.relative_to(PROJECT_ROOT))}
        stats_file = BEHAVIOR_STATS_DIR / f"behavior_statistics_{v}.json"
        if stats_file.exists():
            try:
                with open(stats_file, encoding="utf-8") as f:
                    stats = json.load(f)
                row["test_f1"] = stats.get("test_metrics", {}).get("f1")
                row["test_accuracy"] = stats.get("test_metrics", {}).get("accuracy")
                row["n_features"] = stats.get("n_features")
                row["n_classes"] = stats.get("n_classes")
            except Exception:
                pass
        versions.append(row)
    versions.sort(key=lambda x: x["version"], reverse=True)
    return versions


@router.get("/modelos")
def get_modelos() -> dict[str, Any]:
    """Lista modelos YOLO (runs/*/weights/best.pt) y de comportamiento (behavior_training/models/)."""
    yolo = _list_yolo_models()
    behavior = _list_behavior_models()
    return {"yolo": yolo, "comportamiento": behavior}
