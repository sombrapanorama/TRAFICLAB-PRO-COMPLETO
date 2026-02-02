#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Descarga las etiquetas Detection 2020 de BDD100K y las coloca en bdd100k_kaggle/labels/det_20/
Fuentes: ZIP oficial (si está disponible), Hugging Face (alternativa), o ZIP manual en Descargas.
"""

import json
import os
import sys
import zipfile
from pathlib import Path
from typing import Optional

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Cargar .env para HF_TOKEN (evita error 429 por rate limit)
_env_file = PROJECT_ROOT / ".env"
if _env_file.exists():
    try:
        from dotenv import load_dotenv
        load_dotenv(_env_file)
    except ImportError:
        pass
DET20_ZIP_URLS = [
    "https://dl.cv.ethz.ch/bdd100k/data/bdd100k_det_20_labels_trainval.zip",
    "https://dl.cv.ethz.ch/bdd100k_det_20_labels_trainval.zip",
]
DEST_DIR = PROJECT_ROOT / "data" / "external_datasets" / "downloads" / "bdd100k_kaggle" / "labels" / "det_20"
DEBUG_LOG = PROJECT_ROOT / ".cursor" / "debug.log"


def _log(hypothesis_id: str, message: str, data: dict):
    try:
        payload = {"sessionId": "debug-session", "hypothesisId": hypothesis_id, "location": "descargar_bdd100k_det20_labels.py", "message": message, "data": data, "timestamp": __import__("time").time_ns() // 1_000_000}
        DEBUG_LOG.parent.mkdir(parents=True, exist_ok=True)
        with open(DEBUG_LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")
    except Exception:
        pass


# Categorías BDD100K Detection (category_id 1-10, ver doc.bdd100k.com)
BDD_CATEGORY_NAMES = [
    "", "pedestrian", "rider", "car", "truck", "bus", "train",
    "motorcycle", "bicycle", "traffic light", "traffic sign",
]


def _get_hf_token() -> Optional[str]:
    """Token de Hugging Face desde .env o variable de entorno (evita 429)."""
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not token and (PROJECT_ROOT / ".env").exists():
        try:
            with open(PROJECT_ROOT / ".env", "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line.startswith("HF_TOKEN="):
                        token = line.split("=", 1)[1].strip().strip('"\'')
                        break
                    if line.startswith("HUGGING_FACE_HUB_TOKEN="):
                        token = line.split("=", 1)[1].strip().strip('"\'')
                        break
        except Exception:
            pass
    return token if token else None


def _try_huggingface_fallback() -> bool:
    """Intenta obtener etiquetas desde Hugging Face (dgural/bdd100k)."""
    try:
        from datasets import load_dataset
    except ImportError:
        _log("H3", "Hugging Face fallback skipped", {"reason": "datasets not installed"})
        print("  (Instala con: pip install datasets)")
        return False
    token = _get_hf_token()
    if token:
        print("  Usando HF_TOKEN para mayor límite de descarga.")
    else:
        print("  Sin HF_TOKEN; si ves error 429, añade HF_TOKEN=... en .env")
    try:
        # dgural/bdd100k tiene split train (20k) con detecciones
        ds = load_dataset("dgural/bdd100k", split="train", token=token)
        _log("H3", "HF dataset loaded", {"num_rows": len(ds), "columns": list(ds.column_names)})
    except Exception as e:
        _log("H3", "HF load failed", {"exc_type": type(e).__name__, "exc_msg": str(e)})
        print("  Hugging Face fallback falló:", e)
        return False
    # Construir frames en formato Scalabel (list of {name, size, labels: [{box2d, category_id}]})
    all_frames = []
    for idx, row in enumerate(ds):
        name = None
        if "filepath" in row and row["filepath"]:
            name = Path(row["filepath"]).name
        elif "image" in row and row["image"] is not None:
            img = row["image"]
            if hasattr(img, "filename") and img.filename:
                name = Path(img.filename).name
        if not name or not (name.endswith(".jpg") or name.endswith(".jpeg") or name.endswith(".png")):
            name = f"bdd100k_{idx:06d}.jpg"
        detections = row.get("detections") or row.get("objects") or []
        labels = []
        for det in (detections if isinstance(detections, list) else []):
            if not isinstance(det, dict):
                continue
            bbox = det.get("bbox") or det.get("box") or []
            if len(bbox) < 4:
                continue
            x1, y1, x2, y2 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
            cat = det.get("category_id") or det.get("category")
            if cat is None:
                lbl = (det.get("label") or det.get("label_id") or "").lower()
                cat = next((i for i, c in enumerate(BDD_CATEGORY_NAMES) if c == lbl), None)
            if cat is None or cat < 1 or cat > 10:
                continue
            labels.append({"box2d": {"x1": x1, "y1": y1, "x2": x2, "y2": y2}, "category_id": int(cat)})
        all_frames.append({"name": name, "size": {"width": 1280, "height": 720}, "labels": labels})
    # HF dgural/bdd100k suele ser solo train; partimos 90% train / 10% val
    n = len(all_frames)
    split = max(1, int(n * 0.9))
    train_frames = all_frames[:split]
    val_frames = all_frames[split:]
    if not all_frames:
        _log("H3", "HF fallback no frames", {})
        return False
    written = False
    if train_frames:
        with open(DEST_DIR / "det_train.json", "w", encoding="utf-8") as f:
            json.dump(train_frames, f, indent=1, ensure_ascii=False)
        written = True
        print("  -> det_train.json (desde Hugging Face)")
    if val_frames:
        with open(DEST_DIR / "det_val.json", "w", encoding="utf-8") as f:
            json.dump(val_frames, f, indent=1, ensure_ascii=False)
        written = True
        print("  -> det_val.json (desde Hugging Face)")
    _log("H3", "HF fallback result", {"written": written, "train_frames": len(train_frames), "val_frames": len(val_frames)})
    if written:
        print("OK. Etiquetas desde Hugging Face en:", DEST_DIR)
    return written


def _find_manual_zip() -> Optional[Path]:
    """Busca el ZIP en Downloads o en el directorio del proyecto."""
    downloads = Path.home() / "Downloads"
    candidates = [
        PROJECT_ROOT / "data" / "external_datasets" / "downloads" / "bdd100k_det_20_labels_trainval.zip",
        downloads / "bdd100k_det_20_labels_trainval.zip",
        downloads / "bdd100k_det_20_labels_trainval (1).zip",
    ]
    for p in candidates:
        if p.exists() and p.stat().st_size > 1_000_000:
            return p
    if downloads.exists():
        for f in downloads.glob("*bdd100k*det*.zip"):
            if f.stat().st_size > 1_000_000:
                return f
    return None


def main():
    DEST_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = PROJECT_ROOT / "data" / "external_datasets" / "downloads" / "bdd100k_det_20_labels_trainval.zip"

    if not zip_path.exists() or zip_path.stat().st_size < 1_000_000:
        print("Descargando Detection 2020 Labels (~53 MB)...")
        downloaded = False
        # #region agent log
        for url in DET20_ZIP_URLS:
            try:
                import urllib.request
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"})
                with urllib.request.urlopen(req, timeout=60) as resp:
                    with open(zip_path, "wb") as f:
                        f.write(resp.read())
                downloaded = True
                _log("H1", "urllib download OK", {"url": url})
                break
            except Exception as e:
                _log("H1", "urllib attempt failed", {"url": url, "exc_type": type(e).__name__, "exc_msg": str(e)})
                print(f"  {url}: {e}")
        # #endregion
        if not downloaded:
            try:
                import requests
                for url in DET20_ZIP_URLS:
                    try:
                        r = requests.get(url, timeout=120, stream=True)
                        r.raise_for_status()
                        with open(zip_path, "wb") as f:
                            for chunk in r.iter_content(chunk_size=8192):
                                f.write(chunk)
                        downloaded = True
                        _log("H1", "requests download OK", {"url": url})
                        break
                    except Exception as e:
                        _log("H1", "requests attempt failed", {"url": url, "exc_type": type(e).__name__, "exc_msg": str(e)})
                        print(f"  {url}: {e}")
            except ImportError:
                _log("H2", "requests not available", {})
                pass
        if not downloaded:
            # #region agent log
            manual = _find_manual_zip()
            _log("H2", "search manual zip", {"found": str(manual) if manual else None, "zip_path": str(zip_path)})
            # #endregion
            if manual and manual != zip_path:
                print("ZIP encontrado en otra ubicación. Copiando...")
                import shutil
                shutil.copy2(manual, zip_path)
                downloaded = True
            if not downloaded:
                print("Intentando alternativa: Hugging Face (dgural/bdd100k)...")
                _log("H3", "trying Hugging Face fallback", {})
                ok = _try_huggingface_fallback()
                if ok:
                    return 0
                print("El enlace oficial (dl.cv.ethz.ch) no está disponible desde tu red.")
                print("Opciones:")
                print("  1. Descarga el ZIP desde otra red (móvil, VPN) o pide el archivo a alguien.")
                print("     Nombre: bdd100k_det_20_labels_trainval.zip (~53 MB)")
                print("  2. Guárdalo en Descargas o en: data/external_datasets/downloads/")
                print("  3. Vuelve a ejecutar este script; buscará el ZIP y lo extraerá.")
                return 1
    else:
        _log("H2", "zip already exists", {"path": str(zip_path), "size": zip_path.stat().st_size})
        print("ZIP ya existe. Extrayendo...")

    print("Extrayendo...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        # El zip puede tener estructura bdd100k/labels/det_20/ o labels/det_20/ o directamente det_*.json
        names = zf.namelist()
        for name in names:
            if "det_train.json" in name or "det_val.json" in name:
                base = Path(name).name
                target = DEST_DIR / base
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(name) as src, open(target, "wb") as dst:
                    dst.write(src.read())
                print(f"  -> {target}")

    # Verificar o copiar con nombres alternativos (ej. det_v2_train_release.json -> det_train.json)
    train_dest = DEST_DIR / "det_train.json"
    val_dest = DEST_DIR / "det_val.json"
    if not train_dest.exists() or not val_dest.exists():
        with zipfile.ZipFile(zip_path, "r") as zf:
            name_map = {}  # nombre_corto -> path_en_zip
            for name in zf.namelist():
                if "det" in name.lower() and name.endswith(".json"):
                    n = Path(name).name.lower()
                    if "train" in n and "release" in n:
                        name_map["det_train.json"] = name
                    elif "val" in n and "release" in n:
                        name_map["det_val.json"] = name
                    elif "det_train" in n:
                        name_map["det_train.json"] = name
                    elif "det_val" in n:
                        name_map["det_val.json"] = name
            for dest_name, zip_name in name_map.items():
                target = DEST_DIR / dest_name
                with zf.open(zip_name) as src, open(target, "wb") as dst:
                    dst.write(src.read())
                print(f"  -> {target}")
    if (DEST_DIR / "det_train.json").exists() and (DEST_DIR / "det_val.json").exists():
        print("OK. Etiquetas listas en:", DEST_DIR)
        return 0
    print("No se encontraron det_train.json/det_val.json en el ZIP.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
