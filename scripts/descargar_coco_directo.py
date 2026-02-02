#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Descarga Directa de COCO Dataset
=================================

Descarga COCO usando múltiples métodos automáticos.
"""

import sys
import os
from pathlib import Path
import requests
import zipfile
import shutil
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

def download_file(url: str, output_path: Path, description: str = ""):
    """Descarga un archivo con barra de progreso"""
    print(f"📥 Descargando {description}...")
    print(f"   URL: {url}")
    print(f"   Destino: {output_path}")
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    try:
        response = requests.get(url, stream=True, timeout=30)
        response.raise_for_status()
        
        total_size = int(response.headers.get('content-length', 0))
        
        with open(output_path, 'wb') as f, tqdm(
            desc=description,
            total=total_size,
            unit='B',
            unit_scale=True,
            unit_divisor=1024,
        ) as bar:
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
                    bar.update(len(chunk))
        
        print(f"✅ {description} descargado")
        return True
        
    except Exception as e:
        print(f"❌ Error al descargar {description}: {e}")
        return False

def download_coco_from_official():
    """Descarga COCO desde el sitio oficial"""
    print("\n" + "="*80)
    print("DESCARGANDO COCO DESDE SITIO OFICIAL")
    print("="*80 + "\n")
    
    base_url = "http://images.cocodataset.org"
    downloads_dir = PROJECT_ROOT / "data" / "external_datasets" / "downloads" / "coco_2017"
    downloads_dir.mkdir(parents=True, exist_ok=True)
    
    files_to_download = [
        {
            "url": f"{base_url}/zips/train2017.zip",
            "filename": "train2017.zip",
            "description": "Train images (118K imágenes, ~19 GB)"
        },
        {
            "url": f"{base_url}/zips/val2017.zip",
            "filename": "val2017.zip",
            "description": "Val images (5K imágenes, ~1 GB)"
        },
        {
            "url": f"{base_url}/annotations/annotations_trainval2017.zip",
            "filename": "annotations_trainval2017.zip",
            "description": "Annotations (~241 MB)"
        }
    ]
    
    downloaded_files = []
    
    for file_info in files_to_download:
        zip_path = downloads_dir / file_info["filename"]
        
        # Verificar si ya existe
        if zip_path.exists():
            print(f"⏭️  {file_info['filename']} ya existe, omitiendo...")
            downloaded_files.append(zip_path)
            continue
        
        if download_file(file_info["url"], zip_path, file_info["description"]):
            downloaded_files.append(zip_path)
    
    # Extraer archivos
    if downloaded_files:
        print("\n📦 Extrayendo archivos...")
        extract_dir = downloads_dir
        
        for zip_path in downloaded_files:
            print(f"   Extrayendo {zip_path.name}...")
            try:
                with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                    zip_ref.extractall(extract_dir)
                print(f"   ✅ {zip_path.name} extraído")
            except Exception as e:
                print(f"   ❌ Error al extraer {zip_path.name}: {e}")
        
        # Verificar estructura
        train_dir = extract_dir / "train2017"
        val_dir = extract_dir / "val2017"
        annotations_dir = extract_dir / "annotations"
        
        if train_dir.exists() and val_dir.exists() and annotations_dir.exists():
            print("\n✅ COCO descargado y extraído correctamente")
            print(f"   Ubicación: {extract_dir}")
            return extract_dir
    
    return None

def main():
    """Función principal"""
    print("\n" + "="*80)
    print("DESCARGA AUTOMÁTICA DE COCO DATASET")
    print("="*80)
    print("\n⚠️  ADVERTENCIA: Esto descargará ~25 GB de datos")
    print("   Tiempo estimado: 1-3 horas (depende de tu conexión)")
    print()
    
    respuesta = input("¿Deseas continuar? (s/n): ")
    if respuesta.lower() != 's':
        print("Descarga cancelada")
        return 0
    
    coco_path = download_coco_from_official()
    
    if coco_path:
        print("\n" + "="*80)
        print("✅ DESCARGA COMPLETADA")
        print("="*80)
        print(f"\nDataset COCO disponible en: {coco_path}")
        print("\nPróximo paso: Integrar al Dataset Maestro")
        print(f"  python scripts/integrar_coco.py --coco-path {coco_path}")
    else:
        print("\n❌ Error en la descarga")
        return 1
    
    return 0

if __name__ == "__main__":
    sys.exit(main())
