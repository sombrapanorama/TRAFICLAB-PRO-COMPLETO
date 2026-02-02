#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Script para Integrar COCO al Dataset Maestro
============================================

Integra el dataset COCO descargado al Dataset Maestro.

Uso:
    python scripts/integrar_coco.py [--download] [--coco-path RUTA]
    
Opciones:
    --download: Descarga COCO automáticamente desde Roboflow
    --coco-path RUTA: Ruta al dataset COCO ya descargado
"""

import sys
import os
import argparse
from pathlib import Path

# Configurar encoding para Windows
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from core.external_dataset_integrator import ExternalDatasetIntegrator

print("\n" + "=" * 80)
print("INTEGRACIÓN DE COCO AL DATASET MAESTRO")
print("=" * 80)
print()

# Parsear argumentos
parser = argparse.ArgumentParser(description='Integrar dataset COCO al Dataset Maestro')
parser.add_argument('--download', action='store_true', 
                    help='Descargar COCO automáticamente desde Roboflow')
parser.add_argument('--coco-path', type=str, default=None,
                    help='Ruta al dataset COCO ya descargado')
args = parser.parse_args()

# Buscar el dataset descargado si no se especifica ruta
coco_path = None
if args.coco_path:
    coco_path = Path(args.coco_path)
    if not coco_path.exists():
        print(f"❌ Ruta especificada no existe: {coco_path}")
        sys.exit(1)
elif not args.download:
    # Buscar automáticamente
    download_dir = PROJECT_ROOT / "data" / "external_datasets" / "downloads"
    
    possible_paths = [
        download_dir / "coco_roboflow",
        download_dir / "coco_2017",
        PROJECT_ROOT / "data" / "external_datasets" / "coco_yolo"
    ]
    
    for path in possible_paths:
        if path.exists():
            # Verificar que tenga contenido
            if any(path.rglob("*.json")) or any(path.rglob("train/images")):
                coco_path = path
                print(f"✅ Dataset COCO encontrado en: {coco_path}")
                break
    
    if coco_path is None:
        print("⚠️  No se encontró dataset COCO descargado")
        print("\n💡 Opciones:")
        print("   1. Descargar automáticamente: python scripts/integrar_coco.py --download")
        print("   2. Especificar ruta: python scripts/integrar_coco.py --coco-path RUTA")
        sys.exit(1)

print()

# Integrar
try:
    print("🔄 Iniciando integración...")
    integrator = ExternalDatasetIntegrator()
    
    if args.download:
        print("📥 Descargando COCO desde Roboflow...")
        print("   (Esto puede tardar varios minutos)")
        print()
        stats = integrator.integrate_coco(download=True)
    else:
        stats = integrator.integrate_coco(coco_path=coco_path)
    
    if "error" in stats:
        print(f"❌ Error durante la integración: {stats['error']}")
        sys.exit(1)
    
    print("\n" + "=" * 80)
    print("✅ INTEGRACIÓN COMPLETADA")
    print("=" * 80)
    print()
    print(f"📊 Estadísticas:")
    print(f"   Imágenes agregadas: {stats.get('images_added', 0):,}")
    print(f"   Anotaciones agregadas: {stats.get('annotations_added', 0):,}")
    print(f"   Clases encontradas: {stats.get('classes_found', [])}")
    print()
    print("✅ COCO ha sido integrado exitosamente al Dataset Maestro")
    
except Exception as e:
    print(f"\n❌ Error durante la integración: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
