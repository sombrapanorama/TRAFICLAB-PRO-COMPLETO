#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Script para Descargar COCO Automáticamente
==========================================

Descarga COCO usando múltiples métodos automáticos.
"""

import sys
import os
from pathlib import Path
import zipfile
import shutil

# Configurar encoding para Windows
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

def print_header(text: str):
    """Imprime un encabezado"""
    print("\n" + "="*80)
    print(text.center(80))
    print("="*80 + "\n")

def print_success(text: str):
    """Imprime mensaje de éxito"""
    print(f"✅ {text}")

def print_error(text: str):
    """Imprime mensaje de error"""
    print(f"❌ {text}")

def print_info(text: str):
    """Imprime mensaje informativo"""
    print(f"ℹ️  {text}")

def download_coco_from_ultralytics(output_dir: Path) -> bool:
    """Intenta descargar COCO usando Ultralytics"""
    print_info("Intentando descargar COCO usando Ultralytics...")
    
    try:
        from ultralytics import YOLO
        
        # Ultralytics puede descargar datasets automáticamente
        # Intentar usar el dataset COCO8 como prueba
        print_info("Descargando dataset COCO8 (versión pequeña para prueba)...")
        
        # Crear directorio temporal
        temp_dir = output_dir / "temp_coco"
        temp_dir.mkdir(parents=True, exist_ok=True)
        
        # Nota: Ultralytics descarga datasets automáticamente cuando entrenas
        # Por ahora, mostrar instrucciones para descarga manual
        
        print_warning("Ultralytics no descarga COCO completo automáticamente")
        print_info("Usa uno de los métodos manuales abajo")
        
        return False
        
    except Exception as e:
        print_error(f"Error: {e}")
        return False

def download_coco_manual_instructions():
    """Muestra instrucciones para descarga manual"""
    print_header("INSTRUCCIONES PARA DESCARGAR COCO")
    
    print("Opción 1: Desde Roboflow (Más fácil, formato YOLO)")
    print("="*80)
    print("1. Visita: https://roboflow.com/")
    print("2. Busca: 'COCO Dataset' o 'COCO 2017'")
    print("3. Descarga en formato YOLO")
    print("4. Extrae en: data/external_datasets/downloads/coco_roboflow/")
    print()
    
    print("Opción 2: Desde sitio oficial COCO")
    print("="*80)
    print("1. Visita: https://cocodataset.org/#download")
    print("2. Descarga:")
    print("   - train2017.zip (~19 GB)")
    print("   - val2017.zip (~1 GB)")
    print("   - annotations_trainval2017.zip (~241 MB)")
    print("3. Extrae todo en: data/external_datasets/downloads/coco_2017/")
    print("   Estructura esperada:")
    print("   coco_2017/")
    print("     train2017/")
    print("     val2017/")
    print("     annotations/")
    print("       instances_train2017.json")
    print("       instances_val2017.json")
    print()
    
    print("Opción 3: Usar script de integración directo")
    print("="*80)
    print("Si ya tienes COCO descargado:")
    print("  python scripts/integrar_coco.py --coco-path RUTA_A_COCO")

def main():
    """Función principal"""
    print_header("DESCARGA AUTOMÁTICA DE COCO")
    
    output_dir = PROJECT_ROOT / "data" / "external_datasets" / "downloads"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Intentar método automático
    if not download_coco_from_ultralytics(output_dir):
        # Mostrar instrucciones manuales
        download_coco_manual_instructions()
    
    print("\n" + "="*80)
    print("NOTA: COCO requiere descarga manual debido a su tamaño (~25 GB)")
    print("Una vez descargado, ejecuta:")
    print("  python scripts/integrar_coco.py --coco-path data/external_datasets/downloads/coco_2017")
    print("="*80)
    
    return 0

if __name__ == "__main__":
    sys.exit(main())
