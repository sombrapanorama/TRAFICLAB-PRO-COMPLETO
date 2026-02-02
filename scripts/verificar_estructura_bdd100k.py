#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Script para Verificar Estructura de BDD100K
===========================================

Verifica que el dataset BDD100K tenga la estructura correcta antes de integrarlo.
"""

import sys
from pathlib import Path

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

def verify_bdd100k_structure(bdd_path: Path) -> bool:
    """Verifica la estructura de BDD100K"""
    print_header("VERIFICANDO ESTRUCTURA DE BDD100K")
    
    if not bdd_path.exists():
        print(f"❌ Ruta no existe: {bdd_path}")
        return False
    
    print(f"📁 Verificando: {bdd_path}\n")
    
    # Estructura esperada de BDD100K
    required_paths = [
        "images/100k/train",
        "images/100k/val",
        "labels/det_20/det_train.json",
        "labels/det_20/det_val.json",
    ]
    
    # También puede estar en formato diferente
    alternative_paths = [
        "train/images",
        "val/images",
        "train/labels",
        "val/labels",
    ]
    
    all_ok = True
    
    # Verificar rutas requeridas
    print("Verificando estructura estándar de BDD100K...")
    for req_path in required_paths:
        full_path = bdd_path / req_path
        if full_path.exists():
            if full_path.is_file():
                size = full_path.stat().st_size / (1024*1024)  # MB
                print(f"  ✅ {req_path} ({size:.2f} MB)")
            else:
                file_count = len(list(full_path.rglob("*"))) if full_path.is_dir() else 0
                print(f"  ✅ {req_path} ({file_count} archivos)")
        else:
            print(f"  ⚠️  {req_path} NO ENCONTRADO")
            all_ok = False
    
    # Verificar rutas alternativas
    print("\nVerificando estructura alternativa...")
    alt_found = False
    for alt_path in alternative_paths:
        full_path = bdd_path / alt_path
        if full_path.exists():
            file_count = len(list(full_path.rglob("*"))) if full_path.is_dir() else 0
            print(f"  ✅ {alt_path} ({file_count} archivos)")
            alt_found = True
        else:
            print(f"  ⚠️  {alt_path} NO ENCONTRADO")
    
    if not all_ok and not alt_found:
        print("\n❌ Estructura de BDD100K no reconocida")
        print("\nEstructura esperada:")
        print("  bdd100k/")
        print("    images/100k/train/")
        print("    images/100k/val/")
        print("    labels/det_20/det_train.json")
        print("    labels/det_20/det_val.json")
        return False
    
    print("\n✅ Estructura de BDD100K verificada correctamente")
    return True

def main():
    """Función principal"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Verificar estructura de BDD100K')
    parser.add_argument('--path', type=str, default=None,
                       help='Ruta al dataset BDD100K')
    
    args = parser.parse_args()
    
    if args.path:
        bdd_path = Path(args.path)
    else:
        # Buscar en ubicaciones comunes
        possible_paths = [
            PROJECT_ROOT / "data" / "external_datasets" / "downloads" / "bdd100k_kaggle",
            PROJECT_ROOT / "data" / "external_datasets" / "downloads" / "bdd100k",
            PROJECT_ROOT / "data" / "external_datasets" / "bdd100k_yolo",
        ]
        
        bdd_path = None
        for path in possible_paths:
            if path.exists():
                bdd_path = path
                break
        
        if bdd_path is None:
            print("❌ No se encontró dataset BDD100K")
            print("\nUbicaciones buscadas:")
            for path in possible_paths:
                print(f"  - {path}")
            print("\nUsa --path para especificar la ruta manualmente")
            return 1
    
    if verify_bdd100k_structure(bdd_path):
        return 0
    else:
        return 1

if __name__ == "__main__":
    sys.exit(main())
