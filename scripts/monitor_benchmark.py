#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Monitor de Benchmark
====================
Monitorea el progreso del benchmark y verifica si hay resultados
"""

import sys
import time
from pathlib import Path
from datetime import datetime

if sys.platform == 'win32':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except:
        pass

PROJECT_ROOT = Path(__file__).parent.parent

def check_benchmark_progress():
    """Verifica el progreso del benchmark"""
    benchmark_dir = PROJECT_ROOT / "results" / "benchmark"
    
    print("=" * 80)
    print("MONITOR DE BENCHMARK")
    print("=" * 80)
    print(f"Directorio: {benchmark_dir}")
    print(f"Existe: {benchmark_dir.exists()}")
    print()
    
    if benchmark_dir.exists():
        json_files = list(benchmark_dir.glob("*.json"))
        if json_files:
            latest = max(json_files, key=lambda p: p.stat().st_mtime)
            size_mb = latest.stat().st_size / (1024**2)
            mtime = datetime.fromtimestamp(latest.stat().st_mtime)
            
            print(f"✅ ARCHIVO ENCONTRADO:")
            print(f"   Nombre: {latest.name}")
            print(f"   Tamaño: {size_mb:.2f} MB")
            print(f"   Fecha: {mtime.strftime('%Y-%m-%d %H:%M:%S')}")
            print()
            print("Primeras líneas del archivo:")
            print("-" * 80)
            try:
                with open(latest, 'r', encoding='utf-8') as f:
                    for i, line in enumerate(f):
                        if i < 30:
                            print(line.rstrip())
                        else:
                            break
            except Exception as e:
                print(f"Error leyendo archivo: {e}")
        else:
            print("⏳ Directorio existe pero sin archivos JSON aún")
            print("   El benchmark está en progreso...")
    else:
        print("⏳ Directorio aún no creado")
        print("   El benchmark está en la fase inicial...")
    
    print()
    print("=" * 80)

if __name__ == "__main__":
    check_benchmark_progress()
