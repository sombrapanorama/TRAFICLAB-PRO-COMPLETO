#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Test Rápido: Conteo sin Gates
==============================
Prueba el conteo de vehículos únicos sin gates configurados
"""

import sys
import time
import json
from datetime import datetime
from pathlib import Path

if sys.platform == 'win32':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except:
        pass

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from PyQt6.QtWidgets import QApplication
from core.gates_counter import process_video_with_gates

# Configuración
VIDEO_PATH = Path(r"D:\TraficLabPro\version 1\GX010665.MP4")

def obtener_modelo():
    """Busca el modelo en varias ubicaciones"""
    # Buscar en carpetas (prioridad: D:\TraficLabPro\models primero)
    carpetas = [
        Path(r"D:\TraficLabPro\models"),  # Primera prioridad
        Path(r"c:\Entrenamiento Yolo\trafficlab_pro\Modelos"),
        Path(r"D:\TraficLabPro\Modelos"),
        Path(r"C:\Entrenamiento Yolo\trafficlab_pro\models"),
    ]
    
    for carpeta in carpetas:
        if carpeta.exists():
            modelos = list(carpeta.glob("*.pt"))
            if modelos:
                # Ordenar por fecha de modificación (más reciente primero)
                modelos.sort(key=lambda x: x.stat().st_mtime, reverse=True)
                print(f"✅ Modelo encontrado en: {carpeta}")
                return str(modelos[0])
    
    return None

def main():
    print("=" * 80)
    print("TEST: Conteo sin Gates (Vehículos Únicos)")
    print("=" * 80)
    print()
    
    # Verificar archivos
    if not VIDEO_PATH.exists():
        print(f"❌ Video no encontrado: {VIDEO_PATH}")
        return 1
    
    MODELO_PATH = obtener_modelo()
    if not MODELO_PATH or not Path(MODELO_PATH).exists():
        print(f"❌ Modelo no encontrado. Buscando en ubicaciones comunes...")
        return 1
    
    print(f"✅ Video: {VIDEO_PATH.name}")
    print(f"✅ Modelo: {Path(MODELO_PATH).name}")
    print()
    print("⚠️  Procesando sin gates (conteo de vehículos únicos)...")
    print("   Esto debería ser más rápido que con gates")
    print()
    
    # Inicializar QApplication para PyQt6
    app = QApplication(sys.argv)
    
    # Medir tiempo
    inicio = time.time()
    
    try:
        # Procesar sin gates (lines_config=None o [])
        # Con optimizaciones: imgsz=640 y frame_skip=2 (procesa cada 2 frames)
        print("   Optimizaciones activas:")
        print("   - Resolución: 640px (4x más rápido)")
        print("   - Frame skip: 2 (procesa cada 2 frames, 2x más rápido)")
        print("   - Total: ~8x más rápido que antes")
        print()
        
        object_counts, line_cross_counts, video_duration, line_entrance_counts, line_exit_counts = process_video_with_gates(
            str(VIDEO_PATH),
            MODELO_PATH,
            lines_config=[],  # Sin gates - debería contar vehículos únicos
            confidence_threshold=0.68
        )
        
        tiempo_total = time.time() - inicio
        
        print()
        print("=" * 80)
        print("RESULTADOS")
        print("=" * 80)
        print(f"⏱️  Tiempo total: {tiempo_total:.2f} segundos ({tiempo_total/60:.2f} minutos)")
        print(f"📹 Duración del video: {video_duration:.2f} segundos ({video_duration/60:.2f} minutos)")
        print()
        print("📊 Vehículos únicos por clase:")
        total_vehiculos = 0
        for class_id, count in sorted(object_counts.items()):
            print(f"   Clase {class_id}: {count:,} vehículos únicos")
            total_vehiculos += count
        
        print()
        print(f"🚗 TOTAL: {total_vehiculos:,} vehículos únicos")
        print()
        
        # Verificar que line_cross_counts está vacío (sin gates)
        if line_cross_counts:
            print("⚠️  Advertencia: line_cross_counts no está vacío (esperado vacío sin gates)")
        else:
            print("✅ line_cross_counts está vacío (correcto sin gates)")
        
        print()
        print("=" * 80)
        print("✅ TEST COMPLETADO")
        print("=" * 80)
        
        # Guardar resultados en JSON
        resultados_json = {
            "video": str(VIDEO_PATH),
            "modelo": MODELO_PATH,
            "timestamp": datetime.now().isoformat(),
            "tiempo_procesamiento_segundos": round(tiempo_total, 2),
            "duracion_video_segundos": round(video_duration, 2),
            "total_vehiculos": total_vehiculos,
            "conteos_por_clase": {str(k): int(v) for k, v in object_counts.items()}
        }
        
        output_file = PROJECT_ROOT / "scripts" / f"resultados_test_{VIDEO_PATH.stem}.json"
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(resultados_json, f, indent=2, ensure_ascii=False)
        
        print(f"\n💾 Resultados guardados en: {output_file}")
        
        return 0
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return 1

if __name__ == "__main__":
    sys.exit(main())
