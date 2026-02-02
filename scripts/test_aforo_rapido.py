#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Script Rápido para Ver Aforo
============================
Procesa el video y muestra solo el aforo sin exportaciones
"""

import sys
from pathlib import Path

if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from PyQt6.QtWidgets import QApplication
from core.gates_counter import process_video_with_gates

def main():
    print("=" * 80)
    print("VERIFICACIÓN DE AFORO - GX010665")
    print("=" * 80)
    print()
    
    # Inicializar QApplication (requerido para PyQt6)
    app = QApplication(sys.argv)
    
    # Rutas
    video_path = PROJECT_ROOT / "version 1" / "GX010665.MP4"
    
    if not video_path.exists():
        print(f"❌ Error: Video no encontrado en {video_path}")
        return 1
    
    # Buscar modelo
    carpetas_modelos = [
        Path(r"D:\TraficLabPro\models"),
        Path(r"c:\Entrenamiento Yolo\trafficlab_pro\Modelos"),
        PROJECT_ROOT / "Modelos",
    ]
    
    modelo_path = None
    for carpeta in carpetas_modelos:
        if carpeta.exists():
            modelos = list(carpeta.glob("*.pt"))
            if modelos:
                modelos.sort(key=lambda x: x.stat().st_mtime, reverse=True)
                modelo_path = modelos[0]
                break
    
    if not modelo_path:
        print(f"❌ Error: No se encontraron modelos .pt")
        return 1
    
    print(f"📹 Video: {video_path.name}")
    print(f"🤖 Modelo: {modelo_path.name}")
    print()
    print("🔄 Procesando video (esto puede tardar varios minutos)...")
    print()
    
    try:
        object_counts, line_cross_counts, video_duration, line_entrance_counts, line_exit_counts, track_events, model_classes = process_video_with_gates(
            str(video_path),
            str(modelo_path),
            lines_config=None,  # Sin gates para conteo total
            confidence_threshold=0.68,
            enable_behavior_learning=True,  # Activar aprendizaje de comportamiento
            behavior_patterns_path=str(PROJECT_ROOT / "data" / "behavior_patterns.json")
        )
        
        # Calcular totales
        total_vehiculos = sum(object_counts.values())
        
        print()
        print("=" * 80)
        print("RESULTADOS DEL AFORO")
        print("=" * 80)
        print()
        print(f"⏱️  Duración del video: {video_duration:.2f} segundos ({video_duration/60:.2f} minutos)")
        print(f"🚗 Total de vehículos únicos detectados: {total_vehiculos}")
        print()
        print("📊 Conteos por clase:")
        for class_id, count in sorted(object_counts.items()):
            class_name = model_classes.get(class_id, f"clase_{class_id}") if model_classes else f"clase_{class_id}"
            print(f"   {class_name} (ID {class_id}): {count} vehículos")
        print()
        print(f"📝 Total de eventos registrados: {len(track_events)}")
        print()
        print("=" * 80)
        print("PROCESAMIENTO COMPLETADO")
        print("=" * 80)
        print()
        print("NOTA: El sistema de aprendizaje de comportamiento ha analizado las trayectorias")
        print("      Los patrones aprendidos se guardaron en: data/behavior_patterns.json")
        print()
        
        return 0
        
    except Exception as e:
        print(f"❌ Error durante el procesamiento: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
