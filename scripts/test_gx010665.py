#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Script de Prueba para GX010665
==============================

Prueba el nuevo sistema de Factor K con el video GX010665.MP4
"""

import sys
import json
from pathlib import Path
from datetime import datetime

if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from PyQt6.QtWidgets import QApplication
from core.gates_counter import process_video_with_gates
from core.factor_k.factor_k_calibrator import FactorKCalibrator
from core.factor_k.event_exporter import EventExporter
from core.factor_k.aforo_validator import AforoValidator

def main():
    print("=" * 100)
    print("PRUEBA DEL SISTEMA DE FACTOR K - GX010665")
    print("=" * 100)
    print()
    
    # Inicializar QApplication (requerido para PyQt6)
    app = QApplication(sys.argv)
    
    # Rutas
    video_path = PROJECT_ROOT / "version 1" / "GX010665.MP4"
    
    if not video_path.exists():
        print(f"❌ Error: Video no encontrado en {video_path}")
        return 1
    
    # Buscar modelo en varias ubicaciones
    carpetas_modelos = [
        Path(r"D:\TraficLabPro\models"),
        Path(r"c:\Entrenamiento Yolo\trafficlab_pro\Modelos"),
        PROJECT_ROOT / "Modelos",
        Path(r"C:\Entrenamiento Yolo\trafficlab_pro\models"),
    ]
    
    modelo_path = None
    for carpeta in carpetas_modelos:
        if carpeta.exists():
            modelos = list(carpeta.glob("*.pt"))
            if modelos:
                # Ordenar por fecha de modificación (más reciente primero)
                modelos.sort(key=lambda x: x.stat().st_mtime, reverse=True)
                modelo_path = modelos[0]
                print(f"✅ Modelo encontrado en: {carpeta}")
                break
    
    if not modelo_path:
        print(f"❌ Error: No se encontraron modelos .pt en ninguna de las ubicaciones:")
        for carpeta in carpetas_modelos:
            print(f"   - {carpeta}")
        return 1
    print(f"📹 Video: {video_path}")
    print(f"🤖 Modelo: {modelo_path.name}")
    print()
    
    # Cargar configuración de Factor K
    config_path = PROJECT_ROOT / "data" / "validation" / "config_validacion.json"
    if config_path.exists():
        with open(config_path, 'r', encoding='utf-8') as f:
            config = json.load(f)
        factor_k_config = config.get("factor_k", {})
        umbral_minimo = factor_k_config.get("umbral_minimo", 30)
        k_min = factor_k_config.get("k_min", 0.7)
        k_max = factor_k_config.get("k_max", 1.5)
    else:
        umbral_minimo = 30
        k_min = 0.7
        k_max = 1.5
    
    print("⚙️  Configuración Factor K:")
    print(f"   Umbral mínimo: {umbral_minimo}")
    print(f"   K min: {k_min}, K max: {k_max}")
    print()
    
    # Procesar video
    print("🔄 Procesando video (esto puede tardar varios minutos)...")
    print()
    
    try:
        object_counts, line_cross_counts, video_duration, line_entrance_counts, line_exit_counts, track_events, model_classes = process_video_with_gates(
            str(video_path),
            str(modelo_path),
            lines_config=None,  # Sin gates para conteo total
            confidence_threshold=0.68
        )
        
        # Calcular totales
        total_vehiculos = sum(object_counts.values())
        
        print("=" * 100)
        print("RESULTADOS DEL PROCESAMIENTO")
        print("=" * 100)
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
        
        # Exportar eventos
        event_exporter = EventExporter()
        resultados_dir = PROJECT_ROOT / "results" / "test_gx010665"
        resultados_dir.mkdir(parents=True, exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Exportar JSON
        eventos_json_path = resultados_dir / f"GX010665_eventos_{timestamp}.json"
        fps_estimado = 30.0  # Default
        if video_duration > 0 and track_events:
            max_frame = max(e.get('frame', 0) for e in track_events)
            if max_frame > 0:
                fps_estimado = max_frame / video_duration
        
        event_exporter.exportar_eventos_json(
            track_events,
            str(video_path),
            fps_estimado,
            str(eventos_json_path)
        )
        print(f"✅ Eventos exportados a JSON: {eventos_json_path}")
        
        # Exportar CSV
        eventos_csv_path = resultados_dir / f"GX010665_eventos_{timestamp}.csv"
        event_exporter.exportar_eventos_csv(
            track_events,
            str(eventos_csv_path)
        )
        print(f"✅ Eventos exportados a CSV: {eventos_csv_path}")
        
        # Generar tabla de resumen
        intervalo_segundos = factor_k_config.get("intervalo_tiempo_segundos", 900)
        tabla_resumen = event_exporter.generar_tabla_resumen_intervalos(
            track_events,
            intervalo_segundos=intervalo_segundos,
            model_classes=model_classes
        )
        
        if tabla_resumen:
            tabla_csv_path = resultados_dir / f"GX010665_tabla_resumen_{timestamp}.csv"
            event_exporter.exportar_tabla_resumen_csv(
                tabla_resumen,
                str(tabla_csv_path)
            )
            print(f"✅ Tabla de resumen exportada: {tabla_csv_path}")
            print()
            print(f"📋 Tabla de resumen ({len(tabla_resumen)} intervalos):")
            print("   Intervalo | Clase (ID) | Dirección | Auto | Manual | K")
            print("   " + "-" * 75)
            for fila in tabla_resumen[:10]:  # Mostrar primeros 10
                intervalo_inicio = fila['intervalo_inicio']
                intervalo_fin = fila['intervalo_fin']
                clase = fila['clase']
                clase_nombre = fila.get('clase_nombre', f"clase_{clase}")
                direccion = fila['direccion'] or 'sin_gates'
                auto = fila['auto_count']
                manual = fila['manual_count'] or '-'
                k = f"{fila['K']:.4f}" if fila['K'] else '-'
                print(f"   {intervalo_inicio:.0f}-{intervalo_fin:.0f}s | {clase_nombre:10s} ({clase}) | {direccion:12s} | {auto:4d} | {str(manual):6s} | {k}")
            if len(tabla_resumen) > 10:
                print(f"   ... y {len(tabla_resumen) - 10} intervalos más")
            print()
        
        # Intentar obtener aforo manual
        aforos_path = PROJECT_ROOT / "data" / "validation" / "aforos_manuales_simples.json"
        aforo_validator = AforoValidator(aforos_path if aforos_path.exists() else None)
        comparacion = aforo_validator.comparar_aforos("GX010665.MP4", total_vehiculos)
        
        if comparacion['tiene_referencia']:
            aforo_manual = comparacion['aforo_manual']
            print("=" * 100)
            print("CÁLCULO DE FACTOR K")
            print("=" * 100)
            print()
            print(f"📊 Aforo IA (crudo): {total_vehiculos}")
            print(f"📊 Aforo Manual: {aforo_manual}")
            print()
            
            # Calcular Factor K
            factor_k_calibrator = FactorKCalibrator()
            factor_k = factor_k_calibrator.calcular_factor_k(
                total_vehiculos,
                aforo_manual,
                umbral_minimo=umbral_minimo,
                k_min=k_min,
                k_max=k_max
            )
            
            if factor_k:
                aforo_calibrado = factor_k_calibrator.aplicar_factor_k(total_vehiculos, factor_k)
                exacta, diferencia, porcentaje = factor_k_calibrator.validar_concordancia(
                    aforo_calibrado,
                    aforo_manual
                )
                
                print(f"🔢 Factor K: {factor_k:.4f}")
                print(f"📊 Aforo Calibrado: {aforo_calibrado}")
                print()
                
                if exacta:
                    print("✅ Concordancia EXACTA con aforo manual")
                elif porcentaje <= 1.0:
                    print(f"✅ Concordancia dentro de tolerancia: {diferencia} veh ({porcentaje:.2f}%)")
                else:
                    print(f"⚠️  Diferencia: {diferencia} veh ({porcentaje:.2f}%)")
            else:
                print("⚠️  No se pudo calcular Factor K (aforo IA < umbral mínimo)")
        else:
            print("ℹ️  No se encontró aforo manual para GX010665.MP4")
            print("   Para calcular Factor K, agrega el aforo manual en:")
            print(f"   {aforos_path}")
        
        print()
        print("=" * 100)
        print("✅ PROCESAMIENTO COMPLETADO")
        print("=" * 100)
        print()
        print(f"📁 Resultados guardados en: {resultados_dir}")
        print()
        
        return 0
        
    except Exception as e:
        print(f"❌ Error durante el procesamiento: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
