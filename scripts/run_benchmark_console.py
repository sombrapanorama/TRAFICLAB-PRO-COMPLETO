#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Script para ejecutar benchmark desde consola con monitoreo en tiempo real
"""

import sys
import time
from pathlib import Path

if sys.platform == 'win32':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except:
        pass

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import logging
from core.gates_counter import GatesCounter
from PyQt6.QtCore import QCoreApplication

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

def main():
    """Ejecuta benchmark con monitoreo en consola"""
    
    # Rutas por defecto (ajustar según necesidad)
    video_path = Path(r"D:\TraficLabPro\version 1\GX010665.MP4")
    model_json_path = Path(r"D:\TraficLabPro\Modelos\mejor_modelo_20260120_162229.json")
    
    # Verificar archivos
    if not video_path.exists():
        logger.error(f"❌ Video no encontrado: {video_path}")
        logger.info("💡 Ajusta la ruta en el script o pasa como argumento")
        return 1
    
    # Buscar modelo .pt
    model_path = None
    
    # Si se pasó un .json, leer la ruta del modelo desde el JSON
    if model_json_path.exists() and model_json_path.suffix == '.json':
        try:
            import json
            with open(model_json_path, 'r', encoding='utf-8') as f:
                model_data = json.load(f)
                if 'model_path' in model_data:
                    model_path = Path(model_data['model_path'])
                    logger.info(f"📦 Modelo desde JSON: {model_path}")
        except Exception as e:
            logger.warning(f"⚠️  No se pudo leer JSON: {e}")
    
    # Si no se encontró, buscar en ubicaciones comunes
    if model_path is None or not model_path.exists():
        logger.info("🔍 Buscando modelo en ubicaciones comunes...")
        search_dirs = [
            PROJECT_ROOT / "Modelos",
            PROJECT_ROOT / "models",
            PROJECT_ROOT / "runs" / "detect",
            Path(r"C:\Entrenamiento Yolo\trafficlab_pro\Modelos"),
            Path(r"C:\Entrenamiento Yolo\trafficlab_pro\models"),
        ]
        
        for search_dir in search_dirs:
            if search_dir.exists():
                pt_files = list(search_dir.glob("*.pt"))
                if pt_files:
                    model_path = pt_files[0]
                    logger.info(f"✅ Modelo encontrado: {model_path}")
                    break
        
        if model_path is None or not model_path.exists():
            logger.error("❌ No se encontró ningún modelo .pt")
            logger.info("💡 Busca en:")
            for d in search_dirs:
                logger.info(f"   - {d}")
            return 1
    
    if not model_path.exists():
        logger.error(f"❌ Modelo no encontrado: {model_path}")
        return 1
    
    logger.info("=" * 80)
    logger.info("🚀 INICIANDO BENCHMARK CON MONITOREO")
    logger.info("=" * 80)
    logger.info(f"📹 Video: {video_path.name}")
    logger.info(f"🤖 Modelo: {model_path.name}")
    logger.info(f"⚡ Optimizaciones: imgsz=1280, half=True (FP16)")
    logger.info("=" * 80)
    logger.info("")
    
    # Necesitamos QCoreApplication para las señales de PyQt
    app = QCoreApplication(sys.argv)
    
    # Variables para monitoreo
    start_time = time.time()
    last_progress_time = start_time
    last_processed = 0
    frame_times = []
    
    result_counts = {}
    result_line_counts = {}
    result_duration = 0.0
    error_msg = None
    
    def on_progress(processed, total, status):
        """Callback para progreso con monitoreo en consola"""
        nonlocal last_progress_time, frame_times, last_processed
        
        current_time = time.time()
        
        if processed > 0 and processed > last_processed:
            frames_processed = processed - last_processed
            time_elapsed = current_time - last_progress_time
            
            if frames_processed > 0:
                avg_frame_time_interval = time_elapsed / frames_processed
                frame_times.append(avg_frame_time_interval)
                
                if len(frame_times) > 50:
                    frame_times.pop(0)
                
                if frame_times:
                    avg_frame_time = sum(frame_times) / len(frame_times)
                    fps_processing = 1.0 / avg_frame_time if avg_frame_time > 0 else 0
                    
                    remaining_frames = total - processed
                    eta_seconds = remaining_frames * avg_frame_time if avg_frame_time > 0 else 0
                    eta_minutes = eta_seconds / 60
                    
                    elapsed_seconds = current_time - start_time
                    elapsed_minutes = elapsed_seconds / 60
                    
                    progress_pct = (processed / total) * 100
                    
                    # Mostrar progreso en consola
                    print(f"\r[{progress_pct:5.1f}%] Frame {processed:,}/{total:,} | "
                          f"FPS: {fps_processing:5.1f} | "
                          f"T: {elapsed_minutes:5.1f} min | "
                          f"ETA: {eta_minutes:5.1f} min | "
                          f"{status}", end='', flush=True)
                
                last_progress_time = current_time
                last_processed = processed
    
    def on_finished(obj_counts, line_counts, duration):
        """Callback cuando termina"""
        nonlocal result_counts, result_line_counts, result_duration
        result_counts = obj_counts
        result_line_counts = line_counts
        result_duration = duration
    
    def on_error(msg):
        """Callback de error"""
        nonlocal error_msg
        error_msg = msg
    
    # Crear counter con optimizaciones
    counter = GatesCounter(
        str(video_path),
        str(model_path),
        lines_config=None,
        confidence_threshold=0.68,
        imgsz=1280,  # Optimización: reducir resolución
        half=True    # Optimización: FP16 para GPU
    )
    
    # Conectar señales
    counter.progress_updated.connect(on_progress)
    counter.counting_finished.connect(on_finished)
    counter.error_occurred.connect(on_error)
    
    logger.info("▶️  Iniciando procesamiento...")
    logger.info("")
    
    # Iniciar procesamiento
    counter.start()
    counter.wait()
    
    print()  # Nueva línea después del progreso
    
    if error_msg:
        logger.error(f"❌ Error: {error_msg}")
        return 1
    
    # Calcular métricas finales
    end_time = time.time()
    processing_time = end_time - start_time
    aforo_total = sum(result_counts.values())
    
    fps_processing = counter.total_frames / processing_time if processing_time > 0 else 0
    speed_ratio = result_duration / processing_time if processing_time > 0 else 0
    avg_frame_time = processing_time / counter.total_frames if counter.total_frames > 0 else 0
    
    # Mostrar resultados
    logger.info("")
    logger.info("=" * 80)
    logger.info("✅ BENCHMARK COMPLETADO")
    logger.info("=" * 80)
    logger.info(f"⏱️  Tiempo total: {processing_time:.2f}s ({processing_time/60:.2f} minutos)")
    logger.info(f"🚗 Aforo total: {aforo_total} vehículos")
    logger.info(f"⚡ FPS procesamiento: {fps_processing:.2f}")
    logger.info(f"🎬 Velocidad: {speed_ratio:.2f}x tiempo real")
    logger.info(f"📊 Tiempo por frame: {avg_frame_time*1000:.2f}ms")
    logger.info(f"🎥 Duración video: {result_duration/60:.2f} minutos")
    logger.info("=" * 80)
    
    # Detalles por tipo de vehículo
    if result_counts:
        logger.info("")
        logger.info("Detalles por tipo de vehículo:")
        for vehicle_type, count in sorted(result_counts.items()):
            logger.info(f"  - {vehicle_type}: {count}")
    
    # Guardar resultados en archivo JSON
    try:
        import json
        from datetime import datetime
        
        results_dir = PROJECT_ROOT / "results" / "benchmark"
        results_dir.mkdir(parents=True, exist_ok=True)
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        results_file = results_dir / f"benchmark_console_{timestamp}.json"
        
        results_data = {
            'timestamp': datetime.now().isoformat(),
            'video': {
                'path': str(video_path),
                'name': video_path.name,
                'duration_minutes': result_duration / 60,
                'total_frames': counter.total_frames
            },
            'model': {
                'path': str(model_path),
                'name': model_path.name
            },
            'performance': {
                'processing_time_seconds': processing_time,
                'processing_time_minutes': processing_time / 60,
                'fps_processing': fps_processing,
                'speed_ratio': speed_ratio,
                'avg_frame_time_ms': avg_frame_time * 1000
            },
            'results': {
                'aforo_total': aforo_total,
                'vehicle_counts': result_counts,
                'line_counts': result_line_counts
            },
            'optimizations': {
                'imgsz': 1280,
                'half': True
            }
        }
        
        with open(results_file, 'w', encoding='utf-8') as f:
            json.dump(results_data, f, indent=2, ensure_ascii=False)
        
        logger.info("")
        logger.info(f"💾 Resultados guardados en: {results_file}")
        
    except Exception as e:
        logger.warning(f"⚠️  No se pudieron guardar los resultados: {e}")
    
    return 0

if __name__ == "__main__":
    try:
        exit_code = main()
        sys.exit(exit_code)
    except KeyboardInterrupt:
        logger.info("\n\n⚠️  Interrumpido por el usuario")
        sys.exit(1)
    except Exception as e:
        logger.error(f"\n❌ Error inesperado: {e}", exc_info=True)
        sys.exit(1)
