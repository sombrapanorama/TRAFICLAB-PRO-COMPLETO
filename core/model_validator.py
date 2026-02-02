"""
Validador de Modelo
===================

Ejecuta el modelo múltiples veces sobre el mismo video y captura métricas
para validar consistencia y precisión.
"""

import logging
import time
from pathlib import Path
from typing import Dict, List, Optional, Callable
from datetime import datetime
from statistics import mean, stdev, median
import json
import torch

from core.gates_counter import process_video_with_gates
from core.gpu_monitor import GPUMonitor
from utils.yolo_utils import load_model, verify_gpu_usage

logger = logging.getLogger(__name__)


class ModelValidator:
    """
    Valida el modelo ejecutándolo múltiples veces
    """
    
    def __init__(self, ejecuciones_minimas: int = 5, forzar_gpu: bool = True):
        """
        Inicializa el validador
        
        Args:
            ejecuciones_minimas: Número mínimo de ejecuciones por video
            forzar_gpu: Si True, fuerza uso de GPU
        """
        self.ejecuciones_minimas = ejecuciones_minimas
        self.forzar_gpu = forzar_gpu
        self.gpu_monitor = GPUMonitor(force_gpu=forzar_gpu, stop_on_cpu=True)
    
    def validar_video(self, video_path: str, model_path: str, 
                     lines_config: Optional[List] = None,
                     confidence_threshold: float = 0.68) -> Dict:
        """
        Valida un video ejecutando el modelo N veces
        
        Args:
            video_path: Ruta al video
            model_path: Ruta al modelo YOLO
            lines_config: Configuración de líneas de gates
            confidence_threshold: Umbral de confianza
            
        Returns:
            Dict con resultados de todas las ejecuciones
        """
        video_path = Path(video_path)
        if not video_path.exists():
            raise FileNotFoundError(f"Video no encontrado: {video_path}")
        
        logger.info(f"Iniciando validación de {video_path.name} ({self.ejecuciones_minimas} ejecuciones)")
        
        # Verificar GPU antes de comenzar
        gpu_ok, mensaje = self.gpu_monitor.verify_and_force_gpu()
        if not gpu_ok:
            raise RuntimeError(f"GPU no disponible: {mensaje}")
        
        # Cargar modelo
        model = load_model(model_path, device=0)
        if not model:
            raise RuntimeError("No se pudo cargar el modelo")
        
        # Verificar GPU disponible (el modelo cargará en GPU durante la primera predicción)
        if not torch.cuda.is_available():
            raise RuntimeError("GPU no disponible")
        
        gpu_name = torch.cuda.get_device_name(0)
        logger.info(f"✅ Modelo cargado - GPU disponible: {gpu_name}")
        
        # Ejecutar múltiples veces
        ejecuciones = []
        self.gpu_monitor.start_monitoring()
        
        for ejecucion_num in range(1, self.ejecuciones_minimas + 1):
            logger.info(f"Ejecución {ejecucion_num}/{self.ejecuciones_minimas}")
            
            inicio = time.time()
            gpu_status_inicio = self.gpu_monitor.log_gpu_status()
            
            try:
                # Procesar video
                object_counts, line_cross_counts, video_duration, line_entrance_counts, line_exit_counts, track_events, model_classes = process_video_with_gates(
                    str(video_path),
                    model_path,
                    lines_config,
                    confidence_threshold
                )
                
                fin = time.time()
                tiempo_procesamiento = fin - inicio
                gpu_status_fin = self.gpu_monitor.log_gpu_status()
                
                # Calcular aforo total
                aforo_total = sum(object_counts.values())
                
                ejecucion_result = {
                    'ejecucion_num': ejecucion_num,
                    'timestamp': datetime.now().isoformat(),
                    'tiempo_procesamiento_seg': tiempo_procesamiento,
                    'aforo_total': aforo_total,
                    'object_counts': dict(object_counts),
                    'line_cross_counts': {k: dict(v) for k, v in line_cross_counts.items()},
                    'line_entrance_counts': {k: dict(v) for k, v in line_entrance_counts.items()},
                    'line_exit_counts': {k: dict(v) for k, v in line_exit_counts.items()},
                    'track_events': track_events,  # Eventos IN/OUT con timestamp y coordenadas
                    'model_classes': dict(model_classes),  # Clases del modelo YOLO
                    'video_duration': video_duration,
                    'gpu_status_inicio': gpu_status_inicio,
                    'gpu_status_fin': gpu_status_fin,
                    'gpu_used': gpu_status_fin.get('cuda_available', False)
                }
                
                ejecuciones.append(ejecucion_result)
                
                logger.info(
                    f"Ejecución {ejecucion_num} completada: "
                    f"{aforo_total} vehículos en {tiempo_procesamiento:.2f}s"
                )
                
            except Exception as e:
                logger.error(f"Error en ejecución {ejecucion_num}: {e}", exc_info=True)
                ejecuciones.append({
                    'ejecucion_num': ejecucion_num,
                    'error': str(e),
                    'timestamp': datetime.now().isoformat()
                })
        
        self.gpu_monitor.stop_monitoring()
        
        # Calcular estadísticas
        aforos = [e['aforo_total'] for e in ejecuciones if 'aforo_total' in e]
        tiempos = [e['tiempo_procesamiento_seg'] for e in ejecuciones if 'tiempo_procesamiento_seg' in e]
        
        estadisticas = {
            'total_ejecuciones': len(ejecuciones),
            'ejecuciones_exitosas': len(aforos),
            'ejecuciones_fallidas': len(ejecuciones) - len(aforos),
            'aforo_promedio': mean(aforos) if aforos else None,
            'aforo_mediana': median(aforos) if aforos else None,
            'aforo_min': min(aforos) if aforos else None,
            'aforo_max': max(aforos) if aforos else None,
            'aforo_std': stdev(aforos) if len(aforos) > 1 else 0,
            'coeficiente_variacion': (stdev(aforos) / mean(aforos) * 100) if aforos and mean(aforos) > 0 else 0,
            'tiempo_promedio_seg': mean(tiempos) if tiempos else None,
            'tiempo_min_seg': min(tiempos) if tiempos else None,
            'tiempo_max_seg': max(tiempos) if tiempos else None
        }
        
        # Resumen de GPU
        gpu_summary = self.gpu_monitor.get_gpu_summary()
        
        resultado = {
            'video': video_path.name,
            'video_path': str(video_path),
            'model_path': model_path,
            'ejecuciones': ejecuciones,
            'estadisticas': estadisticas,
            'gpu_summary': gpu_summary,
            'timestamp': datetime.now().isoformat()
        }
        
        logger.info(
            f"Validación completada: {estadisticas['ejecuciones_exitosas']}/{estadisticas['total_ejecuciones']} exitosas, "
            f"Aforo promedio: {estadisticas['aforo_promedio']:.0f} ± {estadisticas['aforo_std']:.2f}"
        )
        
        return resultado
    
    def validar_multiples_videos(self, videos: List[Dict], model_path: str,
                                 lines_config: Optional[List] = None) -> List[Dict]:
        """
        Valida múltiples videos
        
        Args:
            videos: Lista de dicts con 'video_path' y opcionalmente 'lines_config'
            model_path: Ruta al modelo
            lines_config: Configuración de gates (si es común para todos)
            
        Returns:
            Lista de resultados de validación
        """
        resultados = []
        
        for i, video_info in enumerate(videos, 1):
            video_path = video_info.get('video_path')
            video_lines = video_info.get('lines_config', lines_config)
            
            logger.info(f"Validando video {i}/{len(videos)}: {Path(video_path).name}")
            
            try:
                resultado = self.validar_video(
                    video_path,
                    model_path,
                    video_lines,
                    video_info.get('confidence_threshold', 0.68)
                )
                resultados.append(resultado)
            except Exception as e:
                logger.error(f"Error validando {video_path}: {e}", exc_info=True)
                resultados.append({
                    'video': Path(video_path).name,
                    'error': str(e),
                    'timestamp': datetime.now().isoformat()
                })
        
        return resultados
