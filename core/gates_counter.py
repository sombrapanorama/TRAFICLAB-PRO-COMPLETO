"""
Sistema de Conteo por Gates (Líneas de Conteo Multidireccional)
Todas las líneas cuentan todos los cruces independientemente de la dirección
Adecuado para análisis de tráfico en calles multidireccionales
"""

import cv2
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from collections import defaultdict
import logging
import torch
from PyQt6.QtCore import QThread, pyqtSignal

from utils.yolo_utils import load_model, predict_frame, extract_detections, track_video, verify_gpu_usage
from gui.gates_configurator import load_line_config
from core.gpu_monitor import GPUMonitor
from core.trajectory_behavior_analyzer import TrajectoryBehaviorAnalyzer
from core.behavior_pattern_learner import BehaviorPatternLearner
from core.behavior_classifier import BehaviorClassifier
from core.trajectory_stitcher import TrajectoryStitcher

logger = logging.getLogger(__name__)


def point_side_of_line(point: Tuple[int, int], line_start: Tuple[int, int], line_end: Tuple[int, int]) -> float:
    """
    Determina en qué lado de la línea está el punto.
    Retorna: >0 si está a un lado, <0 si está al otro, 0 si está en la línea
    """
    px, py = point
    x1, y1 = line_start
    x2, y2 = line_end
    
    # Ecuación: (y2 - y1) * (px - x1) - (x2 - x1) * (py - y1)
    return (y2 - y1) * (px - x1) - (x2 - x1) * (py - y1)


def crossed_line(prev_center: Tuple[int, int], curr_center: Tuple[int, int], 
                 line_start: Tuple[int, int], line_end: Tuple[int, int]) -> bool:
    """
    Verifica si el objeto cruzó la línea entre la posición previa y actual
    """
    prev_side = point_side_of_line(prev_center, line_start, line_end)
    curr_side = point_side_of_line(curr_center, line_start, line_end)
    
    # Si cambiaron de lado (signos diferentes), cruzó la línea
    if prev_side == 0 or curr_side == 0:
        return False  # No contar si está exactamente en la línea
    
    return (prev_side > 0 and curr_side < 0) or (prev_side < 0 and curr_side > 0)


def _determine_entrance_exit(direction: str, cross_direction: str,
                             prev_center: Tuple[int, int], curr_center: Tuple[int, int],
                             line_start: Tuple[int, int], line_end: Tuple[int, int]) -> bool:
    """
    Determina si un cruce es entrada o salida según la dirección de la línea.
    
    Args:
        direction: Dirección de la línea ('sur', 'norte', 'occidente', 'oriente', 'acceso_alterno')
        cross_direction: Dirección del cruce ('left_to_right' o 'right_to_left')
        prev_center: Posición anterior del objeto
        curr_center: Posición actual del objeto
        line_start: Punto inicial de la línea
        line_end: Punto final de la línea
    
    Returns:
        True si es entrada, False si es salida
    """
    # Calcular vector de la línea
    line_vec = (line_end[0] - line_start[0], line_end[1] - line_start[1])
    
    # Calcular vector del movimiento
    move_vec = (curr_center[0] - prev_center[0], curr_center[1] - prev_center[1])
    
    # Producto cruz para determinar orientación relativa
    cross_product = line_vec[0] * move_vec[1] - line_vec[1] * move_vec[0]
    
    # Para cada dirección, determinar entrada/salida según el sentido del movimiento
    # respecto a la línea
    
    if direction == 'sur':
        # Sur: entrada cuando viene del norte (movimiento hacia abajo en Y)
        # La línea típicamente es horizontal, entrada es cuando cruza de arriba hacia abajo
        return move_vec[1] > 0  # Movimiento hacia abajo = entrada al sur
    
    elif direction == 'norte':
        # Norte: entrada cuando viene del sur (movimiento hacia arriba en Y)
        return move_vec[1] < 0  # Movimiento hacia arriba = entrada al norte
    
    elif direction == 'occidente':
        # Occidente (Oeste): entrada cuando viene del este (movimiento hacia la izquierda en X)
        return move_vec[0] < 0  # Movimiento hacia la izquierda = entrada al occidente
    
    elif direction == 'oriente':
        # Oriente (Este): entrada cuando viene del oeste (movimiento hacia la derecha en X)
        return move_vec[0] > 0  # Movimiento hacia la derecha = entrada al oriente
    
    elif direction == 'acceso_alterno':
        # Acceso alterno: usar el sentido del producto cruz
        # Si el producto cruz es positivo, es entrada
        return cross_product > 0
    
    # Por defecto, usar el sentido del cruce
    return cross_direction == 'left_to_right'


class GatesCounter(QThread):
    """
    Worker thread para procesar video y contar objetos por cruce de líneas de gates
    TODAS las líneas cuentan TODOS los cruces (sin máquina de estados secuencial)
    """
    
    # Señales para comunicación con UI
    frame_processed = pyqtSignal(int, int, dict)  # (frame_idx, total_frames, frame_data)
    progress_updated = pyqtSignal(int, int, str)  # (processed, total, status)
    counting_finished = pyqtSignal(dict, dict, float, dict, dict, list, dict)  # (object_counts, line_cross_counts, video_duration, line_entrance_counts, line_exit_counts, track_events, model_classes)
    error_occurred = pyqtSignal(str)
    
    def __init__(self, video_path: str, model_path: str, lines_config: Optional[List] = None,
                 confidence_threshold: float = 0.68, show_preview: bool = False,
                 imgsz: Optional[int] = None, half: Optional[bool] = None,
                 enable_behavior_learning: bool = False, behavior_patterns_path: Optional[str] = None,
                 use_fallback_ids: bool = False, use_stitching: bool = True):
        super().__init__()
        self.video_path = Path(video_path)
        self.model_path = model_path
        self.lines_config = lines_config or []
        self.confidence_threshold = confidence_threshold
        self.show_preview = show_preview
        self.imgsz = imgsz  # Tamaño de imagen para optimización (None = auto)
        self.half = half  # FP16 para optimización (None = auto)
        self.enable_behavior_learning = enable_behavior_learning
        self.behavior_patterns_path = behavior_patterns_path
        # False = solo contar tracks con ID real de ByteTrack (evita inflar Ciclista/otros por IDs de respaldo)
        self.use_fallback_ids = use_fallback_ids
        # True = unir trayectorias rotas en post-producción para conteo más realista
        self.use_stitching = use_stitching
        
        self.model = None
        self.is_running = False
        self.should_stop = False

        # Clases del modelo YOLO (leídas desde el archivo .best)
        self.model_classes = {}  # class_id -> class_name

        # Resultados
        self.object_counts = defaultdict(int)  # class_id -> count
        self.line_cross_counts = defaultdict(lambda: defaultdict(int))  # direction -> class_id -> count
        self.line_entrance_counts = defaultdict(lambda: defaultdict(int))  # direction -> class_id -> count (entradas)
        self.line_exit_counts = defaultdict(lambda: defaultdict(int))  # direction -> class_id -> count (salidas)
        self.video_duration = 0.0
        self.track_events = []  # Lista de eventos IN/OUT con timestamp, coordenadas, ID y clase
        self.track_history = {}  # track_id -> [(x, y, frame, timestamp), ...] - Trayectorias completas para PKL
        self.track_info_final = {}  # track_id -> info completa - Para exportar a PKL
    
    def run(self):
        """Ejecuta el procesamiento del video"""
        self.is_running = True
        self.should_stop = False
        
        try:
            # Verificar GPU antes de cargar modelo
            gpu_monitor = GPUMonitor(force_gpu=True, stop_on_cpu=True)
            gpu_ok, mensaje = gpu_monitor.verify_and_force_gpu()
            if not gpu_ok:
                self.error_occurred.emit(f"GPU no disponible: {mensaje}")
                return
            
            logger.info(f"[GPU] {mensaje}")
            gpu_monitor.start_monitoring()

            # Optimización: cuDNN benchmark para elegir kernels más rápidos (más uso de GPU)
            if torch.backends.cudnn.is_available():
                torch.backends.cudnn.benchmark = True
                logger.info("[GPU] cuDNN benchmark activado (máximo rendimiento)")
            
            # Cargar modelo
            self.model = load_model(self.model_path, device=0)
            if not self.model:
                self.error_occurred.emit("No se pudo cargar el modelo")
                return

            # Obtener clases desde el modelo YOLO (desde el archivo .best)
            if hasattr(self.model, 'names') and self.model.names:
                self.model_classes = dict(self.model.names)  # class_id -> class_name
                logger.info(f"[MODELO] ✅ Clases cargadas desde {Path(self.model_path).name}: {list(self.model_classes.values())}")
            else:
                # Fallback a clases genéricas si no se pueden leer del modelo
                self.model_classes = {i: f"clase_{i}" for i in range(10)}  # Hasta 10 clases por defecto
                logger.warning(f"[MODELO] ⚠️ No se pudieron leer clases del modelo {Path(self.model_path).name}, usando clases genéricas")
            
            # FORZAR modelo a GPU explícitamente - CRÍTICO para rendimiento
            if not torch.cuda.is_available():
                self.error_occurred.emit("ERROR: GPU no disponible. El procesamiento requiere GPU.")
                logger.error("[GPU] ❌ GPU no disponible - abortando")
                return
            
            try:
                # Mover modelo a GPU explícitamente
                if hasattr(self.model, 'model'):
                    self.model.model = self.model.model.to('cuda:0')
                    logger.info("[GPU] ✅ Modelo movido explícitamente a GPU")
                
                # Verificar que esté en GPU
                if hasattr(self.model, 'model'):
                    for name, param in list(self.model.model.named_parameters())[:1]:  # Solo verificar primer parámetro
                        if param.device.type == 'cuda':
                            logger.info(f"[GPU] ✅ Verificado: modelo en GPU ({param.device})")
                        else:
                            logger.error(f"[GPU] ❌ ERROR: Modelo aún en {param.device.type} - abortando")
                            self.error_occurred.emit(f"ERROR: Modelo no está en GPU (está en {param.device.type})")
                            return
                
                # Verificar que el modelo esté usando GPU
                if not verify_gpu_usage(self.model, device=0):
                    logger.error("[GPU] ❌ Modelo no está usando GPU - abortando")
                    self.error_occurred.emit("ERROR: Modelo no está usando GPU")
                    return
                else:
                    logger.info("[GPU] ✅ Modelo cargado y usando GPU correctamente")
                    
                # Forzar limpieza de cache CPU para evitar uso de CPU
                torch.cuda.empty_cache()
                logger.info("[GPU] ✅ Cache GPU limpiado, listo para procesamiento exclusivo en GPU")
            except Exception as e:
                logger.error(f"[GPU] ❌ Error crítico moviendo modelo a GPU: {e}", exc_info=True)
                self.error_occurred.emit(f"ERROR crítico GPU: {str(e)}")
                return
            
            # Log estado inicial de GPU
            gpu_status = gpu_monitor.log_gpu_status()
            logger.info(f"[GPU] Memoria GPU: {gpu_status.get('memory_allocated_mb', 0):.2f} MB / {gpu_status.get('memory_total_mb', 0):.2f} MB")
            
            # Obtener información del video primero
            cap_info = cv2.VideoCapture(str(self.video_path))
            if not cap_info.isOpened():
                self.error_occurred.emit(f"No se pudo abrir el video: {self.video_path}")
                return
            
            fps = cap_info.get(cv2.CAP_PROP_FPS)
            total_frames = int(cap_info.get(cv2.CAP_PROP_FRAME_COUNT))
            width = int(cap_info.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap_info.get(cv2.CAP_PROP_FRAME_HEIGHT))
            
            # Corregir cálculo de duración con validación
            if fps > 0 and total_frames > 0:
                self.video_duration = total_frames / fps
            else:
                # Intentar método alternativo
                cap_info.set(cv2.CAP_PROP_POS_AVI_RATIO, 1)
                duration_seconds = cap_info.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
                if duration_seconds > 0:
                    self.video_duration = duration_seconds
                    fps = total_frames / duration_seconds if duration_seconds > 0 else fps
                    logger.warning(f"[VIDEO] FPS calculado desde duración: {fps:.2f}")
                else:
                    self.video_duration = 0
                    logger.warning(f"[VIDEO] ⚠️ No se pudo calcular duración del video (fps={fps}, frames={total_frames})")
            
            cap_info.release()
            
            # Logs detallados de información del video
            logger.info(f"[VIDEO] Procesando: {self.video_path.name}")
            logger.info(f"[VIDEO] Resolución: {width}x{height}, FPS: {fps:.2f}, Frames totales: {total_frames}")
            logger.info(f"[VIDEO] Duración: {self.video_duration:.2f} segundos ({self.video_duration/60:.2f} minutos)")
            
            # Inicializar sistema de aprendizaje de comportamiento si está habilitado
            if self.enable_behavior_learning:
                logger.info("[COMPORTAMIENTO] Inicializando sistema de aprendizaje de comportamiento")
                self.behavior_analyzer = TrajectoryBehaviorAnalyzer(fps=fps)
                self.pattern_learner = BehaviorPatternLearner(
                    fps=fps,
                    patterns_path=Path(self.behavior_patterns_path) if self.behavior_patterns_path else None
                )
                
                # Intentar cargar patrones existentes
                if self.pattern_learner.load_patterns():
                    logger.info("[COMPORTAMIENTO] ✅ Patrones existentes cargados")
                    # Crear clasificador con patrones cargados
                    self.behavior_classifier = BehaviorClassifier(self.pattern_learner)
                    logger.info("[COMPORTAMIENTO] ✅ Clasificador de comportamiento inicializado")
                else:
                    logger.info("[COMPORTAMIENTO] No hay patrones previos, se aprenderán nuevos")
            
            # FORZAR uso de GPU - verificar que CUDA esté disponible
            if not torch.cuda.is_available():
                self.error_occurred.emit("ERROR: GPU no disponible - el procesamiento requiere GPU")
                logger.error("[GPU] ❌ GPU no disponible - abortando")
                return
            
            # Tracking requiere frame secuencial: batch=1 para que ByteTrack asigne IDs correctamente.
            # Conf bajo (0.15) para que más detecciones entren al tracker y reciban track_id.
            track_conf = min(self.confidence_threshold, 0.15)  # ByteTrack necesita detecciones de baja conf para asociar
            logger.info(f"[TRACKING] conf={track_conf} para tracker (más detecciones con ID); batch=1 (tracking secuencial)")

            track_params = {
                'source': str(self.video_path),
                'conf': track_conf,  # Bajo para que ByteTrack asigne ID a más detecciones
                'persist': True,
                'verbose': False,
                'device': 0,
                'stream': True,
                'tracker': 'bytetrack.yaml',
                'batch': 1,  # Obligatorio: ByteTrack necesita frames secuenciales para tracking estable
            }

            # Agregar optimizaciones si están disponibles
            if self.imgsz is not None:
                track_params['imgsz'] = self.imgsz
            else:
                track_params['imgsz'] = 640
                logger.info("[OPTIMIZACIÓN] Usando imgsz=640 para máxima velocidad en GPU")

            if self.half is not None:
                track_params['half'] = self.half
            else:
                track_params['half'] = True
                logger.info("[OPTIMIZACIÓN] Usando FP16 (half=True) para máxima velocidad en GPU")
            
            # Optimización: cuando no hay gates, procesar cada N frames para velocidad
            frame_skip = 1 if self.lines_config else 2  # Procesar cada 2 frames sin gates (2x más rápido)
            if not self.lines_config:
                logger.info(f"[OPTIMIZACIÓN] Frame skip={frame_skip} (procesa cada {frame_skip} frames sin gates)")
            
            # Verificar GPU antes de procesar
            gpu_memory_before = torch.cuda.memory_allocated(0) / 1024**2
            logger.info(f"[GPU] Memoria GPU antes del tracking: {gpu_memory_before:.2f} MB")
            logger.info(f"[GPU] Procesando video completo en GPU con: device=0, imgsz={track_params.get('imgsz')}, half={track_params.get('half')}")
            
            # Sistema de tracking y conteo
            track_info = {}
            self.track_history = {}  # track_id -> [(x, y, frame, timestamp), ...] - Trayectorias completas para PKL
            self.unique_tracks_by_class = defaultdict(set)  # class_id -> set de track_ids únicos
            frame_idx = 0
            active_tracks_prev_frame = set()  # Para detectar entrada/salida del frame sin gates
            
            # Contadores de estadísticas para diagnóstico
            total_detections = 0
            detections_with_tracking = 0
            detections_without_tracking_total = 0
            frames_processed = 0
            fallback_id_counter = 0  # IDs de respaldo cuando el tracker no asigna ID

            logger.info(f"[CONTEO] Iniciando procesamiento - Modo: {'Con gates' if self.lines_config else 'Sin gates (vehículos únicos)'}")
            
            # Procesar video completo en GPU usando stream (MUCHO MÁS RÁPIDO)
            try:
                results_generator = self.model.track(**track_params)
                
                if not results_generator:
                    raise RuntimeError("No se pudo iniciar el tracking del video en GPU")
                
                # Verificar que se usó GPU
                gpu_memory_after = torch.cuda.memory_allocated(0) / 1024**2
                if gpu_memory_after > gpu_memory_before:
                    logger.info(f"[GPU] ✅ GPU está siendo utilizada (memoria: {gpu_memory_after:.2f} MB)")
                else:
                    logger.warning(f"[GPU] ⚠️ Posible uso de CPU - memoria GPU no aumentó")
                
                # Procesar resultados frame por frame desde el generador
                try:
                    for result in results_generator:
                        if self.should_stop:
                            break
                        
                        # IMPORTANTE: NO descartar frames del generador
                        # Procesar todos los frames para mantener tracking activo y contar todos los vehículos
                        current_time = frame_idx / fps if fps > 0 else 0
                        
                        if not result or not hasattr(result, 'boxes') or result.boxes is None:
                            frame_idx += 1
                            if frame_idx % 10 == 0:
                                self.progress_updated.emit(frame_idx, total_frames, f"Procesando... {frame_idx}/{total_frames}")
                            continue
                    
                        boxes = result.boxes
                        detections_without_tracking = 0
                        frames_processed += 1
                        active_tracks_this_frame = set()  # Tracks activos en este frame
                        
                        # Procesar cada detección con tracking
                        for i in range(len(boxes)):
                            total_detections += 1
                            
                            # Obtener track_id del resultado de tracking
                            # Patrón correcto: boxes.id es un tensor, acceder directamente sin len()
                            # Aplicando el mismo patrón que funciona en object_tracker.py
                            track_id = None
                            try:
                                if hasattr(boxes, 'id') and boxes.id is not None:
                                    # Acceder directamente al tensor - el índice i ya está validado por range(len(boxes))
                                    track_id_val = boxes.id[i]
                                    if track_id_val is not None:
                                        track_id = int(track_id_val.item())
                            except (IndexError, AttributeError, RuntimeError, TypeError) as e:
                                # Log error de extracción de track_id para diagnóstico
                                if frame_idx % 100 == 0:  # Log cada 100 frames para no saturar
                                    logger.warning(
                                        f"Frame {frame_idx}, detección {i}: Error extrayendo track_id: {e}. "
                                        f"boxes.id type: {type(boxes.id) if hasattr(boxes, 'id') else 'N/A'}, "
                                        f"boxes.id shape: {boxes.id.shape if hasattr(boxes, 'id') and boxes.id is not None and hasattr(boxes.id, 'shape') else 'N/A'}, "
                                        f"len(boxes): {len(boxes)}"
                                    )
                                track_id = None
                            
                            if track_id is None:
                                detections_without_tracking += 1
                                detections_without_tracking_total += 1
                                if self.use_fallback_ids:
                                    fallback_id_counter += 1
                                    track_id = -(1000000 + fallback_id_counter)  # ID de respaldo (puede inflar conteo)
                                else:
                                    continue  # Solo contar tracks estables de ByteTrack (conteo más realista)
                            
                            detections_with_tracking += 1
                            
                            # Extraer información de la detección
                            cls_id = int(boxes.cls[i])
                            bbox = boxes.xyxy[i].cpu().numpy()
                            class_id = cls_id
                            
                            # Calcular centro en píxeles
                            x1, y1, x2, y2 = bbox
                            center_px = (int((x1 + x2) / 2), int((y1 + y2) / 2))
                            
                            # Inicializar información del track si es nuevo
                            is_new_track = track_id not in track_info
                            if is_new_track:
                                track_info[track_id] = {
                                    'last_center': center_px,
                                    'class_id': class_id,
                                    'last_cross_direction': {},  # dict: line_idx -> dirección
                                    'entry_frame': frame_idx,
                                    'entry_time': current_time
                                }
                                # Inicializar historial de trayectoria para PKL
                                self.track_history[track_id] = []
                                # Registrar evento de entrada al frame (sin gates)
                                if not self.lines_config:
                                    self.track_events.append({
                                        'timestamp': current_time,
                                        'frame': frame_idx,
                                        'direccion': 'IN',
                                        'id_objeto': track_id,
                                        'clase': class_id,
                                        'x': center_px[0],
                                        'y': center_px[1],
                                        'line_direction': None
                                    })
                            else:
                                # Actualizar clase predominante
                                track_info[track_id]['class_id'] = class_id
                            
                            # Marcar track como activo en este frame
                            active_tracks_this_frame.add(track_id)
                            
                            # SIEMPRE rastrear vehículos únicos (con o sin gates)
                            # IMPORTANTE: Agregar TODOS los tracks para no perder vehículos
                            # El frame_skip solo afecta la velocidad de procesamiento, no el conteo
                            # Usar la clase predominante del track
                            final_class_id = track_info[track_id]['class_id']
                            # Agregar track a conjunto de vehículos únicos (set evita duplicados)
                            self.unique_tracks_by_class[final_class_id].add(track_id)
                            
                            # Verificar cruces de líneas
                            if self.lines_config:
                                prev_center = track_info[track_id]['last_center']
                                
                                for line_idx, (line_start, line_end, direction) in enumerate(self.lines_config):
                                    # direction es: 'sur', 'norte', 'occidente', 'oriente', 'acceso_alterno'
                                    if crossed_line(prev_center, center_px, line_start, line_end):
                                        # Determinar dirección del cruce (left_to_right o right_to_left)
                                        prev_side = point_side_of_line(prev_center, line_start, line_end)
                                        curr_side = point_side_of_line(center_px, line_start, line_end)
                                        
                                        if prev_side < 0 and curr_side > 0:
                                            cross_direction = 'left_to_right'
                                        elif prev_side > 0 and curr_side < 0:
                                            cross_direction = 'right_to_left'
                                        else:
                                            continue  # No es un cruce válido
                                        
                                        # Determinar si es entrada o salida según la dirección de la línea
                                        # y la dirección del cruce
                                        is_entrance = _determine_entrance_exit(direction, cross_direction, 
                                                                               prev_center, center_px, 
                                                                               line_start, line_end)
                                        
                                        # Evitar doble conteo: solo contar si cambió la dirección del cruce
                                        last_cross_direction = track_info[track_id]['last_cross_direction'].get(line_idx)
                                        
                                        if last_cross_direction is None or last_cross_direction != cross_direction:
                                            # NO contar aquí - solo registrar cruces para análisis de dirección
                                            # El conteo de vehículos únicos se hace al final usando unique_tracks_by_class
                                            self.line_cross_counts[direction][class_id] += 1
                                            
                                            # Contar entrada o salida
                                            if is_entrance:
                                                self.line_entrance_counts[direction][class_id] += 1
                                                event_direccion = 'IN'
                                            else:
                                                self.line_exit_counts[direction][class_id] += 1
                                                event_direccion = 'OUT'
                                            
                                            # Registrar evento IN/OUT con timestamp y coordenadas
                                            self.track_events.append({
                                                'timestamp': current_time,
                                                'frame': frame_idx,
                                                'direccion': event_direccion,
                                                'id_objeto': track_id,
                                                'clase': class_id,
                                                'x': center_px[0],
                                                'y': center_px[1],
                                                'line_direction': direction
                                            })
                                            
                                            # Guardar dirección del cruce
                                            track_info[track_id]['last_cross_direction'][line_idx] = cross_direction
                            
                            # Actualizar última posición
                            track_info[track_id]['last_center'] = center_px
                            
                            # Guardar punto de trayectoria para PKL (importante para calibración)
                            self.track_history[track_id].append({
                                'x': float(center_px[0]),
                                'y': float(center_px[1]),
                                'frame': frame_idx,
                                'timestamp': current_time
                            })
                        
                        # Detectar tracks que salieron del frame (sin gates)
                        if not self.lines_config and frame_idx > 0:
                            # Comparar tracks activos del frame anterior con los actuales
                            tracks_que_salieron = active_tracks_prev_frame - active_tracks_this_frame
                            for track_id_salio in tracks_que_salieron:
                                if track_id_salio in track_info:
                                    # Registrar evento de salida del frame
                                    track_data = track_info[track_id_salio]
                                    self.track_events.append({
                                        'timestamp': current_time,
                                        'frame': frame_idx,
                                        'direccion': 'OUT',
                                        'id_objeto': track_id_salio,
                                        'clase': track_data['class_id'],
                                        'x': track_data['last_center'][0],
                                        'y': track_data['last_center'][1],
                                        'line_direction': None
                                    })
                        
                        # Actualizar tracks del frame anterior para la próxima iteración
                        active_tracks_prev_frame = active_tracks_this_frame.copy()
                        
                        if detections_without_tracking > 0 and frame_idx % 500 == 0:
                            if self.use_fallback_ids:
                                logger.info(f"Frame {frame_idx}: {detections_without_tracking} detecciones con ID de respaldo.")
                            else:
                                logger.debug(f"Frame {frame_idx}: {detections_without_tracking} detecciones sin track (no se cuentan).")
                        
                        # Log periódico de estadísticas (cada 1000 frames)
                        if frame_idx % 1000 == 0 and frame_idx > 0:
                            logger.info(
                                f"[ESTADÍSTICAS] Frame {frame_idx}/{total_frames}: "
                                f"Detecciones totales: {total_detections}, "
                                f"Con tracking: {detections_with_tracking}, "
                                f"Sin tracking: {detections_without_tracking_total}, "
                                f"Tracks únicos: {sum(len(tracks) for tracks in self.unique_tracks_by_class.values())}"
                            )
                        
                        frame_idx += 1
                        
                        # Emitir progreso cada 10 frames
                        if frame_idx % 10 == 0 or frame_idx >= total_frames:
                            progress_pct = (frame_idx / total_frames * 100) if total_frames > 0 else 0
                            self.progress_updated.emit(frame_idx, total_frames, f"Procesando en GPU... {progress_pct:.1f}%")
                
                except StopIteration:
                    pass  # Generador terminó normalmente
                except Exception as e:
                    logger.error(f"Error procesando frame {frame_idx} desde generador GPU: {e}", exc_info=True)
                    self.error_occurred.emit(f"Error en procesamiento GPU: {str(e)}")
                    return
            
            except Exception as e:
                logger.error(f"Error en procesamiento GPU del video: {e}", exc_info=True)
                self.error_occurred.emit(f"Error en procesamiento GPU: {str(e)}")
                return
            
            # Guardar track_info final para exportación a PKL
            self.track_info_final = track_info.copy()
            
            # Post-producción: unir trayectorias rotas (mismo objeto, IDs distintos) para conteo realista
            if self.use_stitching and self.track_history and len(self.track_history) > 1:
                try:
                    trajectories_for_stitch = {}
                    for tid, history in self.track_history.items():
                        trajectories_for_stitch[tid] = [
                            (float(p['x']), float(p['y']), int(p.get('frame', 0)))
                            for p in history
                        ]
                    track_info_for_stitch = {}
                    for tid, info in track_info.items():
                        cid = info.get('class_id', -1)
                        track_info_for_stitch[tid] = {
                            'class_id': cid,
                            'class_name': self.model_classes.get(cid, f'clase_{cid}')
                        }
                    stitcher = TrajectoryStitcher(max_gap_frames=30, distance_threshold=100.0)
                    stitched_trajectories, stitched_track_info = stitcher.stitch_trajectories(
                        trajectories_for_stitch, track_info_for_stitch
                    )
                    # Convertir de vuelta a track_history y actualizar track_info
                    self.track_history = {}
                    for tid, traj in stitched_trajectories.items():
                        self.track_history[tid] = [
                            {'x': x, 'y': y, 'frame': t, 'timestamp': t / fps if fps and fps > 0 else 0}
                            for x, y, t in traj
                        ]
                    # Reconstruir track_info para los IDs que quedaron (con last_center y entry para eventos)
                    track_info = {}
                    for tid, traj in stitched_trajectories.items():
                        if not traj:
                            continue
                        info = stitched_track_info.get(tid, {})
                        first_pt, last_pt = traj[0], traj[-1]
                        track_info[tid] = {
                            'class_id': info.get('class_id', -1),
                            'last_center': (int(last_pt[0]), int(last_pt[1])),
                            'entry_frame': first_pt[2],
                            'entry_time': first_pt[2] / fps if fps and fps > 0 else 0,
                        }
                    # Reconstruir unique_tracks_by_class desde las trayectorias unidas
                    self.unique_tracks_by_class = defaultdict(set)
                    for tid in self.track_history.keys():
                        info = stitched_track_info.get(tid, {})
                        cid = info.get('class_id', -1)
                        self.unique_tracks_by_class[cid].add(tid)
                    self.track_info_final = track_info
                    logger.info(f"[STITCHING] Trayectorias unidas: {len(trajectories_for_stitch)} -> {len(stitched_trajectories)} tracks")
                except Exception as e:
                    logger.warning(f"[STITCHING] Error al unir trayectorias, usando conteo sin unir: {e}", exc_info=True)
            
            # Análisis de comportamiento y aprendizaje (si está habilitado)
            if self.enable_behavior_learning:
                logger.info("[COMPORTAMIENTO] Analizando comportamiento de trayectorias")
                self._analyze_behavior_and_learn(track_info, fps)
            
            # SIEMPRE contar vehículos únicos al final (con o sin gates)
            # Los vehículos únicos se cuentan por trayectorias (track_ids únicos)
            # Los gates solo se usan para determinar dirección y generar eventos IN/OUT
            logger.info("[CONTEO] Contando vehículos únicos por clase (trayectorias)")
            total_unique_vehicles = 0
            for class_id, track_ids in self.unique_tracks_by_class.items():
                self.object_counts[class_id] = len(track_ids)
                total_unique_vehicles += len(track_ids)
                logger.info(f"[CONTEO] Clase {class_id}: {len(track_ids)} vehículos únicos")
            logger.info(f"[CONTEO] TOTAL vehículos únicos: {total_unique_vehicles}")
            if self.lines_config:
                logger.info("[CONTEO] Con gates: Los cruces de líneas se registran en line_cross_counts para análisis de dirección")
                logger.info("[CONTEO] Pero el conteo principal (object_counts) es siempre vehículos únicos por trayectoria")
            
            # Log final de estadísticas
            logger.info("=" * 80)
            logger.info("[ESTADÍSTICAS FINALES]")
            logger.info(f"  Frames procesados: {frames_processed}")
            logger.info(f"  Detecciones totales: {total_detections}")
            logger.info(f"  Detecciones con tracking: {detections_with_tracking}")
            logger.info(f"  Detecciones sin tracking: {detections_without_tracking_total}")
            if total_detections > 0:
                tracking_rate = (detections_with_tracking / total_detections) * 100
                logger.info(f"  Tasa de tracking: {tracking_rate:.2f}%")
            logger.info("=" * 80)
            
            # Detener monitoreo GPU y obtener resumen
            gpu_monitor.stop_monitoring()
            gpu_summary = gpu_monitor.get_gpu_summary()
            if gpu_summary['gpu_used']:
                logger.info(f"[GPU] ✅ Procesamiento completado usando GPU (memoria promedio: {gpu_summary['avg_memory_mb']:.2f} MB)")
            else:
                logger.warning("[GPU] ⚠️ Procesamiento completado pero no se detectó uso de GPU")
            
            # Registrar eventos de salida final para tracks que aún estaban activos (sin gates)
            if not self.lines_config:
                for track_id, track_data in track_info.items():
                    # Si el track no tiene evento de salida, agregarlo
                    tiene_salida = any(
                        e['id_objeto'] == track_id and e['direccion'] == 'OUT' 
                        for e in self.track_events
                    )
                    if not tiene_salida:
                        self.track_events.append({
                            'timestamp': self.video_duration,
                            'frame': frame_idx - 1,
                            'direccion': 'OUT',
                            'id_objeto': track_id,
                            'clase': track_data['class_id'],
                            'x': track_data['last_center'][0],
                            'y': track_data['last_center'][1],
                            'line_direction': None
                        })
            
            # Emitir resultados finales
            self.counting_finished.emit(
                dict(self.object_counts),
                {k: dict(v) for k, v in self.line_cross_counts.items()},
                self.video_duration,
                {k: dict(v) for k, v in self.line_entrance_counts.items()},
                {k: dict(v) for k, v in self.line_exit_counts.items()},
                self.track_events,
                dict(self.model_classes)  # Clases del modelo YOLO
            )
            
            if self.lines_config:
                logger.info("Conteo por gates completado")
            else:
                logger.info("Conteo de vehículos únicos completado")
            
        except Exception as e:
            logger.error(f"Error en conteo por gates: {e}", exc_info=True)
            self.error_occurred.emit(f"Error: {str(e)}")
        finally:
            self.is_running = False
    
    def stop(self):
        """Detiene el procesamiento"""
        self.should_stop = True
    
    def _analyze_behavior_and_learn(self, track_info: Dict, fps: float):
        """
        Analiza comportamiento de trayectorias y aprende patrones
        
        Args:
            track_info: Información de tracks
            fps: FPS del video
        """
        try:
            # Agrupar trayectorias por clase
            trajectories_by_class = defaultdict(dict)
            yolo_classes = {}
            
            for track_id, history in self.track_history.items():
                if not history:
                    continue
                
                # Obtener clase YOLO del track
                track_data = track_info.get(track_id, {})
                class_id = track_data.get('class_id', -1)
                
                if class_id < 0:
                    continue
                
                # Agregar trayectoria al grupo de su clase
                trajectories_by_class[class_id][track_id] = history
                yolo_classes[track_id] = class_id
            
            if not trajectories_by_class:
                logger.warning("[COMPORTAMIENTO] No hay trayectorias para analizar")
                return
            
            logger.info(f"[COMPORTAMIENTO] Analizando {sum(len(t) for t in trajectories_by_class.values())} trayectorias en {len(trajectories_by_class)} clases")
            
            # Si hay clasificador (patrones cargados), validar clases
            if self.behavior_classifier:
                logger.info("[COMPORTAMIENTO] Validando clases usando comportamiento aprendido")
                validation_results = self.behavior_classifier.validate_batch(
                    {tid: self.track_history[tid] for tid in yolo_classes.keys()},
                    yolo_classes
                )
                
                # Guardar clases validadas
                corrections = 0
                for track_id, (validated_class, confidence, details) in validation_results.items():
                    self.validated_classes[track_id] = validated_class
                    
                    if details.get('correction_made', False):
                        corrections += 1
                        logger.debug(
                            f"[COMPORTAMIENTO] Track {track_id}: "
                            f"YOLO={yolo_classes[track_id]} → Validado={validated_class} "
                            f"(confianza: {confidence:.2f})"
                        )
                
                if corrections > 0:
                    logger.info(f"[COMPORTAMIENTO] ✅ {corrections} clasificaciones corregidas por comportamiento")
            
            # Aprender patrones de comportamiento
            logger.info("[COMPORTAMIENTO] Aprendiendo patrones de comportamiento")
            patterns = self.pattern_learner.learn_patterns(
                trajectories_by_class,
                track_info
            )
            
            # Guardar patrones aprendidos
            if self.behavior_patterns_path:
                self.pattern_learner.save_patterns(Path(self.behavior_patterns_path))
            else:
                self.pattern_learner.save_patterns()
            
            logger.info(f"[COMPORTAMIENTO] ✅ Patrones aprendidos para {len(patterns)} clases")
            
            # Extraer características para exportación
            for track_id, trajectory in self.track_history.items():
                try:
                    features = self.behavior_analyzer.extract_features(trajectory)
                    self.trajectory_features[track_id] = features
                except Exception as e:
                    logger.warning(f"[COMPORTAMIENTO] Error extrayendo características para track {track_id}: {e}")
            
            logger.info(f"[COMPORTAMIENTO] ✅ Características extraídas para {len(self.trajectory_features)} trayectorias")
            
        except Exception as e:
            logger.error(f"[COMPORTAMIENTO] Error en análisis de comportamiento: {e}", exc_info=True)
    
    def exportar_resultados_pkl(self, video_path: str, output_path: str, 
                                fps: Optional[float] = None) -> str:
        """
        Exporta resultados de tracking a archivo PKL con conteo, trayectorias y track_ids
        IMPORTANTE: Los track_ids son esenciales para la calibración del Factor K
        
        Args:
            video_path: Ruta al video procesado
            output_path: Ruta donde guardar el PKL
            fps: FPS del video (opcional, se calcula si no se proporciona)
            
        Returns:
            Ruta del archivo guardado
        """
        import pickle
        from collections import Counter
        
        # Obtener FPS si no se proporciona
        if fps is None or fps <= 0:
            import cv2
            cap = cv2.VideoCapture(str(video_path))
            if cap.isOpened():
                fps = cap.get(cv2.CAP_PROP_FPS)
                cap.release()
            else:
                fps = 30.0  # Default
        
        # Convertir trayectorias a formato simple (manteniendo track_ids)
        trayectorias = {}
        for track_id, history in self.track_history.items():
            trayectorias[track_id] = [
                {
                    'x': float(point['x']),
                    'y': float(point['y']),
                    'frame': int(point.get('frame', 0)),
                    'timestamp': float(point.get('timestamp', 0))
                }
                for point in history
            ]
        
        # Preparar información de tracks (track_ids con sus clases)
        track_info_pkl = {}
        for track_id, info in self.track_info_final.items():
            class_id = info.get('class_id', -1)
            class_name = self.model_classes.get(class_id, f'clase_{class_id}')
            track_info_pkl[track_id] = {
                'class_id': class_id,
                'class_name': class_name,
                'trajectory_length': len(self.track_history.get(track_id, [])),
                'entry_frame': info.get('entry_frame', 0),
                'entry_time': info.get('entry_time', 0.0),
                'last_seen': info.get('entry_time', 0.0)  # Usar entry_time como aproximación
            }
        
        # Calcular total_frames desde las trayectorias
        total_frames = 0
        if self.track_history:
            max_frame = max(
                (max((p.get('frame', 0) for p in hist), default=0) for hist in self.track_history.values()),
                default=0
            )
            total_frames = max_frame + 1  # +1 porque los frames empiezan en 0
        
        # Preparar datos para PKL (compatible con formato de object_tracker.py)
        resultados_pkl = {
            'video_path': str(video_path),
            'fps': float(fps),
            'total_frames': total_frames,
            'total_trayectorias': len(self.track_history),
            'total_conteo': sum(self.object_counts.values()),
            'conteo_por_clase': dict(self.object_counts),
            'trayectorias': trayectorias,  # track_id -> [(x, y, frame, timestamp), ...]
            'track_info': track_info_pkl,  # track_id -> {class_id, class_name, trajectory_length, ...}
            'track_events': self.track_events,  # Eventos IN/OUT con track_ids
            'line_cross_counts': {k: dict(v) for k, v in self.line_cross_counts.items()},
            'line_entrance_counts': {k: dict(v) for k, v in self.line_entrance_counts.items()},
            'line_exit_counts': {k: dict(v) for k, v in self.line_exit_counts.items()},
            'metadata': {
                'total_tracks': len(self.track_history),
                'total_detections': sum(len(history) for history in self.track_history.values()),
                'classes_detected': sorted(set(self.object_counts.keys())),
                'has_gates': len(self.lines_config) > 0,
                'unique_tracks_by_class': {
                    class_id: list(track_ids) 
                    for class_id, track_ids in self.unique_tracks_by_class.items()
                },
                'behavior_learning_enabled': self.enable_behavior_learning
            }
        }
        
        # Agregar datos de comportamiento si están disponibles
        if self.enable_behavior_learning:
            resultados_pkl['trajectory_features'] = self.trajectory_features
            resultados_pkl['validated_classes'] = self.validated_classes
            if self.pattern_learner:
                resultados_pkl['behavior_patterns'] = self.pattern_learner.get_all_patterns()

        # Guardar en PKL
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_file, 'wb') as f:
            pickle.dump(resultados_pkl, f)
        
        logger.info(f"✅ Resultados exportados a PKL: {output_file}")
        logger.info(f"   - Total trayectorias (track_ids únicos): {resultados_pkl['total_trayectorias']}")
        logger.info(f"   - Total conteo: {resultados_pkl['total_conteo']}")
        logger.info(f"   - Conteo por clase: {resultados_pkl['conteo_por_clase']}")
        logger.info(f"   - Track events (cruces): {len(self.track_events)}")
        logger.info(f"   ⚠️ IMPORTANTE: Los track_ids están guardados en 'trayectorias' y 'track_info' para calibración")
        
        return str(output_file)


def process_video_with_gates(video_path: str, model_path: str, 
                             lines_config: Optional[List] = None,
                             confidence_threshold: float = 0.68,
                             imgsz: Optional[int] = None,
                             half: Optional[bool] = None,
                             enable_behavior_learning: bool = False,
                             behavior_patterns_path: Optional[str] = None,
                             use_fallback_ids: bool = False,
                             use_stitching: bool = True) -> Tuple[Dict, Dict, float, Dict, Dict, List, Dict]:
    """
    Procesa un video y cuenta objetos por cruce de líneas de gates
    
    Args:
        video_path: Ruta al video
        model_path: Ruta al modelo YOLO
        lines_config: Lista de líneas [(start, end, type), ...] o None para cargar desde archivo
        confidence_threshold: Umbral de confianza para detecciones
        imgsz: Tamaño de imagen para optimización (None = auto, 640 recomendado para velocidad)
        half: Usar FP16 (None = auto, True recomendado para GPU)
    
    Returns:
        Tuple[object_counts, line_cross_counts, video_duration, line_entrance_counts, line_exit_counts, track_events, model_classes]
    """
    # Si no se proporciona lines_config, intentar cargar desde archivo
    if lines_config is None:
        lines_config = load_line_config(video_path)
        if lines_config is None:
            logger.warning(f"No se encontró configuración de líneas para {video_path}")
            lines_config = []
    
    # Optimización automática: si no hay gates y no se especifica imgsz, usar 640 para velocidad
    if imgsz is None and not lines_config:
        imgsz = 640
        logger.info("[OPTIMIZACIÓN] Sin gates detectado - usando imgsz=640 para máxima velocidad")
    
    # Optimización automática: si no se especifica half y hay GPU, usar FP16
    if half is None:
        import torch
        half = torch.cuda.is_available()
        if half:
            logger.info("[OPTIMIZACIÓN] GPU detectada - usando FP16 (half=True) para velocidad")
    
    # Crear contador y ejecutar
    counter = GatesCounter(video_path, model_path, lines_config, confidence_threshold, 
                           imgsz=imgsz, half=half,
                           enable_behavior_learning=enable_behavior_learning,
                           behavior_patterns_path=behavior_patterns_path,
                           use_fallback_ids=use_fallback_ids,
                           use_stitching=use_stitching)
    
    # Variables para capturar resultados
    result_counts = {}
    result_line_counts = {}
    result_duration = 0.0
    result_entrance_counts = {}
    result_exit_counts = {}
    result_track_events = []
    result_model_classes = {}
    error_msg = None
    
    def on_finished(obj_counts, line_counts, duration, entrance_counts, exit_counts, track_events, model_classes):
        nonlocal result_counts, result_line_counts, result_duration, result_entrance_counts, result_exit_counts, result_track_events, result_model_classes
        result_counts = obj_counts
        result_line_counts = line_counts
        result_duration = duration
        result_entrance_counts = entrance_counts
        result_exit_counts = exit_counts
        result_track_events = track_events
        result_model_classes = model_classes
    
    def on_error(msg):
        nonlocal error_msg
        error_msg = msg
    
    counter.counting_finished.connect(on_finished)
    counter.error_occurred.connect(on_error)
    
    counter.start()
    counter.wait()  # Esperar a que termine
    
    if error_msg:
        raise Exception(error_msg)
    
    return result_counts, result_line_counts, result_duration, result_entrance_counts, result_exit_counts, result_track_events, result_model_classes
