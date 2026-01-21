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
from PyQt6.QtCore import QThread, pyqtSignal

from utils.yolo_utils import load_model, predict_frame, extract_detections, track_video
from gui.gates_configurator import load_line_config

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
    counting_finished = pyqtSignal(dict, dict, float)  # (object_counts, line_cross_counts, video_duration)
    error_occurred = pyqtSignal(str)
    
    def __init__(self, video_path: str, model_path: str, lines_config: Optional[List] = None,
                 confidence_threshold: float = 0.68, show_preview: bool = False):
        super().__init__()
        self.video_path = Path(video_path)
        self.model_path = model_path
        self.lines_config = lines_config or []
        self.confidence_threshold = confidence_threshold
        self.show_preview = show_preview
        
        self.model = None
        self.is_running = False
        self.should_stop = False
        
        # Resultados
        self.object_counts = defaultdict(int)  # class_id -> count
        self.line_cross_counts = defaultdict(lambda: defaultdict(int))  # direction -> class_id -> count
        self.line_entrance_counts = defaultdict(lambda: defaultdict(int))  # direction -> class_id -> count (entradas)
        self.line_exit_counts = defaultdict(lambda: defaultdict(int))  # direction -> class_id -> count (salidas)
        self.video_duration = 0.0
    
    def run(self):
        """Ejecuta el procesamiento del video"""
        self.is_running = True
        self.should_stop = False
        
        try:
            # Cargar modelo
            self.model = load_model(self.model_path)
            if not self.model:
                self.error_occurred.emit("No se pudo cargar el modelo")
                return
            
            # Abrir video
            cap = cv2.VideoCapture(str(self.video_path))
            if not cap.isOpened():
                self.error_occurred.emit(f"No se pudo abrir el video: {self.video_path}")
                return
            
            fps = cap.get(cv2.CAP_PROP_FPS)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            self.video_duration = total_frames / fps if fps > 0 else 0
            
            logger.info(f"Procesando video: {self.video_path.name}")
            logger.info(f"Duración: {self.video_duration/60:.2f} minutos, Frames: {total_frames}")
            
            # Sistema de tracking y conteo
            # track_info: track_id -> {last_center, class_id, last_cross_direction}
            # last_cross_direction: dict[line_idx] -> dirección ('left_to_right' o 'right_to_left')
            track_info = {}
            frame_idx = 0
            
            while not self.should_stop:
                ret, frame = cap.read()
                if not ret:
                    break
                
                current_time = frame_idx / fps if fps > 0 else 0
                
                # Usar model.track() para obtener tracking (requerido para gates)
                # El sistema de gates necesita track_id para rastrear movimiento entre frames
                try:
                    results = self.model.track(
                        frame,
                        conf=self.confidence_threshold,
                        persist=True,
                        verbose=False
                    )
                    if not results or len(results) == 0:
                        frame_idx += 1
                        self.progress_updated.emit(frame_idx, total_frames, "Procesando...")
                        continue
                    
                    result = results[0] if isinstance(results, list) else results
                except Exception as e:
                    logger.error(f"Error en tracking del frame {frame_idx}: {e}", exc_info=True)
                    frame_idx += 1
                    self.progress_updated.emit(frame_idx, total_frames, "Error en tracking...")
                    continue
                
                # Extraer detecciones con tracking
                if not result or not hasattr(result, 'boxes') or result.boxes is None:
                    frame_idx += 1
                    self.progress_updated.emit(frame_idx, total_frames, "Procesando...")
                    continue
                
                boxes = result.boxes
                detections_without_tracking = 0
                
                # Procesar cada detección con tracking
                for i in range(len(boxes)):
                    # Obtener track_id del resultado de tracking
                    track_id = None
                    if hasattr(boxes, 'id') and boxes.id is not None and i < len(boxes.id):
                        track_id_val = boxes.id[i]
                        if track_id_val is not None:
                            track_id = int(track_id_val.item())
                    
                    if track_id is None:
                        # El sistema de gates requiere tracking para funcionar correctamente
                        detections_without_tracking += 1
                        continue
                    
                    # Extraer información de la detección
                    cls_id = int(boxes.cls[i])
                    bbox = boxes.xyxy[i].cpu().numpy()
                    class_id = cls_id
                    
                    # Calcular centro en píxeles
                    x1, y1, x2, y2 = bbox
                    center_px = (int((x1 + x2) / 2), int((y1 + y2) / 2))
                    
                    # Inicializar información del track si es nuevo
                    if track_id not in track_info:
                        track_info[track_id] = {
                            'last_center': center_px,
                            'class_id': class_id,
                            'last_cross_direction': {}  # dict: line_idx -> dirección
                        }
                    else:
                        # Actualizar clase predominante
                        track_info[track_id]['class_id'] = class_id
                    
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
                                    # CONTAR - TODAS las líneas cuentan todos los cruces
                                    self.object_counts[class_id] += 1
                                    self.line_cross_counts[direction][class_id] += 1
                                    
                                    # Contar entrada o salida
                                    if is_entrance:
                                        self.line_entrance_counts[direction][class_id] += 1
                                    else:
                                        self.line_exit_counts[direction][class_id] += 1
                                    
                                    # Guardar dirección del cruce
                                    track_info[track_id]['last_cross_direction'][line_idx] = cross_direction
                    
                    # Actualizar última posición
                    track_info[track_id]['last_center'] = center_px
                
                # Advertir si hay muchas detecciones sin tracking
                if detections_without_tracking > 0 and frame_idx % 100 == 0:
                    logger.warning(
                        f"Frame {frame_idx}: {detections_without_tracking} detecciones sin tracking. "
                        "El sistema de gates requiere tracking activo para contar correctamente."
                    )
                
                frame_idx += 1
                
                # Emitir progreso cada 10 frames
                if frame_idx % 10 == 0 or frame_idx == total_frames:
                    progress_pct = (frame_idx / total_frames * 100) if total_frames > 0 else 0
                    self.progress_updated.emit(frame_idx, total_frames, f"Procesando... {progress_pct:.1f}%")
            
            cap.release()
            
            # Emitir resultados finales
            self.counting_finished.emit(
                dict(self.object_counts),
                {k: dict(v) for k, v in self.line_cross_counts.items()},
                self.video_duration
            )
            
            logger.info("Conteo por gates completado")
            
        except Exception as e:
            logger.error(f"Error en conteo por gates: {e}", exc_info=True)
            self.error_occurred.emit(f"Error: {str(e)}")
        finally:
            self.is_running = False
    
    def stop(self):
        """Detiene el procesamiento"""
        self.should_stop = True


def process_video_with_gates(video_path: str, model_path: str, 
                             lines_config: Optional[List] = None,
                             confidence_threshold: float = 0.68) -> Tuple[Dict, Dict, float]:
    """
    Procesa un video y cuenta objetos por cruce de líneas de gates
    
    Args:
        video_path: Ruta al video
        model_path: Ruta al modelo YOLO
        lines_config: Lista de líneas [(start, end, type), ...] o None para cargar desde archivo
        confidence_threshold: Umbral de confianza para detecciones
    
    Returns:
        Tuple[object_counts, line_cross_counts, video_duration]
    """
    # Si no se proporciona lines_config, intentar cargar desde archivo
    if lines_config is None:
        lines_config = load_line_config(video_path)
        if lines_config is None:
            logger.warning(f"No se encontró configuración de líneas para {video_path}")
            lines_config = []
    
    # Crear contador y ejecutar
    counter = GatesCounter(video_path, model_path, lines_config, confidence_threshold)
    
    # Variables para capturar resultados
    result_counts = {}
    result_line_counts = {}
    result_duration = 0.0
    error_msg = None
    
    def on_finished(obj_counts, line_counts, duration):
        nonlocal result_counts, result_line_counts, result_duration
        result_counts = obj_counts
        result_line_counts = line_counts
        result_duration = duration
    
    def on_error(msg):
        nonlocal error_msg
        error_msg = msg
    
    counter.counting_finished.connect(on_finished)
    counter.error_occurred.connect(on_error)
    
    counter.start()
    counter.wait()  # Esperar a que termine
    
    if error_msg:
        raise Exception(error_msg)
    
    return result_counts, result_line_counts, result_duration
