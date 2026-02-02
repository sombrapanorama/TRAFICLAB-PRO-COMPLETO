"""
Tracker de Objetos usando YOLO Tracking
Mantiene historial de objetos entre frames para análisis de trayectorias
"""

import cv2
import logging
import torch
from pathlib import Path
from typing import List, Dict, Optional, Tuple, Callable, Any
import json
import pickle
from collections import defaultdict, Counter
import math

from utils.yolo_utils import load_model, track_video, detect_gpu_type
from utils.config_manager import get_config_manager
from core.behavior_validator import BehaviorValidator
from core.unified_database_manager import UnifiedDatabaseManager

logger = logging.getLogger(__name__)


class ObjectTracker:
    """
    Tracker de objetos que mantiene historial de posiciones entre frames
    """
    
    def __init__(self, model_path: str, tracker_type: str = 'bytetrack', 
                 conf_threshold: float = 0.25, persist: bool = True,
                 device: Optional[int] = None,
                 conf_thresholds_by_class: Optional[Dict[int, float]] = None):
        """
        Inicializa el tracker
        
        Args:
            model_path: Ruta al modelo YOLO
            tracker_type: Tipo de tracker ('bytetrack' o 'botsort')
            conf_threshold: Umbral de confianza global para detecciones (usado si no hay umbrales por clase)
            persist: Si True, mantiene tracks entre frames
            device: Dispositivo a usar (None para auto-detectar GPU)
            conf_thresholds_by_class: Dict {class_id: threshold} para umbrales específicos por clase
        """
        self.model_path = model_path
        self.tracker_type = tracker_type
        self.conf_threshold = conf_threshold
        self.conf_thresholds_by_class = conf_thresholds_by_class or {}
        self.persist = persist
        self.config = get_config_manager()
        
        # Detectar y configurar dispositivo GPU
        if device is None:
            gpu_type, gpu_name, device_str = detect_gpu_type()
            if gpu_type and gpu_type != "CPU" and device_str != "cpu":
                self.device = 0 if device_str.startswith("cuda") else device_str
                logger.info(f"[GPU] ObjectTracker usando {gpu_type.upper()}: {gpu_name}")
            else:
                self.device = 'cpu'
                logger.warning("[CPU] GPU no disponible, usando CPU (más lento)")
        else:
            self.device = device
        
        # Cargar modelo con dispositivo explícito
        self.model = load_model(model_path, device=self.device)
        if not self.model:
            raise ValueError(f"No se pudo cargar modelo: {model_path}")
        
        # Historial de tracks: {track_id: [(x, y, t, frame_number), ...]}
        self.track_history = defaultdict(list)

        # Historial de clases por track (para estabilizar por mayoría)
        self.class_id_counts = defaultdict(Counter)
        
        # Tracks activos: {track_id: TrackInfo}
        self.active_tracks = {}

        # --- Estabilización de IDs (stitching) ---
        # ByteTrack puede cambiar IDs cuando un objeto se pierde y reaparece.
        # Esta capa intenta "anclar" el ID reasignando el nuevo raw_id al mismo stable_id
        # usando cercanía del centro e IoU del bbox dentro de una ventana de frames.
        self._raw_to_stable: Dict[int, int] = {}
        self._stable_last_bbox: Dict[int, List[float]] = {}
        self._stable_last_center: Dict[int, Tuple[float, float]] = {}
        self._stable_last_seen: Dict[int, int] = {}
        self._lost_stables: List[Dict[str, Any]] = []  # [{'stable_id', 'frame', 'bbox', 'center'}]

        # Parámetros (ajustados para vehículos grandes que pueden perderse temporalmente)
        # Aumentado de 30 a 90 frames (3 segundos a 30fps) para mantener IDs de buses/camiones
        self._id_max_gap_frames = int(self.config.get("traffic_analysis.tracking.id_max_gap_frames", 90))
        # Aumentada distancia máxima para vehículos grandes que se mueven lento
        self._id_max_center_dist_px = float(self.config.get("traffic_analysis.tracking.id_max_center_dist_px", 120.0))
        # IoU mínimo más permisivo para vehículos grandes con bboxes que cambian de tamaño
        self._id_min_iou = float(self.config.get("traffic_analysis.tracking.id_min_iou", 0.08))
        
        # Frame actual
        self.current_frame_number = 0
        
        # Behavior Validator (opcional)
        self.behavior_validator = None
        self._init_behavior_validator()
        
        # Buffer de ventanas para validación por comportamiento
        # {track_id: [ventana de últimos N frames]}
        self.trajectory_windows: Dict[int, List[Dict]] = defaultdict(list)
        
        # Unified Database (opcional, para trazabilidad)
        try:
            self.unified_db = UnifiedDatabaseManager(enabled=True)
        except Exception as e:
            logger.warning(f"No se pudo inicializar unified_db: {e}")
            self.unified_db = None
        
        # Información del video actual (para vínculos)
        self.current_video_id: Optional[str] = None
        self.current_video_path: Optional[Path] = None
        
        logger.info(f"ObjectTracker inicializado con tracker: {tracker_type}, device: {self.device}")
    
    def _init_behavior_validator(self):
        """Inicializa Behavior Validator si está habilitado"""
        try:
            validation_enabled = self.config.get("behavior_validation.enabled", False)
            if validation_enabled:
                model_version = self.config.get("behavior_validation.model_version", "v001")
                fps = 30.0  # Se puede obtener del video si está disponible
                
                self.behavior_validator = BehaviorValidator(fps=fps, model_version=model_version)
                if self.behavior_validator.is_loaded:
                    logger.info(f"Behavior Validator habilitado (modelo: {model_version})")
                else:
                    logger.warning("Behavior Validator habilitado pero modelo no cargado")
                    self.behavior_validator = None
            else:
                logger.debug("Behavior Validator deshabilitado")
        except Exception as e:
            logger.warning(f"Error al inicializar Behavior Validator: {e}")
            self.behavior_validator = None
    
    def process_frame(self, frame: cv2.Mat, frame_number: int = None) -> Dict:
        """
        Procesa un frame y actualiza el historial de tracks
        
        Args:
            frame: Frame de video (numpy array)
            frame_number: Número de frame (opcional, se auto-incrementa)
            
        Returns:
            Dict con tracks detectados:
            {
                'tracks': [
                    {
                        'track_id': int,
                        'bbox': [x1, y1, x2, y2],
                        'class_id': int,
                        'class_name': str,
                        'confidence': float,
                        'center': (x, y)
                    },
                    ...
                ],
                'frame_number': int
            }
        """
        if frame_number is None:
            self.current_frame_number += 1
            frame_number = self.current_frame_number
        else:
            self.current_frame_number = frame_number
        
        try:
            # Usar umbral mínimo global o el más bajo de los umbrales por clase
            min_conf = self.conf_threshold
            if self.conf_thresholds_by_class:
                min_conf = min(self.conf_threshold, min(self.conf_thresholds_by_class.values()))
            
            # Usar model.track() para tracking persistente
            # Usamos el umbral mínimo para capturar todas las detecciones, luego filtramos por clase
            results = self.model.track(
                source=frame,
                persist=self.persist,
                tracker=f'{self.tracker_type}.yaml',
                conf=min_conf,
                verbose=False
            )
            
            if not results or len(results) == 0:
                return {'tracks': [], 'frame_number': frame_number}
            
            result = results[0]
            tracks = []
            
            # Extraer información de tracks
            if hasattr(result, 'boxes') and result.boxes is not None:
                boxes = result.boxes
                
                # Verificar si hay track_ids
                if hasattr(boxes, 'id') and boxes.id is not None:
                    num_detections = len(boxes)
                    
                    for i in range(num_detections):
                        track_id = int(boxes.id[i].item()) if boxes.id[i] is not None else None
                        
                        if track_id is None:
                            continue
                        
                        # Bounding box
                        bbox = boxes.xyxy[i].cpu().numpy()
                        x1, y1, x2, y2 = bbox
                        
                        # Clase
                        cls_id = int(boxes.cls[i])
                        class_name = result.names[cls_id] if hasattr(result, 'names') else str(cls_id)
                        
                        # Confianza
                        conf = float(boxes.conf[i])
                        
                        # Aplicar umbral específico por clase si existe
                        if self.conf_thresholds_by_class and cls_id in self.conf_thresholds_by_class:
                            class_threshold = self.conf_thresholds_by_class[cls_id]
                            if conf < class_threshold:
                                continue  # Filtrar esta detección
                        elif conf < self.conf_threshold:
                            continue  # Usar umbral global si no hay umbral específico
                        
                        # Centro del objeto
                        center_x = (x1 + x2) / 2
                        center_y = (y1 + y2) / 2
                        
                        track_info = {
                            'track_id': track_id,
                            'bbox': [float(x1), float(y1), float(x2), float(y2)],
                            'class_id': cls_id,
                            'class_name': class_name,
                            'confidence': conf,
                            'center': (float(center_x), float(center_y))
                        }
                        
                        tracks.append(track_info)
                        
                        # Actualizar historial
                        self.track_history[track_id].append({
                            'x': float(center_x),
                            'y': float(center_y),
                            't': frame_number,
                            'frame_number': frame_number,
                            'bbox': [float(x1), float(y1), float(x2), float(y2)],
                            'class_id': cls_id,
                            'confidence': conf
                        })

                        # Actualizar conteo de clases por track (para clase estable)
                        self.class_id_counts[track_id][cls_id] += 1
                        # Elegir clase por mayoría para este track (estable)
                        stable_cls_id = cls_id
                        if self.class_id_counts[track_id]:
                            stable_cls_id = int(self.class_id_counts[track_id].most_common(1)[0][0])
                        stable_class_name = result.names[stable_cls_id] if hasattr(result, 'names') else str(stable_cls_id)
                        
                        # Actualizar track activo
                        self.active_tracks[track_id] = {
                            'last_seen': frame_number,
                            # Clase estable (por mayoría) para reportes/OD
                            'class_id': stable_cls_id,
                            'class_name': stable_class_name,
                            # Clase del último frame (útil para debug)
                            'last_class_id': cls_id,
                            'last_class_name': class_name,
                            'trajectory_length': len(self.track_history[track_id]),
                            # Bbox para reclasificación por tamaño
                            'bbox': [float(x1), float(y1), float(x2), float(y2)]
                        }
            
            return {
                'tracks': tracks,
                'frame_number': frame_number
            }
            
        except Exception as e:
            logger.error(f"Error al procesar frame {frame_number}: {e}", exc_info=True)
            return {'tracks': [], 'frame_number': frame_number}
    
    def process_video(self, video_path: str, output_dir: Optional[Path] = None,
                     progress_callback: Optional[Callable[[int, int], None]] = None,
                     preview_callback: Optional[Callable[[Any, int, int], None]] = None,
                     preview_stride: int = 30,
                     preview_with_boxes: bool = True) -> Dict:
        """
        Procesa un video completo y genera trayectorias usando método optimizado con GPU
        
        Args:
            video_path: Ruta al video
            output_dir: Directorio donde guardar trayectorias (opcional)
            progress_callback: Función callback(current_frame, total_frames) para actualizar progreso
            
        Returns:
            Dict con información de procesamiento:
            {
                'total_frames': int,
                'total_tracks': int,
                'trajectories': {track_id: [(x, y, t), ...]},
                'output_path': str (si se guardó)
            }
        """
        video_path = Path(video_path)
        if not video_path.exists():
            raise FileNotFoundError(f"Video no encontrado: {video_path}")
        
        # Guardar información del video para vínculos
        self.current_video_path = video_path
        self.current_video_id = video_path.stem
        
        # Obtener información del video
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"No se pudo abrir video: {video_path}")
        
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        
        logger.info(f"Procesando video: {video_path.name} ({total_frames} frames, {fps:.2f} fps)")
        logger.info(f"Usando dispositivo: {self.device}")
        
        # Resetear historial
        self.track_history = defaultdict(list)
        self.class_id_counts = defaultdict(Counter)
        self.active_tracks = {}
        self.current_frame_number = 0
        self.trajectory_windows = defaultdict(list)
        if self.behavior_validator:
            self.behavior_validator.reset_track_history(None)

        # Parámetros para validación por comportamiento en vivo
        window_size_frames = self.config.get("behavior_validation.window_size_frames", 60)
        min_frames_for_validation = self.config.get("behavior_validation.min_frames_for_validation", 20)
        min_consecutive_windows = self.config.get("behavior_validation.min_consecutive_windows", 3)

        # Resetear estabilización de IDs
        self._raw_to_stable = {}
        self._stable_last_bbox = {}
        self._stable_last_center = {}
        self._stable_last_seen = {}
        self._lost_stables = []
        
        # Obtener configuración de imagen size para optimización
        imgsz_config = self.config.get("extraction.output_resolution", [1920, 1080])
        # Usar el ancho como referencia, pero limitar a 1280 para velocidad
        # (mantiene calidad pero acelera procesamiento significativamente)
        if isinstance(imgsz_config, list):
            imgsz_optimized = min(imgsz_config[0], 1280)
        else:
            imgsz_optimized = 1280
        
        # Usar track_video optimizado que procesa directamente con GPU
        tracker_file = f'{self.tracker_type}.yaml'
        
        # Verificar y loggear uso de GPU
        if self.device != 'cpu' and torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            memory_before = torch.cuda.memory_allocated(0) / 1024**2  # MB
            logger.info(f"[GPU] Iniciando procesamiento de video en {gpu_name}")
            logger.info(f"[GPU] Memoria GPU antes: {memory_before:.2f} MB")
        
        # Procesar video con método optimizado usando GPU
        results_generator = track_video(
            model=self.model,
            video_path=str(video_path),
            conf=self.conf_threshold,
            device=self.device,
            persist=self.persist,
            tracker=tracker_file,
            imgsz=imgsz_optimized,
            half=(self.device != 'cpu')  # FP16 solo en GPU
        )
        
        if not results_generator:
            raise RuntimeError("No se pudo iniciar el tracking del video")
        
        # Procesar resultados frame por frame
        frame_number = 0
        processed_count = 0
        
        try:
            for result in results_generator:
                if result is None:
                    continue

                def _bbox_iou(a: List[float], b: List[float]) -> float:
                    ax1, ay1, ax2, ay2 = a
                    bx1, by1, bx2, by2 = b
                    inter_x1 = max(ax1, bx1)
                    inter_y1 = max(ay1, by1)
                    inter_x2 = min(ax2, bx2)
                    inter_y2 = min(ay2, by2)
                    iw = max(0.0, inter_x2 - inter_x1)
                    ih = max(0.0, inter_y2 - inter_y1)
                    inter = iw * ih
                    if inter <= 0:
                        return 0.0
                    area_a = max(0.0, (ax2 - ax1)) * max(0.0, (ay2 - ay1))
                    area_b = max(0.0, (bx2 - bx1)) * max(0.0, (by2 - by1))
                    denom = area_a + area_b - inter
                    return float(inter / denom) if denom > 0 else 0.0

                def _center_dist(c1: Tuple[float, float], c2: Tuple[float, float]) -> float:
                    return float(math.hypot(c1[0] - c2[0], c1[1] - c2[1]))

                def _purge_lost(now_frame: int):
                    if not self._lost_stables:
                        return
                    self._lost_stables = [
                        r for r in self._lost_stables
                        if (now_frame - int(r.get('frame', 0))) <= self._id_max_gap_frames
                    ]

                def _match_lost(now_frame: int, bbox: List[float], center: Tuple[float, float]) -> Optional[int]:
                    _purge_lost(now_frame)
                    best = None
                    best_score = -1.0
                    for r in self._lost_stables:
                        gap = now_frame - int(r.get('frame', 0))
                        if gap <= 0 or gap > self._id_max_gap_frames:
                            continue
                        r_center = r.get('center')
                        r_bbox = r.get('bbox')
                        if not r_center or not r_bbox:
                            continue
                        d = _center_dist(center, r_center)
                        if d > self._id_max_center_dist_px:
                            continue
                        iou = _bbox_iou(bbox, r_bbox)
                        if iou < self._id_min_iou:
                            continue
                        # Score simple: priorizar IoU y luego distancia
                        score = iou * 2.0 - (d / max(1.0, self._id_max_center_dist_px))
                        if score > best_score:
                            best_score = score
                            best = int(r['stable_id'])
                    if best is None:
                        return None
                    # Consumir el candidato para evitar reutilizarlo
                    self._lost_stables = [r for r in self._lost_stables if int(r.get('stable_id', -1)) != best]
                    return best
                
                # Extraer información de tracks del frame actual
                if hasattr(result, 'boxes') and result.boxes is not None:
                    boxes = result.boxes
                    
                    # Verificar si hay track_ids
                    if hasattr(boxes, 'id') and boxes.id is not None:
                        num_detections = len(boxes)

                        seen_stable_ids = set()
                        
                        for i in range(num_detections):
                            raw_id = int(boxes.id[i].item()) if boxes.id[i] is not None else None
                            
                            if raw_id is None:
                                continue
                            
                            # Bounding box
                            bbox = boxes.xyxy[i].cpu().numpy()
                            x1, y1, x2, y2 = bbox
                            bbox_list = [float(x1), float(y1), float(x2), float(y2)]
                            
                            # Clase
                            cls_id = int(boxes.cls[i])
                            class_name = result.names[cls_id] if hasattr(result, 'names') else str(cls_id)
                            
                            # Confianza
                            conf = float(boxes.conf[i])
                            
                            # Centro del objeto
                            center_x = (x1 + x2) / 2
                            center_y = (y1 + y2) / 2
                            center = (float(center_x), float(center_y))

                            # Resolver stable_id: si el raw_id ya estaba mapeado, usarlo;
                            # si no, intentar "coser" con un stable perdido; si no, usar raw_id.
                            stable_id = self._raw_to_stable.get(raw_id)
                            if stable_id is None:
                                matched = _match_lost(frame_number, bbox_list, center)
                                stable_id = matched if matched is not None else raw_id
                                self._raw_to_stable[raw_id] = stable_id

                            # Evitar colisiones (dos detecciones en el mismo frame al mismo stable_id)
                            if stable_id in seen_stable_ids:
                                # En este caso, no coser: mantener el raw_id como nuevo estable
                                stable_id = raw_id
                                self._raw_to_stable[raw_id] = stable_id
                            seen_stable_ids.add(stable_id)
                            
                            # Actualizar historial
                            self.track_history[stable_id].append({
                                'x': float(center_x),
                                'y': float(center_y),
                                't': frame_number,
                                'frame_number': frame_number,
                                'bbox': bbox_list,
                                'class_id': cls_id,
                                'confidence': conf,
                                'raw_track_id': raw_id
                            })

                            # Actualizar conteo de clases por track (para clase estable)
                            self.class_id_counts[stable_id][cls_id] += 1

                            # Validación en vivo por comportamiento: ventana de trayectoria y corrección
                            self.trajectory_windows[stable_id] = self.track_history[stable_id][-window_size_frames:]
                            if (self.behavior_validator and self.behavior_validator.is_loaded
                                    and len(self.trajectory_windows[stable_id]) >= min_frames_for_validation):
                                window_for_validator = [
                                    dict(p, t=p.get("frame_number", p.get("frame", 0)))
                                    for p in self.trajectory_windows[stable_id]
                                ]
                                final_class, was_corrected, _ = self.behavior_validator.validate_and_correct(
                                    stable_id, cls_id, conf, window_for_validator,
                                    len(self.track_history[stable_id])
                                )
                                if was_corrected:
                                    self.class_id_counts[stable_id][final_class] += min_consecutive_windows

                            stable_cls_id = cls_id
                            if self.class_id_counts[stable_id]:
                                stable_cls_id = int(self.class_id_counts[stable_id].most_common(1)[0][0])
                            stable_class_name = result.names[stable_cls_id] if hasattr(result, 'names') else str(stable_cls_id)
                            
                            # Calcular bbox promedio del historial para reclasificación por tamaño
                            bbox_avg = None
                            if self.track_history[stable_id]:
                                bboxes = [p.get('bbox') for p in self.track_history[stable_id] if p.get('bbox')]
                                if bboxes:
                                    # Usar el último bbox (más representativo del tamaño actual)
                                    bbox_avg = bboxes[-1]
                            
                            # Actualizar track activo
                            self.active_tracks[stable_id] = {
                                'last_seen': frame_number,
                                # Clase estable (por mayoría) para reportes/OD
                                'class_id': stable_cls_id,
                                'class_name': stable_class_name,
                                # Clase del último frame (útil para debug)
                                'last_class_id': cls_id,
                                'last_class_name': class_name,
                                'trajectory_length': len(self.track_history[stable_id]),
                                'raw_track_id': raw_id,
                                # Bbox para reclasificación por tamaño
                                'bbox': bbox_avg if bbox_avg else bbox_list
                            }

                            # Guardar última geometría para stitching
                            self._stable_last_bbox[stable_id] = bbox_list
                            self._stable_last_center[stable_id] = center
                            self._stable_last_seen[stable_id] = frame_number

                        # Marcar stables que se perdieron justo en este frame (para poder reasignar luego)
                        # Añadir a lista de "perdidos" todos los stables que no se vieron en este frame
                        # pero que se vieron recientemente.
                        for sid, last_seen in list(self._stable_last_seen.items()):
                            if sid in seen_stable_ids:
                                continue
                            if (frame_number - int(last_seen)) == 1:
                                bb = self._stable_last_bbox.get(sid)
                                cc = self._stable_last_center.get(sid)
                                if bb and cc:
                                    self._lost_stables.append({'stable_id': sid, 'frame': frame_number, 'bbox': bb, 'center': cc})
                
                frame_number += 1
                processed_count += 1
                
                # Actualizar progreso cada 10 frames o cuando se solicite
                if progress_callback and (processed_count % 10 == 0 or processed_count == 1):
                    progress_callback(processed_count, total_frames)

                # Vista previa (cada N frames)
                if preview_callback and preview_stride and (processed_count % int(preview_stride) == 0 or processed_count == 1):
                    try:
                        preview_img = None
                        if preview_with_boxes and hasattr(result, 'plot'):
                            preview_img = result.plot()  # ndarray BGR
                        elif hasattr(result, 'orig_img') and result.orig_img is not None:
                            preview_img = result.orig_img.copy()

                        # Construir tracks del frame para debug (IDs, clase, bbox, centro)
                        frame_tracks: List[Dict[str, Any]] = []
                        if hasattr(result, 'boxes') and result.boxes is not None:
                            boxes = result.boxes
                            if hasattr(boxes, 'id') and boxes.id is not None:
                                num_detections = len(boxes)
                                for i in range(num_detections):
                                    tid = int(boxes.id[i].item()) if boxes.id[i] is not None else None
                                    if tid is None:
                                        continue
                                    bbox = boxes.xyxy[i].cpu().numpy()
                                    x1, y1, x2, y2 = bbox
                                    cls_id = int(boxes.cls[i])
                                    class_name = result.names[cls_id] if hasattr(result, 'names') else str(cls_id)
                                    cx = float((x1 + x2) / 2)
                                    cy = float((y1 + y2) / 2)
                                    stable_id = self._raw_to_stable.get(tid, tid)
                                    frame_tracks.append({
                                        # ID estable para que el debug no “salte”
                                        'track_id': stable_id,
                                        'raw_track_id': tid,
                                        'class_id': cls_id,
                                        'class_name': class_name,
                                        'bbox': [float(x1), float(y1), float(x2), float(y2)],
                                        'center': (cx, cy),
                                    })

                        if preview_img is not None:
                            preview_callback({'frame': preview_img, 'tracks': frame_tracks}, processed_count, total_frames)
                    except Exception as e:
                        # No bloquear el tracking por fallos de preview, pero dejar rastro para depurar.
                        logger.debug(f"Fallo en generación de vista previa (frame={processed_count}): {e}", exc_info=True)
                
                # Log progreso cada 100 frames
                if processed_count % 100 == 0:
                    logger.info(f"Procesados {processed_count}/{total_frames} frames ({len(self.active_tracks)} tracks activos)")
        
        except Exception as e:
            logger.error(f"Error durante procesamiento de video: {e}", exc_info=True)
            raise
        finally:
            # Limpiar memoria GPU si se usó
            if self.device != 'cpu' and torch.cuda.is_available():
                memory_after = torch.cuda.memory_allocated(0) / 1024**2  # MB
                logger.info(f"[GPU] Memoria GPU después: {memory_after:.2f} MB")
                torch.cuda.empty_cache()
                logger.info(f"[GPU] Memoria GPU liberada")
        
        # Convertir historial a formato de trayectorias
        trajectories = {}
        for track_id, history in self.track_history.items():
            trajectories[track_id] = [
                (point['x'], point['y'], point['t']) 
                for point in history
            ]
        
        result = {
            'total_frames': processed_count,
            'total_tracks': len(self.track_history),
            'trajectories': trajectories,
            'active_tracks': dict(self.active_tracks)
        }
        
        # Guardar si se especificó output_dir
        if output_dir:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            
            output_file = output_dir / f"{video_path.stem}_trajectories.json"
            
            # Preparar datos para JSON
            json_data = {
                'video_path': str(video_path),
                'total_frames': processed_count,
                'total_tracks': len(self.track_history),
                'fps': fps,
                'trajectories': {
                    str(track_id): [
                        {'x': x, 'y': y, 't': t} 
                        for x, y, t in traj
                    ]
                    for track_id, traj in trajectories.items()
                },
                'track_info': {
                    str(track_id): info 
                    for track_id, info in self.active_tracks.items()
                }
            }
            
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(json_data, f, indent=2, ensure_ascii=False)
            
            result['output_path'] = str(output_file)
            logger.info(f"Trayectorias guardadas en: {output_file}")
            
            # Registrar vínculos de todas las trayectorias en unified_db
            if self.unified_db and self.unified_db.enabled:
                self._register_trajectory_links(trajectories, output_file)
            
            # Opcional: Unir tracks rotos (stitching)
            if self.config.get("tracking.enable_stitching", False):
                self.stitch_broken_tracks(trajectories, self.active_tracks)
        
        logger.info(f"Tracking completado: {processed_count} frames, {len(self.track_history)} tracks")
        return result
    
    def get_trajectory(self, track_id: int) -> List[Tuple[float, float, int]]:
        """
        Obtiene la trayectoria completa de un track
        
        Args:
            track_id: ID del track
            
        Returns:
            Lista de (x, y, frame_number)
        """
        if track_id not in self.track_history:
            return []
        
        return [
            (point['x'], point['y'], point['t'])
            for point in self.track_history[track_id]
        ]
    
    def _register_trajectory_links(self, trajectories: Dict[int, List[Tuple[float, float, int]]],
                                  trajectory_path: str):
        """
        Registra vínculos de todas las trayectorias en unified_db
        
        Args:
            trajectories: Dict {track_id: [(x, y, t), ...]}
            trajectory_path: Ruta al archivo de trayectorias
        """
        if not self.unified_db or not self.unified_db.enabled:
            return
        
        try:
            video_id = self.current_video_id or "unknown"
            
            # Registrar vínculos para cada track
            for track_id, trajectory in trajectories.items():
                if not trajectory:
                    continue
                
                # Obtener información del track desde active_tracks
                track_info = self.active_tracks.get(track_id, {})
                class_id = track_info.get('class_id', 0)
                confidence = 0.85  # Valor por defecto si no está disponible
                
                # Registrar vínculo para el primer frame de la trayectoria
                first_point = trajectory[0]
                frame_id = first_point[2] if len(first_point) > 2 else 0
                
                self.unified_db.create_link(
                    video_id=video_id,
                    frame_id=frame_id,
                    track_id=track_id,
                    yolo_class=class_id,
                    yolo_confidence=confidence,
                    trajectory_path=trajectory_path,
                    model_version=None  # Se puede obtener del modelo usado
                )
            
            logger.debug(f"Vínculos de trayectorias registrados: {len(trajectories)} tracks")
        
        except Exception as e:
            logger.warning(f"Error al registrar vínculos de trayectorias: {e}")
    
    def get_all_trajectories(self) -> Dict[int, List[Tuple[float, float, int]]]:
        """
        Obtiene todas las trayectorias
        
        Returns:
            Dict {track_id: [(x, y, t), ...]}
        """
        trajectories = {}
        for track_id, history in self.track_history.items():
            trajectories[track_id] = [
                (point['x'], point['y'], point['t'])
                for point in history
            ]
        return trajectories
    
    def clear_history(self):
        """Limpia el historial de tracks"""
        self.track_history = defaultdict(list)
        self.active_tracks = {}
        self.current_frame_number = 0
        logger.info("Historial de tracks limpiado")
    
    def stitch_broken_tracks(self, trajectories: Dict[int, List[Tuple[float, float, int]]],
                           track_info: Dict[int, Dict]) -> Dict[int, List[Tuple[float, float, int]]]:
        """
        Une tracks rotos usando TrajectoryStitcher (opcional)
        
        Args:
            trajectories: Dict {track_id: [(x, y, t), ...]}
            track_info: Dict {track_id: {class_id, class_name, ...}}
        
        Returns:
            Dict con trayectorias unidas
        """
        if not self.config.get("tracking.enable_stitching", False):
            return trajectories
        
        try:
            from core.trajectory_stitcher import TrajectoryStitcher
            
            max_gap = self.config.get("tracking.stitch_max_gap_frames", 30)
            distance_threshold = self.config.get("tracking.stitch_distance_threshold", 100.0)
            
            stitcher = TrajectoryStitcher(
                max_gap_frames=max_gap,
                distance_threshold=distance_threshold
            )
            
            stitched_trajectories, stitched_track_info = stitcher.stitch_trajectories(
                trajectories, track_info
            )
            
            # Actualizar track_history y active_tracks
            self.track_history = {}
            for track_id, traj in stitched_trajectories.items():
                self.track_history[track_id] = [
                    {'x': x, 'y': y, 't': t}
                    for x, y, t in traj
                ]
            
            self.active_tracks.update(stitched_track_info)
            
            logger.info(f"Stitching aplicado: {len(trajectories)} -> {len(stitched_trajectories)} tracks")
            
            return stitched_trajectories
        
        except Exception as e:
            logger.warning(f"Error al aplicar stitching: {e}", exc_info=True)
            return trajectories
    
    def exportar_resultados_pkl(self, video_path: str, output_path: str, 
                                fps: Optional[float] = None) -> str:
        """
        Exporta resultados de tracking a archivo PKL con conteo y trayectorias
        
        Args:
            video_path: Ruta al video procesado
            output_path: Ruta donde guardar el PKL
            fps: FPS del video (opcional, se calcula si no se proporciona)
            
        Returns:
            Ruta del archivo guardado
        """
        from collections import Counter
        
        # Calcular conteo por clase desde active_tracks
        conteo_por_clase = Counter()
        for track_id, track_info in self.active_tracks.items():
            class_id = track_info.get('class_id', -1)
            if class_id >= 0:
                conteo_por_clase[class_id] += 1
        
        # Convertir trayectorias a formato simple
        trayectorias = {}
        for track_id, history in self.track_history.items():
            trayectorias[track_id] = [
                {
                    'x': float(point['x']),
                    'y': float(point['y']),
                    'frame': int(point.get('frame_number', point.get('t', 0))),
                    'timestamp': float(point.get('t', 0)) / fps if fps and fps > 0 else 0.0
                }
                for point in history
            ]
        
        # Obtener FPS si no se proporciona
        if fps is None or fps <= 0:
            import cv2
            cap = cv2.VideoCapture(video_path)
            if cap.isOpened():
                fps = cap.get(cv2.CAP_PROP_FPS)
                cap.release()
            else:
                fps = 30.0  # Default
        
        # Preparar datos para PKL
        resultados_pkl = {
            'video_path': str(video_path),
            'fps': float(fps),
            'total_frames': self.current_frame_number,
            'total_trayectorias': len(self.track_history),
            'total_conteo': sum(conteo_por_clase.values()),
            'conteo_por_clase': dict(conteo_por_clase),
            'trayectorias': trayectorias,
            'track_info': {
                track_id: {
                    'class_id': info.get('class_id', -1),
                    'class_name': info.get('class_name', 'unknown'),
                    'trajectory_length': len(self.track_history.get(track_id, [])),
                    'last_seen': info.get('last_seen', 0)
                }
                for track_id, info in self.active_tracks.items()
            },
            'metadata': {
                'total_tracks': len(self.track_history),
                'total_detections': sum(len(history) for history in self.track_history.values()),
                'classes_detected': sorted(set(conteo_por_clase.keys()))
            }
        }
        
        # Guardar en PKL
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_file, 'wb') as f:
            pickle.dump(resultados_pkl, f)
        
        logger.info(f"Resultados exportados a PKL: {output_file}")
        logger.info(f"  - Total trayectorias: {resultados_pkl['total_trayectorias']}")
        logger.info(f"  - Total conteo: {resultados_pkl['total_conteo']}")
        logger.info(f"  - Conteo por clase: {resultados_pkl['conteo_por_clase']}")
        
        return str(output_file)
