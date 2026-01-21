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
from collections import defaultdict, Counter
import math

from utils.yolo_utils import load_model, track_video, detect_gpu_type
from utils.config_manager import get_config_manager

logger = logging.getLogger(__name__)


class ObjectTracker:
    """
    Tracker de objetos que mantiene historial de posiciones entre frames
    """
    
    def __init__(self, model_path: str, tracker_type: str = 'bytetrack', 
                 conf_threshold: float = 0.25, persist: bool = True,
                 device: Optional[int] = None):
        """
        Inicializa el tracker
        
        Args:
            model_path: Ruta al modelo YOLO
            tracker_type: Tipo de tracker ('bytetrack' o 'botsort')
            conf_threshold: Umbral de confianza para detecciones
            persist: Si True, mantiene tracks entre frames
            device: Dispositivo a usar (None para auto-detectar GPU)
        """
        self.model_path = model_path
        self.tracker_type = tracker_type
        self.conf_threshold = conf_threshold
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

        # Parámetros (defaults conservadores)
        self._id_max_gap_frames = int(self.config.get("traffic_analysis.tracking.id_max_gap_frames", 30))
        self._id_max_center_dist_px = float(self.config.get("traffic_analysis.tracking.id_max_center_dist_px", 80.0))
        self._id_min_iou = float(self.config.get("traffic_analysis.tracking.id_min_iou", 0.10))
        
        # Frame actual
        self.current_frame_number = 0
        
        logger.info(f"ObjectTracker inicializado con tracker: {tracker_type}, device: {self.device}")
    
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
            # Usar model.track() para tracking persistente
            results = self.model.track(
                source=frame,
                persist=self.persist,
                tracker=f'{self.tracker_type}.yaml',
                conf=self.conf_threshold,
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
                            'trajectory_length': len(self.track_history[track_id])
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
                            stable_cls_id = cls_id
                            if self.class_id_counts[stable_id]:
                                stable_cls_id = int(self.class_id_counts[stable_id].most_common(1)[0][0])
                            stable_class_name = result.names[stable_cls_id] if hasattr(result, 'names') else str(stable_cls_id)
                            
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
                                'raw_track_id': raw_id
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
                torch.cuda.empty_cache()
        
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
