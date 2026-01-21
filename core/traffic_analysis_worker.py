"""
Worker Thread para Análisis de Tráfico
Procesa video en segundo plano con tracking, conteo RILSA y detección de conflictos
"""

import logging
import cv2
import numpy as np
import torch
from pathlib import Path
from typing import Dict, Optional
from PyQt6.QtCore import QThread, pyqtSignal
from PyQt6.QtGui import QImage

from core.object_tracker import ObjectTracker
from core.zone_manager import ZoneManager
from core.traffic_analyser import TrafficCounter
from core.conflict_detector import ConflictDetector
from utils.config_manager import get_config_manager
from utils.vehicle_class_mapper import VehicleClassMapper

logger = logging.getLogger(__name__)

try:
    from shapely.geometry import Point
    SHAPELY_AVAILABLE = True
except ImportError:
    SHAPELY_AVAILABLE = False


class TrafficAnalysisWorker(QThread):
    """
    Worker thread para procesamiento de video en segundo plano
    """
    
    # Señales
    progress_updated = pyqtSignal(int, int, str)  # (current, total, status)
    tracking_finished = pyqtSignal(dict)  # {trajectories, track_info}
    analysis_finished = pyqtSignal(dict)  # {movements, conflicts, summary}
    preview_frame_ready = pyqtSignal(object, int, str)  # (QImage, frame_number, status)
    preview_log_line = pyqtSignal(str)  # texto para debug (entradas/salidas)
    error_occurred = pyqtSignal(str)
    finished = pyqtSignal()
    
    def __init__(self, video_path: str, model_path: str, zone_manager: ZoneManager,
                 fps: float = 30.0,
                 preview_enabled: bool = False,
                 preview_stride: int = 30,
                 preview_with_boxes: bool = True):
        """
        Inicializa el worker
        
        Args:
            video_path: Ruta al video
            model_path: Ruta al modelo YOLO
            zone_manager: Gestor de zonas
            fps: Frames por segundo del video
        """
        super().__init__()
        self.video_path = Path(video_path)
        self.model_path = model_path
        self.zone_manager = zone_manager
        self.fps = fps
        self.preview_enabled = preview_enabled
        self.preview_stride = preview_stride
        self.preview_with_boxes = preview_with_boxes
        self._vehicle_mapper = VehicleClassMapper()
        self._debug_prev_center = {}  # track_id -> (x,y)
        self._debug_state = {}  # track_id -> {'type': str, 'entry': {...}, 'exit': {...}}
        
        self.config = get_config_manager()
        self.should_stop = False
        
        # Resultados
        self.trajectories = {}
        self.track_info = {}
        self.movements = []
        self.conflicts = []
    
    def run(self):
        """Ejecuta el análisis completo con progreso continuo"""
        try:
            # Paso 1: Tracking (0-70% del progreso total)
            self.progress_updated.emit(0, 100, "Iniciando tracking con GPU...")
            self._perform_tracking()
            
            if self.should_stop:
                return
            
            # Paso 2: Análisis RILSA (70-90% del progreso total)
            self.progress_updated.emit(70, 100, "Analizando movimientos RILSA...")
            self._analyze_movements()
            
            if self.should_stop:
                return
            
            # NOTA: Detección de conflictos DESHABILITADA temporalmente
            # El algoritmo O(n²) es muy lento con muchos tracks (419 tracks = 87,571 pares)
            # TODO: Optimizar con KD-trees o limitar a tracks cercanos temporalmente
            # self.progress_updated.emit(80, 100, "Detectando conflictos viales...")
            # self._detect_conflicts()
            logger.info("Detección de conflictos DESHABILITADA (optimización pendiente)")
            self.conflicts = []  # Lista vacía por ahora
            
            if self.should_stop:
                return
            
            # Paso 3: Generar resumen (90-100% del progreso total)
            self.progress_updated.emit(90, 100, "Generando resumen...")
            summary = self._generate_summary()
            
            self.progress_updated.emit(100, 100, "Análisis completado")
            
            # Emitir resultados
            self.analysis_finished.emit({
                'movements': self.movements,
                'conflicts': self.conflicts,
                'summary': summary,
                'trajectories': self.trajectories,
                'track_info': self.track_info
            })
            
        except Exception as e:
            logger.error(f"Error en análisis de tráfico: {e}", exc_info=True)
            self.error_occurred.emit(str(e))
        finally:
            # Limpiar memoria GPU
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            self.finished.emit()
    
    def _perform_tracking(self):
        """Realiza tracking del video con GPU optimizado y progreso continuo"""
        try:
            # Detectar GPU primero
            from utils.yolo_utils import detect_gpu_type
            gpu_type, gpu_name, device_str = detect_gpu_type()
            
            if gpu_type and gpu_type != "CPU" and device_str != "cpu":
                device = 0 if device_str.startswith("cuda") else device_str
                logger.info(f"[GPU] Análisis de tráfico usando {gpu_type.upper()}: {gpu_name}")
            else:
                device = 'cpu'
                logger.warning("[CPU] GPU no disponible para análisis de tráfico")
            
            # Obtener configuración de tracking
            tracking_config = self.config.get("traffic_analysis.tracking", {})
            tracker_type = tracking_config.get("tracker_type", "bytetrack")
            conf_threshold = tracking_config.get("conf_threshold", 0.25)
            persist = tracking_config.get("persist", True)
            
            # Obtener información del video para calcular progreso
            cap = cv2.VideoCapture(str(self.video_path))
            if cap.isOpened():
                total_frames_video = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                cap.release()
            else:
                total_frames_video = 0
            
            # Crear tracker con dispositivo GPU explícito
            tracker = ObjectTracker(
                model_path=self.model_path,
                tracker_type=tracker_type,
                conf_threshold=conf_threshold,
                persist=persist,
                device=device  # Pasar dispositivo explícitamente
            )
            
            # Procesar video con callback de progreso continuo
            project_root = Path(__file__).parent.parent
            output_dir = project_root / "trajectories"

            if self.preview_enabled:
                self.preview_log_line.emit(f"[PREVIEW] Activo (cada {int(self.preview_stride)} frames)")
            
            def progress_callback(current_frame, total_frames):
                """Callback para actualizar progreso durante tracking"""
                if total_frames > 0:
                    # Tracking representa 0-60% del progreso total
                    progress = int((current_frame / total_frames) * 60)
                    active_tracks_count = len(tracker.active_tracks) if hasattr(tracker, 'active_tracks') else 0
                    status = f"Tracking: {current_frame}/{total_frames} frames ({active_tracks_count} tracks)"
                    self.progress_updated.emit(progress, 100, status)

            def _line_side(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
                # Signo del producto cruzado (A->B) x (A->P)
                return (bx - ax) * (py - ay) - (by - ay) * (px - ax)

            def preview_callback(payload, current_frame, total_frames):
                """Callback para enviar frames a la UI (debug)."""
                if not self.preview_enabled:
                    return
                try:
                    frame_bgr = payload['frame'] if isinstance(payload, dict) else payload
                    frame_tracks = payload.get('tracks', []) if isinstance(payload, dict) else []

                    # Detectar eventos de cruce (barato, sin shapely) usando el centro del bbox
                    # Nota: esto es para depuración visual y para descubrir por qué aparece ESTE-ESTE.
                    lines = [
                        z for _, z in self.zone_manager.get_all_zones().items()
                        if z.zone_type in ['entry_line', 'exit_line'] and z.points and len(z.points) >= 2
                        and (True if not z.metadata else z.metadata.get('enabled', True))
                    ]

                    # Zonas OD por polígonos (N/S/E/O) - para depurar el nuevo conteo por estado
                    direction_polys = self.zone_manager.get_direction_polygons_filtered(include_disabled=False)

                    for tr in frame_tracks:
                        tid = tr.get('track_id')
                        cx, cy = tr.get('center', (None, None))
                        if tid is None or cx is None or cy is None:
                            continue

                        cls_id = tr.get('class_id', -1)
                        cls_name = tr.get('class_name', 'unknown')
                        vtype = self._vehicle_mapper.map_to_engineering_class(cls_id, cls_name)

                        prev = self._debug_prev_center.get(tid)
                        self._debug_prev_center[tid] = (cx, cy)
                        if prev is None:
                            # Inicializar estado
                            if tid not in self._debug_state:
                                self._debug_state[tid] = {
                                    'type': vtype,
                                    'type_locked': None,
                                    'entry': None,
                                    'exit': None,
                                    # Estado OD por polígonos
                                    'poly_origin': None,
                                    'poly_origin_frame': None,
                                    'poly_counted': False,
                                    'poly_was_outside': False,
                                    'poly_last': None,
                                }
                            continue

                        px, py = prev
                        # Actualizar tipo por si cambia (mantener último)
                        if tid not in self._debug_state:
                            self._debug_state[tid] = {
                                'type': vtype,
                                'type_locked': None,
                                'entry': None,
                                'exit': None,
                                'poly_origin': None,
                                'poly_origin_frame': None,
                                'poly_counted': False,
                                'poly_was_outside': False,
                                'poly_last': None,
                            }
                        else:
                            # No “bailar” la clase en los logs: si ya se fijó al entrar, mantenerla.
                            if self._debug_state[tid].get('type_locked') is None:
                                self._debug_state[tid]['type'] = vtype

                        # --- Debug OD por polígonos: primer polígono = ORIGEN, segundo = DESTINO ---
                        if direction_polys and SHAPELY_AVAILABLE:
                            inside_poly_id = None
                            try:
                                p = Point(float(cx), float(cy))
                                for zid, z in direction_polys.items():
                                    if z.geometry is not None and z.geometry.contains(p):
                                        inside_poly_id = zid
                                        break
                            except Exception:
                                inside_poly_id = None

                            st = self._debug_state[tid]
                            last_poly = st.get('poly_last')
                            # Detectar entrada por transición None -> zid
                            if last_poly is None and inside_poly_id is not None:
                                # Lock tipo en el primer evento OD
                                if st.get('type_locked') is None:
                                    st['type_locked'] = st.get('type') or vtype

                                if st.get('poly_origin') is None:
                                    st['poly_origin'] = inside_poly_id
                                    st['poly_origin_frame'] = int(current_frame)
                                    st['poly_counted'] = False
                                    st['poly_was_outside'] = False
                                    o = direction_polys[inside_poly_id]
                                    odir = (o.metadata.get('direction') if o.metadata else '') or ''
                                    self.preview_log_line.emit(
                                        f"ORIGEN | track {tid} | {st['type_locked']} | {o.name} | dir {odir.upper()} | frame {int(current_frame)}"
                                    )
                                else:
                                    # Solo aceptar destino si el track fue visto fuera de zonas entre medio
                                    if (not st.get('poly_counted')) and st.get('poly_was_outside') and inside_poly_id != st.get('poly_origin'):
                                        o = direction_polys.get(st.get('poly_origin'))
                                        d = direction_polys.get(inside_poly_id)
                                        odir = ((o.metadata.get('direction') if (o and o.metadata) else '') or '').upper()
                                        ddir = ((d.metadata.get('direction') if (d and d.metadata) else '') or '').upper()
                                        movement = f"{odir}-{ddir}".upper()
                                        self.preview_log_line.emit(
                                            f"DESTINO | track {tid} | {st['type_locked']} | {o.name if o else 'ORIGEN'} -> {d.name if d else 'DEST'} | mov {movement} | frame {int(current_frame)}"
                                        )
                                        st['poly_counted'] = True
                                        st['poly_was_outside'] = False

                            # Marcar que estuvo fuera al menos una vez después del origen
                            if inside_poly_id is None and st.get('poly_origin') is not None and (not st.get('poly_counted')):
                                st['poly_was_outside'] = True

                            st['poly_last'] = inside_poly_id

                        for z in lines:
                            ax, ay = float(z.points[0][0]), float(z.points[0][1])
                            bx, by = float(z.points[1][0]), float(z.points[1][1])
                            s1 = _line_side(px, py, ax, ay, bx, by)
                            s2 = _line_side(cx, cy, ax, ay, bx, by)

                            # Evitar ruido en puntos casi colineales
                            eps = 1e-6
                            if abs(s1) < eps or abs(s2) < eps:
                                continue
                            crossed = (s1 > 0) != (s2 > 0)
                            if not crossed:
                                continue

                            st = self._debug_state[tid]
                            log_type = st.get('type_locked') or st.get('type') or vtype
                            # Registrar primera entrada
                            if z.is_entry_line() and st['entry'] is None:
                                st['entry'] = {'zone': z.name, 'dir': (z.metadata.get('direction') if z.metadata else ''), 'frame': int(current_frame)}
                                st['type_locked'] = log_type or vtype
                                self.preview_log_line.emit(f"ENTRÓ | track {tid} | {st['type_locked']} | {z.name} | frame {int(current_frame)}")
                            # Registrar primera salida posterior a entrada
                            if z.is_exit_line() and st['entry'] is not None and st['exit'] is None:
                                # evitar salida inmediata por ruido: al menos 5 frames después
                                if int(current_frame) <= int(st['entry']['frame']) + 5:
                                    continue
                                st['exit'] = {'zone': z.name, 'dir': (z.metadata.get('direction') if z.metadata else ''), 'frame': int(current_frame)}
                                movement = f"{st['entry']['dir']}-{st['exit']['dir']}".upper()
                                flag = " ⚠ ESTE-ESTE" if movement == "ESTE-ESTE" else ""
                                self.preview_log_line.emit(
                                    f"SALIÓ | track {tid} | {st.get('type_locked') or log_type or vtype} | {st['entry']['zone']} -> {z.name} | mov {movement} | frame {int(current_frame)}{flag}"
                                )

                    # Dibujar líneas de entrada/salida encima para depurar
                    overlay = frame_bgr.copy()
                    for _, z in self.zone_manager.get_all_zones().items():
                        if z.zone_type not in ['entry_line', 'exit_line']:
                            continue
                        if not z.points or len(z.points) < 2:
                            continue
                        enabled = True if not z.metadata else z.metadata.get('enabled', True)
                        color = (0, 255, 0) if z.is_entry_line() else (0, 0, 255)
                        if not enabled:
                            color = (160, 160, 160)
                        x1, y1 = int(z.points[0][0]), int(z.points[0][1])
                        x2, y2 = int(z.points[1][0]), int(z.points[1][1])
                        cv2.line(overlay, (x1, y1), (x2, y2), color, 3)
                        cv2.putText(overlay, z.name, (x1 + 5, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

                    # Dibujar polígonos OD (N/S/E/O)
                    if direction_polys:
                        for _, z in direction_polys.items():
                            if not z.points or len(z.points) < 3:
                                continue
                            enabled = True if not z.metadata else z.metadata.get('enabled', True)
                            direction = (z.metadata.get('direction') if z.metadata else '') or ''
                            if not enabled:
                                color = (160, 160, 160)
                            elif direction.lower().startswith('n'):
                                color = (255, 180, 0)  # Norte (BGR)
                            elif direction.lower().startswith('s'):
                                color = (180, 80, 255)  # Sur
                            elif direction.lower().startswith('e'):
                                color = (0, 200, 255)  # Este
                            elif direction.lower().startswith('o'):
                                color = (0, 140, 255)  # Oeste
                            else:
                                color = (0, 0, 255)
                            pts = [(int(p[0]), int(p[1])) for p in z.points]
                            if len(pts) >= 3:
                                cv2.polylines(overlay, [np.array(pts, dtype=np.int32)], True, color, 2)
                                cv2.putText(overlay, z.name, (pts[0][0] + 5, pts[0][1] - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

                    # Convertir a QImage (RGB)
                    rgb = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)
                    h, w, ch = rgb.shape
                    bytes_per_line = ch * w
                    qimg = QImage(rgb.data, w, h, bytes_per_line, QImage.Format.Format_RGB888).copy()
                    status = f"Preview: frame {current_frame}/{total_frames}"
                    self.preview_frame_ready.emit(qimg, int(current_frame), status)
                except Exception:
                    logger.debug("Fallo en preview_callback (worker)", exc_info=True)
            
            result = tracker.process_video(
                str(self.video_path),
                output_dir=output_dir,
                progress_callback=progress_callback,
                preview_callback=preview_callback if self.preview_enabled else None,
                preview_stride=self.preview_stride,
                preview_with_boxes=self.preview_with_boxes
            )
            
            self.trajectories = result.get('trajectories', {})
            self.track_info = result.get('active_tracks', {})
            
            # Emitir señal de tracking completado
            self.tracking_finished.emit({
                'trajectories': self.trajectories,
                'track_info': self.track_info,
                'total_tracks': result.get('total_tracks', 0),
                'total_frames': result.get('total_frames', 0)
            })
            
            logger.info(f"Tracking completado: {len(self.trajectories)} tracks")
            
        except Exception as e:
            logger.error(f"Error en tracking: {e}", exc_info=True)
            raise
    
    def _analyze_movements(self):
        """Analiza movimientos RILSA con progreso"""
        try:
            # Crear contador de tráfico
            rilsa_config = self.config.get("traffic_analysis.rilsa", {})
            interval_minutes = rilsa_config.get("interval_minutes", 15)
            
            counter = TrafficCounter(
                zone_manager=self.zone_manager,
                interval_minutes=interval_minutes
            )
            
            # Analizar trayectorias (60-80% del progreso)
            total_tracks = len(self.trajectories)
            processed = 0
            
            # Analizar trayectorias
            self.movements = counter.analyze_trajectories(
                trajectories=self.trajectories,
                track_info=self.track_info,
                fps=self.fps
            )
            
            # Actualizar progreso durante análisis
            self.progress_updated.emit(70, 100, f"Procesando {total_tracks} trayectorias...")
            
            logger.info(f"Movimientos detectados: {len(self.movements)}")
            
            # Completar progreso de análisis RILSA
            self.progress_updated.emit(80, 100, f"Análisis RILSA completado: {len(self.movements)} movimientos")
            
        except Exception as e:
            logger.error(f"Error en análisis de movimientos: {e}", exc_info=True)
            raise
    
    def _detect_conflicts(self):
        """Detecta conflictos viales con progreso"""
        try:
            # Obtener configuración de conflictos
            conflicts_config = self.config.get("traffic_analysis.conflicts", {})
            pet_threshold = conflicts_config.get("pet_threshold", 1.5)
            ttc_threshold = conflicts_config.get("ttc_threshold", 3.0)
            min_distance_px = conflicts_config.get("min_distance_px", 50)
            
            # Crear detector
            detector = ConflictDetector(
                pet_threshold=pet_threshold,
                ttc_threshold=ttc_threshold,
                min_distance_px=min_distance_px,
                fps=self.fps
            )
            
            # Actualizar progreso
            self.progress_updated.emit(82, 100, "Analizando interacciones entre vehículos...")
            
            # Detectar conflictos (80-95% del progreso)
            self.conflicts = detector.detect_conflicts(
                trajectories=self.trajectories,
                track_info=self.track_info
            )
            
            logger.info(f"Conflictos detectados: {len(self.conflicts)}")
            
            # Completar progreso de detección de conflictos
            self.progress_updated.emit(95, 100, f"Detección de conflictos completada: {len(self.conflicts)} conflictos")
            
        except Exception as e:
            logger.error(f"Error en detección de conflictos: {e}", exc_info=True)
            raise
    
    def _generate_summary(self) -> Dict:
        """Genera resumen del análisis"""
        try:
            # Resumen de movimientos
            movements_summary = {}
            if self.movements:
                import pandas as pd
                df = pd.DataFrame(self.movements)
                movements_summary = {
                    'total': len(self.movements),
                    'by_vehicle_type': df['vehicle_type'].value_counts().to_dict() if 'vehicle_type' in df.columns else {},
                    'by_origin_dest': df.groupby(['origin_zone', 'destination_zone']).size().to_dict() if all(col in df.columns for col in ['origin_zone', 'destination_zone']) else {}
                }
            
            # Resumen de conflictos
            conflicts_summary = {}
            if self.conflicts:
                import pandas as pd
                df = pd.DataFrame(self.conflicts)
                conflicts_summary = {
                    'total': len(self.conflicts),
                    'by_type': df['conflict_type'].value_counts().to_dict() if 'conflict_type' in df.columns else {},
                    'by_severity': df['severity'].value_counts().to_dict() if 'severity' in df.columns else {}
                }
            
            return {
                'trajectories': {
                    'total_tracks': len(self.trajectories),
                    'total_points': sum(len(traj) for traj in self.trajectories.values())
                },
                'movements': movements_summary,
                'conflicts': conflicts_summary
            }
            
        except Exception as e:
            logger.error(f"Error al generar resumen: {e}", exc_info=True)
            return {}
    
    def stop(self):
        """Detiene el procesamiento"""
        self.should_stop = True
