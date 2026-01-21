"""
Analizador de Tráfico RILSA
Detecta cruces de zonas y calcula movimientos Origen-Destino
"""

import logging
from pathlib import Path
from typing import List, Dict, Optional
from datetime import datetime, timedelta
from collections import defaultdict
import pandas as pd

from core.object_tracker import ObjectTracker
from core.zone_manager import ZoneManager
from utils.vehicle_class_mapper import VehicleClassMapper

logger = logging.getLogger(__name__)

try:
    from shapely.geometry import Point
    SHAPELY_AVAILABLE = True
except ImportError:
    SHAPELY_AVAILABLE = False


class TrafficCounter:
    """
    Contador de tráfico que detecta movimientos RILSA
    """
    
    def __init__(self, zone_manager: ZoneManager, 
                 interval_minutes: int = 15):
        """
        Inicializa el contador de tráfico
        
        Args:
            zone_manager: Gestor de zonas
            interval_minutes: Intervalo de tiempo para agrupar conteos (minutos)
        """
        self.zone_manager = zone_manager
        self.interval_minutes = interval_minutes
        self.vehicle_mapper = VehicleClassMapper()
        
        # Registro de movimientos: {track_id: [movimientos]}
        self.movements = []
        
        logger.info(f"TrafficCounter inicializado (intervalo: {interval_minutes} min)")
    
    def analyze_trajectories(self, trajectories: Dict[int, List], 
                           track_info: Dict[int, Dict],
                           fps: float = 30.0) -> List[Dict]:
        """
        Analiza trayectorias y detecta movimientos RILSA
        
        Args:
            trajectories: Dict {track_id: [(x, y, t), ...]}
            track_info: Dict {track_id: {class_id, class_name, ...}}
            fps: Frames por segundo del video
            
        Returns:
            Lista de movimientos detectados:
            [
                {
                    'track_id': int,
                    'vehicle_type': str,
                    'origin_zone': str,
                    'destination_zone': str,
                    'timestamp': datetime,
                    'frame_number': int
                },
                ...
            ]
        """
        self.movements = []

        # -----------------------------
        # MODO NUEVO (recomendado): Polígonos direccionales OD
        # - Un polígono por brazo: Norte/Sur/Este/Oeste
        # - El primer polígono en el que entra un track define ORIGEN
        # - El siguiente polígono distinto (después de salir del origen) define DESTINO
        # - Se registra 1 movimiento por track
        # -----------------------------
        direction_polys = self.zone_manager.get_direction_polygons_filtered(include_disabled=False)
        if len(direction_polys) >= 2:
            logger.info(f"Conteo OD por polígonos activado: {len(direction_polys)} zonas direccionales")

            min_gap_frames = int(max(5, fps * 0.25))  # ~0.25s o 5 frames

            # Cache de eventos por track/polígono para evitar recalcular
            for track_id, trajectory in trajectories.items():
                if not trajectory:
                    continue

                # Info del vehículo (clase estable)
                info = track_info.get(track_id, {})
                class_id = info.get('class_id', info.get('last_class_id', -1))
                class_name = info.get('class_name', info.get('last_class_name', 'unknown'))
                vehicle_type = self.vehicle_mapper.map_to_engineering_class(class_id, class_name)

                # 1) Detectar primera "entrada" a cualquier polígono (origen)
                entry_candidates: List[tuple] = []  # (zone_id, frame)
                zone_events: Dict[str, List[Dict]] = {}

                for zid, z in direction_polys.items():
                    ev = self.zone_manager.check_polygon_entry(trajectory, zid) or []
                    zone_events[zid] = ev
                    for e in ev:
                        if e.get('event') == 'entry':
                            entry_candidates.append((zid, int(e.get('frame_number', 0))))

                # Si no hubo eventos, intentar fallback: si el track comienza ya dentro de un polígono,
                # considerar ese primer frame como "entry" (evita perder origen en tracks que arrancan dentro).
                # Usar buffer para vehículos grandes (buses/camiones)
                if (not entry_candidates) and SHAPELY_AVAILABLE and trajectory:
                    x0, y0, t0 = trajectory[0]
                    p0 = Point(float(x0), float(y0))
                    buffer_radius = 25.0  # mismo que en check_polygon_entry
                    for zid, z in direction_polys.items():
                        try:
                            if z.geometry is not None:
                                # Verificar si contiene el punto
                                if z.geometry.contains(p0):
                                    entry_candidates.append((zid, int(t0)))
                                else:
                                    # Si no contiene, intentar con buffer (para vehículos grandes)
                                    try:
                                        p0_buffered = p0.buffer(buffer_radius)
                                        if z.geometry.intersects(p0_buffered):
                                            entry_candidates.append((zid, int(t0)))
                                    except Exception:
                                        pass
                        except Exception:
                            continue

                if not entry_candidates:
                    continue

                origin_zone_id, origin_entry_frame = min(entry_candidates, key=lambda it: it[1])
                origin_zone = direction_polys[origin_zone_id]

                # 2) Detectar salida del origen (para evitar contar destino por superposición/jitter)
                origin_exit_frame = origin_entry_frame
                origin_exit_candidates = []
                for e in zone_events.get(origin_zone_id, []) or []:
                    if e.get('event') == 'exit':
                        fr = int(e.get('frame_number', 0))
                        if fr > origin_entry_frame + min_gap_frames:
                            origin_exit_candidates.append(fr)
                if origin_exit_candidates:
                    origin_exit_frame = min(origin_exit_candidates)
                else:
                    # Si no detectamos exit (p.ej. por ruido), usar un mínimo para no bloquear
                    origin_exit_frame = origin_entry_frame + min_gap_frames

                # 3) Destino = primera entrada a otro polígono después de salir del origen
                dest_candidates: List[tuple] = []  # (zone_id, frame)
                for zid, z in direction_polys.items():
                    if zid == origin_zone_id:
                        continue
                    for e in zone_events.get(zid, []) or []:
                        if e.get('event') != 'entry':
                            continue
                        fr = int(e.get('frame_number', 0))
                        if fr <= origin_exit_frame:
                            continue
                        dest_candidates.append((zid, fr))

                if not dest_candidates:
                    continue

                dest_zone_id, dest_entry_frame = min(dest_candidates, key=lambda it: it[1])
                dest_zone = direction_polys[dest_zone_id]

                # Regla: ignorar movimientos "mismo-mismo" por defecto
                origin_dir = (origin_zone.metadata.get('direction') if origin_zone.metadata else '') or ''
                dest_dir = (dest_zone.metadata.get('direction') if dest_zone.metadata else '') or ''
                if origin_dir and dest_dir and origin_dir.strip().lower() == dest_dir.strip().lower():
                    continue

                timestamp = self._frame_to_timestamp(dest_entry_frame, fps)
                self.movements.append({
                    'track_id': track_id,
                    'vehicle_type': vehicle_type,
                    'origin_zone': origin_zone.name,
                    'destination_zone': dest_zone.name,
                    'origin_zone_id': origin_zone_id,
                    'destination_zone_id': dest_zone_id,
                    'timestamp': timestamp,
                    'frame_number': dest_entry_frame,
                    'entry_frame': origin_entry_frame,
                    'exit_frame': dest_entry_frame
                })

            # Resumen por tipo de vehículo para debug
            if self.movements:
                import pandas as pd
                df_mov = pd.DataFrame(self.movements)
                by_type = df_mov['vehicle_type'].value_counts().to_dict()
                logger.info(f"Movimientos detectados (polígonos): {len(self.movements)}")
                logger.info(f"Desglose por tipo: {by_type}")
                # Log específico para buses/camiones
                buses_count = by_type.get('BUSES', 0)
                camiones_count = by_type.get('CAMIONES', 0)
                if buses_count > 0 or camiones_count > 0:
                    logger.info(f"✓ Buses detectados: {buses_count}, Camiones detectados: {camiones_count}")
                else:
                    logger.warning("⚠ No se detectaron buses ni camiones. Verifica que el modelo los detecte y que crucen los polígonos.")
            else:
                logger.warning("⚠ No se detectaron movimientos con polígonos.")
            return self.movements
        
        # Obtener líneas de entrada y salida habilitadas
        # (las deshabilitadas no se usan para conteo)
        entry_lines = self.zone_manager.get_entry_lines()
        exit_lines = self.zone_manager.get_exit_lines()
        
        logger.info(f"Líneas de entrada: {len(entry_lines)}, Líneas de salida: {len(exit_lines)}")
        
        # Analizar cada trayectoria
        for track_id, trajectory in trajectories.items():
            if not trajectory:
                continue
            
            # Obtener información del vehículo
            info = track_info.get(track_id, {})
            # Preferir clase estable por mayoría (ObjectTracker), caer a last si no existe
            class_id = info.get('class_id', info.get('last_class_id', -1))
            class_name = info.get('class_name', info.get('last_class_name', 'unknown'))
            vehicle_type = self.vehicle_mapper.map_to_engineering_class(class_id, class_name)
            
            # Buscar cruces de líneas de entrada/salida
            # Importante: registrar SOLO 1 movimiento por track para evitar combinaciones falsas
            # (antes se combinaban todas las entradas con todas las salidas, inflando ESTE-OESTE, etc.).
            entry_events = []
            for entry_zone_id, entry_zone in entry_lines.items():
                crossings = self.zone_manager.check_line_crossing(trajectory, entry_zone_id)
                for c in crossings or []:
                    entry_events.append((entry_zone_id, c['frame_number']))

            if not entry_events:
                continue

            # Elegir la entrada más temprana
            entry_zone_id, entry_frame = min(entry_events, key=lambda x: x[1])

            exit_events = []
            for exit_zone_id, exit_zone in exit_lines.items():
                crossings = self.zone_manager.check_line_crossing(trajectory, exit_zone_id)
                for c in crossings or []:
                    exit_events.append((exit_zone_id, c['frame_number']))

            if not exit_events:
                continue

            # Elegir la salida más temprana DESPUÉS de la entrada (con margen anti-ruido)
            min_gap_frames = int(max(5, fps * 0.25))  # ~0.25s o 5 frames
            valid_exits = [(zid, fr) for (zid, fr) in exit_events if fr > entry_frame + min_gap_frames]
            if not valid_exits:
                continue
            exit_zone_id, exit_frame = min(valid_exits, key=lambda x: x[1])

            entry_zone = entry_lines[entry_zone_id]
            exit_zone = exit_lines[exit_zone_id]

            # Timestamp basado en el frame de salida (para intervalos)
            timestamp = self._frame_to_timestamp(exit_frame, fps)

            movement = {
                'track_id': track_id,
                'vehicle_type': vehicle_type,
                'origin_zone': entry_zone.name,
                'destination_zone': exit_zone.name,
                'origin_zone_id': entry_zone_id,
                'destination_zone_id': exit_zone_id,
                'timestamp': timestamp,
                'frame_number': exit_frame,
                'entry_frame': entry_frame,
                'exit_frame': exit_frame
            }
            self.movements.append(movement)
        
        logger.info(f"Movimientos detectados: {len(self.movements)}")
        return self.movements
    
    def _frame_to_timestamp(self, frame_number: int, fps: float, 
                           start_time: Optional[datetime] = None) -> datetime:
        """
        Convierte número de frame a timestamp
        
        Args:
            frame_number: Número de frame
            fps: Frames por segundo
            start_time: Tiempo de inicio del video (opcional)
            
        Returns:
            Timestamp
        """
        if start_time is None:
            # Usar hora actual como referencia
            start_time = datetime.now().replace(second=0, microsecond=0)
        
        seconds = frame_number / fps if fps > 0 else 0
        return start_time + timedelta(seconds=seconds)
    
    def generate_rilsa_matrix(self, start_time: Optional[datetime] = None) -> pd.DataFrame:
        """
        Genera matriz RILSA (Origen-Destino) agrupada por intervalos
        
        Args:
            start_time: Tiempo de inicio del análisis (opcional)
            
        Returns:
            DataFrame con matriz RILSA:
            - Index: Intervalos de tiempo
            - Columns: Combinaciones de origen-destino-tipo_vehículo
        """
        if not self.movements:
            logger.warning("No hay movimientos para generar matriz RILSA")
            return pd.DataFrame()
        
        # Crear DataFrame
        df = pd.DataFrame(self.movements)
        
        # Agrupar por intervalos de tiempo
        df['time_bucket'] = pd.cut(
            pd.to_datetime(df['timestamp']),
            bins=pd.date_range(
                start=df['timestamp'].min(),
                end=df['timestamp'].max() + timedelta(minutes=self.interval_minutes),
                freq=f'{self.interval_minutes}min'
            ),
            include_lowest=True
        )
        
        # Crear columna combinada origen-destino-tipo
        df['movement'] = df.apply(
            lambda row: f"{row['origin_zone']}-{row['destination_zone']}-{row['vehicle_type']}",
            axis=1
        )
        
        # Crear tabla pivote
        pivot = pd.pivot_table(
            df,
            values='track_id',  # Contar tracks
            index='time_bucket',
            columns='movement',
            aggfunc='count',
            fill_value=0
        )
        
        return pivot
    
    def get_summary(self) -> Dict:
        """
        Obtiene resumen de análisis
        
        Returns:
            Dict con estadísticas
        """
        if not self.movements:
            return {
                'total_movements': 0,
                'vehicle_types': {},
                'origin_destinations': {}
            }
        
        df = pd.DataFrame(self.movements)
        
        vehicle_counts = df['vehicle_type'].value_counts().to_dict()
        od_counts = df.groupby(['origin_zone', 'destination_zone']).size().to_dict()
        
        return {
            'total_movements': len(self.movements),
            'vehicle_types': vehicle_counts,
            'origin_destinations': {f"{o}-{d}": count for (o, d), count in od_counts.items()}
        }
