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
from core.gates_counter import crossed_line, _determine_entrance_exit

logger = logging.getLogger(__name__)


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
                           fps: float = 30.0,
                           gates_config: Optional[List] = None) -> List[Dict]:
        """
        Analiza trayectorias y detecta movimientos RILSA
        
        Args:
            trajectories: Dict {track_id: [(x, y, t), ...]}
            track_info: Dict {track_id: {class_id, class_name, ...}}
            fps: Frames por segundo del video
            gates_config: Configuración de gates para conteo RILSA (opcional)
            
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

        # Solo usar análisis por gates - sistema de polígonos y líneas de entrada/salida eliminado
        if gates_config and len(gates_config) > 0:
            return self._analyze_with_gates(trajectories, track_info, fps, gates_config)
        
        # Si no hay configuración de gates, retornar lista vacía
        logger.warning("No hay configuración de gates. Por favor configura las líneas de gates antes de iniciar el análisis.")
        return []
    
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
    
    def _analyze_with_gates(self, trajectories: Dict[int, List], 
                           track_info: Dict[int, Dict],
                           fps: float,
                           gates_config: List) -> List[Dict]:
        """
        Analiza trayectorias usando configuración de gates con MÁQUINA DE ESTADOS
        para determinar origen-destino. Maneja correctamente vehículos grandes que
        cruzan múltiples líneas simultáneamente.
        
        Args:
            trajectories: Dict {track_id: [(x, y, t), ...]}
            track_info: Dict {track_id: {class_id, class_name, bbox?, ...}}
            fps: Frames por segundo del video
            gates_config: Lista de gates [(start, end, direction), ...]
            
        Returns:
            Lista de movimientos detectados
        """
        movements = []
        
        if not gates_config or len(gates_config) == 0:
            logger.warning("No hay configuración de gates, retornando lista vacía")
            return movements
        
        logger.info(f"Analizando con {len(gates_config)} líneas de gates (máquina de estados)")
        
        # Período de inmunidad después de un cruce (en frames)
        # Evita contar múltiples cruces cuando un vehículo grande cruza varias líneas a la vez
        IMMUNITY_FRAMES = 10  # ~0.33 segundos a 30fps
        
        for track_id, trajectory in trajectories.items():
            if not trajectory or len(trajectory) < 2:
                continue
            
            # Info del vehículo
            info = track_info.get(track_id, {})
            class_id = info.get('class_id', info.get('last_class_id', -1))
            class_name = info.get('class_name', info.get('last_class_name', 'unknown'))
            
            # Calcular área del bbox si está disponible (para reclasificación por tamaño)
            bbox_area = None
            frame_area = None
            if 'bbox' in info and info['bbox']:
                bbox = info['bbox']
                if len(bbox) >= 4:
                    x1, y1, x2, y2 = bbox[:4]
                    bbox_area = abs((x2 - x1) * (y2 - y1))
                    # Estimar área del frame (asumiendo resolución típica, se puede mejorar)
                    # Si tenemos información del frame, usarla; si no, usar estimación conservadora
                    frame_area = 1920 * 1080  # Resolución típica HD
            
            # Mapear clase con reclasificación por tamaño si es posible
            vehicle_type = self.vehicle_mapper.map_to_engineering_class(
                class_id, class_name, bbox_area, frame_area
            )
            
            # MÁQUINA DE ESTADOS para tracking de cruces
            # Estados: "sin_origen" -> "con_origen" -> "completado"
            state = "sin_origen"
            origin_direction = None
            destination_direction = None
            origin_frame = None
            destination_frame = None
            
            # Rastreo de último cruce para período de inmunidad
            last_cross_frame = None
            last_cross_direction = None
            
            prev_point = None
            for point in trajectory:
                x, y, t = point
                curr_point = (int(x), int(y))
                frame_number = int(t)
                
                if prev_point is None:
                    prev_point = curr_point
                    continue
                
                # Verificar si estamos en período de inmunidad
                in_immunity = False
                if last_cross_frame is not None:
                    frames_since_cross = frame_number - last_cross_frame
                    if frames_since_cross < IMMUNITY_FRAMES:
                        in_immunity = True
                
                # Verificar cruces con cada línea de gate
                for line_start, line_end, direction in gates_config:
                    if crossed_line(prev_point, curr_point, line_start, line_end):
                        # Si estamos en período de inmunidad, ignorar este cruce
                        if in_immunity:
                            logger.debug(f"Track {track_id}: Ignorando cruce en frame {frame_number} (inmunidad activa)")
                            continue
                        
                        # Determinar si es entrada o salida
                        is_entrance = _determine_entrance_exit(
                            direction, 'left_to_right',
                            prev_point, curr_point,
                            line_start, line_end
                        )
                        
                        # Actualizar estado según máquina de estados
                        if state == "sin_origen":
                            if is_entrance:
                                # Registrar origen
                                origin_direction = direction.upper()
                                origin_frame = frame_number
                                state = "con_origen"
                                last_cross_frame = frame_number
                                last_cross_direction = direction
                                logger.debug(f"Track {track_id}: Origen detectado: {origin_direction} (frame {frame_number})")
                        
                        elif state == "con_origen":
                            if not is_entrance:  # Es una salida
                                # Validar que el destino sea diferente al origen
                                if direction.upper() != origin_direction:
                                    destination_direction = direction.upper()
                                    destination_frame = frame_number
                                    state = "completado"
                                    last_cross_frame = frame_number
                                    logger.debug(f"Track {track_id}: Destino detectado: {destination_direction} (frame {frame_number})")
                                    break  # Ya tenemos origen y destino, salir del loop de gates
                                else:
                                    # Mismo origen y destino, ignorar (posible rebote)
                                    logger.debug(f"Track {track_id}: Ignorando salida en misma dirección que origen")
                            else:
                                # Nueva entrada mientras ya tenemos origen
                                # Esto puede pasar si el vehículo rebota o cambia de dirección
                                # Mantener el primer origen y actualizar inmunidad
                                last_cross_frame = frame_number
                                logger.debug(f"Track {track_id}: Nueva entrada detectada pero ya tenemos origen, manteniendo {origin_direction}")
                        
                        elif state == "completado":
                            # Ya completamos el movimiento, ignorar cruces adicionales
                            break
                
                # Si ya completamos, salir del loop de trayectoria
                if state == "completado":
                    break
                
                prev_point = curr_point
            
            # Si tenemos origen y destino válidos, crear movimiento
            if origin_direction and destination_direction and origin_direction != destination_direction:
                timestamp = self._frame_to_timestamp(origin_frame, fps)
                movement = {
                    'track_id': track_id,
                    'vehicle_type': vehicle_type,
                    'origin_zone': origin_direction,
                    'destination_zone': destination_direction,
                    'timestamp': timestamp,
                    'frame_number': origin_frame
                }
                movements.append(movement)
                logger.debug(f"Movimiento detectado: {track_id} {origin_direction}->{destination_direction} ({vehicle_type})")
            elif origin_direction and not destination_direction:
                logger.debug(f"Track {track_id}: Solo origen detectado ({origin_direction}), sin destino")
        
        logger.info(f"Total movimientos detectados con gates: {len(movements)}")
        return movements