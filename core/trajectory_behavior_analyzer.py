"""
Analizador de Comportamiento de Trayectorias
============================================

Extrae características de comportamiento de trayectorias para:
- Clasificación por comportamiento
- Validación de clases YOLO
- Aprendizaje de patrones
"""

import numpy as np
import logging
from typing import List, Dict, Tuple, Optional
from collections import defaultdict
from scipy.spatial.distance import euclidean
from scipy import stats
import math

from utils.trajectory_utils import calculate_velocity, calculate_acceleration, calculate_trajectory_statistics

logger = logging.getLogger(__name__)


class TrajectoryBehaviorAnalyzer:
    """
    Analiza el comportamiento de trayectorias para extraer características
    que permitan clasificar y validar vehículos por su movimiento
    """
    
    def __init__(self, fps: float = 30.0):
        """
        Inicializa el analizador
        
        Args:
            fps: Frames por segundo del video (para cálculos temporales)
        """
        self.fps = fps
    
    def extract_features(self, trajectory: List[Dict]) -> Dict:
        """
        Extrae características de comportamiento de una trayectoria
        
        Args:
            trajectory: Lista de puntos [(x, y, frame, timestamp), ...]
            
        Returns:
            Dict con características de comportamiento:
            {
                'movement_pattern': str,  # 'rectilinear', 'curved', 'zigzag', 'stationary'
                'velocity_pattern': str,  # 'constant', 'accelerating', 'decelerating', 'variable'
                'direction_pattern': str,  # 'horizontal', 'vertical', 'diagonal', 'mixed'
                'stop_patterns': int,  # Número de detenciones
                'avg_velocity': float,
                'max_velocity': float,
                'velocity_variance': float,
                'avg_acceleration': float,
                'acceleration_variance': float,
                'path_length': float,
                'straightness': float,  # 0-1, 1 = línea recta perfecta
                'direction_changes': int,  # Cambios significativos de dirección
                'curvature': float,  # Medida de curvatura promedio
                'duration': float,
                'bbox_size_avg': Optional[float],
                'bbox_size_variance': Optional[float]
            }
        """
        if len(trajectory) < 2:
            return self._default_features()
        
        # Convertir a formato (x, y, frame) para compatibilidad
        traj_points = [
            (point.get('x', 0), point.get('y', 0), point.get('frame', 0))
            for point in trajectory
        ]
        
        # Calcular estadísticas básicas
        stats = calculate_trajectory_statistics(traj_points, self.fps)
        
        # Calcular velocidades y aceleraciones
        velocities = calculate_velocity(traj_points, self.fps)
        accelerations = calculate_acceleration(traj_points, self.fps)
        
        # Extraer características
        features = {
            'avg_velocity': stats['avg_velocity'],
            'max_velocity': stats['max_velocity'],
            'avg_acceleration': stats['avg_acceleration'],
            'path_length': stats['length'],
            'duration': stats['duration'],
            'velocity_variance': float(np.var(velocities)) if velocities else 0.0,
            'acceleration_variance': float(np.var(accelerations)) if accelerations else 0.0,
        }
        
        # Patrón de movimiento
        features['movement_pattern'] = self._classify_movement_pattern(
            traj_points, velocities, stats
        )
        
        # Patrón de velocidad
        features['velocity_pattern'] = self._classify_velocity_pattern(
            velocities, accelerations
        )
        
        # Patrón de dirección
        features['direction_pattern'] = self._classify_direction_pattern(traj_points)
        
        # Patrones de detención
        features['stop_patterns'] = self._count_stops(velocities, traj_points)
        
        # Rectitud (straightness)
        features['straightness'] = self._calculate_straightness(traj_points)
        
        # Cambios de dirección
        features['direction_changes'] = self._count_direction_changes(traj_points)
        
        # Curvatura
        features['curvature'] = self._calculate_curvature(traj_points)
        
        # Tamaño de bbox (si está disponible)
        if trajectory and 'bbox_size' in trajectory[0]:
            bbox_sizes = [p.get('bbox_size', 0) for p in trajectory if 'bbox_size' in p]
            if bbox_sizes:
                features['bbox_size_avg'] = float(np.mean(bbox_sizes))
                features['bbox_size_variance'] = float(np.var(bbox_sizes))
            else:
                features['bbox_size_avg'] = None
                features['bbox_size_variance'] = None
        else:
            features['bbox_size_avg'] = None
            features['bbox_size_variance'] = None
        
        return features
    
    def _classify_movement_pattern(self, trajectory: List[Tuple], 
                                   velocities: List[float],
                                   stats: Dict) -> str:
        """Clasifica el patrón de movimiento"""
        if len(trajectory) < 3:
            return 'stationary'
        
        # Si la velocidad promedio es muy baja, estático
        if stats['avg_velocity'] < 5.0:  # píxeles/segundo
            return 'stationary'
        
        # Calcular rectitud
        straightness = self._calculate_straightness(trajectory)
        
        # Calcular cambios de dirección
        direction_changes = self._count_direction_changes(trajectory)
        
        # Si es muy recto, rectilíneo
        if straightness > 0.9:
            return 'rectilinear'
        
        # Si tiene muchos cambios de dirección, zigzag
        if direction_changes > len(trajectory) * 0.3:
            return 'zigzag'
        
        # Si tiene curvatura significativa, curvo
        curvature = self._calculate_curvature(trajectory)
        if curvature > 0.1:
            return 'curved'
        
        return 'mixed'
    
    def _classify_velocity_pattern(self, velocities: List[float],
                                  accelerations: List[float]) -> str:
        """Clasifica el patrón de velocidad"""
        if len(velocities) < 2:
            return 'constant'
        
        # Calcular tendencia de velocidad
        velocity_trend = np.polyfit(range(len(velocities)), velocities, 1)[0]
        
        # Calcular varianza de aceleración
        accel_var = np.var(accelerations) if accelerations else 0
        
        # Si la velocidad aumenta consistentemente
        if velocity_trend > 2.0:
            return 'accelerating'
        
        # Si la velocidad disminuye consistentemente
        if velocity_trend < -2.0:
            return 'decelerating'
        
        # Si la aceleración varía mucho, velocidad variable
        if accel_var > 100.0:
            return 'variable'
        
        return 'constant'
    
    def _classify_direction_pattern(self, trajectory: List[Tuple]) -> str:
        """Clasifica el patrón de dirección"""
        if len(trajectory) < 2:
            return 'mixed'
        
        # Calcular desplazamiento total
        start_x, start_y = trajectory[0][0], trajectory[0][1]
        end_x, end_y = trajectory[-1][0], trajectory[-1][1]
        
        dx = abs(end_x - start_x)
        dy = abs(end_y - start_y)
        
        # Si el movimiento es principalmente horizontal
        if dx > dy * 2:
            return 'horizontal'
        
        # Si el movimiento es principalmente vertical
        if dy > dx * 2:
            return 'vertical'
        
        # Si hay movimiento significativo en ambas direcciones
        if dx > 10 and dy > 10:
            return 'diagonal'
        
        return 'mixed'
    
    def _count_stops(self, velocities: List[float], 
                     trajectory: List[Tuple]) -> int:
        """Cuenta el número de detenciones (velocidad muy baja)"""
        if not velocities:
            return 0
        
        STOP_THRESHOLD = 3.0  # píxeles/segundo
        MIN_STOP_DURATION = 0.5  # segundos
        
        stops = 0
        in_stop = False
        stop_start_frame = 0
        
        for i, vel in enumerate(velocities):
            if vel < STOP_THRESHOLD:
                if not in_stop:
                    in_stop = True
                    stop_start_frame = trajectory[i][2] if i < len(trajectory) else 0
            else:
                if in_stop:
                    # Calcular duración de la detención
                    stop_end_frame = trajectory[i-1][2] if i > 0 else 0
                    stop_duration = (stop_end_frame - stop_start_frame) / self.fps
                    
                    if stop_duration >= MIN_STOP_DURATION:
                        stops += 1
                    in_stop = False
        
        # Verificar si termina en detención
        if in_stop and len(trajectory) > 0:
            stop_duration = (trajectory[-1][2] - stop_start_frame) / self.fps
            if stop_duration >= MIN_STOP_DURATION:
                stops += 1
        
        return stops
    
    def _calculate_straightness(self, trajectory: List[Tuple]) -> float:
        """
        Calcula la rectitud de una trayectoria (0-1)
        1 = línea recta perfecta, 0 = muy curvo
        """
        if len(trajectory) < 2:
            return 1.0
        
        # Distancia en línea recta del inicio al final
        start_point = trajectory[0][:2]
        end_point = trajectory[-1][:2]
        straight_distance = euclidean(start_point, end_point)
        
        if straight_distance == 0:
            return 0.0
        
        # Distancia total recorrida
        total_distance = 0.0
        for i in range(1, len(trajectory)):
            p1 = trajectory[i-1][:2]
            p2 = trajectory[i][:2]
            total_distance += euclidean(p1, p2)
        
        if total_distance == 0:
            return 1.0
        
        # Ratio de rectitud
        straightness = straight_distance / total_distance
        return float(np.clip(straightness, 0.0, 1.0))
    
    def _count_direction_changes(self, trajectory: List[Tuple], 
                                threshold: float = 30.0) -> int:
        """
        Cuenta cambios significativos de dirección (en grados)
        
        Args:
            threshold: Umbral mínimo de cambio de dirección en grados
        """
        if len(trajectory) < 3:
            return 0
        
        changes = 0
        prev_angle = None
        
        for i in range(1, len(trajectory)):
            p1 = trajectory[i-1][:2]
            p2 = trajectory[i][:2]
            
            # Calcular ángulo de dirección
            dx = p2[0] - p1[0]
            dy = p2[1] - p1[1]
            
            if dx == 0 and dy == 0:
                continue
            
            angle = math.degrees(math.atan2(dy, dx))
            
            if prev_angle is not None:
                # Calcular diferencia de ángulo
                angle_diff = abs(angle - prev_angle)
                # Normalizar a 0-180
                if angle_diff > 180:
                    angle_diff = 360 - angle_diff
                
                if angle_diff > threshold:
                    changes += 1
            
            prev_angle = angle
        
        return changes
    
    def _calculate_curvature(self, trajectory: List[Tuple]) -> float:
        """
        Calcula una medida de curvatura promedio
        Valores más altos = más curvo
        """
        if len(trajectory) < 3:
            return 0.0
        
        curvatures = []
        
        for i in range(1, len(trajectory) - 1):
            p1 = trajectory[i-1][:2]
            p2 = trajectory[i][:2]
            p3 = trajectory[i+1][:2]
            
            # Calcular curvatura usando tres puntos
            # Área del triángulo formado por los tres puntos
            area = abs((p2[0] - p1[0]) * (p3[1] - p1[1]) - 
                      (p3[0] - p1[0]) * (p2[1] - p1[1])) / 2.0
            
            # Distancias entre puntos
            d1 = euclidean(p1, p2)
            d2 = euclidean(p2, p3)
            d3 = euclidean(p1, p3)
            
            if d1 > 0 and d2 > 0 and d3 > 0:
                # Curvatura aproximada (área / producto de distancias)
                curvature = area / (d1 * d2 * d3 + 1e-6)
                curvatures.append(curvature)
        
        return float(np.mean(curvatures)) if curvatures else 0.0
    
    def _default_features(self) -> Dict:
        """Retorna características por defecto para trayectorias inválidas"""
        return {
            'movement_pattern': 'stationary',
            'velocity_pattern': 'constant',
            'direction_pattern': 'mixed',
            'stop_patterns': 0,
            'avg_velocity': 0.0,
            'max_velocity': 0.0,
            'velocity_variance': 0.0,
            'avg_acceleration': 0.0,
            'acceleration_variance': 0.0,
            'path_length': 0.0,
            'straightness': 0.0,
            'direction_changes': 0,
            'curvature': 0.0,
            'duration': 0.0,
            'bbox_size_avg': None,
            'bbox_size_variance': None
        }
    
    def extract_features_batch(self, trajectories: Dict[int, List[Dict]]) -> Dict[int, Dict]:
        """
        Extrae características de múltiples trayectorias
        
        Args:
            trajectories: Dict {track_id: [puntos]}
            
        Returns:
            Dict {track_id: características}
        """
        features_by_track = {}
        
        for track_id, trajectory in trajectories.items():
            try:
                features = self.extract_features(trajectory)
                features_by_track[track_id] = features
            except Exception as e:
                logger.warning(f"Error extrayendo características para track {track_id}: {e}")
                features_by_track[track_id] = self._default_features()
        
        return features_by_track
