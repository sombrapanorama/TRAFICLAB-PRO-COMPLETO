"""
Extractor de Features de Comportamiento
========================================

Convierte trayectorias en vectores numéricos de features para clasificación por comportamiento.

Features extraídas (20-25):
- Velocidad: v_mean, v_max, v_std, v_percentile_75
- Aceleración: a_mean, a_max, a_min, a_std
- Heading: turn_rate_mean, turn_rate_max, heading_std
- Curvatura: curvature_mean, curvature_std
- Rectitud: straightness_ratio
- Stop-and-go: stop_count, stop_time_ratio
- Suavidad: jerk_mean
- BBox: bbox_area_mean, bbox_area_std, aspect_ratio_mean, bbox_variation
- Duración: track_length_frames, time_visible_seconds
- Interacciones: min_distance_to_others, density_around
"""

import numpy as np
import logging
from typing import List, Dict, Optional, Tuple
from collections import defaultdict
from scipy.spatial.distance import euclidean
from scipy import stats

from utils.trajectory_utils import (
    calculate_velocity, 
    calculate_acceleration, 
    calculate_trajectory_statistics
)

logger = logging.getLogger(__name__)


class BehaviorFeatureExtractor:
    """
    Extrae características numéricas de comportamiento de trayectorias
    """
    
    def __init__(self, fps: float = 30.0):
        """
        Inicializa el extractor de features
        
        Args:
            fps: Frames por segundo del video (para cálculos temporales)
        """
        self.fps = fps
    
    def extract_features(self, trajectory_window: List[Dict]) -> Dict[str, float]:
        """
        Extrae features de una ventana de trayectoria
        
        Args:
            trajectory_window: Lista de puntos de trayectoria, cada uno con:
                {
                    'x': float, 'y': float, 't': int (frame),
                    'bbox': Optional[List[float]],  # [x1, y1, x2, y2]
                    'class_id': Optional[int],
                    'confidence': Optional[float]
                }
        
        Returns:
            Dict con features ordenadas (mismo orden siempre)
        """
        if len(trajectory_window) < 2:
            return self._default_features()
        
        # Convertir a formato (x, y, t) para compatibilidad con trajectory_utils
        traj_points = [
            (point.get('x', 0), point.get('y', 0), point.get('t', point.get('frame', 0)))
            for point in trajectory_window
        ]
        
        features = {}
        
        # 1. Features de Velocidad (4 features)
        velocities = calculate_velocity(traj_points, self.fps)
        if velocities:
            features['v_mean'] = float(np.mean(velocities))
            features['v_max'] = float(np.max(velocities))
            features['v_std'] = float(np.std(velocities)) if len(velocities) > 1 else 0.0
            features['v_percentile_75'] = float(np.percentile(velocities, 75))
        else:
            features['v_mean'] = 0.0
            features['v_max'] = 0.0
            features['v_std'] = 0.0
            features['v_percentile_75'] = 0.0
        
        # 2. Features de Aceleración (4 features)
        accelerations = calculate_acceleration(traj_points, self.fps)
        if accelerations:
            features['a_mean'] = float(np.mean(accelerations))
            features['a_max'] = float(np.max(accelerations))
            features['a_min'] = float(np.min(accelerations))
            features['a_std'] = float(np.std(accelerations)) if len(accelerations) > 1 else 0.0
        else:
            features['a_mean'] = 0.0
            features['a_max'] = 0.0
            features['a_min'] = 0.0
            features['a_std'] = 0.0
        
        # 3. Features de Heading/Cambios de dirección (3 features)
        headings = self._calculate_headings(traj_points)
        if headings:
            turn_rates = self._calculate_turn_rates(headings)
            features['turn_rate_mean'] = float(np.mean(turn_rates)) if turn_rates else 0.0
            features['turn_rate_max'] = float(np.max(turn_rates)) if turn_rates else 0.0
            features['heading_std'] = float(np.std(headings)) if len(headings) > 1 else 0.0
        else:
            features['turn_rate_mean'] = 0.0
            features['turn_rate_max'] = 0.0
            features['heading_std'] = 0.0
        
        # 4. Features de Curvatura (2 features)
        curvatures = self._calculate_curvatures(traj_points)
        if curvatures:
            features['curvature_mean'] = float(np.mean(curvatures))
            features['curvature_std'] = float(np.std(curvatures)) if len(curvatures) > 1 else 0.0
        else:
            features['curvature_mean'] = 0.0
            features['curvature_std'] = 0.0
        
        # 5. Feature de Rectitud (1 feature)
        features['straightness_ratio'] = self._calculate_straightness_ratio(traj_points)
        
        # 6. Features de Stop-and-go (2 features)
        stop_features = self._calculate_stop_features(traj_points, velocities)
        features['stop_count'] = stop_features['stop_count']
        features['stop_time_ratio'] = stop_features['stop_time_ratio']
        
        # 7. Feature de Suavidad (1 feature)
        features['jerk_mean'] = self._calculate_jerk_mean(accelerations)
        
        # 8. Features de BBox (4 features)
        bbox_features = self._calculate_bbox_features(trajectory_window)
        features['bbox_area_mean'] = bbox_features['area_mean']
        features['bbox_area_std'] = bbox_features['area_std']
        features['aspect_ratio_mean'] = bbox_features['aspect_ratio_mean']
        features['bbox_variation'] = bbox_features['variation']
        
        # 9. Features de Duración (2 features)
        features['track_length_frames'] = float(len(trajectory_window))
        features['time_visible_seconds'] = features['track_length_frames'] / self.fps if self.fps > 0 else 0.0
        
        # 10. Features de Interacciones (2 features) - Requiere todas las trayectorias
        # Se calculan por separado si se proporcionan todas las trayectorias
        features['min_distance_to_others'] = 0.0  # Se calcula externamente si es necesario
        features['density_around'] = 0.0  # Se calcula externamente si es necesario
        
        return features
    
    def _calculate_headings(self, traj_points: List[Tuple[float, float, int]]) -> List[float]:
        """Calcula heading (dirección) en cada punto"""
        headings = []
        for i in range(1, len(traj_points)):
            x1, y1, _ = traj_points[i-1]
            x2, y2, _ = traj_points[i]
            heading = np.arctan2(y2 - y1, x2 - x1)
            headings.append(heading)
        return headings
    
    def _calculate_turn_rates(self, headings: List[float]) -> List[float]:
        """Calcula tasa de cambio de dirección"""
        turn_rates = []
        for i in range(1, len(headings)):
            # Diferencia angular normalizada a [-pi, pi]
            diff = headings[i] - headings[i-1]
            # Normalizar a [-pi, pi]
            while diff > np.pi:
                diff -= 2 * np.pi
            while diff < -np.pi:
                diff += 2 * np.pi
            turn_rates.append(abs(diff))
        return turn_rates
    
    def _calculate_curvatures(self, traj_points: List[Tuple[float, float, int]]) -> List[float]:
        """Calcula curvatura en cada punto"""
        curvatures = []
        for i in range(1, len(traj_points) - 1):
            x1, y1, _ = traj_points[i-1]
            x2, y2, _ = traj_points[i]
            x3, y3, _ = traj_points[i+1]
            
            # Vectores
            v1 = np.array([x2 - x1, y2 - y1])
            v2 = np.array([x3 - x2, y3 - y2])
            
            # Normas
            n1 = np.linalg.norm(v1)
            n2 = np.linalg.norm(v2)
            
            if n1 > 0 and n2 > 0:
                # Ángulo entre vectores
                cos_angle = np.dot(v1, v2) / (n1 * n2)
                cos_angle = np.clip(cos_angle, -1.0, 1.0)
                angle = np.arccos(cos_angle)
                
                # Curvatura aproximada
                curvature = angle / (n1 + n2) if (n1 + n2) > 0 else 0.0
                curvatures.append(curvature)
            else:
                curvatures.append(0.0)
        
        return curvatures
    
    def _calculate_straightness_ratio(self, traj_points: List[Tuple[float, float, int]]) -> float:
        """Calcula ratio de rectitud: distancia directa / distancia recorrida"""
        if len(traj_points) < 2:
            return 1.0
        
        # Distancia directa (start a end)
        x_start, y_start, _ = traj_points[0]
        x_end, y_end, _ = traj_points[-1]
        direct_distance = euclidean([x_start, y_start], [x_end, y_end])
        
        # Distancia recorrida (suma de segmentos)
        total_distance = 0.0
        for i in range(1, len(traj_points)):
            x1, y1, _ = traj_points[i-1]
            x2, y2, _ = traj_points[i]
            total_distance += euclidean([x1, y1], [x2, y2])
        
        if total_distance > 0:
            return float(direct_distance / total_distance)
        return 1.0
    
    def _calculate_stop_features(self, traj_points: List[Tuple[float, float, int]], 
                                velocities: List[float]) -> Dict[str, float]:
        """Calcula features de stop-and-go"""
        if not velocities:
            return {"stop_count": 0.0, "stop_time_ratio": 0.0}
        
        # Umbral de velocidad para considerar "detenido" (píxeles/segundo)
        stop_threshold = 5.0  # Ajustable según resolución
        
        stop_count = 0
        stop_frames = 0
        in_stop = False
        
        for i, v in enumerate(velocities):
            if v < stop_threshold:
                if not in_stop:
                    stop_count += 1
                    in_stop = True
                stop_frames += 1
            else:
                in_stop = False
        
        stop_time_ratio = stop_frames / len(velocities) if velocities else 0.0
        
        return {
            "stop_count": float(stop_count),
            "stop_time_ratio": float(stop_time_ratio)
        }
    
    def _calculate_jerk_mean(self, accelerations: List[float]) -> float:
        """Calcula jerk promedio (derivada de aceleración)"""
        if len(accelerations) < 2:
            return 0.0
        
        jerks = []
        for i in range(1, len(accelerations)):
            jerk = abs(accelerations[i] - accelerations[i-1])
            jerks.append(jerk)
        
        return float(np.mean(jerks)) if jerks else 0.0
    
    def _calculate_bbox_features(self, trajectory_window: List[Dict]) -> Dict[str, float]:
        """Calcula features relacionadas con bounding boxes"""
        bbox_areas = []
        aspect_ratios = []
        
        for point in trajectory_window:
            bbox = point.get('bbox')
            if bbox and len(bbox) >= 4:
                x1, y1, x2, y2 = bbox[:4]
                width = abs(x2 - x1)
                height = abs(y2 - y1)
                
                if width > 0 and height > 0:
                    area = width * height
                    aspect_ratio = width / height
                    bbox_areas.append(area)
                    aspect_ratios.append(aspect_ratio)
        
        if bbox_areas:
            area_mean = float(np.mean(bbox_areas))
            area_std = float(np.std(bbox_areas)) if len(bbox_areas) > 1 else 0.0
            aspect_ratio_mean = float(np.mean(aspect_ratios))
            
            # Variación de área (coeficiente de variación)
            variation = area_std / area_mean if area_mean > 0 else 0.0
        else:
            area_mean = 0.0
            area_std = 0.0
            aspect_ratio_mean = 1.0
            variation = 0.0
        
        return {
            "area_mean": area_mean,
            "area_std": area_std,
            "aspect_ratio_mean": aspect_ratio_mean,
            "variation": variation
        }
    
    def _default_features(self) -> Dict[str, float]:
        """Retorna features por defecto para trayectorias vacías o muy cortas"""
        return {
            'v_mean': 0.0, 'v_max': 0.0, 'v_std': 0.0, 'v_percentile_75': 0.0,
            'a_mean': 0.0, 'a_max': 0.0, 'a_min': 0.0, 'a_std': 0.0,
            'turn_rate_mean': 0.0, 'turn_rate_max': 0.0, 'heading_std': 0.0,
            'curvature_mean': 0.0, 'curvature_std': 0.0,
            'straightness_ratio': 1.0,
            'stop_count': 0.0, 'stop_time_ratio': 0.0,
            'jerk_mean': 0.0,
            'bbox_area_mean': 0.0, 'bbox_area_std': 0.0, 'aspect_ratio_mean': 1.0, 'bbox_variation': 0.0,
            'track_length_frames': 0.0, 'time_visible_seconds': 0.0,
            'min_distance_to_others': 0.0, 'density_around': 0.0
        }
    
    def get_feature_names(self) -> List[str]:
        """
        Retorna lista de nombres de features en el orden correcto
        
        IMPORTANTE: Este orden debe coincidir exactamente con el feature_schema
        usado en el entrenamiento del modelo.
        """
        return [
            'v_mean', 'v_max', 'v_std', 'v_percentile_75',
            'a_mean', 'a_max', 'a_min', 'a_std',
            'turn_rate_mean', 'turn_rate_max', 'heading_std',
            'curvature_mean', 'curvature_std',
            'straightness_ratio',
            'stop_count', 'stop_time_ratio',
            'jerk_mean',
            'bbox_area_mean', 'bbox_area_std', 'aspect_ratio_mean', 'bbox_variation',
            'track_length_frames', 'time_visible_seconds',
            'min_distance_to_others', 'density_around'
        ]
    
    def extract_features_batch(self, trajectories: Dict[int, List[Dict]]) -> Dict[int, Dict[str, float]]:
        """
        Extrae features de múltiples trayectorias en batch
        
        Args:
            trajectories: Dict {track_id: [puntos de trayectoria]}
        
        Returns:
            Dict {track_id: {feature_name: value}}
        """
        features_by_track = {}
        for track_id, trajectory in trajectories.items():
            try:
                features = self.extract_features(trajectory)
                features_by_track[track_id] = features
            except Exception as e:
                logger.error(f"Error al extraer features de track {track_id}: {e}")
                features_by_track[track_id] = self._default_features()
        
        return features_by_track
