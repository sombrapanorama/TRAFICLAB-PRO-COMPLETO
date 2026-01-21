"""
Utilidades para análisis de trayectorias
Cálculo de velocidades, aceleraciones, filtrado, etc.
"""

import numpy as np
import logging
from typing import List, Tuple, Dict, Optional
from scipy.interpolate import interp1d
from scipy.spatial.distance import euclidean

logger = logging.getLogger(__name__)


def calculate_velocity(trajectory: List[Tuple[float, float, int]], 
                      fps: float = 30.0) -> List[float]:
    """
    Calcula la velocidad de un objeto en cada punto de la trayectoria
    
    Args:
        trajectory: Lista de (x, y, frame_number)
        fps: Frames por segundo del video
        
    Returns:
        Lista de velocidades en píxeles/segundo
    """
    if len(trajectory) < 2:
        return [0.0]
    
    velocities = [0.0]  # Primera velocidad es 0
    
    for i in range(1, len(trajectory)):
        x1, y1, t1 = trajectory[i-1]
        x2, y2, t2 = trajectory[i]
        
        # Distancia en píxeles
        distance = euclidean([x1, y1], [x2, y2])
        
        # Tiempo en segundos
        dt = (t2 - t1) / fps if fps > 0 else 1.0
        
        # Velocidad en píxeles/segundo
        velocity = distance / dt if dt > 0 else 0.0
        velocities.append(velocity)
    
    return velocities


def calculate_acceleration(trajectory: List[Tuple[float, float, int]], 
                         fps: float = 30.0) -> List[float]:
    """
    Calcula la aceleración de un objeto en cada punto de la trayectoria
    
    Args:
        trajectory: Lista de (x, y, frame_number)
        fps: Frames por segundo del video
        
    Returns:
        Lista de aceleraciones en píxeles/segundo²
    """
    velocities = calculate_velocity(trajectory, fps)
    
    if len(velocities) < 2:
        return [0.0]
    
    accelerations = [0.0]  # Primera aceleración es 0
    
    for i in range(1, len(velocities)):
        v1 = velocities[i-1]
        v2 = velocities[i]
        
        # Tiempo entre frames
        if i < len(trajectory):
            t1 = trajectory[i-1][2]
            t2 = trajectory[i][2]
            dt = (t2 - t1) / fps if fps > 0 else 1.0
        else:
            dt = 1.0 / fps if fps > 0 else 1.0
        
        # Aceleración
        acceleration = (v2 - v1) / dt if dt > 0 else 0.0
        accelerations.append(acceleration)
    
    return accelerations


def interpolate_trajectory(trajectory: List[Tuple[float, float, int]], 
                           method: str = 'linear') -> List[Tuple[float, float, int]]:
    """
    Interpola una trayectoria para suavizar y rellenar gaps
    
    Args:
        trajectory: Lista de (x, y, frame_number)
        method: Método de interpolación ('linear', 'cubic', 'quadratic')
        
    Returns:
        Trayectoria interpolada
    """
    if len(trajectory) < 2:
        return trajectory
    
    # Extraer datos
    frames = [t for _, _, t in trajectory]
    x_coords = [x for x, _, _ in trajectory]
    y_coords = [y for _, y, _ in trajectory]
    
    # Crear funciones de interpolación
    try:
        f_x = interp1d(frames, x_coords, kind=method, 
                       bounds_error=False, fill_value='extrapolate')
        f_y = interp1d(frames, y_coords, kind=method,
                       bounds_error=False, fill_value='extrapolate')
        
        # Interpolar para todos los frames entre el primero y el último
        min_frame = min(frames)
        max_frame = max(frames)
        interpolated_frames = list(range(min_frame, max_frame + 1))
        
        interpolated = []
        for frame in interpolated_frames:
            if frame in frames:
                # Usar valor original si existe
                idx = frames.index(frame)
                interpolated.append((x_coords[idx], y_coords[idx], frame))
            else:
                # Interpolar
                x_interp = float(f_x(frame))
                y_interp = float(f_y(frame))
                interpolated.append((x_interp, y_interp, frame))
        
        return interpolated
        
    except Exception as e:
        logger.warning(f"Error en interpolación: {e}. Retornando trayectoria original.")
        return trajectory


def filter_short_tracks(trajectories: Dict[int, List[Tuple[float, float, int]]], 
                       min_length: int = 10) -> Dict[int, List[Tuple[float, float, int]]]:
    """
    Filtra trayectorias muy cortas (probablemente falsos positivos)
    
    Args:
        trajectories: Dict {track_id: [(x, y, t), ...]}
        min_length: Longitud mínima de frames para mantener un track
        
    Returns:
        Trayectorias filtradas
    """
    filtered = {}
    for track_id, trajectory in trajectories.items():
        if len(trajectory) >= min_length:
            filtered[track_id] = trajectory
        else:
            logger.debug(f"Track {track_id} filtrado (longitud: {len(trajectory)} < {min_length})")
    
    return filtered


def calculate_trajectory_statistics(trajectory: List[Tuple[float, float, int]], 
                                   fps: float = 30.0) -> Dict:
    """
    Calcula estadísticas de una trayectoria
    
    Args:
        trajectory: Lista de (x, y, frame_number)
        fps: Frames por segundo
        
    Returns:
        Dict con estadísticas:
        {
            'length': float,  # Longitud total en píxeles
            'duration': float,  # Duración en segundos
            'avg_velocity': float,  # Velocidad promedio
            'max_velocity': float,  # Velocidad máxima
            'avg_acceleration': float,  # Aceleración promedio
            'start_point': (x, y),
            'end_point': (x, y)
        }
    """
    if len(trajectory) < 2:
        return {
            'length': 0.0,
            'duration': 0.0,
            'avg_velocity': 0.0,
            'max_velocity': 0.0,
            'avg_acceleration': 0.0,
            'start_point': trajectory[0][:2] if trajectory else (0, 0),
            'end_point': trajectory[-1][:2] if trajectory else (0, 0)
        }
    
    # Calcular longitud total
    total_length = 0.0
    for i in range(1, len(trajectory)):
        x1, y1, _ = trajectory[i-1]
        x2, y2, _ = trajectory[i]
        total_length += euclidean([x1, y1], [x2, y2])
    
    # Duración
    start_frame = trajectory[0][2]
    end_frame = trajectory[-1][2]
    duration = (end_frame - start_frame) / fps if fps > 0 else 0.0
    
    # Velocidades
    velocities = calculate_velocity(trajectory, fps)
    avg_velocity = np.mean(velocities) if velocities else 0.0
    max_velocity = np.max(velocities) if velocities else 0.0
    
    # Aceleraciones
    accelerations = calculate_acceleration(trajectory, fps)
    avg_acceleration = np.mean(accelerations) if accelerations else 0.0
    
    return {
        'length': float(total_length),
        'duration': float(duration),
        'avg_velocity': float(avg_velocity),
        'max_velocity': float(max_velocity),
        'avg_acceleration': float(avg_acceleration),
        'start_point': trajectory[0][:2],
        'end_point': trajectory[-1][:2]
    }


def pixel_to_meter(trajectory: List[Tuple[float, float, int]], 
                  pixel_to_meter_ratio: float) -> List[Tuple[float, float, int]]:
    """
    Convierte coordenadas de píxeles a metros
    
    Args:
        trajectory: Trayectoria en píxeles
        pixel_to_meter_ratio: Factor de conversión (metros por píxel)
        
    Returns:
        Trayectoria en metros
    """
    return [
        (x * pixel_to_meter_ratio, y * pixel_to_meter_ratio, t)
        for x, y, t in trajectory
    ]


def calculate_min_distance(trajectory1: List[Tuple[float, float, int]], 
                          trajectory2: List[Tuple[float, float, int]]) -> Tuple[float, int, int]:
    """
    Calcula la distancia mínima entre dos trayectorias y los frames donde ocurre
    
    Args:
        trajectory1: Primera trayectoria
        trajectory2: Segunda trayectoria
        
    Returns:
        (distancia_mínima, frame1, frame2)
    """
    min_distance = float('inf')
    min_frame1 = -1
    min_frame2 = -1
    
    for x1, y1, t1 in trajectory1:
        for x2, y2, t2 in trajectory2:
            distance = euclidean([x1, y1], [x2, y2])
            if distance < min_distance:
                min_distance = distance
                min_frame1 = t1
                min_frame2 = t2
    
    return (min_distance if min_distance != float('inf') else 0.0, min_frame1, min_frame2)
