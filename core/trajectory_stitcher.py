"""
Trajectory Stitcher - Re-identificación de Tracks Rotos
========================================================

Une trayectorias rotas del mismo objeto físico que fueron asignadas IDs diferentes
por el tracker (por ejemplo, cuando un objeto se oculta temporalmente).
"""

import logging
import numpy as np
from typing import Dict, List, Tuple, Optional
from collections import defaultdict
from scipy.spatial.distance import euclidean

logger = logging.getLogger(__name__)


class TrajectoryStitcher:
    """
    Une trayectorias rotas del mismo objeto
    
    Algoritmo:
    1. Identificar tracks que terminan cerca de donde otros empiezan
    2. Validar dirección y velocidad similar
    3. Unir si gap temporal < threshold
    4. Actualizar IDs en track_info
    """
    
    def __init__(self, max_gap_frames: int = 30, distance_threshold: float = 100.0,
                 velocity_similarity_threshold: float = 0.7, direction_similarity_threshold: float = 0.8):
        """
        Inicializa el Trajectory Stitcher
        
        Args:
            max_gap_frames: Máximo gap temporal permitido (frames)
            distance_threshold: Distancia máxima en píxeles para considerar unión
            velocity_similarity_threshold: Umbral de similitud de velocidad (0-1)
            direction_similarity_threshold: Umbral de similitud de dirección (0-1)
        """
        self.max_gap_frames = max_gap_frames
        self.distance_threshold = distance_threshold
        self.velocity_similarity_threshold = velocity_similarity_threshold
        self.direction_similarity_threshold = direction_similarity_threshold
        
        logger.info(f"TrajectoryStitcher inicializado: max_gap={max_gap_frames}, "
                   f"distance_threshold={distance_threshold}")
    
    def detect_broken_tracks(self, trajectories: Dict[int, List[Tuple[float, float, int]]],
                            track_info: Dict[int, Dict]) -> List[Dict]:
        """
        Detecta pares de tracks que probablemente son el mismo objeto
        
        Args:
            trajectories: Dict {track_id: [(x, y, t), ...]}
            track_info: Dict {track_id: {class_id, class_name, ...}}
        
        Returns:
            Lista de candidatos a unir:
            [
                {
                    'track1_id': int,
                    'track2_id': int,
                    'similarity_score': float,
                    'gap_frames': int,
                    'distance': float
                },
                ...
            ]
        """
        candidates = []
        track_ids = list(trajectories.keys())
        
        for i, id1 in enumerate(track_ids):
            traj1 = trajectories.get(id1, [])
            if not traj1:
                continue
            
            # Obtener último punto de traj1
            last_point1 = traj1[-1]
            x1_end, y1_end, t1_end = last_point1
            
            # Calcular velocidad y dirección del final de traj1
            if len(traj1) >= 2:
                v1, dir1 = self._calculate_end_velocity_direction(traj1)
            else:
                v1, dir1 = 0.0, 0.0
            
            for id2 in track_ids[i+1:]:
                traj2 = trajectories.get(id2, [])
                if not traj2:
                    continue
                
                # Obtener primer punto de traj2
                first_point2 = traj2[0]
                x2_start, y2_start, t2_start = first_point2
                
                # Calcular gap temporal
                gap_frames = t2_start - t1_end
                
                if gap_frames <= 0 or gap_frames > self.max_gap_frames:
                    continue
                
                # Calcular distancia espacial
                distance = euclidean([x1_end, y1_end], [x2_start, y2_start])
                
                if distance > self.distance_threshold:
                    continue
                
                # Validar que sean de la misma clase
                class1 = track_info.get(id1, {}).get('class_id', -1)
                class2 = track_info.get(id2, {}).get('class_id', -1)
                
                if class1 != class2 and class1 != -1 and class2 != -1:
                    continue
                
                # Calcular velocidad y dirección del inicio de traj2
                if len(traj2) >= 2:
                    v2, dir2 = self._calculate_start_velocity_direction(traj2)
                else:
                    v2, dir2 = 0.0, 0.0
                
                # Calcular similitud
                similarity = self._calculate_similarity(
                    (x1_end, y1_end, t1_end, v1, dir1),
                    (x2_start, y2_start, t2_start, v2, dir2),
                    gap_frames, distance
                )
                
                if similarity > 0.5:  # Umbral mínimo de similitud
                    candidates.append({
                        'track1_id': id1,
                        'track2_id': id2,
                        'similarity_score': similarity,
                        'gap_frames': gap_frames,
                        'distance': distance,
                        'class_id': class1
                    })
        
        # Ordenar por similitud (mayor primero)
        candidates.sort(key=lambda x: x['similarity_score'], reverse=True)
        
        logger.info(f"Detectados {len(candidates)} pares de tracks candidatos a unir")
        return candidates
    
    def stitch_trajectories(self, trajectories: Dict[int, List[Tuple[float, float, int]]],
                           track_info: Optional[Dict[int, Dict]] = None,
                           max_gap_frames: Optional[int] = None,
                           distance_threshold: Optional[float] = None) -> Tuple[Dict, Dict]:
        """
        Une trayectorias rotas
        
        Args:
            trajectories: Dict {track_id: [(x, y, t), ...]}
            track_info: Dict {track_id: {class_id, class_name, ...}} (opcional)
            max_gap_frames: Override de max_gap_frames (opcional)
            distance_threshold: Override de distance_threshold (opcional)
        
        Returns:
            Tuple (trajectories_stitched, track_info_updated):
            - trajectories_stitched: Dict con trayectorias unidas
            - track_info_updated: Dict con track_info actualizado
        """
        if track_info is None:
            track_info = {}
        
        if max_gap_frames is not None:
            self.max_gap_frames = max_gap_frames
        if distance_threshold is not None:
            self.distance_threshold = distance_threshold
        
        # Detectar candidatos
        candidates = self.detect_broken_tracks(trajectories, track_info)
        
        if not candidates:
            logger.info("No se encontraron tracks para unir")
            return trajectories.copy(), track_info.copy()
        
        # Crear copias para modificar
        stitched_trajectories = {tid: traj.copy() for tid, traj in trajectories.items()}
        stitched_track_info = {tid: info.copy() for tid, info in track_info.items()}
        
        # Mapa de IDs antiguos a nuevos (para evitar conflictos)
        id_mapping = {tid: tid for tid in trajectories.keys()}
        used_ids = set()
        stitches_applied = []
        
        # Aplicar uniones (una por una, evitando conflictos)
        for candidate in candidates:
            id1 = candidate['track1_id']
            id2 = candidate['track2_id']
            
            # Obtener IDs finales (pueden haber sido mapeados)
            final_id1 = id_mapping.get(id1, id1)
            final_id2 = id_mapping.get(id2, id2)
            
            # Verificar que no hayan sido usados ya
            if final_id1 in used_ids or final_id2 in used_ids:
                continue
            
            # Verificar que ambos tracks existan
            if final_id1 not in stitched_trajectories or final_id2 not in stitched_trajectories:
                continue
            
            # Unir trayectorias
            traj1 = stitched_trajectories[final_id1]
            traj2 = stitched_trajectories[final_id2]
            
            # Combinar (traj1 + traj2)
            combined_traj = traj1 + traj2
            
            # Actualizar ID de traj2 a traj1
            id_mapping[final_id2] = final_id1
            used_ids.add(final_id2)
            
            # Actualizar trayectoria
            stitched_trajectories[final_id1] = combined_traj
            
            # Eliminar traj2
            if final_id2 in stitched_trajectories:
                del stitched_trajectories[final_id2]
            
            # Actualizar track_info
            if final_id2 in stitched_track_info:
                # Combinar información (preferir traj1)
                info1 = stitched_track_info.get(final_id1, {})
                info2 = stitched_track_info.get(final_id2, {})
                
                # Actualizar con información combinada
                stitched_track_info[final_id1] = {
                    **info1,
                    **info2,
                    'stitched_from': [final_id1, final_id2],
                    'stitch_similarity': candidate['similarity_score']
                }
                
                del stitched_track_info[final_id2]
            
            stitches_applied.append({
                'track1_id': final_id1,
                'track2_id': final_id2,
                'similarity': candidate['similarity_score']
            })
        
        logger.info(f"Unidas {len(stitches_applied)} parejas de tracks")
        
        return stitched_trajectories, stitched_track_info
    
    def _calculate_end_velocity_direction(self, trajectory: List[Tuple[float, float, int]]) -> Tuple[float, float]:
        """
        Calcula velocidad y dirección al final de una trayectoria
        
        Args:
            trajectory: Lista de puntos [(x, y, t), ...]
        
        Returns:
            Tuple (velocity, direction_angle)
        """
        if len(trajectory) < 2:
            return 0.0, 0.0
        
        # Usar últimos 3 puntos para calcular velocidad/dirección
        n_points = min(3, len(trajectory))
        points = trajectory[-n_points:]
        
        # Calcular velocidad promedio
        velocities = []
        for i in range(1, len(points)):
            x1, y1, t1 = points[i-1]
            x2, y2, t2 = points[i]
            
            if t2 > t1:
                dt = t2 - t1
                dx = x2 - x1
                dy = y2 - y1
                v = np.sqrt(dx**2 + dy**2) / dt if dt > 0 else 0.0
                velocities.append(v)
        
        velocity = np.mean(velocities) if velocities else 0.0
        
        # Calcular dirección (ángulo del último segmento)
        if len(points) >= 2:
            x1, y1, _ = points[-2]
            x2, y2, _ = points[-1]
            dx = x2 - x1
            dy = y2 - y1
            direction = np.arctan2(dy, dx)
        else:
            direction = 0.0
        
        return float(velocity), float(direction)
    
    def _calculate_start_velocity_direction(self, trajectory: List[Tuple[float, float, int]]) -> Tuple[float, float]:
        """
        Calcula velocidad y dirección al inicio de una trayectoria
        
        Args:
            trajectory: Lista de puntos [(x, y, t), ...]
        
        Returns:
            Tuple (velocity, direction_angle)
        """
        if len(trajectory) < 2:
            return 0.0, 0.0
        
        # Usar primeros 3 puntos
        n_points = min(3, len(trajectory))
        points = trajectory[:n_points]
        
        # Calcular velocidad promedio
        velocities = []
        for i in range(1, len(points)):
            x1, y1, t1 = points[i-1]
            x2, y2, t2 = points[i]
            
            if t2 > t1:
                dt = t2 - t1
                dx = x2 - x1
                dy = y2 - y1
                v = np.sqrt(dx**2 + dy**2) / dt if dt > 0 else 0.0
                velocities.append(v)
        
        velocity = np.mean(velocities) if velocities else 0.0
        
        # Calcular dirección (ángulo del primer segmento)
        if len(points) >= 2:
            x1, y1, _ = points[0]
            x2, y2, _ = points[1]
            dx = x2 - x1
            dy = y2 - y1
            direction = np.arctan2(dy, dx)
        else:
            direction = 0.0
        
        return float(velocity), float(direction)
    
    def _calculate_similarity(self, end_point: Tuple[float, float, int, float, float],
                             start_point: Tuple[float, float, int, float, float],
                             gap_frames: int, distance: float) -> float:
        """
        Calcula score de similitud entre dos puntos de trayectoria
        
        Args:
            end_point: (x, y, t, velocity, direction) del final de traj1
            start_point: (x, y, t, velocity, direction) del inicio de traj2
            gap_frames: Gap temporal entre puntos
            distance: Distancia espacial
        
        Returns:
            Score de similitud (0-1)
        """
        x1, y1, t1, v1, dir1 = end_point
        x2, y2, t2, v2, dir2 = start_point
        
        # Score de distancia (más cerca = mayor score)
        distance_score = max(0.0, 1.0 - (distance / self.distance_threshold))
        
        # Score de gap temporal (menor gap = mayor score)
        gap_score = max(0.0, 1.0 - (gap_frames / self.max_gap_frames))
        
        # Score de velocidad (similar = mayor score)
        if v1 > 0 and v2 > 0:
            v_ratio = min(v1, v2) / max(v1, v2)
            velocity_score = v_ratio
        else:
            velocity_score = 1.0 if v1 == 0 and v2 == 0 else 0.5
        
        # Score de dirección (similar = mayor score)
        dir_diff = abs(dir1 - dir2)
        # Normalizar a [0, pi]
        if dir_diff > np.pi:
            dir_diff = 2 * np.pi - dir_diff
        direction_score = max(0.0, 1.0 - (dir_diff / np.pi))
        
        # Score combinado (pesos)
        similarity = (
            0.3 * distance_score +
            0.2 * gap_score +
            0.25 * velocity_score +
            0.25 * direction_score
        )
        
        return float(similarity)
