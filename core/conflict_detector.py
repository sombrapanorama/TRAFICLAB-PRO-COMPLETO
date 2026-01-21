"""
Detector de Conflictos Viales
Calcula métricas PET, TTC, DRAC para análisis de seguridad
"""

import logging
import numpy as np
from typing import List, Dict, Optional, Tuple
from collections import defaultdict

from utils.trajectory_utils import calculate_velocity, calculate_min_distance

logger = logging.getLogger(__name__)


class ConflictDetector:
    """
    Detecta conflictos viales usando métricas estándar de ingeniería de tráfico
    """
    
    def __init__(self, pet_threshold: float = 1.5, ttc_threshold: float = 3.0,
                 min_distance_px: float = 50.0, fps: float = 30.0):
        """
        Inicializa el detector de conflictos
        
        Args:
            pet_threshold: Umbral de PET (Post-Encroachment Time) en segundos
            ttc_threshold: Umbral de TTC (Time To Collision) en segundos
            min_distance_px: Distancia mínima en píxeles para considerar conflicto
            fps: Frames por segundo del video
        """
        self.pet_threshold = pet_threshold
        self.ttc_threshold = ttc_threshold
        self.min_distance_px = min_distance_px
        self.fps = fps
        
        self.conflicts = []
        
        logger.info(f"ConflictDetector inicializado (PET: {pet_threshold}s, TTC: {ttc_threshold}s)")
    
    def detect_conflicts(self, trajectories: Dict[int, List], 
                       track_info: Dict[int, Dict]) -> List[Dict]:
        """
        Detecta conflictos entre trayectorias
        
        Args:
            trajectories: Dict {track_id: [(x, y, t), ...]}
            track_info: Dict {track_id: {class_id, class_name, ...}}
            
        Returns:
            Lista de conflictos detectados:
            [
                {
                    'track_id_1': int,
                    'track_id_2': int,
                    'conflict_type': str,  # 'vehicle-vehicle', 'vehicle-pedestrian', etc.
                    'pet': float,  # Post-Encroachment Time
                    'ttc': float,  # Time To Collision
                    'drac': float,  # Deceleration Rate
                    'min_distance': float,
                    'frame_number': int,
                    'severity': str  # 'low', 'medium', 'high'
                },
                ...
            ]
        """
        self.conflicts = []
        track_ids = list(trajectories.keys())
        
        # Analizar pares de trayectorias
        for i, id1 in enumerate(track_ids):
            for id2 in track_ids[i+1:]:
                traj1 = trajectories[id1]
                traj2 = trajectories[id2]
                
                if not traj1 or not traj2:
                    continue
                
                # Obtener información de clases
                info1 = track_info.get(id1, {})
                info2 = track_info.get(id2, {})
                class1 = info1.get('class_name', 'unknown')
                class2 = info2.get('class_name', 'unknown')
                
                # Determinar tipo de conflicto
                conflict_type = self._determine_conflict_type(class1, class2)
                
                # Calcular métricas
                conflict = self._analyze_trajectory_pair(
                    traj1, traj2, id1, id2, conflict_type
                )
                
                if conflict:
                    self.conflicts.append(conflict)
        
        logger.info(f"Conflictos detectados: {len(self.conflicts)}")
        return self.conflicts
    
    def _determine_conflict_type(self, class1: str, class2: str) -> str:
        """
        Determina el tipo de conflicto basado en las clases
        
        Args:
            class1: Clase del primer objeto
            class2: Clase del segundo objeto
            
        Returns:
            Tipo de conflicto
        """
        classes = {class1.lower(), class2.lower()}
        
        if 'pedestrian' in classes or 'person' in classes:
            return 'vehicle-pedestrian'
        elif 'bicycle' in classes or 'bike' in classes:
            return 'vehicle-bicycle'
        else:
            return 'vehicle-vehicle'
    
    def _analyze_trajectory_pair(self, traj1: List, traj2: List, 
                                id1: int, id2: int, conflict_type: str) -> Optional[Dict]:
        """
        Analiza un par de trayectorias para detectar conflictos
        
        Args:
            traj1: Primera trayectoria
            traj2: Segunda trayectoria
            id1: ID del primer track
            id2: ID del segundo track
            conflict_type: Tipo de conflicto
            
        Returns:
            Dict con información del conflicto o None si no hay conflicto
        """
        # Calcular distancia mínima
        min_dist, frame1, frame2 = calculate_min_distance(traj1, traj2)
        
        if min_dist > self.min_distance_px:
            return None  # No hay conflicto
        
        # Calcular PET (Post-Encroachment Time)
        pet = self._calculate_pet(traj1, traj2, min_dist, frame1, frame2)
        
        # Calcular TTC (Time To Collision)
        ttc = self._calculate_ttc(traj1, traj2, min_dist)
        
        # Calcular DRAC (Deceleration Rate)
        drac = self._calculate_drac(traj1, traj2, min_dist)
        
        # Determinar severidad
        severity = self._determine_severity(pet, ttc, drac)
        
        # Frame donde ocurre el conflicto
        conflict_frame = min(frame1, frame2) if frame1 > 0 and frame2 > 0 else 0
        
        return {
            'track_id_1': id1,
            'track_id_2': id2,
            'conflict_type': conflict_type,
            'pet': float(pet) if pet is not None else None,
            'ttc': float(ttc) if ttc is not None else None,
            'drac': float(drac) if drac is not None else None,
            'min_distance': float(min_dist),
            'frame_number': conflict_frame,
            'severity': severity
        }
    
    def _calculate_pet(self, traj1: List, traj2: List, 
                      min_dist: float, frame1: int, frame2: int) -> Optional[float]:
        """
        Calcula Post-Encroachment Time
        
        PET es el tiempo entre cuando un vehículo abandona el punto de conflicto
        y el otro llega
        """
        if frame1 < 0 or frame2 < 0:
            return None
        
        # Encontrar frames donde ocurre la distancia mínima
        # Simplificado: usar diferencia de frames
        frame_diff = abs(frame1 - frame2)
        pet = frame_diff / self.fps if self.fps > 0 else 0.0
        
        return pet if pet <= self.pet_threshold else None
    
    def _calculate_ttc(self, traj1: List, traj2: List, 
                      min_dist: float) -> Optional[float]:
        """
        Calcula Time To Collision
        
        TTC es el tiempo estimado hasta colisión si ambos objetos mantienen su velocidad
        """
        if len(traj1) < 2 or len(traj2) < 2:
            return None
        
        # Calcular velocidades
        v1 = calculate_velocity(traj1, self.fps)
        v2 = calculate_velocity(traj2, self.fps)
        
        if not v1 or not v2:
            return None
        
        # Velocidad promedio reciente
        avg_v1 = np.mean(v1[-5:]) if len(v1) >= 5 else np.mean(v1)
        avg_v2 = np.mean(v2[-5:]) if len(v2) >= 5 else np.mean(v2)
        
        # Velocidad relativa
        relative_velocity = abs(avg_v1 - avg_v2)
        
        if relative_velocity == 0:
            return None
        
        # TTC = distancia / velocidad_relativa
        ttc = min_dist / relative_velocity if relative_velocity > 0 else None
        
        return ttc if ttc is not None and ttc <= self.ttc_threshold else None
    
    def _calculate_drac(self, traj1: List, traj2: List, 
                       min_dist: float) -> Optional[float]:
        """
        Calcula Deceleration Rate to Avoid Crash
        
        DRAC es la tasa de desaceleración necesaria para evitar colisión
        """
        ttc = self._calculate_ttc(traj1, traj2, min_dist)
        
        if ttc is None or ttc <= 0:
            return None
        
        # Calcular velocidades
        v1 = calculate_velocity(traj1, self.fps)
        v2 = calculate_velocity(traj2, self.fps)
        
        if not v1 or not v2:
            return None
        
        avg_v1 = np.mean(v1[-5:]) if len(v1) >= 5 else np.mean(v1)
        avg_v2 = np.mean(v2[-5:]) if len(v2) >= 5 else np.mean(v2)
        
        # DRAC = velocidad / TTC
        # Usar la velocidad del objeto que necesita desacelerar más
        drac = max(avg_v1, avg_v2) / ttc if ttc > 0 else None
        
        return drac
    
    def _determine_severity(self, pet: Optional[float], ttc: Optional[float], 
                           drac: Optional[float]) -> str:
        """
        Determina la severidad del conflicto
        
        Args:
            pet: Post-Encroachment Time
            ttc: Time To Collision
            drac: Deceleration Rate
            
        Returns:
            'low', 'medium', o 'high'
        """
        severity_score = 0
        
        # PET bajo = más severo
        if pet is not None:
            if pet < 0.5:
                severity_score += 3
            elif pet < 1.0:
                severity_score += 2
            elif pet < self.pet_threshold:
                severity_score += 1
        
        # TTC bajo = más severo
        if ttc is not None:
            if ttc < 1.0:
                severity_score += 3
            elif ttc < 2.0:
                severity_score += 2
            elif ttc < self.ttc_threshold:
                severity_score += 1
        
        # DRAC alto = más severo
        if drac is not None:
            if drac > 3.0:
                severity_score += 3
            elif drac > 2.0:
                severity_score += 2
            elif drac > 1.0:
                severity_score += 1
        
        if severity_score >= 6:
            return 'high'
        elif severity_score >= 3:
            return 'medium'
        else:
            return 'low'
    
    def get_conflicts_summary(self) -> Dict:
        """
        Obtiene resumen de conflictos
        
        Returns:
            Dict con estadísticas
        """
        if not self.conflicts:
            return {
                'total_conflicts': 0,
                'by_type': {},
                'by_severity': {}
            }
        
        by_type = defaultdict(int)
        by_severity = defaultdict(int)
        
        for conflict in self.conflicts:
            by_type[conflict['conflict_type']] += 1
            by_severity[conflict['severity']] += 1
        
        return {
            'total_conflicts': len(self.conflicts),
            'by_type': dict(by_type),
            'by_severity': dict(by_severity)
        }
