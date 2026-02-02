"""
Aprendizaje de Patrones de Comportamiento
=========================================

Aprende y almacena patrones de comportamiento de trayectorias por clase
para mejorar la clasificación y calibración.
"""

import json
import pickle
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from collections import defaultdict
import numpy as np
from datetime import datetime

from core.trajectory_behavior_analyzer import TrajectoryBehaviorAnalyzer

logger = logging.getLogger(__name__)


class BehaviorPatternLearner:
    """
    Aprende patrones de comportamiento de trayectorias agrupadas por clase
    """
    
    def __init__(self, fps: float = 30.0, patterns_path: Optional[Path] = None):
        """
        Inicializa el aprendiz de patrones
        
        Args:
            fps: Frames por segundo del video
            patterns_path: Ruta donde guardar/cargar patrones aprendidos
        """
        self.fps = fps
        self.analyzer = TrajectoryBehaviorAnalyzer(fps)
        self.patterns_path = patterns_path or Path("data/behavior_patterns.json")
        
        # Patrones aprendidos: {class_id: {feature_name: estadísticas}}
        self.patterns = defaultdict(dict)
        
        # Contador de trayectorias por clase
        self.trajectory_counts = defaultdict(int)
    
    def learn_patterns(self, trajectories_by_class: Dict[int, Dict[int, List[Dict]]],
                      track_info: Optional[Dict[int, Dict]] = None) -> Dict:
        """
        Aprende patrones de comportamiento agrupando trayectorias por clase
        
        Args:
            trajectories_by_class: Dict {class_id: {track_id: [puntos]}}
            track_info: Dict {track_id: info} opcional para validación
            
        Returns:
            Dict con patrones aprendidos por clase
        """
        logger.info(f"Aprendiendo patrones de comportamiento para {len(trajectories_by_class)} clases")
        
        all_features_by_class = defaultdict(list)
        
        # Extraer características de todas las trayectorias
        for class_id, trajectories in trajectories_by_class.items():
            logger.info(f"Procesando clase {class_id}: {len(trajectories)} trayectorias")
            
            # Extraer características
            features_by_track = self.analyzer.extract_features_batch(trajectories)
            
            # Agrupar por clase
            for track_id, features in features_by_track.items():
                all_features_by_class[class_id].append(features)
                self.trajectory_counts[class_id] += 1
        
        # Calcular estadísticas por clase
        for class_id, features_list in all_features_by_class.items():
            if not features_list:
                continue
            
            logger.info(f"Calculando estadísticas para clase {class_id} ({len(features_list)} trayectorias)")
            self.patterns[class_id] = self._calculate_class_statistics(class_id, features_list)
        
        logger.info(f"✅ Patrones aprendidos para {len(self.patterns)} clases")
        return dict(self.patterns)
    
    def _calculate_class_statistics(self, class_id: int, 
                                   features_list: List[Dict]) -> Dict:
        """
        Calcula estadísticas de características para una clase
        
        Args:
            class_id: ID de la clase
            features_list: Lista de características de trayectorias
            
        Returns:
            Dict con estadísticas por característica
        """
        if not features_list:
            return {}
        
        stats = {
            'class_id': class_id,
            'sample_count': len(features_list),
            'learned_at': datetime.now().isoformat(),
            'features': {}
        }
        
        # Obtener todas las claves de características
        feature_keys = set()
        for features in features_list:
            feature_keys.update(features.keys())
        
        # Calcular estadísticas para cada característica numérica
        for key in feature_keys:
            values = []
            for features in features_list:
                value = features.get(key)
                if value is not None and isinstance(value, (int, float)):
                    values.append(value)
            
            if values:
                stats['features'][key] = {
                    'mean': float(np.mean(values)),
                    'std': float(np.std(values)),
                    'min': float(np.min(values)),
                    'max': float(np.max(values)),
                    'median': float(np.median(values)),
                    'q25': float(np.percentile(values, 25)),
                    'q75': float(np.percentile(values, 75))
                }
        
        # Calcular distribuciones para características categóricas
        categorical_features = [
            'movement_pattern', 'velocity_pattern', 'direction_pattern'
        ]
        
        for cat_feature in categorical_features:
            if cat_feature in feature_keys:
                values = [f.get(cat_feature) for f in features_list if f.get(cat_feature)]
                if values:
                    value_counts = defaultdict(int)
                    for v in values:
                        value_counts[v] += 1
                    
                    total = len(values)
                    stats['features'][cat_feature] = {
                        'distribution': {
                            k: v / total 
                            for k, v in value_counts.items()
                        },
                        'most_common': max(value_counts.items(), key=lambda x: x[1])[0] if value_counts else None
                    }
        
        return stats
    
    def save_patterns(self, path: Optional[Path] = None) -> Path:
        """
        Guarda los patrones aprendidos en un archivo
        
        Args:
            path: Ruta donde guardar (opcional, usa self.patterns_path si no se proporciona)
            
        Returns:
            Ruta del archivo guardado
        """
        save_path = path or self.patterns_path
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Preparar datos para guardar
        data = {
            'version': '1.0',
            'learned_at': datetime.now().isoformat(),
            'fps': self.fps,
            'trajectory_counts': dict(self.trajectory_counts),
            'patterns': {
                str(k): v for k, v in self.patterns.items()
            }
        }
        
        # Guardar como JSON (legible) o PKL (más eficiente)
        if save_path.suffix == '.pkl':
            import pickle
            with open(save_path, 'wb') as f:
                pickle.dump(data, f)
        else:
            with open(save_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
        
        logger.info(f"✅ Patrones guardados en: {save_path}")
        logger.info(f"   - {len(self.patterns)} clases")
        logger.info(f"   - {sum(self.trajectory_counts.values())} trayectorias totales")
        
        return save_path
    
    def load_patterns(self, path: Optional[Path] = None) -> bool:
        """
        Carga patrones aprendidos desde un archivo
        
        Args:
            path: Ruta del archivo (opcional, usa self.patterns_path si no se proporciona)
            
        Returns:
            True si se cargaron exitosamente, False en caso contrario
        """
        load_path = path or self.patterns_path
        load_path = Path(load_path)
        
        if not load_path.exists():
            logger.warning(f"Archivo de patrones no encontrado: {load_path}")
            return False
        
        try:
            if load_path.suffix == '.pkl':
                import pickle
                with open(load_path, 'rb') as f:
                    data = pickle.load(f)
            else:
                with open(load_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
            
            # Restaurar patrones
            self.patterns = defaultdict(dict)
            for class_id_str, pattern in data.get('patterns', {}).items():
                class_id = int(class_id_str)
                self.patterns[class_id] = pattern
            
            # Restaurar contadores
            self.trajectory_counts = defaultdict(int)
            for class_id_str, count in data.get('trajectory_counts', {}).items():
                self.trajectory_counts[int(class_id_str)] = count
            
            # Restaurar FPS si está disponible
            if 'fps' in data:
                self.fps = data['fps']
                self.analyzer = TrajectoryBehaviorAnalyzer(self.fps)
            
            logger.info(f"✅ Patrones cargados desde: {load_path}")
            logger.info(f"   - {len(self.patterns)} clases")
            logger.info(f"   - {sum(self.trajectory_counts.values())} trayectorias")
            
            return True
            
        except Exception as e:
            logger.error(f"Error cargando patrones desde {load_path}: {e}", exc_info=True)
            return False
    
    def update_patterns(self, new_trajectories_by_class: Dict[int, Dict[int, List[Dict]]],
                       learning_rate: float = 0.1) -> Dict:
        """
        Actualiza patrones existentes con nuevas trayectorias (aprendizaje incremental)
        
        Args:
            new_trajectories_by_class: Nuevas trayectorias por clase
            learning_rate: Tasa de aprendizaje (0-1), más alto = más peso a nuevas trayectorias
            
        Returns:
            Patrones actualizados
        """
        logger.info(f"Actualizando patrones con {sum(len(t) for t in new_trajectories_by_class.values())} nuevas trayectorias")
        
        # Extraer características de nuevas trayectorias
        new_features_by_class = defaultdict(list)
        
        for class_id, trajectories in new_trajectories_by_class.items():
            features_by_track = self.analyzer.extract_features_batch(trajectories)
            for features in features_by_track.values():
                new_features_by_class[class_id].append(features)
        
        # Actualizar estadísticas por clase
        for class_id, new_features in new_features_by_class.items():
            if class_id not in self.patterns:
                # Si no hay patrones previos, aprender desde cero
                self.patterns[class_id] = self._calculate_class_statistics(
                    class_id, new_features
                )
            else:
                # Actualizar estadísticas existentes
                old_stats = self.patterns[class_id]
                old_count = old_stats.get('sample_count', 0)
                new_count = len(new_features)
                
                if new_count == 0:
                    continue
                
                # Combinar características antiguas y nuevas
                # (simplificado: recalculamos todo, pero podríamos hacer actualización incremental)
                all_features = []
                
                # Agregar nuevas características
                all_features.extend(new_features)
                
                # Actualizar contador
                total_count = old_count + new_count
                self.trajectory_counts[class_id] = total_count
                
                # Recalcular estadísticas
                self.patterns[class_id] = self._calculate_class_statistics(
                    class_id, all_features
                )
                self.patterns[class_id]['sample_count'] = total_count
        
        logger.info(f"✅ Patrones actualizados para {len(self.patterns)} clases")
        return dict(self.patterns)
    
    def get_pattern(self, class_id: int) -> Optional[Dict]:
        """
        Obtiene el patrón aprendido para una clase
        
        Args:
            class_id: ID de la clase
            
        Returns:
            Dict con patrón o None si no existe
        """
        return self.patterns.get(class_id)
    
    def get_all_patterns(self) -> Dict:
        """Retorna todos los patrones aprendidos"""
        return dict(self.patterns)
    
    def get_class_behavior_summary(self, class_id: int) -> Optional[Dict]:
        """
        Obtiene un resumen del comportamiento típico de una clase
        
        Args:
            class_id: ID de la clase
            
        Returns:
            Dict con resumen de comportamiento o None
        """
        pattern = self.get_pattern(class_id)
        if not pattern:
            return None
        
        features = pattern.get('features', {})
        
        summary = {
            'class_id': class_id,
            'sample_count': pattern.get('sample_count', 0),
            'typical_movement': features.get('movement_pattern', {}).get('most_common'),
            'typical_velocity_pattern': features.get('velocity_pattern', {}).get('most_common'),
            'typical_direction': features.get('direction_pattern', {}).get('most_common'),
            'avg_velocity': features.get('avg_velocity', {}).get('mean'),
            'avg_straightness': features.get('straightness', {}).get('mean'),
            'avg_stops': features.get('stop_patterns', {}).get('mean'),
        }
        
        return summary
