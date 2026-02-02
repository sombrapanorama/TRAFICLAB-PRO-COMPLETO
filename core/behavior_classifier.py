"""
Clasificador de Comportamiento
==============================

Clasifica y valida vehículos usando patrones de comportamiento aprendidos
"""

import logging
from typing import Dict, List, Optional, Tuple
import numpy as np
from scipy.spatial.distance import mahalanobis

from core.trajectory_behavior_analyzer import TrajectoryBehaviorAnalyzer
from core.behavior_pattern_learner import BehaviorPatternLearner

logger = logging.getLogger(__name__)


class BehaviorClassifier:
    """
    Clasifica trayectorias usando patrones de comportamiento aprendidos
    y valida/corrige clasificaciones de YOLO
    """
    
    def __init__(self, pattern_learner: BehaviorPatternLearner,
                 confidence_threshold: float = 0.7):
        """
        Inicializa el clasificador
        
        Args:
            pattern_learner: Aprendiz de patrones con patrones cargados
            confidence_threshold: Umbral mínimo de confianza para validación
        """
        self.pattern_learner = pattern_learner
        self.analyzer = TrajectoryBehaviorAnalyzer(pattern_learner.fps)
        self.confidence_threshold = confidence_threshold
    
    def validate_class(self, trajectory: List[Dict], 
                     yolo_class_id: int) -> Tuple[int, float, Dict]:
        """
        Valida la clase YOLO usando comportamiento aprendido
        
        Args:
            trajectory: Trayectoria completa
            yolo_class_id: Clase asignada por YOLO
            
        Returns:
            Tuple (validated_class_id, confidence, details):
            - validated_class_id: Clase validada (puede ser diferente a YOLO)
            - confidence: Confianza en la validación (0-1)
            - details: Dict con detalles de la validación
        """
        # Extraer características de la trayectoria
        features = self.analyzer.extract_features(trajectory)
        
        # Obtener patrón de la clase YOLO
        yolo_pattern = self.pattern_learner.get_pattern(yolo_class_id)
        
        # Calcular similitud con la clase YOLO
        yolo_similarity = 0.0
        if yolo_pattern:
            yolo_similarity = self._calculate_similarity(features, yolo_pattern)
        
        # Buscar la clase que mejor coincide
        best_class = yolo_class_id
        best_similarity = yolo_similarity
        all_similarities = {yolo_class_id: yolo_similarity}
        
        # Comparar con todas las clases conocidas
        for class_id, pattern in self.pattern_learner.get_all_patterns().items():
            if class_id == yolo_class_id:
                continue
            
            similarity = self._calculate_similarity(features, pattern)
            all_similarities[class_id] = similarity
            
            if similarity > best_similarity:
                best_similarity = similarity
                best_class = class_id
        
        # Calcular confianza
        confidence = self._calculate_confidence(best_similarity, all_similarities)
        
        # Decidir si validar o corregir
        validated_class = best_class
        correction_made = (best_class != yolo_class_id)
        
        # Si la confianza es baja, mantener la clase YOLO (más confiable)
        if confidence < self.confidence_threshold:
            validated_class = yolo_class_id
            correction_made = False
            confidence = 1.0 - confidence  # Invertir confianza (baja confianza en corrección)
        
        details = {
            'yolo_class': yolo_class_id,
            'validated_class': validated_class,
            'correction_made': correction_made,
            'yolo_similarity': yolo_similarity,
            'best_similarity': best_similarity,
            'all_similarities': all_similarities,
            'confidence': confidence,
            'features': features
        }
        
        return validated_class, confidence, details
    
    def classify_trajectory(self, trajectory: List[Dict]) -> Tuple[Optional[int], float, Dict]:
        """
        Clasifica una trayectoria solo por comportamiento (sin YOLO)
        
        Args:
            trajectory: Trayectoria completa
            
        Returns:
            Tuple (predicted_class_id, confidence, details):
            - predicted_class_id: Clase predicha o None si no hay suficiente confianza
            - confidence: Confianza en la predicción (0-1)
            - details: Dict con detalles
        """
        # Extraer características
        features = self.analyzer.extract_features(trajectory)
        
        # Comparar con todas las clases conocidas
        similarities = {}
        for class_id, pattern in self.pattern_learner.get_all_patterns().items():
            similarity = self._calculate_similarity(features, pattern)
            similarities[class_id] = similarity
        
        if not similarities:
            return None, 0.0, {'error': 'No hay patrones aprendidos'}
        
        # Encontrar la mejor coincidencia
        best_class = max(similarities.items(), key=lambda x: x[1])
        best_class_id, best_similarity = best_class
        
        # Calcular confianza
        confidence = self._calculate_confidence(best_similarity, similarities)
        
        # Solo retornar si la confianza es suficiente
        if confidence < self.confidence_threshold:
            return None, confidence, {
                'best_class': best_class_id,
                'best_similarity': best_similarity,
                'confidence': confidence,
                'all_similarities': similarities,
                'features': features
            }
        
        details = {
            'predicted_class': best_class_id,
            'similarity': best_similarity,
            'confidence': confidence,
            'all_similarities': similarities,
            'features': features
        }
        
        return best_class_id, confidence, details
    
    def _calculate_similarity(self, features: Dict, pattern: Dict) -> float:
        """
        Calcula la similitud entre características y un patrón aprendido
        
        Args:
            features: Características de la trayectoria
            pattern: Patrón aprendido de una clase
            
        Returns:
            Similitud (0-1), 1 = perfecta coincidencia
        """
        pattern_features = pattern.get('features', {})
        
        if not pattern_features:
            return 0.0
        
        similarities = []
        weights = []
        
        # Comparar características numéricas
        numeric_features = [
            'avg_velocity', 'max_velocity', 'velocity_variance',
            'avg_acceleration', 'acceleration_variance',
            'path_length', 'straightness', 'curvature',
            'duration', 'stop_patterns', 'direction_changes'
        ]
        
        for feature_name in numeric_features:
            if feature_name not in features or feature_name not in pattern_features:
                continue
            
            value = features[feature_name]
            if value is None:
                continue
            
            stats = pattern_features[feature_name]
            mean = stats.get('mean', 0)
            std = stats.get('std', 1.0)
            
            if std == 0:
                # Si no hay variación, comparar directamente
                similarity = 1.0 if abs(value - mean) < 0.01 else 0.0
            else:
                # Usar distancia normalizada (similar a z-score)
                z_score = abs((value - mean) / std)
                # Convertir a similitud (menor z-score = mayor similitud)
                similarity = np.exp(-z_score / 2.0)  # Distribución normal
                similarity = float(np.clip(similarity, 0.0, 1.0))
            
            # Peso según importancia de la característica
            weight = self._get_feature_weight(feature_name)
            similarities.append(similarity)
            weights.append(weight)
        
        # Comparar características categóricas
        categorical_features = [
            'movement_pattern', 'velocity_pattern', 'direction_pattern'
        ]
        
        for feature_name in categorical_features:
            if feature_name not in features or feature_name not in pattern_features:
                continue
            
            value = features[feature_name]
            if value is None:
                continue
            
            dist = pattern_features[feature_name].get('distribution', {})
            probability = dist.get(value, 0.0)
            
            weight = self._get_feature_weight(feature_name)
            similarities.append(probability)
            weights.append(weight)
        
        if not similarities:
            return 0.0
        
        # Calcular similitud promedio ponderada
        total_weight = sum(weights)
        if total_weight == 0:
            return 0.0
        
        weighted_similarity = sum(s * w for s, w in zip(similarities, weights)) / total_weight
        return float(np.clip(weighted_similarity, 0.0, 1.0))
    
    def _get_feature_weight(self, feature_name: str) -> float:
        """
        Retorna el peso de una característica para el cálculo de similitud
        
        Características más importantes tienen mayor peso
        """
        weights = {
            # Características muy importantes
            'avg_velocity': 2.0,
            'movement_pattern': 2.0,
            'straightness': 1.5,
            
            # Características importantes
            'velocity_pattern': 1.5,
            'direction_pattern': 1.5,
            'curvature': 1.0,
            'stop_patterns': 1.0,
            
            # Características menos importantes
            'max_velocity': 0.8,
            'velocity_variance': 0.5,
            'avg_acceleration': 0.5,
            'acceleration_variance': 0.3,
            'path_length': 0.5,
            'duration': 0.3,
            'direction_changes': 0.5,
        }
        
        return weights.get(feature_name, 0.5)
    
    def _calculate_confidence(self, best_similarity: float, 
                             all_similarities: Dict[int, float]) -> float:
        """
        Calcula la confianza en la clasificación basada en similitudes
        
        Args:
            best_similarity: Mejor similitud encontrada
            all_similarities: Todas las similitudes por clase
            
        Returns:
            Confianza (0-1)
        """
        if not all_similarities:
            return 0.0
        
        similarities = list(all_similarities.values())
        
        # Si solo hay una clase, confianza basada en similitud absoluta
        if len(similarities) == 1:
            return float(np.clip(best_similarity, 0.0, 1.0))
        
        # Ordenar similitudes
        sorted_sims = sorted(similarities, reverse=True)
        best = sorted_sims[0]
        second_best = sorted_sims[1] if len(sorted_sims) > 1 else 0.0
        
        # Confianza = similitud del mejor * diferencia con el segundo
        difference = best - second_best
        confidence = best * (1.0 + difference)  # Más diferencia = más confianza
        
        return float(np.clip(confidence, 0.0, 1.0))
    
    def validate_batch(self, trajectories: Dict[int, List[Dict]],
                      yolo_classes: Dict[int, int]) -> Dict[int, Tuple[int, float, Dict]]:
        """
        Valida múltiples trayectorias
        
        Args:
            trajectories: Dict {track_id: trayectoria}
            yolo_classes: Dict {track_id: class_id_yolo}
            
        Returns:
            Dict {track_id: (validated_class, confidence, details)}
        """
        results = {}
        
        for track_id, trajectory in trajectories.items():
            yolo_class = yolo_classes.get(track_id)
            if yolo_class is None:
                logger.warning(f"No hay clase YOLO para track {track_id}")
                continue
            
            try:
                validated_class, confidence, details = self.validate_class(
                    trajectory, yolo_class
                )
                results[track_id] = (validated_class, confidence, details)
            except Exception as e:
                logger.error(f"Error validando track {track_id}: {e}", exc_info=True)
                # En caso de error, mantener clase YOLO
                results[track_id] = (yolo_class, 0.5, {'error': str(e)})
        
        return results
