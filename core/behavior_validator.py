"""
Validador de Comportamiento
===========================

Valida y corrige clasificaciones YOLO usando características de comportamiento.

Funcionalidades:
- Carga modelo versionado (model + scaler + schema)
- Predice probabilidades por clase
- Aplica reglas de corrección conservadoras
- Anti-flip-flop (requerir M ventanas consecutivas)
- Logging de correcciones
"""

import logging
from typing import Dict, List, Optional, Tuple
from collections import defaultdict
import numpy as np

from utils.config_manager import get_config_manager
from utils.behavior_database_manager import BehaviorDatabaseManager
from core.behavior_feature_extractor import BehaviorFeatureExtractor
from core.unified_database_manager import UnifiedDatabaseManager
from core.ai_brain import AIBrain

logger = logging.getLogger(__name__)


class BehaviorValidator:
    """
    Validador de comportamiento que corrige clasificaciones YOLO
    
    Usa un modelo de ML entrenado para predecir la clase más probable
    basándose en características de movimiento de la trayectoria.
    """
    
    def __init__(self, fps: float = 30.0, model_version: Optional[str] = None):
        """
        Inicializa el validador
        
        Args:
            fps: Frames por segundo del video
            model_version: Versión del modelo a cargar (None = última versión)
        """
        self.config = get_config_manager()
        self.fps = fps
        
        # Inicializar componentes
        self.feature_extractor = BehaviorFeatureExtractor(fps)
        self.db_manager = BehaviorDatabaseManager()
        
        # Unified Database y AI Brain (opcionales, para trazabilidad)
        try:
            self.unified_db = UnifiedDatabaseManager(enabled=True)
            self.ai_brain = AIBrain(enabled=True)
        except Exception as e:
            logger.warning(f"No se pudo inicializar unified_db/ai_brain: {e}")
            self.unified_db = None
            self.ai_brain = None
        
        # Modelo y artifacts
        self.model = None
        self.scaler = None
        self.schema = None
        self.model_version = None
        self.model_type = 'sklearn'  # 'sklearn' | 'lstm'
        self.is_loaded = False
        
        # Configuración
        self.yolo_confidence_threshold = self.config.get(
            "behavior_validation.yolo_confidence_threshold", 0.90
        )
        self.contradiction_threshold = self.config.get(
            "behavior_validation.behavior_contradiction_threshold", 0.20
        )
        self.alternative_threshold = self.config.get(
            "behavior_validation.behavior_alternative_threshold", 0.70
        )
        self.min_consecutive_windows = self.config.get(
            "behavior_validation.min_consecutive_windows", 3
        )
        
        # Historial de correcciones por track (para anti-flip-flop)
        self.correction_history: Dict[int, List[Dict]] = defaultdict(list)
        
        # Cargar modelo si se especifica versión
        if model_version:
            self.load_model(model_version)
        else:
            # Intentar cargar última versión
            latest_version = self.db_manager.get_latest_version()
            if latest_version:
                self.load_model(latest_version)
    
    def load_model(self, version: str) -> bool:
        """
        Carga modelo versionado con todos sus artifacts (detección automática de formato)
        
        Args:
            version: Versión del modelo (ej: "v003")
        
        Returns:
            True si se cargó exitosamente
        """
        try:
            # Intentar cargar con detección automática
            model_data = self.db_manager.load_model_auto(version)
            
            if model_data is None:
                # Fallback a método antiguo (compatibilidad)
                model_data = self.db_manager.load_model(version)
                if model_data:
                    model_data['model_type'] = 'sklearn'
            
            if model_data is None:
                logger.error(f"No se pudo cargar modelo versión {version}")
                return False
            
            self.model_type = model_data.get('model_type', 'sklearn')
            self.model = model_data['model']
            self.scaler = model_data['scaler']
            self.schema = model_data['schema']
            self.model_version = version
            self.is_loaded = True
            
            logger.info(f"Modelo de comportamiento versión {version} cargado exitosamente (tipo: {self.model_type})")
            return True
        
        except Exception as e:
            logger.error(f"Error al cargar modelo versión {version}: {e}", exc_info=True)
            self.is_loaded = False
            return False
    
    def predict(self, trajectory_window: List[Dict]) -> Optional[Dict[int, float]]:
        """
        Predice probabilidades por clase para una ventana de trayectoria
        
        Args:
            trajectory_window: Lista de puntos de trayectoria
        
        Returns:
            Dict {class_id: probability} o None si hay error
        """
        if not self.is_loaded:
            logger.warning("Modelo no cargado, no se puede predecir")
            return None
        
        try:
            # Extraer features
            features = self.feature_extractor.extract_features(trajectory_window)
            
            # Validar compatibilidad con schema
            is_compatible, error_msg = self.db_manager.validate_feature_compatibility(
                features, self.schema
            )
            if not is_compatible:
                logger.error(f"Features incompatibles con schema: {error_msg}")
                return None
            
            # Procesar según tipo de modelo
            if self.model_type == 'lstm':
                # Procesar secuencia para LSTM
                sequence = self._prepare_sequence(features, trajectory_window)
                if sequence is None:
                    return None
                
                # Predecir con LSTM
                probabilities = self.model.predict_proba(sequence)
                
                # Convertir a dict {class_id: probability}
                num_classes = self.model.num_classes
                result = {int(class_id): float(prob) for class_id, prob in enumerate(probabilities)}
            else:
                # Método scikit-learn (existente)
                feature_array = self.db_manager.features_to_array(features, self.schema)
                if feature_array is None:
                    return None
                
                # Normalizar si hay scaler
                if self.scaler is not None:
                    feature_array = self.scaler.transform([feature_array])[0]
                
                # Predecir probabilidades
                probabilities = self.model.predict_proba([feature_array])[0]
                
                # Convertir a dict {class_id: probability}
                class_ids = self.model.classes_ if hasattr(self.model, 'classes_') else list(range(len(probabilities)))
                result = {int(class_id): float(prob) for class_id, prob in zip(class_ids, probabilities)}
            
            return result
        
        except Exception as e:
            logger.error(f"Error al predecir: {e}", exc_info=True)
            return None
    
    def should_correct(self, yolo_class: int, yolo_confidence: float,
                      behavior_probs: Dict[int, float], track_length: int) -> Tuple[bool, Optional[int], str]:
        """
        Decide si debe corregir la clasificación YOLO
        
        Reglas de corrección conservadoras:
        1. No corregir si YOLO muy seguro (conf > threshold) y track estable (>30 frames)
        2. Solo corregir si contradicción fuerte: p_behavior(yolo_class) < threshold y p_behavior(best) > threshold
        3. Peso dinámico: w_behavior crece con longitud del track
        4. Score combinado: score_behavior > score_yolo * 1.2
        
        Args:
            yolo_class: Clase predicha por YOLO
            yolo_confidence: Confianza de YOLO
            behavior_probs: Probabilidades por clase del modelo de comportamiento
            track_length: Longitud del track en frames
        
        Returns:
            (debe_corregir, nueva_clase, razón)
        """
        if not behavior_probs:
            return False, None, "No hay probabilidades de comportamiento"
        
        # Regla 1: No corregir si YOLO muy seguro y track estable
        if yolo_confidence > self.yolo_confidence_threshold and track_length > 30:
            return False, None, f"YOLO muy confiable (conf={yolo_confidence:.2f}) y track estable ({track_length} frames)"
        
        # Obtener probabilidad de comportamiento para la clase YOLO
        p_behavior_yolo = behavior_probs.get(yolo_class, 0.0)
        
        # Obtener mejor clase según comportamiento
        best_behavior_class = max(behavior_probs, key=behavior_probs.get)
        p_behavior_best = behavior_probs[best_behavior_class]
        
        # Regla 2: Solo corregir si contradicción fuerte
        if p_behavior_yolo < self.contradiction_threshold and p_behavior_best > self.alternative_threshold:
            # Hay contradicción fuerte y alternativa clara
            return True, best_behavior_class, f"Contradicción fuerte: p(yolo)={p_behavior_yolo:.2f} < {self.contradiction_threshold}, p(best)={p_behavior_best:.2f} > {self.alternative_threshold}"
        
        # Regla 3: Peso dinámico según longitud del track
        T_full = 60  # frames para peso completo
        w_behavior = min(1.0, track_length / T_full)
        w_yolo = 1.0 - w_behavior
        
        # Score combinado
        score_yolo = w_yolo * yolo_confidence
        score_behavior = w_behavior * p_behavior_best
        
        # Regla 4: Corregir si comportamiento es significativamente mejor
        if score_behavior > score_yolo * 1.2:  # 20% mejor
            return True, best_behavior_class, f"Score comportamiento ({score_behavior:.2f}) > score YOLO ({score_yolo:.2f}) * 1.2"
        
        return False, None, "Sin corrección necesaria"
    
    def validate_and_correct(self, track_id: int, yolo_class: int, yolo_confidence: float,
                           trajectory_window: List[Dict], track_length: int) -> Tuple[int, bool, Optional[str]]:
        """
        Valida y corrige clasificación para un track
        
        Args:
            track_id: ID del track
            yolo_class: Clase predicha por YOLO
            yolo_confidence: Confianza de YOLO
            trajectory_window: Ventana de trayectoria reciente
            track_length: Longitud total del track
        
        Returns:
            (clase_final, fue_corregida, razón)
        """
        if not self.is_loaded:
            return yolo_class, False, "Modelo no cargado"
        
        # Predecir probabilidades
        behavior_probs = self.predict(trajectory_window)
        if behavior_probs is None:
            return yolo_class, False, "Error al predecir"
        
        # Decidir si corregir
        should_correct, new_class, reason = self.should_correct(
            yolo_class, yolo_confidence, behavior_probs, track_length
        )
        
        if not should_correct:
            return yolo_class, False, reason
        
        # Aplicar anti-flip-flop: requerir M ventanas consecutivas
        correction_entry = {
            'frame': track_length,
            'yolo_class': yolo_class,
            'new_class': new_class,
            'reason': reason
        }
        self.correction_history[track_id].append(correction_entry)
        
        # Verificar si hay suficientes correcciones consecutivas
        recent_corrections = self.correction_history[track_id][-self.min_consecutive_windows:]
        if len(recent_corrections) >= self.min_consecutive_windows:
            # Verificar que todas apunten a la misma clase
            all_same_class = all(
                corr['new_class'] == new_class 
                for corr in recent_corrections
            )
            
            if all_same_class:
                logger.debug(
                    f"Track {track_id}: Corrección aplicada {yolo_class} -> {new_class} "
                    f"(razón: {reason})"
                )
                
                # Registrar corrección en unified_database y ai_brain
                self._register_correction(track_id, yolo_class, new_class, reason, yolo_confidence)
                
                return new_class, True, reason
            else:
                # Correcciones inconsistentes, no aplicar
                return yolo_class, False, "Correcciones inconsistentes (anti-flip-flop)"
        
        # Aún no hay suficientes correcciones consecutivas
        return yolo_class, False, f"Esperando {self.min_consecutive_windows} ventanas consecutivas"
    
    def get_correction_statistics(self) -> Dict:
        """Obtiene estadísticas de correcciones realizadas"""
        total_corrections = sum(len(history) for history in self.correction_history.values())
        applied_corrections = sum(
            1 for history in self.correction_history.values()
            if len(history) >= self.min_consecutive_windows
        )
        
        return {
            "total_tracks_with_corrections": len(self.correction_history),
            "total_correction_attempts": total_corrections,
            "applied_corrections": applied_corrections,
            "model_version": self.model_version,
            "model_type": self.model_type,
            "is_loaded": self.is_loaded
        }
    
    def _prepare_sequence(self, features: Dict[str, float], trajectory_window: List[Dict]) -> Optional[np.ndarray]:
        """
        Prepara secuencia temporal para LSTM desde features y ventana de trayectoria
        
        Args:
            features: Features extraídas (dict)
            trajectory_window: Ventana de trayectoria original
        
        Returns:
            Array numpy [1, seq_len, n_features] o None si hay error
        """
        if self.model_type != 'lstm':
            return None
        
        try:
            import numpy as np
            
            # Obtener orden de features del schema
            feature_order = self.schema.get('feature_order', [])
            if not feature_order:
                feature_order = self.schema.get('feature_names', [])
            
            if not feature_order:
                logger.error("No se pudo obtener orden de features del schema")
                return None
            
            # Crear secuencia: usar la ventana completa para extraer features por timestep
            # Si la ventana es pequeña, repetir el último punto
            min_seq_len = 5  # Mínimo de timesteps para LSTM
            seq_len = max(min_seq_len, len(trajectory_window))
            
            # Extraer features para cada punto de la trayectoria
            sequence = []
            for i, point in enumerate(trajectory_window):
                # Extraer features de este punto y contexto
                # Usar ventana deslizante de 3 puntos centrada en este punto
                start_idx = max(0, i - 1)
                end_idx = min(len(trajectory_window), i + 2)
                window_slice = trajectory_window[start_idx:end_idx]
                
                # Extraer features de esta sub-ventana
                point_features = self.feature_extractor.extract_features(window_slice)
                
                # Convertir a array en orden correcto
                feature_array = self.db_manager.features_to_array(point_features, self.schema)
                if feature_array is None:
                    # Usar features globales si falla
                    feature_array = self.db_manager.features_to_array(features, self.schema)
                    if feature_array is None:
                        return None
                
                sequence.append(feature_array)
            
            # Si la secuencia es muy corta, repetir el último punto
            while len(sequence) < min_seq_len:
                if sequence:
                    sequence.append(sequence[-1].copy())
                else:
                    # Fallback: usar features globales
                    feature_array = self.db_manager.features_to_array(features, self.schema)
                    if feature_array is None:
                        return None
                    sequence.append(feature_array)
            
            # Normalizar si hay scaler
            if self.scaler is not None:
                sequence = self.scaler.transform(sequence)
            
            # Convertir a numpy array y agregar dimensión de batch
            sequence_array = np.array(sequence, dtype=np.float32)
            sequence_array = np.expand_dims(sequence_array, 0)  # [1, seq_len, n_features]
            
            return sequence_array
        
        except Exception as e:
            logger.error(f"Error al preparar secuencia para LSTM: {e}", exc_info=True)
            return None
    
    def reset_track_history(self, track_id: Optional[int] = None):
        """
        Resetea historial de correcciones
        
        Args:
            track_id: ID del track específico (None = todos)
        """
        if track_id is not None:
            if track_id in self.correction_history:
                del self.correction_history[track_id]
        else:
            self.correction_history.clear()
    
    def _register_correction(self, track_id: int, yolo_class: int, corrected_class: int,
                            reason: str, yolo_confidence: float,
                            video_id: Optional[str] = None, frame_id: Optional[int] = None):
        """
        Registra corrección en unified_database y ai_brain
        
        Args:
            track_id: ID del track
            yolo_class: Clase original
            corrected_class: Clase corregida
            reason: Razón de la corrección
            yolo_confidence: Confianza de YOLO
            video_id: ID del video (opcional)
            frame_id: ID del frame (opcional)
        """
        try:
            # Registrar en unified_database si está disponible
            if self.unified_db and self.unified_db.enabled:
                self.unified_db.create_link(
                    video_id=video_id or "unknown",
                    frame_id=frame_id or 0,
                    track_id=track_id,
                    yolo_class=yolo_class,
                    yolo_confidence=yolo_confidence,
                    behavior_corrected_class=corrected_class,
                    correction_applied=True,
                    correction_reason=reason,
                    behavior_model_version=self.model_version
                )
                
                # Registrar en corrections_log
                self.unified_db.register_correction(
                    video_id=video_id or "unknown",
                    track_id=track_id,
                    frame_id=frame_id or 0,
                    yolo_class=yolo_class,
                    corrected_class=corrected_class,
                    reason=reason
                )
            
            # Registrar en ai_brain si está disponible
            if self.ai_brain and self.ai_brain.enabled:
                self.ai_brain.record_learning(
                    event_type="correction_applied",
                    data={
                        "track_id": track_id,
                        "video_id": video_id or "unknown",
                        "frame_id": frame_id or 0,
                        "yolo_class": yolo_class,
                        "corrected_class": corrected_class,
                        "reason": reason,
                        "yolo_confidence": yolo_confidence,
                        "behavior_model_version": self.model_version
                    }
                )
        
        except Exception as e:
            logger.warning(f"Error al registrar corrección: {e}")
