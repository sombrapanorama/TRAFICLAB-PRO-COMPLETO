"""
IA para Validación de Labels
Valida la calidad de las anotaciones YOLO generadas automáticamente
"""

import logging
import numpy as np
from pathlib import Path
from typing import List, Dict, Optional, Tuple
import pickle

logger = logging.getLogger(__name__)

# Intentar importar scikit-learn
try:
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.preprocessing import StandardScaler
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    logger.warning("scikit-learn no disponible. IA Label Validator deshabilitado.")


class AILabelValidator:
    """
    Validador inteligente de labels usando Machine Learning
    
    Aprende de correcciones manuales del usuario para predecir
    qué labels necesitan revisión o corrección.
    """
    
    def __init__(self, model_path: Optional[Path] = None):
        """
        Inicializa el validador de labels
        
        Args:
            model_path: Ruta al modelo entrenado (opcional)
        """
        self.model = None
        self.scaler = None
        self.model_path = model_path
        self.is_trained = False
        
        if not SKLEARN_AVAILABLE:
            logger.warning("scikit-learn no disponible. Label Validator funcionará en modo básico.")
            return
        
        # Cargar modelo si existe
        if model_path and Path(model_path).exists():
            self.load_model(model_path)
        else:
            # Inicializar modelo nuevo
            self.model = RandomForestRegressor(
                n_estimators=100,
                max_depth=10,
                min_samples_split=5,
                random_state=42,
                n_jobs=-1
            )
            self.scaler = StandardScaler()
    
    def extract_features(self, detections: List[Dict], frame_shape: Tuple[int, int],
                        original_confidence: float) -> np.ndarray:
        """
        Extrae características de las detecciones para validación
        
        Args:
            detections: Lista de detecciones YOLO
            frame_shape: (ancho, alto) del frame
            original_confidence: Confianza promedio original de las detecciones
            
        Returns:
            Array de características normalizadas
        """
        features = []
        
        w, h = frame_shape
        
        # 1. Características básicas
        num_detections = len(detections)
        features.append(num_detections)
        features.append(original_confidence)
        
        if num_detections > 0:
            confidences = [d.get('confidence', 0) for d in detections]
            features.append(np.mean(confidences))
            features.append(np.std(confidences))
            features.append(np.min(confidences))
            features.append(np.max(confidences))
            
            # Distribución de confianza
            very_low = sum(1 for c in confidences if c < 0.25)
            low = sum(1 for c in confidences if 0.25 <= c < 0.4)
            medium = sum(1 for c in confidences if 0.4 <= c < 0.6)
            high = sum(1 for c in confidences if c >= 0.6)
            features.extend([very_low, low, medium, high])
            
            # Características de bounding boxes
            areas = []
            aspect_ratios = []
            positions_x = []
            positions_y = []
            
            for det in detections:
                bbox = det.get('bbox', [0, 0, 0, 0])
                if len(bbox) == 4:
                    x1, y1, x2, y2 = bbox
                    area = (x2 - x1) * (y2 - y1)
                    areas.append(area)
                    
                    width = x2 - x1
                    height = y2 - y1
                    if height > 0:
                        aspect_ratio = width / height
                        aspect_ratios.append(aspect_ratio)
                    
                    # Posición relativa
                    center_x = (x1 + x2) / 2 / w
                    center_y = (y1 + y2) / 2 / h
                    positions_x.append(center_x)
                    positions_y.append(center_y)
            
            if areas:
                features.append(np.mean(areas) / (w * h))  # Área relativa promedio
                features.append(np.std(areas) / (w * h))   # Variabilidad de áreas
                features.append(np.min(areas) / (w * h))   # Área mínima
                features.append(np.max(areas) / (w * h))   # Área máxima
            else:
                features.extend([0, 0, 0, 0])
            
            if aspect_ratios:
                features.append(np.mean(aspect_ratios))
                features.append(np.std(aspect_ratios))
            else:
                features.extend([0, 0])
            
            if positions_x:
                features.append(np.mean(positions_x))  # Centro X promedio
                features.append(np.std(positions_x))   # Dispersión X
                features.append(np.mean(positions_y))  # Centro Y promedio
                features.append(np.std(positions_y))   # Dispersión Y
            else:
                features.extend([0, 0, 0, 0])
            
            # Diversidad de clases
            classes = [d.get('class_id', -1) for d in detections]
            unique_classes = len(set(classes))
            features.append(unique_classes)
            
            # Frecuencia de cada clase
            class_counts = {}
            for cls_id in classes:
                class_counts[cls_id] = class_counts.get(cls_id, 0) + 1
            max_class_freq = max(class_counts.values()) if class_counts else 0
            features.append(max_class_freq / num_detections)  # Frecuencia relativa máxima
            
        else:
            # Sin detecciones
            features.extend([0] * 25)
        
        # 2. Características de consistencia (si hay múltiples detecciones)
        if num_detections > 1:
            # Calcular superposiciones (IoU)
            overlaps = []
            for i, det1 in enumerate(detections):
                for det2 in detections[i+1:]:
                    bbox1 = det1.get('bbox', [0, 0, 0, 0])
                    bbox2 = det2.get('bbox', [0, 0, 0, 0])
                    if len(bbox1) == 4 and len(bbox2) == 4:
                        iou = self._calculate_iou(bbox1, bbox2)
                        overlaps.append(iou)
            
            if overlaps:
                features.append(np.mean(overlaps))  # Superposición promedio
                features.append(np.max(overlaps))    # Superposición máxima
                features.append(sum(1 for o in overlaps if o > 0.5))  # Número de superposiciones altas
            else:
                features.extend([0, 0, 0])
        else:
            features.extend([0, 0, 0])
        
        return np.array(features, dtype=np.float32)
    
    def _calculate_iou(self, box1: List[float], box2: List[float]) -> float:
        """Calcula IoU entre dos bounding boxes"""
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])
        
        if x2 <= x1 or y2 <= y1:
            return 0.0
        
        intersection = (x2 - x1) * (y2 - y1)
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0.0
    
    def predict_quality_score(self, detections: List[Dict], frame_shape: Tuple[int, int],
                            original_confidence: float) -> Tuple[float, Dict[str, float]]:
        """
        Predice un score de calidad para las detecciones (0-1, mayor es mejor)
        
        Args:
            detections: Lista de detecciones YOLO
            frame_shape: (ancho, alto) del frame
            original_confidence: Confianza promedio original
            
        Returns:
            (score_calidad, detalles)
        """
        if not SKLEARN_AVAILABLE or not self.is_trained:
            # Modo básico: usar heurística simple
            return self._basic_heuristic(detections, original_confidence)
        
        try:
            # Extraer características
            features = self.extract_features(detections, frame_shape, original_confidence)
            features = features.reshape(1, -1)
            
            # Normalizar
            if self.scaler is not None:
                features = self.scaler.transform(features)
            
            # Predecir score (0-1)
            score = self.model.predict(features)[0]
            score = max(0.0, min(1.0, score))  # Clamp entre 0 y 1
            
            # Detalles adicionales
            details = {
                'num_detections': len(detections),
                'avg_confidence': np.mean([d.get('confidence', 0) for d in detections]) if detections else 0,
                'predicted_score': float(score)
            }
            
            return float(score), details
            
        except Exception as e:
            logger.error(f"Error en predicción de calidad: {e}")
            return self._basic_heuristic(detections, original_confidence)
    
    def _basic_heuristic(self, detections: List[Dict], original_confidence: float) -> Tuple[float, Dict[str, float]]:
        """
        Heurística básica cuando el modelo no está entrenado
        
        Args:
            detections: Lista de detecciones
            original_confidence: Confianza promedio
            
        Returns:
            (score, detalles)
        """
        if not detections:
            return 0.3, {'num_detections': 0, 'avg_confidence': 0, 'predicted_score': 0.3}
        
        num_detections = len(detections)
        avg_conf = np.mean([d.get('confidence', 0) for d in detections])
        
        # Score basado en número de detecciones y confianza
        if num_detections == 0:
            score = 0.3
        elif 1 <= num_detections <= 5 and 0.4 <= avg_conf <= 0.7:
            score = 0.8  # Rango óptimo
        elif num_detections > 10:
            score = 0.5  # Demasiadas detecciones (posibles falsos positivos)
        elif avg_conf < 0.3:
            score = 0.4  # Confianza muy baja
        elif avg_conf > 0.8:
            score = 0.7  # Confianza muy alta (puede estar bien, pero menos diverso)
        else:
            score = 0.6  # Rango medio
        
        return score, {
            'num_detections': num_detections,
            'avg_confidence': avg_conf,
            'predicted_score': score
        }
    
    def needs_review(self, detections: List[Dict], frame_shape: Tuple[int, int],
                    original_confidence: float, threshold: float = 0.6) -> Tuple[bool, float, Dict]:
        """
        Determina si un label necesita revisión manual
        
        Args:
            detections: Lista de detecciones
            frame_shape: (ancho, alto) del frame
            original_confidence: Confianza promedio
            threshold: Umbral de calidad (por debajo necesita revisión)
            
        Returns:
            (necesita_revisión, score, detalles)
        """
        score, details = self.predict_quality_score(detections, frame_shape, original_confidence)
        needs_review = score < threshold
        
        return needs_review, score, details
    
    def train(self, training_data: List[Tuple[List[Dict], Tuple[int, int], float, float]]):
        """
        Entrena el modelo con datos históricos
        
        Args:
            training_data: Lista de (detections, frame_shape, original_confidence, quality_score)
                          donde quality_score es el score real basado en correcciones manuales
        """
        if not SKLEARN_AVAILABLE:
            logger.error("scikit-learn no disponible. No se puede entrenar.")
            return False
        
        if not training_data:
            logger.warning("No hay datos de entrenamiento")
            return False
        
        try:
            X = []
            y = []
            
            for detections, frame_shape, original_confidence, quality_score in training_data:
                features = self.extract_features(detections, frame_shape, original_confidence)
                X.append(features)
                y.append(quality_score)
            
            X = np.array(X)
            y = np.array(y)
            
            # Normalizar características
            self.scaler.fit(X)
            X_scaled = self.scaler.transform(X)
            
            # Entrenar modelo
            self.model.fit(X_scaled, y)
            self.is_trained = True
            
            # Calcular error
            predictions = self.model.predict(X_scaled)
            mse = np.mean((predictions - y) ** 2)
            logger.info(f"Modelo entrenado con {len(training_data)} ejemplos. MSE: {mse:.4f}")
            
            return True
            
        except Exception as e:
            logger.error(f"Error al entrenar modelo: {e}", exc_info=True)
            return False
    
    def save_model(self, output_path: Path):
        """Guarda el modelo entrenado"""
        if not self.is_trained:
            logger.warning("Modelo no entrenado. No se puede guardar.")
            return False
        
        try:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            model_data = {
                'model': self.model,
                'scaler': self.scaler,
                'is_trained': self.is_trained
            }
            
            with open(output_path, 'wb') as f:
                pickle.dump(model_data, f)
            
            logger.info(f"Modelo guardado en: {output_path}")
            return True
            
        except Exception as e:
            logger.error(f"Error al guardar modelo: {e}")
            return False
    
    def load_model(self, model_path: Path):
        """Carga un modelo entrenado"""
        try:
            model_path = Path(model_path)
            if not model_path.exists():
                logger.warning(f"Modelo no encontrado: {model_path}")
                return False
            
            with open(model_path, 'rb') as f:
                model_data = pickle.load(f)
            
            self.model = model_data['model']
            self.scaler = model_data['scaler']
            self.is_trained = model_data.get('is_trained', True)
            
            logger.info(f"Modelo cargado desde: {model_path}")
            return True
            
        except Exception as e:
            logger.error(f"Error al cargar modelo: {e}")
            return False
    
    def is_available(self) -> bool:
        """Verifica si el validador está disponible y entrenado"""
        return SKLEARN_AVAILABLE and self.is_trained
