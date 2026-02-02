"""
IA para Selección Inteligente de Frames
Predice si un frame es útil para entrenamiento basado en características extraídas
"""

import logging
import numpy as np
from pathlib import Path
from typing import List, Dict, Optional, Tuple
import pickle
import json

logger = logging.getLogger(__name__)

# Intentar importar scikit-learn
try:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import StandardScaler
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    logger.warning("scikit-learn no disponible. IA Frame Selector deshabilitado.")


class AIFrameSelector:
    """
    Selector inteligente de frames usando Machine Learning
    
    Aprende de decisiones históricas del usuario (frames aceptados/rechazados)
    para predecir qué frames son más útiles para entrenamiento.
    """
    
    def __init__(self, model_path: Optional[Path] = None):
        """
        Inicializa el selector de frames
        
        Args:
            model_path: Ruta al modelo entrenado (opcional)
        """
        self.model = None
        self.scaler = None
        self.model_path = model_path
        self.is_trained = False
        
        if not SKLEARN_AVAILABLE:
            logger.warning("scikit-learn no disponible. Frame Selector funcionará en modo básico.")
            return
        
        # Cargar modelo si existe
        if model_path and Path(model_path).exists():
            self.load_model(model_path)
        else:
            # Inicializar modelo nuevo
            self.model = RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                min_samples_split=5,
                random_state=42,
                n_jobs=-1
            )
            self.scaler = StandardScaler()
    
    def extract_features(self, frame: np.ndarray, detections: List[Dict], 
                        video_metadata: Optional[Dict] = None) -> np.ndarray:
        """
        Extrae características de un frame para el modelo
        
        Args:
            frame: Frame de video (numpy array)
            detections: Lista de detecciones YOLO
            video_metadata: Metadata adicional del video (opcional)
            
        Returns:
            Array de características normalizadas
        """
        features = []
        
        # 1. Características de detecciones
        num_detections = len(detections)
        features.append(num_detections)
        
        if num_detections > 0:
            confidences = [d.get('confidence', 0) for d in detections]
            features.append(np.mean(confidences))  # Confianza promedio
            features.append(np.std(confidences))   # Desviación estándar
            features.append(np.min(confidences))   # Confianza mínima
            features.append(np.max(confidences))   # Confianza máxima
            
            # Número de detecciones por nivel de confianza
            low_conf = sum(1 for c in confidences if c < 0.3)
            med_conf = sum(1 for c in confidences if 0.3 <= c < 0.5)
            high_conf = sum(1 for c in confidences if c >= 0.5)
            features.extend([low_conf, med_conf, high_conf])
            
            # Diversidad de clases
            classes = [d.get('class_id', -1) for d in detections]
            unique_classes = len(set(classes))
            features.append(unique_classes)
            
            # Tamaño promedio de bounding boxes
            areas = []
            for det in detections:
                bbox = det.get('bbox', [0, 0, 0, 0])
                if len(bbox) == 4:
                    area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
                    areas.append(area)
            if areas:
                features.append(np.mean(areas))
                features.append(np.std(areas))
            else:
                features.extend([0, 0])
        else:
            # Sin detecciones
            features.extend([0] * 10)  # Rellenar con ceros
        
        # 2. Características del frame
        if frame is not None:
            h, w = frame.shape[:2]
            features.append(w)   # Ancho
            features.append(h)    # Alto
            features.append(w * h)  # Área total
            
            # Estadísticas de brillo
            if len(frame.shape) == 3:
                gray = np.mean(frame, axis=2)
            else:
                gray = frame
            features.append(np.mean(gray))   # Brillo promedio
            features.append(np.std(gray))    # Contraste
        else:
            features.extend([0] * 5)
        
        # 3. Metadata del video (si disponible)
        if video_metadata:
            features.append(video_metadata.get('fps', 30))
            features.append(video_metadata.get('duration', 0))
        else:
            features.extend([30, 0])
        
        return np.array(features, dtype=np.float32)
    
    def predict(self, frame: np.ndarray, detections: List[Dict], 
               video_metadata: Optional[Dict] = None) -> Tuple[bool, float]:
        """
        Predice si un frame es útil
        
        Args:
            frame: Frame de video
            detections: Lista de detecciones YOLO
            video_metadata: Metadata del video
            
        Returns:
            (es_útil, probabilidad)
        """
        if not SKLEARN_AVAILABLE or not self.is_trained:
            # Modo básico: usar heurística simple
            return self._basic_heuristic(detections)
        
        try:
            # Extraer características
            features = self.extract_features(frame, detections, video_metadata)
            features = features.reshape(1, -1)
            
            # Normalizar
            if self.scaler is not None:
                features = self.scaler.transform(features)
            
            # Predecir
            prediction = self.model.predict(features)[0]
            probability = self.model.predict_proba(features)[0][1]  # Probabilidad de clase positiva
            
            return bool(prediction), float(probability)
            
        except Exception as e:
            logger.error(f"Error en predicción de frame: {e}")
            return self._basic_heuristic(detections)
    
    def _basic_heuristic(self, detections: List[Dict]) -> Tuple[bool, float]:
        """
        Heurística básica cuando el modelo no está entrenado
        
        Args:
            detections: Lista de detecciones
            
        Returns:
            (es_útil, probabilidad_estimada)
        """
        if not detections:
            return False, 0.2  # Frames sin detecciones menos útiles
        
        num_detections = len(detections)
        avg_confidence = np.mean([d.get('confidence', 0) for d in detections])
        
        # Heurística simple: frames con detecciones moderadas y confianza media
        if 2 <= num_detections <= 10 and 0.3 <= avg_confidence <= 0.7:
            return True, 0.7
        elif num_detections > 0:
            return True, 0.5
        else:
            return False, 0.2
    
    def train(self, training_data: List[Tuple[np.ndarray, List[Dict], bool, Optional[Dict]]]):
        """
        Entrena el modelo con datos históricos
        
        Args:
            training_data: Lista de (frame, detections, es_útil, metadata)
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
            
            for frame, detections, is_useful, metadata in training_data:
                features = self.extract_features(frame, detections, metadata)
                X.append(features)
                y.append(1 if is_useful else 0)
            
            X = np.array(X)
            y = np.array(y)
            
            # Normalizar características
            self.scaler.fit(X)
            X_scaled = self.scaler.transform(X)
            
            # Entrenar modelo
            self.model.fit(X_scaled, y)
            self.is_trained = True
            
            # Calcular precisión
            accuracy = self.model.score(X_scaled, y)
            logger.info(f"Modelo entrenado con {len(training_data)} ejemplos. Precisión: {accuracy:.2%}")
            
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
            
            # Guardar modelo y scaler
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
        """Verifica si el selector está disponible y entrenado"""
        return SKLEARN_AVAILABLE and self.is_trained
