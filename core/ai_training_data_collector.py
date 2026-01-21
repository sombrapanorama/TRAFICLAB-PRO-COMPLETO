"""
Recolector de Datos de Entrenamiento para IA
Captura decisiones del usuario (aceptar/rechazar frames) para entrenar modelos IA
"""

import json
import logging
from pathlib import Path
from typing import List, Dict, Optional
from datetime import datetime
import numpy as np
import cv2

from core.ai_frame_selector import AIFrameSelector
from utils.config_manager import get_config_manager

logger = logging.getLogger(__name__)


class AITrainingDataCollector:
    """
    Recolecta datos de entrenamiento para modelos IA basado en decisiones del usuario
    """
    
    def __init__(self, data_dir: Optional[Path] = None):
        """
        Inicializa el recolector de datos
        
        Args:
            data_dir: Directorio donde guardar los datos (opcional)
        """
        self.config = get_config_manager()
        
        # Directorio de datos
        if data_dir is None:
            project_root = Path(__file__).parent.parent
            data_dir = project_root / "data" / "ai_training_data"
        
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
        # Archivos de datos
        self.frame_decisions_file = self.data_dir / "frame_decisions.json"
        self.label_corrections_file = self.data_dir / "label_corrections.json"
        
        # Frame selector para extraer características
        self.frame_selector = AIFrameSelector()
        
        # Cargar datos existentes
        self.frame_decisions = self._load_json(self.frame_decisions_file, [])
        self.label_corrections = self._load_json(self.label_corrections_file, [])
        
        logger.info(f"AI Training Data Collector inicializado. Datos en: {self.data_dir}")
    
    def _load_json(self, file_path: Path, default: List) -> List:
        """Carga datos JSON o retorna default si no existe"""
        if file_path.exists():
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except Exception as e:
                logger.warning(f"Error al cargar {file_path}: {e}")
        return default.copy()
    
    def _save_json(self, file_path: Path, data: List):
        """Guarda datos en JSON"""
        try:
            with open(file_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
        except Exception as e:
            logger.error(f"Error al guardar {file_path}: {e}")
    
    def record_frame_decision(self, frame_path: str, detections: List[Dict], 
                             accepted: bool, video_metadata: Optional[Dict] = None,
                             frame_image: Optional[np.ndarray] = None):
        """
        Registra una decisión del usuario sobre un frame
        
        Args:
            frame_path: Ruta al frame
            detections: Lista de detecciones YOLO
            accepted: True si el frame fue aceptado, False si fue rechazado
            video_metadata: Metadata del video (opcional)
            frame_image: Imagen del frame como numpy array (opcional, se carga si no se proporciona)
        """
        try:
            frame_path = Path(frame_path)
            
            # Cargar frame si no se proporciona
            if frame_image is None:
                if frame_path.exists():
                    frame_image = cv2.imread(str(frame_path))
                else:
                    logger.warning(f"Frame no encontrado: {frame_path}")
                    return
            
            if frame_image is None:
                logger.warning(f"No se pudo cargar frame: {frame_path}")
                return
            
            # Extraer características usando AIFrameSelector
            features = self.frame_selector.extract_features(
                frame_image, detections, video_metadata
            )
            
            # Crear registro
            record = {
                "frame_path": str(frame_path),
                "detections": detections,
                "metadata": video_metadata or {},
                "accepted": accepted,
                "timestamp": datetime.now().isoformat(),
                "features": features.tolist() if isinstance(features, np.ndarray) else features
            }
            
            # Agregar a la lista
            self.frame_decisions.append(record)
            
            # Guardar periódicamente (cada 10 registros)
            if len(self.frame_decisions) % 10 == 0:
                self._save_json(self.frame_decisions_file, self.frame_decisions)
                logger.debug(f"Guardados {len(self.frame_decisions)} registros de decisiones")
            
            logger.debug(f"Registro de decisión: {frame_path.name} - {'Aceptado' if accepted else 'Rechazado'}")
            
        except Exception as e:
            logger.error(f"Error al registrar decisión de frame: {e}", exc_info=True)
    
    def record_label_correction(self, frame_path: str, original_detections: List[Dict],
                               corrected_detections: List[Dict], frame_shape: tuple):
        """
        Registra una corrección manual de labels
        
        Args:
            frame_path: Ruta al frame
            original_detections: Detecciones originales (auto-generadas)
            corrected_detections: Detecciones corregidas manualmente
            frame_shape: (ancho, alto) del frame
        """
        try:
            # Calcular score de calidad basado en correcciones
            # Si hubo muchas correcciones, el score original era bajo
            num_original = len(original_detections)
            num_corrected = len(corrected_detections)
            
            # Calcular diferencias
            changes = abs(num_original - num_corrected)
            
            # Score de calidad estimado (0-1)
            # Si hubo muchos cambios, el score original era bajo
            if num_original > 0:
                quality_score = max(0.0, 1.0 - (changes / num_original))
            else:
                quality_score = 0.5 if num_corrected > 0 else 0.3
            
            # Calcular confianza promedio original
            original_confidence = 0.0
            if original_detections:
                confidences = [d.get('confidence', 0) for d in original_detections]
                original_confidence = np.mean(confidences) if confidences else 0.0
            
            # Crear registro
            record = {
                "frame_path": str(frame_path),
                "original_detections": original_detections,
                "corrected_detections": corrected_detections,
                "frame_shape": frame_shape,
                "original_confidence": float(original_confidence),
                "quality_score": float(quality_score),
                "timestamp": datetime.now().isoformat()
            }
            
            # Agregar a la lista
            self.label_corrections.append(record)
            
            # Guardar periódicamente
            if len(self.label_corrections) % 10 == 0:
                self._save_json(self.label_corrections_file, self.label_corrections)
                logger.debug(f"Guardados {len(self.label_corrections)} registros de correcciones")
            
            logger.debug(f"Registro de corrección: {Path(frame_path).name} - Score: {quality_score:.2f}")
            
        except Exception as e:
            logger.error(f"Error al registrar corrección de label: {e}", exc_info=True)
    
    def get_training_data_for_frame_selector(self) -> List[tuple]:
        """
        Obtiene datos de entrenamiento para AIFrameSelector
        
        Returns:
            Lista de (frame, detections, is_useful, metadata)
        """
        training_data = []
        
        for record in self.frame_decisions:
            try:
                frame_path = Path(record['frame_path'])
                if not frame_path.exists():
                    continue
                
                frame = cv2.imread(str(frame_path))
                if frame is None:
                    continue
                
                detections = record.get('detections', [])
                is_useful = record.get('accepted', False)
                metadata = record.get('metadata', {})
                
                training_data.append((frame, detections, is_useful, metadata))
                
            except Exception as e:
                logger.warning(f"Error al procesar registro para entrenamiento: {e}")
                continue
        
        return training_data
    
    def get_training_data_for_label_validator(self) -> List[tuple]:
        """
        Obtiene datos de entrenamiento para AILabelValidator
        
        Returns:
            Lista de (detections, frame_shape, original_confidence, quality_score)
        """
        training_data = []
        
        for record in self.label_corrections:
            try:
                detections = record.get('original_detections', [])
                frame_shape = tuple(record.get('frame_shape', (640, 480)))
                original_confidence = record.get('original_confidence', 0.0)
                quality_score = record.get('quality_score', 0.5)
                
                training_data.append((detections, frame_shape, original_confidence, quality_score))
                
            except Exception as e:
                logger.warning(f"Error al procesar registro para entrenamiento: {e}")
                continue
        
        return training_data
    
    def get_frame_decisions_count(self) -> int:
        """Retorna el número de decisiones de frames registradas"""
        return len(self.frame_decisions)
    
    def get_label_corrections_count(self) -> int:
        """Retorna el número de correcciones de labels registradas"""
        return len(self.label_corrections)
    
    def save_all(self):
        """Guarda todos los datos en disco"""
        self._save_json(self.frame_decisions_file, self.frame_decisions)
        self._save_json(self.label_corrections_file, self.label_corrections)
        logger.info("Todos los datos guardados en disco")
    
    def clear_data(self):
        """Limpia todos los datos (usar con precaución)"""
        self.frame_decisions = []
        self.label_corrections = []
        self.save_all()
        logger.warning("Todos los datos de entrenamiento han sido eliminados")
