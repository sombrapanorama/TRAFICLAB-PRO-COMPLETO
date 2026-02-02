"""
Entrenador Automático de Modelos IA
Entrena modelos de Frame Selector y Label Validator cuando hay suficientes datos
"""

import logging
from pathlib import Path
from typing import Optional, Dict
from PyQt6.QtCore import QThread, pyqtSignal

from core.ai_training_data_collector import AITrainingDataCollector
from core.ai_frame_selector import AIFrameSelector
from core.ai_label_validator import AILabelValidator
from utils.config_manager import get_config_manager

logger = logging.getLogger(__name__)


class AIModelTrainer(QThread):
    """
    Worker thread para entrenar modelos IA en segundo plano
    """
    
    # Señales
    training_started = pyqtSignal(str)  # Nombre del modelo
    training_finished = pyqtSignal(str, bool, str)  # (modelo, éxito, mensaje)
    training_progress = pyqtSignal(str, int, int)  # (modelo, actual, total)
    
    def __init__(self, data_collector: Optional[AITrainingDataCollector] = None,
                 min_frame_samples: int = 100, min_label_samples: int = 50):
        """
        Inicializa el entrenador
        
        Args:
            data_collector: Recolector de datos (opcional, se crea uno nuevo si no se proporciona)
            min_frame_samples: Mínimo de muestras para entrenar Frame Selector
            min_label_samples: Mínimo de muestras para entrenar Label Validator
        """
        super().__init__()
        self.config = get_config_manager()
        
        self.data_collector = data_collector or AITrainingDataCollector()
        self.min_frame_samples = min_frame_samples
        self.min_label_samples = min_label_samples
        
        # Rutas de modelos
        project_root = Path(__file__).parent.parent
        self.models_dir = project_root / "models"
        self.models_dir.mkdir(parents=True, exist_ok=True)
        
        self.frame_selector_model_path = self.models_dir / "ai_frame_selector.pkl"
        self.label_validator_model_path = self.models_dir / "ai_label_validator.pkl"
        
        self.should_stop = False
    
    def run(self):
        """Ejecuta el entrenamiento en segundo plano"""
        try:
            # Verificar datos disponibles
            frame_count = self.data_collector.get_frame_decisions_count()
            label_count = self.data_collector.get_label_corrections_count()
            
            logger.info(f"Datos disponibles: {frame_count} decisiones de frames, {label_count} correcciones de labels")
            
            # Entrenar Frame Selector si hay suficientes datos
            if frame_count >= self.min_frame_samples:
                self._train_frame_selector()
            else:
                logger.info(f"Frame Selector: Insuficientes datos ({frame_count}/{self.min_frame_samples})")
            
            # Entrenar Label Validator si hay suficientes datos
            if label_count >= self.min_label_samples:
                self._train_label_validator()
            else:
                logger.info(f"Label Validator: Insuficientes datos ({label_count}/{self.min_label_samples})")
            
        except Exception as e:
            logger.error(f"Error en entrenamiento automático: {e}", exc_info=True)
    
    def _train_frame_selector(self):
        """Entrena el modelo Frame Selector"""
        try:
            self.training_started.emit("Frame Selector")
            logger.info("Iniciando entrenamiento de Frame Selector...")
            
            # Obtener datos de entrenamiento
            training_data = self.data_collector.get_training_data_for_frame_selector()
            
            if not training_data:
                self.training_finished.emit("Frame Selector", False, "No hay datos de entrenamiento")
                return
            
            logger.info(f"Entrenando Frame Selector con {len(training_data)} ejemplos...")
            
            # Crear y entrenar modelo
            frame_selector = AIFrameSelector()
            
            # Actualizar progreso
            self.training_progress.emit("Frame Selector", 0, len(training_data))
            
            # Entrenar
            success = frame_selector.train(training_data)
            
            if success:
                # Guardar modelo
                frame_selector.save_model(self.frame_selector_model_path)
                self.training_finished.emit(
                    "Frame Selector", 
                    True, 
                    f"Modelo entrenado con {len(training_data)} ejemplos"
                )
                logger.info(f"Frame Selector entrenado y guardado en: {self.frame_selector_model_path}")
            else:
                self.training_finished.emit("Frame Selector", False, "Error al entrenar modelo")
                logger.error("Error al entrenar Frame Selector")
                
        except Exception as e:
            logger.error(f"Error al entrenar Frame Selector: {e}", exc_info=True)
            self.training_finished.emit("Frame Selector", False, f"Error: {str(e)}")
    
    def _train_label_validator(self):
        """Entrena el modelo Label Validator"""
        try:
            self.training_started.emit("Label Validator")
            logger.info("Iniciando entrenamiento de Label Validator...")
            
            # Obtener datos de entrenamiento
            training_data = self.data_collector.get_training_data_for_label_validator()
            
            if not training_data:
                self.training_finished.emit("Label Validator", False, "No hay datos de entrenamiento")
                return
            
            logger.info(f"Entrenando Label Validator con {len(training_data)} ejemplos...")
            
            # Crear y entrenar modelo
            label_validator = AILabelValidator()
            
            # Actualizar progreso
            self.training_progress.emit("Label Validator", 0, len(training_data))
            
            # Entrenar
            success = label_validator.train(training_data)
            
            if success:
                # Guardar modelo
                label_validator.save_model(self.label_validator_model_path)
                self.training_finished.emit(
                    "Label Validator", 
                    True, 
                    f"Modelo entrenado con {len(training_data)} ejemplos"
                )
                logger.info(f"Label Validator entrenado y guardado en: {self.label_validator_model_path}")
            else:
                self.training_finished.emit("Label Validator", False, "Error al entrenar modelo")
                logger.error("Error al entrenar Label Validator")
                
        except Exception as e:
            logger.error(f"Error al entrenar Label Validator: {e}", exc_info=True)
            self.training_finished.emit("Label Validator", False, f"Error: {str(e)}")
    
    def check_and_train_if_ready(self):
        """
        Verifica si hay suficientes datos y entrena automáticamente
        Retorna True si se inició el entrenamiento
        """
        frame_count = self.data_collector.get_frame_decisions_count()
        label_count = self.data_collector.get_label_corrections_count()
        
        should_train = False
        
        # Verificar Frame Selector
        if frame_count >= self.min_frame_samples:
            if not self.frame_selector_model_path.exists():
                should_train = True
                logger.info("Frame Selector: Datos suficientes, modelo no existe. Iniciando entrenamiento...")
        
        # Verificar Label Validator
        if label_count >= self.min_label_samples:
            if not self.label_validator_model_path.exists():
                should_train = True
                logger.info("Label Validator: Datos suficientes, modelo no existe. Iniciando entrenamiento...")
        
        if should_train:
            self.start()  # Iniciar thread
            return True
        
        return False
    
    def stop(self):
        """Detiene el entrenamiento"""
        self.should_stop = True


class AIModelTrainerManager:
    """
    Gestor para entrenamiento automático de modelos IA
    """
    
    def __init__(self):
        self.config = get_config_manager()
        self.data_collector = AITrainingDataCollector()
        
        # Configuración desde config
        ai_config = self.config.get("ai_automation", {})
        frame_config = ai_config.get("frame_selector", {})
        label_config = ai_config.get("label_validator", {})
        
        min_frame_samples = frame_config.get("min_training_samples", 100)
        min_label_samples = label_config.get("min_training_samples", 50)
        
        self.trainer = AIModelTrainer(
            data_collector=self.data_collector,
            min_frame_samples=min_frame_samples,
            min_label_samples=min_label_samples
        )
        
        # Conectar señales
        self.trainer.training_finished.connect(self._on_training_finished)
    
    def _on_training_finished(self, model_name: str, success: bool, message: str):
        """Callback cuando termina el entrenamiento"""
        if success:
            logger.info(f"✅ {model_name} entrenado exitosamente: {message}")
        else:
            logger.warning(f"⚠️ {model_name} falló: {message}")
    
    def check_and_train(self):
        """
        Verifica y entrena modelos si hay suficientes datos
        Retorna True si se inició el entrenamiento
        """
        return self.trainer.check_and_train_if_ready()
    
    def get_status(self) -> Dict:
        """
        Retorna el estado actual de los modelos
        
        Returns:
            Dict con información de estado
        """
        frame_count = self.data_collector.get_frame_decisions_count()
        label_count = self.data_collector.get_label_corrections_count()
        
        project_root = Path(__file__).parent.parent
        models_dir = project_root / "models"
        frame_selector_path = models_dir / "ai_frame_selector.pkl"
        label_validator_path = models_dir / "ai_label_validator.pkl"
        
        ai_config = self.config.get("ai_automation", {})
        frame_config = ai_config.get("frame_selector", {})
        label_config = ai_config.get("label_validator", {})
        
        min_frame_samples = frame_config.get("min_training_samples", 100)
        min_label_samples = label_config.get("min_training_samples", 50)
        
        return {
            "frame_selector": {
                "trained": frame_selector_path.exists(),
                "data_count": frame_count,
                "min_samples": min_frame_samples,
                "ready": frame_count >= min_frame_samples,
                "model_path": str(frame_selector_path)
            },
            "label_validator": {
                "trained": label_validator_path.exists(),
                "data_count": label_count,
                "min_samples": min_label_samples,
                "ready": label_count >= min_label_samples,
                "model_path": str(label_validator_path)
            }
        }
    
    def train_manually(self):
        """
        Inicia entrenamiento manual de modelos
        """
        if self.trainer.isRunning():
            logger.warning("Entrenamiento ya en progreso")
            return False
        
        self.trainer.start()
        return True
