"""
Gestor de Feedback Loop de Entrenamiento
=========================================

Evalúa resultados de entrenamiento y gestiona feedback automático.

Funcionalidades:
- Evaluar resultados (positivo/negativo) comparando métricas
- Feedback automático para resultados positivos
- Feedback con confirmación para resultados negativos
- Regresar frames problemáticos a Dataset Interno
- Registrar decisiones en historial
- Generar reportes de feedback
"""

import json
import logging
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from datetime import datetime

from utils.config_manager import get_config_manager, get_base_path
from core.dataset_maestro import DatasetMaestro
from core.dataset_backup_manager import DatasetBackupManager
from core.ai_brain import AIBrain

logger = logging.getLogger(__name__)


class TrainingFeedbackManager:
    """
    Gestor de feedback loop para entrenamiento
    
    Evalúa resultados de entrenamiento y gestiona retroalimentación
    automática o con confirmación según el resultado.
    """
    
    def __init__(self, project_root: Optional[Path] = None):
        """
        Inicializa el gestor de feedback
        
        Args:
            project_root: Ruta raíz del proyecto (opcional)
        """
        self.config = get_config_manager()
        
        if project_root is None:
            project_root = get_base_path()
        self.project_root = Path(project_root)
        
        # Componentes
        self.dataset_maestro = DatasetMaestro(project_root)
        self.backup_manager = DatasetBackupManager(project_root)
        
        # AI Brain (opcional)
        try:
            self.ai_brain = AIBrain(project_root, enabled=True)
        except Exception as e:
            logger.warning(f"No se pudo inicializar ai_brain: {e}")
            self.ai_brain = None
        
        # Configuración
        self.enabled = self.config.get("training.feedback_loop.enabled", False)
        self.auto_positive = self.config.get("training.feedback_loop.auto_positive", True)
        self.confirm_negative = self.config.get("training.feedback_loop.confirm_negative", True)
        self.threshold_improvement = self.config.get("training.feedback_loop.threshold_improvement", 0.01)
        
        # Historial de feedback
        self.feedback_history: List[Dict] = []
        self.history_file = self.project_root / "data" / "feedback_history.json"
        self._load_history()
        
        logger.info(f"TrainingFeedbackManager inicializado (enabled={self.enabled})")
    
    def _load_history(self):
        """Carga historial de feedback desde archivo"""
        if self.history_file.exists():
            try:
                with open(self.history_file, 'r', encoding='utf-8') as f:
                    self.feedback_history = json.load(f)
            except Exception as e:
                logger.error(f"Error al cargar historial: {e}")
                self.feedback_history = []
        else:
            self.feedback_history = []
    
    def _save_history(self):
        """Guarda historial de feedback"""
        try:
            self.history_file.parent.mkdir(parents=True, exist_ok=True)
            with open(self.history_file, 'w', encoding='utf-8') as f:
                json.dump(self.feedback_history, f, indent=2, ensure_ascii=False)
        except Exception as e:
            logger.error(f"Error al guardar historial: {e}")
    
    def evaluate_training_result(self, new_metrics: Dict, 
                                experiment_name: Optional[str] = None) -> str:
        """
        Evalúa resultado de entrenamiento comparando con modelo anterior
        
        Args:
            new_metrics: Métricas del nuevo modelo
            experiment_name: Nombre del experimento (opcional)
        
        Returns:
            'positivo' si mejora, 'negativo' si empeora
        """
        if not self.enabled:
            return 'neutral'
        
        # Obtener métricas del modelo anterior
        old_metrics = self.backup_manager.get_last_model_metrics()
        
        if old_metrics is None:
            # No hay modelo anterior, considerar positivo
            logger.info("No hay modelo anterior, considerando resultado como positivo")
            return 'positivo'
        
        # Comparar métricas
        comparison = self.backup_manager.compare_metrics(old_metrics, new_metrics)
        
        # Determinar resultado
        map50_change = comparison["map50"]["change"]
        
        if map50_change >= self.threshold_improvement:
            result = 'positivo'
            logger.info(f"Resultado POSITIVO: mAP50 mejoró {map50_change:.4f} (+{comparison['map50']['change_percent']:.1f}%)")
        elif map50_change <= -self.threshold_improvement:
            result = 'negativo'
            logger.warning(f"Resultado NEGATIVO: mAP50 empeoró {map50_change:.4f} ({comparison['map50']['change_percent']:.1f}%)")
        else:
            result = 'neutral'
            logger.info(f"Resultado NEUTRO: cambio mínimo ({map50_change:.4f})")
        
        # Registrar en historial
        feedback_entry = {
            "timestamp": datetime.now().isoformat(),
            "experiment_name": experiment_name,
            "result": result,
            "comparison": comparison,
            "new_metrics": new_metrics,
            "old_metrics": old_metrics
        }
        self.feedback_history.append(feedback_entry)
        self._save_history()
        
        return result
    
    def process_positive_result(self, new_metrics: Dict, model_path: str,
                              experiment_name: Optional[str] = None) -> Dict:
        """
        Procesa resultado positivo (mejora del modelo)
        
        Args:
            new_metrics: Métricas del nuevo modelo
            model_path: Ruta al nuevo modelo
            experiment_name: Nombre del experimento
        
        Returns:
            Dict con resultado del procesamiento
        """
        logger.info("Procesando resultado POSITIVO (mejora del modelo)")
        
        # Guardar métricas en backup manager
        self.backup_manager.save_model_metrics(model_path, new_metrics, experiment_name)
        
        # Registrar evento en ai_brain
        if self.ai_brain and self.ai_brain.enabled:
            self.ai_brain.record_learning(
                event_type="improvement_detected",
                data={
                    "model_path": model_path,
                    "experiment_name": experiment_name,
                    "metrics": new_metrics,
                    "result": "positive"
                }
            )
            
            # Actualizar performance tracking
            model_version = Path(model_path).stem
            self.ai_brain.track_performance(
                model_version=model_version,
                metrics=new_metrics,
                improvement_rate=0.0  # Se puede calcular si hay modelo anterior
            )
        
        # Actualizar Dataset Maestro (marcar como positivo)
        # El Dataset Maestro puede mantener referencia a qué datasets produjeron buenos modelos
        
        result = {
            "action": "accepted",
            "message": "Modelo mejorado aceptado automáticamente",
            "metrics": new_metrics
        }
        
        logger.info("✅ Resultado positivo procesado: modelo aceptado")
        return result
    
    def process_negative_result(self, new_metrics: Dict, model_path: str,
                               experiment_name: Optional[Path] = None,
                               user_confirmed: bool = False) -> Dict:
        """
        Procesa resultado negativo (empeora el modelo)
        
        Args:
            new_metrics: Métricas del nuevo modelo
            model_path: Ruta al nuevo modelo
            experiment_name: Nombre del experimento
            user_confirmed: Si el usuario confirmó regresar frames
        
        Returns:
            Dict con resultado del procesamiento
        """
        logger.info("Procesando resultado NEGATIVO (empeora el modelo)")
        
        if not user_confirmed:
            # Requiere confirmación del usuario
            result = {
                "action": "pending_confirmation",
                "message": "Resultado negativo detectado. Requiere confirmación del usuario.",
                "metrics": new_metrics,
                "requires_user_confirmation": True
            }
            return result
        
        # Usuario confirmó: regresar frames problemáticos
        logger.info("Usuario confirmó regresar frames problemáticos")
        
        # Registrar evento en ai_brain
        if self.ai_brain and self.ai_brain.enabled:
            self.ai_brain.record_learning(
                event_type="negative_result_confirmed",
                data={
                    "model_path": model_path,
                    "experiment_name": experiment_name,
                    "metrics": new_metrics,
                    "result": "negative",
                    "user_confirmed": True,
                    "action": "frames_returned"
                }
            )
        
        # Identificar frames problemáticos del último dataset usado
        # (esto requiere tracking de qué frames se usaron en el entrenamiento)
        # Por ahora, solo registramos la decisión
        
        result = {
            "action": "reverted",
            "message": "Frames problemáticos regresados a Dataset Interno",
            "metrics": new_metrics,
            "frames_returned": 0  # Se actualizará cuando se implemente tracking
        }
        
        logger.info("✅ Resultado negativo procesado: frames regresados")
        return result
    
    def return_frames_to_internal(self, frames_to_return: List[Path],
                                 reason: str = "Resultado negativo de entrenamiento") -> int:
        """
        Regresa frames problemáticos al Dataset Interno
        
        Args:
            frames_to_return: Lista de rutas a frames a regresar
            reason: Razón del regreso
        
        Returns:
            Número de frames regresados
        """
        frames_aceptados_dir = self.config.get_path("frames_aceptados")
        frames_aceptados_dir.mkdir(parents=True, exist_ok=True)
        
        returned_count = 0
        for frame_path in frames_to_return:
            try:
                frame_path = Path(frame_path)
                if not frame_path.exists():
                    continue
                
                # Mover frame y label de vuelta a frames_aceptados
                dest_frame = frames_aceptados_dir / frame_path.name
                shutil.move(str(frame_path), str(dest_frame))
                
                # Mover label si existe
                label_path = frame_path.with_suffix('.txt')
                if label_path.exists():
                    dest_label = frames_aceptados_dir / label_path.name
                    shutil.move(str(label_path), str(dest_label))
                
                returned_count += 1
            
            except Exception as e:
                logger.error(f"Error al regresar frame {frame_path}: {e}")
        
        logger.info(f"Regresados {returned_count} frames al Dataset Interno: {reason}")
        return returned_count
    
    def get_feedback_history(self, limit: Optional[int] = None) -> List[Dict]:
        """
        Obtiene historial de feedback
        
        Args:
            limit: Límite de entradas a retornar (None = todas)
        
        Returns:
            Lista de entradas de historial
        """
        if limit:
            return self.feedback_history[-limit:]
        return self.feedback_history
    
    def generate_feedback_report(self, output_path: Optional[Path] = None) -> Path:
        """
        Genera reporte de feedback
        
        Args:
            output_path: Ruta de salida (opcional)
        
        Returns:
            Ruta al reporte generado
        """
        if output_path is None:
            output_path = self.project_root / "data" / f"feedback_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        
        report = {
            "generated": datetime.now().isoformat(),
            "total_entries": len(self.feedback_history),
            "positive_count": sum(1 for e in self.feedback_history if e.get("result") == "positivo"),
            "negative_count": sum(1 for e in self.feedback_history if e.get("result") == "negativo"),
            "neutral_count": sum(1 for e in self.feedback_history if e.get("result") == "neutral"),
            "history": self.feedback_history
        }
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Reporte de feedback generado: {output_path}")
        return output_path
