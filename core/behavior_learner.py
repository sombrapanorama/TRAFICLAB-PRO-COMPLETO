"""
Aprendizaje Continuo de Comportamiento
=======================================

Recolecta trayectorias confiables, decide cuándo reentrenar y gestiona versionado.

Funcionalidades:
- Recolectar trayectorias confiables
- Generar ventanas (2s con step 1s)
- Decidir cuándo reentrenar (cada N videos o X días)
- Validar nuevo modelo vs anterior
- Versionado y rollback automático
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta
from collections import defaultdict

from utils.config_manager import get_config_manager, get_base_path
from utils.behavior_database_manager import BehaviorDatabaseManager
from core.behavior_feature_extractor import BehaviorFeatureExtractor

logger = logging.getLogger(__name__)


class BehaviorLearner:
    """
    Aprendizaje continuo de patrones de comportamiento
    
    Recolecta trayectorias confiables y decide cuándo reentrenar el modelo.
    """
    
    def __init__(self, project_root: Optional[Path] = None):
        """
        Inicializa el learner
        
        Args:
            project_root: Ruta raíz del proyecto (opcional)
        """
        self.config = get_config_manager()
        
        if project_root is None:
            project_root = get_base_path()
        self.project_root = Path(project_root)
        
        # Componentes
        self.db_manager = BehaviorDatabaseManager(project_root)
        self.feature_extractor = BehaviorFeatureExtractor()
        
        # Configuración
        self.min_track_length = 30  # Mínimo de frames para considerar confiable
        self.window_size_seconds = 2.0  # Ventana de 2 segundos
        self.window_step_seconds = 1.0  # Step de 1 segundo
        self.fps = 30.0  # FPS del video (se puede ajustar)
        
        # Criterios de reentrenamiento
        self.min_videos_for_retrain = 5  # Mínimo de videos procesados
        self.min_days_for_retrain = 7  # Mínimo de días desde último entrenamiento
        
        # Estado
        self.last_training_date: Optional[datetime] = None
        self.videos_processed_since_training = 0
        self.state_file = self.project_root / "data" / "behavior_learner_state.json"
        self._load_state()
        
        logger.info("BehaviorLearner inicializado")
    
    def _load_state(self):
        """Carga estado del learner"""
        if self.state_file.exists():
            try:
                with open(self.state_file, 'r', encoding='utf-8') as f:
                    state = json.load(f)
                    if state.get("last_training_date"):
                        self.last_training_date = datetime.fromisoformat(state["last_training_date"])
                    self.videos_processed_since_training = state.get("videos_processed_since_training", 0)
            except Exception as e:
                logger.error(f"Error al cargar estado: {e}")
                self.last_training_date = None
                self.videos_processed_since_training = 0
        else:
            self.last_training_date = None
            self.videos_processed_since_training = 0
    
    def _save_state(self):
        """Guarda estado del learner"""
        state = {
            "last_training_date": self.last_training_date.isoformat() if self.last_training_date else None,
            "videos_processed_since_training": self.videos_processed_since_training
        }
        try:
            self.state_file.parent.mkdir(parents=True, exist_ok=True)
            with open(self.state_file, 'w', encoding='utf-8') as f:
                json.dump(state, f, indent=2, ensure_ascii=False)
        except Exception as e:
            logger.error(f"Error al guardar estado: {e}")
    
    def collect_reliable_trajectories(self, trajectories: Dict[int, List[Dict]],
                                     video_id: Optional[str] = None) -> List[Dict]:
        """
        Recolecta trayectorias confiables y genera ventanas
        
        Args:
            trajectories: Dict {track_id: [puntos de trayectoria]}
            video_id: ID del video (opcional)
        
        Returns:
            Lista de muestras con features y labels
        """
        samples = []
        
        for track_id, trajectory in trajectories.items():
            # Filtrar trayectorias muy cortas
            if len(trajectory) < self.min_track_length:
                continue
            
            # Generar ventanas deslizantes
            window_size_frames = int(self.window_size_seconds * self.fps)
            window_step_frames = int(self.window_step_seconds * self.fps)
            
            for start_idx in range(0, len(trajectory) - window_size_frames + 1, window_step_frames):
                window = trajectory[start_idx:start_idx + window_size_frames]
                
                # Extraer features
                try:
                    features = self.feature_extractor.extract_features(window)
                    
                    # Obtener clase más común en la ventana (label)
                    class_ids = [point.get('class_id') for point in window if point.get('class_id') is not None]
                    if not class_ids:
                        continue
                    
                    from collections import Counter
                    most_common_class = Counter(class_ids).most_common(1)[0][0]
                    
                    # Crear muestra
                    sample = {
                        'video_id': video_id or 'unknown',
                        'track_id': track_id,
                        'window_start': start_idx,
                        'window_end': start_idx + window_size_frames,
                        'class_id': int(most_common_class),
                        **features
                    }
                    
                    samples.append(sample)
                
                except Exception as e:
                    logger.warning(f"Error al extraer features de track {track_id}: {e}")
                    continue
        
        logger.info(f"Recolectadas {len(samples)} muestras confiables de {len(trajectories)} tracks")
        return samples
    
    def add_samples_to_database(self, samples: List[Dict]):
        """
        Agrega muestras a la base de datos
        
        Args:
            samples: Lista de muestras con features y labels
        """
        if not samples:
            return
        
        # Cargar dataset existente
        df_existing = self.db_manager.load_dataset()
        
        # Convertir nuevas muestras a DataFrame
        try:
            import pandas as pd
            df_new = pd.DataFrame(samples)
            
            # Combinar con existente
            if df_existing is not None:
                df_combined = pd.concat([df_existing, df_new], ignore_index=True)
            else:
                df_combined = df_new
            
            # Guardar
            self.db_manager.save_dataset(df_combined.to_dict('records'))
            logger.info(f"Agregadas {len(samples)} muestras a la base de datos")
        
        except ImportError:
            logger.error("pandas no disponible, no se pueden agregar muestras")
        except Exception as e:
            logger.error(f"Error al agregar muestras: {e}")
    
    def should_retrain(self) -> Tuple[bool, str]:
        """
        Decide si debe reentrenar el modelo
        
        Returns:
            (debe_reentrenar, razón)
        """
        # Verificar si hay suficientes videos procesados
        if self.videos_processed_since_training >= self.min_videos_for_retrain:
            return True, f"{self.videos_processed_since_training} videos procesados desde último entrenamiento"
        
        # Verificar si han pasado suficientes días
        if self.last_training_date:
            days_since = (datetime.now() - self.last_training_date).days
            if days_since >= self.min_days_for_retrain:
                return True, f"{days_since} días desde último entrenamiento"
        
        # Verificar si hay suficientes muestras nuevas
        df = self.db_manager.load_dataset()
        if df is not None:
            # Comparar con última versión (simplificado)
            # En producción, se podría comparar número de muestras nuevas
            pass
        
        return False, "Criterios de reentrenamiento no cumplidos"
    
    def validate_new_model(self, new_model_version: str) -> Tuple[bool, Dict]:
        """
        Valida nuevo modelo comparándolo con el anterior
        
        Args:
            new_model_version: Versión del nuevo modelo
        
        Returns:
            (es_mejor, métricas_comparación)
        """
        # Cargar modelos
        new_model_data = self.db_manager.load_model(new_model_version)
        if new_model_data is None:
            return False, {"error": "No se pudo cargar nuevo modelo"}
        
        # Obtener versión anterior
        available_versions = self.db_manager.get_available_versions()
        if len(available_versions) < 2:
            # No hay modelo anterior, aceptar
            return True, {"message": "Primer modelo, aceptado automáticamente"}
        
        previous_version = available_versions[1]  # Segunda más reciente
        previous_model_data = self.db_manager.load_model(previous_version)
        if previous_model_data is None:
            return True, {"message": "No se pudo cargar modelo anterior, aceptando nuevo"}
        
        # Comparar estadísticas
        new_stats = self.db_manager.load_statistics(new_model_version)
        old_stats = self.db_manager.load_statistics(previous_version)
        
        if new_stats and old_stats:
            new_accuracy = new_stats.get("test_metrics", {}).get("accuracy", 0)
            old_accuracy = old_stats.get("test_metrics", {}).get("accuracy", 0)
            
            if new_accuracy > old_accuracy:
                return True, {
                    "new_accuracy": new_accuracy,
                    "old_accuracy": old_accuracy,
                    "improvement": new_accuracy - old_accuracy
                }
            else:
                return False, {
                    "new_accuracy": new_accuracy,
                    "old_accuracy": old_accuracy,
                    "degradation": old_accuracy - new_accuracy
                }
        
        # Si no hay estadísticas, aceptar por defecto
        return True, {"message": "No hay estadísticas para comparar, aceptando nuevo modelo"}
    
    def mark_training_completed(self, model_version: str):
        """
        Marca entrenamiento como completado
        
        Args:
            model_version: Versión del modelo entrenado
        """
        self.last_training_date = datetime.now()
        self.videos_processed_since_training = 0
        self._save_state()
        
        logger.info(f"Entrenamiento completado: modelo {model_version}")
    
    def mark_video_processed(self):
        """Marca que se procesó un video"""
        self.videos_processed_since_training += 1
        self._save_state()
    
    def get_status(self) -> Dict:
        """Obtiene estado actual del learner"""
        should_retrain, reason = self.should_retrain()
        
        return {
            "last_training_date": self.last_training_date.isoformat() if self.last_training_date else None,
            "videos_processed_since_training": self.videos_processed_since_training,
            "should_retrain": should_retrain,
            "retrain_reason": reason,
            "min_videos_for_retrain": self.min_videos_for_retrain,
            "min_days_for_retrain": self.min_days_for_retrain
        }
