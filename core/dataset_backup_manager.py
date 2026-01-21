"""
Gestor de Respaldo de Datasets
- Crea respaldos antes de distribuir nuevo dataset
- Compara métricas entre modelos
- Permite restaurar dataset anterior
"""

import shutil
import json
from pathlib import Path
from datetime import datetime
from typing import Dict, Optional, List
import logging

logger = logging.getLogger(__name__)


class DatasetBackupManager:
    """Gestiona respaldos y versiones de datasets"""
    
    def __init__(self, project_root: Path):
        self.project_root = project_root
        self.backups_dir = project_root / "dataset_backups"
        self.backups_dir.mkdir(parents=True, exist_ok=True)
        self.metadata_file = self.backups_dir / "backups_metadata.json"
        self.metadata = self._load_metadata()
    
    def _load_metadata(self) -> Dict:
        """Carga metadatos de respaldos"""
        if self.metadata_file.exists():
            try:
                with open(self.metadata_file, 'r', encoding='utf-8') as f:
                    metadata = json.load(f)
                    # Asegurar estructura con historial de modelos
                    if "model_history" not in metadata:
                        metadata["model_history"] = []
                    return metadata
            except Exception as e:
                logger.error(f"Error al cargar metadata: {e}")
        return {
            "backups": [], 
            "current": None, 
            "last_model_metrics": None,
            "model_history": []  # Historial de modelos entrenados
        }
    
    def _save_metadata(self):
        """Guarda metadatos de respaldos"""
        try:
            with open(self.metadata_file, 'w', encoding='utf-8') as f:
                json.dump(self.metadata, f, indent=2, ensure_ascii=False)
        except Exception as e:
            logger.error(f"Error al guardar metadata: {e}")
    
    def create_backup(self, dataset_dir: Path, model_metrics: Optional[Dict] = None) -> str:
        """
        Crea un respaldo del dataset actual
        
        Args:
            dataset_dir: Directorio del dataset a respaldar
            model_metrics: Métricas del modelo entrenado con este dataset
            
        Returns:
            ID del respaldo creado
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_id = f"backup_{timestamp}"
        backup_path = self.backups_dir / backup_id
        
        if not dataset_dir.exists():
            raise ValueError(f"El dataset no existe: {dataset_dir}")
        
        # Copiar dataset completo
        shutil.copytree(dataset_dir, backup_path, dirs_exist_ok=True)
        
        # Guardar metadatos
        backup_info = {
            "id": backup_id,
            "timestamp": timestamp,
            "date": datetime.now().isoformat(),
            "source_path": str(dataset_dir),
            "backup_path": str(backup_path),
            "model_metrics": model_metrics,
            "stats": self._count_files(backup_path)
        }
        
        self.metadata["backups"].append(backup_info)
        if self.metadata["current"]:
            # Guardar referencia al backup anterior
            backup_info["previous_backup"] = self.metadata["current"]
        self.metadata["current"] = backup_id
        self._save_metadata()
        
        logger.info(f"Respaldo creado: {backup_id}")
        return backup_id
    
    def _count_files(self, dataset_dir: Path) -> Dict[str, int]:
        """Cuenta archivos en el dataset"""
        stats = {}
        for split in ["train", "val", "test"]:
            images_dir = dataset_dir / split / "images"
            labels_dir = dataset_dir / split / "labels"
            stats[f"{split}_images"] = len(list(images_dir.glob("*.jpg")) + list(images_dir.glob("*.png"))) if images_dir.exists() else 0
            stats[f"{split}_labels"] = len(list(labels_dir.glob("*.txt"))) if labels_dir.exists() else 0
        return stats
    
    def restore_backup(self, backup_id: str, target_dir: Path) -> bool:
        """
        Restaura un respaldo
        
        Args:
            backup_id: ID del respaldo a restaurar
            target_dir: Directorio donde restaurar
            
        Returns:
            True si se restauró exitosamente
        """
        backup_info = self._get_backup_info(backup_id)
        if not backup_info:
            return False
        
        backup_path = Path(backup_info["backup_path"])
        if not backup_path.exists():
            logger.error(f"El respaldo no existe: {backup_path}")
            return False
        
        # Eliminar dataset actual si existe
        if target_dir.exists():
            shutil.rmtree(target_dir)
        
        # Copiar respaldo
        shutil.copytree(backup_path, target_dir)
        
        # Actualizar metadata
        self.metadata["current"] = backup_id
        self._save_metadata()
        
        logger.info(f"Dataset restaurado desde: {backup_id}")
        return True
    
    def _get_backup_info(self, backup_id: str) -> Optional[Dict]:
        """Obtiene información de un respaldo"""
        for backup in self.metadata["backups"]:
            if backup["id"] == backup_id:
                return backup
        return None
    
    def get_last_backup(self) -> Optional[Dict]:
        """Obtiene el último respaldo"""
        if not self.metadata["backups"]:
            return None
        return self.metadata["backups"][-1]
    
    def get_last_model_metrics(self) -> Optional[Dict]:
        """Obtiene métricas del último modelo entrenado"""
        return self.metadata.get("last_model_metrics")
    
    def update_last_model_metrics(self, metrics: Dict):
        """Actualiza métricas del último modelo"""
        self.metadata["last_model_metrics"] = metrics
        self._save_metadata()
    
    def compare_metrics(self, old_metrics: Dict, new_metrics: Dict) -> Dict:
        """
        Compara métricas entre dos modelos
        
        Returns:
            Diccionario con comparación detallada
        """
        comparison = {
            "map50": {
                "old": old_metrics.get("map50", 0),
                "new": new_metrics.get("map50", 0),
                "change": new_metrics.get("map50", 0) - old_metrics.get("map50", 0),
                "change_percent": 0
            },
            "map50_95": {
                "old": old_metrics.get("map50_95", 0),
                "new": new_metrics.get("map50_95", 0),
                "change": new_metrics.get("map50_95", 0) - old_metrics.get("map50_95", 0),
                "change_percent": 0
            },
            "precision": {
                "old": old_metrics.get("precision", 0),
                "new": new_metrics.get("precision", 0),
                "change": new_metrics.get("precision", 0) - old_metrics.get("precision", 0),
                "change_percent": 0
            },
            "recall": {
                "old": old_metrics.get("recall", 0),
                "new": new_metrics.get("recall", 0),
                "change": new_metrics.get("recall", 0) - old_metrics.get("recall", 0),
                "change_percent": 0
            }
        }
        
        # Calcular porcentajes de cambio
        for metric_name, metric_data in comparison.items():
            old_val = metric_data["old"]
            if old_val > 0:
                metric_data["change_percent"] = (metric_data["change"] / old_val) * 100
            else:
                metric_data["change_percent"] = 0 if metric_data["new"] == 0 else 100
        
        # Determinar si mejora
        map50_improved = comparison["map50"]["change"] > 0
        significant_improvement = comparison["map50"]["change"] >= 0.01  # 1% mejora
        
        comparison["improved"] = map50_improved
        comparison["significant_improvement"] = significant_improvement
        comparison["recommendation"] = self._get_recommendation(comparison)
        
        return comparison
    
    def _get_recommendation(self, comparison: Dict) -> str:
        """Genera recomendación basada en la comparación"""
        map50_change = comparison["map50"]["change"]
        map50_change_pct = comparison["map50"]["change_percent"]
        
        if map50_change >= 0.02:  # Mejora significativa (>2%)
            return "MANTENER - Mejora significativa en mAP50"
        elif map50_change >= 0.01:  # Mejora moderada (1-2%)
            return "MANTENER - Mejora moderada en mAP50"
        elif map50_change >= 0:  # Mejora pequeña (0-1%)
            return "MANTENER - Mejora pequeña, pero positiva"
        elif map50_change >= -0.01:  # Pequeña pérdida (0 a -1%)
            return "REVISAR - Pérdida pequeña, considerar mantener si otras métricas mejoran"
        elif map50_change >= -0.02:  # Pérdida moderada (-1% a -2%)
            return "REVERTIR - Pérdida moderada en mAP50"
        else:  # Pérdida significativa (>-2%)
            return "REVERTIR - Pérdida significativa en mAP50"
    
    def save_model_metrics(self, model_path: str, metrics: Dict, experiment_name: str = None) -> str:
        """
        Guarda métricas de un modelo entrenado en el historial
        
        Args:
            model_path: Ruta al archivo .pt del modelo
            metrics: Diccionario con métricas del modelo
            experiment_name: Nombre del experimento (opcional)
            
        Returns:
            ID del modelo guardado
        """
        model_id = f"model_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        model_info = {
            "id": model_id,
            "model_path": str(model_path),
            "experiment_name": experiment_name or Path(model_path).parent.parent.name,
            "timestamp": datetime.now().strftime("%Y%m%d_%H%M%S"),
            "date": datetime.now().isoformat(),
            "metrics": metrics.copy()
        }
        
        self.metadata["model_history"].append(model_info)
        self.metadata["last_model_metrics"] = metrics
        self._save_metadata()
        
        logger.info(f"Métricas de modelo guardadas: {model_id} (mAP50: {metrics.get('map50', 0):.4f})")
        return model_id
    
    def get_model_history(self) -> List[Dict]:
        """Obtiene el historial completo de modelos entrenados"""
        return self.metadata.get("model_history", [])
    
    def get_model_by_id(self, model_id: str) -> Optional[Dict]:
        """Obtiene información de un modelo por su ID"""
        for model in self.metadata.get("model_history", []):
            if model["id"] == model_id:
                return model
        return None
    
    def get_previous_model(self, current_model_id: str = None) -> Optional[Dict]:
        """
        Obtiene el modelo anterior al actual o al especificado
        
        Args:
            current_model_id: ID del modelo actual (opcional). Si no se especifica,
                            retorna el penúltimo modelo del historial.
                            
        Returns:
            Diccionario con información del modelo anterior, o None si no existe
        """
        history = self.metadata.get("model_history", [])
        if len(history) < 2:
            return None
        
        if current_model_id:
            # Buscar el modelo anterior al especificado
            for i, model in enumerate(history):
                if model["id"] == current_model_id and i > 0:
                    return history[i - 1]
            return None
        else:
            # Retornar el penúltimo modelo (el anterior al último)
            return history[-2] if len(history) >= 2 else None

