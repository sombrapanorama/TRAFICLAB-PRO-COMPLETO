"""
Gestor de Base de Datos Unificada
===================================

Conecta todos los componentes del sistema mediante vínculos (sample_links.parquet).

Funcionalidades:
- Crear/actualizar vínculos video→frame→track→corrección
- Registrar correcciones de Behavior Validator
- Vincular frames con labels corregidos
- Vincular modelos YOLO con datasets usados
- Consultar historial de correcciones
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Any
from datetime import datetime

try:
    import pandas as pd
    PANDAS_AVAILABLE = True
except ImportError:
    PANDAS_AVAILABLE = False

from utils.config_manager import get_base_path

logger = logging.getLogger(__name__)


class UnifiedDatabaseManager:
    """
    Gestor de base de datos unificada
    
    Conecta todos los componentes mediante vínculos en sample_links.parquet
    """
    
    def __init__(self, project_root: Optional[Path] = None, enabled: bool = True):
        """
        Inicializa el gestor de BD unificada
        
        Args:
            project_root: Ruta raíz del proyecto (opcional)
            enabled: Si False, deshabilita todas las operaciones (modo compatible)
        """
        self.enabled = enabled and PANDAS_AVAILABLE
        
        if project_root is None:
            project_root = get_base_path()
        self.project_root = Path(project_root)
        
        # Directorios
        self.base_dir = self.project_root / "data" / "unified_database"
        self.links_dir = self.base_dir / "links"
        self.corrections_dir = self.base_dir / "corrections"
        
        # Archivos
        self.links_file = self.links_dir / "sample_links.parquet"
        self.training_history_file = self.links_dir / "training_history.json"
        self.corrections_log_file = self.corrections_dir / "corrections_log.json"
        
        # Crear directorios si no existen
        if self.enabled:
            for dir_path in [self.base_dir, self.links_dir, self.corrections_dir]:
                dir_path.mkdir(parents=True, exist_ok=True)
            
            # Inicializar archivos si no existen
            self._initialize_files()
        
        logger.info(f"UnifiedDatabaseManager inicializado (enabled={self.enabled})")
    
    def _initialize_files(self):
        """Inicializa archivos si no existen"""
        # Inicializar sample_links.parquet vacío
        if not self.links_file.exists():
            df = pd.DataFrame(columns=[
                'video_id', 'frame_id', 'track_id', 'yolo_class', 'yolo_confidence',
                'behavior_corrected_class', 'correction_applied', 'correction_reason',
                'timestamp', 'model_version', 'behavior_model_version',
                'frame_path', 'label_path', 'trajectory_path'
            ])
            df.to_parquet(self.links_file, index=False, engine='pyarrow')
            logger.info(f"sample_links.parquet inicializado: {self.links_file}")
        
        # Inicializar training_history.json
        if not self.training_history_file.exists():
            history = {
                "trainings": [],
                "last_updated": datetime.now().isoformat()
            }
            with open(self.training_history_file, 'w', encoding='utf-8') as f:
                json.dump(history, f, indent=2, ensure_ascii=False)
        
        # Inicializar corrections_log.json
        if not self.corrections_log_file.exists():
            log = {
                "corrections": [],
                "last_updated": datetime.now().isoformat()
            }
            with open(self.corrections_log_file, 'w', encoding='utf-8') as f:
                json.dump(log, f, indent=2, ensure_ascii=False)
    
    def create_link(self, video_id: str, frame_id: int, track_id: int,
                   yolo_class: int, yolo_confidence: float,
                   behavior_corrected_class: Optional[int] = None,
                   correction_applied: bool = False,
                   correction_reason: Optional[str] = None,
                   model_version: Optional[str] = None,
                   behavior_model_version: Optional[str] = None,
                   frame_path: Optional[str] = None,
                   label_path: Optional[str] = None,
                   trajectory_path: Optional[str] = None) -> bool:
        """
        Crea vínculo entre componentes
        
        Args:
            video_id: ID del video
            frame_id: ID del frame
            track_id: ID del track
            yolo_class: Clase predicha por YOLO
            yolo_confidence: Confianza de YOLO
            behavior_corrected_class: Clase corregida por behavior (opcional)
            correction_applied: Si se aplicó corrección
            correction_reason: Razón de la corrección (opcional)
            model_version: Versión del modelo YOLO (opcional)
            behavior_model_version: Versión del modelo behavior (opcional)
            frame_path: Ruta al frame (opcional)
            label_path: Ruta al label (opcional)
            trajectory_path: Ruta a trayectoria (opcional)
        
        Returns:
            True si se creó exitosamente
        """
        if not self.enabled:
            return False
        
        try:
            # Cargar DataFrame existente
            if self.links_file.exists():
                df = pd.read_parquet(self.links_file, engine='pyarrow')
            else:
                df = pd.DataFrame(columns=[
                    'video_id', 'frame_id', 'track_id', 'yolo_class', 'yolo_confidence',
                    'behavior_corrected_class', 'correction_applied', 'correction_reason',
                    'timestamp', 'model_version', 'behavior_model_version',
                    'frame_path', 'label_path', 'trajectory_path'
                ])
            
            # Crear nueva fila
            new_row = {
                'video_id': str(video_id),
                'frame_id': int(frame_id),
                'track_id': int(track_id),
                'yolo_class': int(yolo_class),
                'yolo_confidence': float(yolo_confidence),
                'behavior_corrected_class': int(behavior_corrected_class) if behavior_corrected_class is not None else None,
                'correction_applied': bool(correction_applied),
                'correction_reason': str(correction_reason) if correction_reason else None,
                'timestamp': datetime.now().isoformat(),
                'model_version': str(model_version) if model_version else None,
                'behavior_model_version': str(behavior_model_version) if behavior_model_version else None,
                'frame_path': str(frame_path) if frame_path else None,
                'label_path': str(label_path) if label_path else None,
                'trajectory_path': str(trajectory_path) if trajectory_path else None
            }
            
            # Agregar fila
            df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
            
            # Guardar
            df.to_parquet(self.links_file, index=False, engine='pyarrow')
            
            logger.debug(f"Vínculo creado: video={video_id}, track={track_id}, frame={frame_id}")
            return True
        
        except Exception as e:
            logger.error(f"Error al crear vínculo: {e}", exc_info=True)
            return False
    
    def get_correction_history(self, track_id: Optional[int] = None,
                              video_id: Optional[str] = None) -> List[Dict]:
        """
        Obtiene historial de correcciones
        
        Args:
            track_id: ID del track (opcional, filtra por track)
            video_id: ID del video (opcional, filtra por video)
        
        Returns:
            Lista de correcciones
        """
        if not self.enabled or not self.links_file.exists():
            return []
        
        try:
            df = pd.read_parquet(self.links_file, engine='pyarrow')
            
            # Filtrar solo correcciones
            df_corrections = df[df['correction_applied'] == True]
            
            # Filtrar por track_id si se especifica
            if track_id is not None:
                df_corrections = df_corrections[df_corrections['track_id'] == track_id]
            
            # Filtrar por video_id si se especifica
            if video_id is not None:
                df_corrections = df_corrections[df_corrections['video_id'] == str(video_id)]
            
            # Convertir a lista de diccionarios
            return df_corrections.to_dict('records')
        
        except Exception as e:
            logger.error(f"Error al obtener historial de correcciones: {e}")
            return []
    
    def get_track_links(self, track_id: int) -> List[Dict]:
        """
        Obtiene todos los vínculos de un track
        
        Args:
            track_id: ID del track
        
        Returns:
            Lista de vínculos
        """
        if not self.enabled or not self.links_file.exists():
            return []
        
        try:
            df = pd.read_parquet(self.links_file, engine='pyarrow')
            df_track = df[df['track_id'] == track_id]
            return df_track.to_dict('records')
        
        except Exception as e:
            logger.error(f"Error al obtener vínculos del track {track_id}: {e}")
            return []
    
    def update_label_correction(self, frame_path: str, label_path: str,
                               original_class: int, corrected_class: int) -> bool:
        """
        Actualiza cuando se corrige un label manualmente
        
        Args:
            frame_path: Ruta al frame
            label_path: Ruta al label corregido
            original_class: Clase original
            corrected_class: Clase corregida
        
        Returns:
            True si se actualizó exitosamente
        """
        if not self.enabled:
            return False
        
        try:
            # Buscar vínculos con este frame_path
            if self.links_file.exists():
                df = pd.read_parquet(self.links_file, engine='pyarrow')
                
                # Actualizar label_path y marcar como corregido
                mask = df['frame_path'] == str(frame_path)
                if mask.any():
                    df.loc[mask, 'label_path'] = str(label_path)
                    df.loc[mask, 'correction_applied'] = True
                    df.loc[mask, 'behavior_corrected_class'] = int(corrected_class)
                    df.loc[mask, 'correction_reason'] = 'Manual correction'
                    
                    df.to_parquet(self.links_file, index=False, engine='pyarrow')
                    logger.info(f"Label corregido actualizado: {frame_path}")
                    return True
        
        except Exception as e:
            logger.error(f"Error al actualizar corrección de label: {e}")
        
        return False
    
    def link_model_to_dataset(self, model_version: str, model_path: str,
                             dataset_path: str, metrics: Dict) -> bool:
        """
        Vincula modelo YOLO con dataset usado
        
        Args:
            model_version: Versión del modelo (ej: "yolo_v002")
            model_path: Ruta al modelo .pt
            dataset_path: Ruta al dataset usado
            metrics: Métricas del modelo
        
        Returns:
            True si se vinculó exitosamente
        """
        if not self.enabled:
            return False
        
        try:
            # Cargar training_history
            if self.training_history_file.exists():
                with open(self.training_history_file, 'r', encoding='utf-8') as f:
                    history = json.load(f)
            else:
                history = {"trainings": [], "last_updated": None}
            
            # Agregar entrada
            training_entry = {
                "model_version": model_version,
                "model_path": str(model_path),
                "dataset_path": str(dataset_path),
                "metrics": metrics,
                "timestamp": datetime.now().isoformat()
            }
            
            history["trainings"].append(training_entry)
            history["last_updated"] = datetime.now().isoformat()
            
            # Guardar
            with open(self.training_history_file, 'w', encoding='utf-8') as f:
                json.dump(history, f, indent=2, ensure_ascii=False)
            
            logger.info(f"Modelo {model_version} vinculado con dataset {dataset_path}")
            return True
        
        except Exception as e:
            logger.error(f"Error al vincular modelo con dataset: {e}")
            return False
    
    def register_correction(self, video_id: str, track_id: int, frame_id: int,
                           yolo_class: int, corrected_class: int, reason: str) -> bool:
        """
        Registra corrección en corrections_log.json
        
        Args:
            video_id: ID del video
            track_id: ID del track
            frame_id: ID del frame
            yolo_class: Clase original
            corrected_class: Clase corregida
            reason: Razón de la corrección
        
        Returns:
            True si se registró exitosamente
        """
        if not self.enabled:
            return False
        
        try:
            # Cargar log
            if self.corrections_log_file.exists():
                with open(self.corrections_log_file, 'r', encoding='utf-8') as f:
                    log = json.load(f)
            else:
                log = {"corrections": [], "last_updated": None}
            
            # Agregar corrección
            correction_entry = {
                "video_id": str(video_id),
                "track_id": int(track_id),
                "frame_id": int(frame_id),
                "yolo_class": int(yolo_class),
                "corrected_class": int(corrected_class),
                "reason": str(reason),
                "timestamp": datetime.now().isoformat()
            }
            
            log["corrections"].append(correction_entry)
            log["last_updated"] = datetime.now().isoformat()
            
            # Guardar
            with open(self.corrections_log_file, 'w', encoding='utf-8') as f:
                json.dump(log, f, indent=2, ensure_ascii=False)
            
            logger.debug(f"Corrección registrada: track={track_id}, {yolo_class}->{corrected_class}")
            return True
        
        except Exception as e:
            logger.error(f"Error al registrar corrección: {e}")
            return False
    
    def get_statistics(self) -> Dict:
        """
        Obtiene estadísticas de la BD unificada
        
        Returns:
            Dict con estadísticas
        """
        if not self.enabled or not self.links_file.exists():
            return {
                "total_links": 0,
                "total_corrections": 0,
                "enabled": False
            }
        
        try:
            df = pd.read_parquet(self.links_file, engine='pyarrow')
            
            return {
                "total_links": len(df),
                "total_corrections": int(df['correction_applied'].sum()) if 'correction_applied' in df.columns else 0,
                "unique_videos": df['video_id'].nunique() if 'video_id' in df.columns else 0,
                "unique_tracks": df['track_id'].nunique() if 'track_id' in df.columns else 0,
                "enabled": True
            }
        
        except Exception as e:
            logger.error(f"Error al obtener estadísticas: {e}")
            return {"error": str(e), "enabled": False}
