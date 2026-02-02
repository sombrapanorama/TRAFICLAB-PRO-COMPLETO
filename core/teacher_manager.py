"""
Teacher Manager - Gestor del YOLO11x para Auto-Labeling
=======================================================

Gestiona el modelo YOLO11x (maestro pesado) para auto-etiquetado de frames.
Carga lazy (solo cuando se necesita) para no gastar RAM/GPU en tiempo real.
"""

import logging
import torch
from pathlib import Path
from typing import Optional, List, Dict, Tuple
import cv2
import numpy as np

try:
    from ultralytics import YOLO
    ULTRALYTICS_AVAILABLE = True
except ImportError:
    ULTRALYTICS_AVAILABLE = False
    YOLO = None

from utils.config_manager import get_config_manager, get_base_path
from utils.yolo_utils import load_model, predict_frame, extract_detections, save_yolo_label

logger = logging.getLogger(__name__)


class TeacherManager:
    """
    Gestor del modelo YOLO11x para auto-labeling
    
    Funcionalidades:
    - Descarga yolo11x.pt si no existe
    - Carga lazy (solo cuando se necesita)
    - Auto-labeling de frames individuales o batch
    - Libera memoria cuando no se usa
    """
    
    def __init__(self, project_root: Optional[Path] = None, enabled: bool = True):
        """
        Inicializa el Teacher Manager
        
        Args:
            project_root: Ruta raíz del proyecto (opcional)
            enabled: Si False, deshabilita todas las operaciones
        """
        self.enabled = enabled and ULTRALYTICS_AVAILABLE
        
        if project_root is None:
            project_root = get_base_path()
        self.project_root = Path(project_root)
        
        self.config = get_config_manager()
        
        # Directorio de cache
        self.cache_dir = self.project_root / "data" / "models_cache"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        
        # Ruta del modelo maestro
        model_path = self.config.get("teacher.model_path", "data/models_cache/yolo11x.pt")
        if not Path(model_path).is_absolute():
            self.model_path = self.project_root / model_path
        else:
            self.model_path = Path(model_path)
        
        # Configuración
        self.auto_download = self.config.get("teacher.auto_download", True)
        self.confidence_threshold = self.config.get("teacher.confidence_threshold", 0.5)
        
        # Estado
        self.model: Optional[object] = None
        self.is_loaded = False
        self.device: Optional[int] = None
        
        logger.info(f"TeacherManager inicializado (enabled={self.enabled}, model_path={self.model_path})")
    
    def download_yolo11x(self) -> bool:
        """
        Descarga yolo11x.pt si no existe
        
        Returns:
            True si el modelo está disponible (descargado o ya existía)
        """
        if not self.enabled:
            return False
        
        if self.model_path.exists():
            logger.info(f"Modelo maestro ya existe: {self.model_path}")
            return True
        
        if not self.auto_download:
            logger.warning("Auto-download deshabilitado. Modelo no encontrado.")
            return False
        
        try:
            logger.info("Descargando YOLO11x (esto puede tardar varios minutos)...")
            
            # Ultralytics descarga automáticamente si se pasa el nombre del modelo
            # yolo11x.pt se descarga desde el repositorio de Ultralytics
            temp_model = YOLO('yolo11x.pt')
            
            # Guardar en cache
            import shutil
            shutil.copy2('yolo11x.pt', self.model_path)
            
            # Limpiar archivo temporal si existe en directorio actual
            temp_path = Path('yolo11x.pt')
            if temp_path.exists() and temp_path != self.model_path:
                temp_path.unlink()
            
            logger.info(f"YOLO11x descargado y guardado en: {self.model_path}")
            return True
        
        except Exception as e:
            logger.error(f"Error al descargar YOLO11x: {e}", exc_info=True)
            return False
    
    def load_teacher_model(self, force_reload: bool = False) -> bool:
        """
        Carga el modelo maestro (lazy loading)
        
        Args:
            force_reload: Si True, recarga aunque ya esté cargado
        
        Returns:
            True si se cargó exitosamente
        """
        if not self.enabled:
            return False
        
        if self.is_loaded and not force_reload:
            return True
        
        # Verificar que el modelo existe
        if not self.model_path.exists():
            if not self.download_yolo11x():
                logger.error("No se pudo descargar YOLO11x")
                return False
        
        try:
            # Detectar dispositivo
            if torch.cuda.is_available():
                self.device = 0
                logger.info(f"Cargando modelo maestro en GPU: {torch.cuda.get_device_name(0)}")
            else:
                self.device = 'cpu'
                logger.warning("GPU no disponible, cargando modelo maestro en CPU (será lento)")
            
            # Cargar modelo usando yolo_utils
            self.model = load_model(str(self.model_path), device=self.device)
            
            if self.model is None:
                logger.error("No se pudo cargar el modelo maestro")
                return False
            
            self.is_loaded = True
            logger.info(f"Modelo maestro cargado: {self.model_path.name}")
            return True
        
        except Exception as e:
            logger.error(f"Error al cargar modelo maestro: {e}", exc_info=True)
            self.is_loaded = False
            return False
    
    def unload_model(self):
        """Libera memoria GPU/CPU descargando el modelo"""
        if self.model is not None:
            # Limpiar modelo
            del self.model
            self.model = None
            self.is_loaded = False
            
            # Limpiar cache de GPU si está disponible
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            logger.info("Modelo maestro descargado de memoria")
    
    def auto_label_frame(self, frame: np.ndarray, confidence_threshold: Optional[float] = None) -> List[Dict]:
        """
        Auto-labeling de un frame
        
        Args:
            frame: Frame de video (numpy array BGR)
            confidence_threshold: Umbral de confianza (opcional, usa config si None)
        
        Returns:
            Lista de detecciones en formato YOLO:
            [
                {
                    'class_id': int,
                    'bbox': [x_center, y_center, width, height],  # Normalizado [0-1]
                    'confidence': float
                },
                ...
            ]
        """
        if not self.enabled:
            return []
        
        if not self.is_loaded:
            if not self.load_teacher_model():
                logger.error("No se pudo cargar modelo maestro para auto-labeling")
                return []
        
        if confidence_threshold is None:
            confidence_threshold = self.confidence_threshold
        
        try:
            # Predecir con el modelo maestro
            results = predict_frame(
                model=self.model,
                frame=frame,
                conf=confidence_threshold,
                device=self.device,
                imgsz=640  # Tamaño estándar para auto-labeling
            )
            
            if results is None:
                return []
            
            # Extraer detecciones en formato YOLO
            detections = extract_detections(results, frame.shape[:2])
            
            return detections
        
        except Exception as e:
            logger.error(f"Error en auto-labeling de frame: {e}", exc_info=True)
            return []
    
    def auto_label_batch(self, frames_dir: Path, output_dir: Path, 
                        confidence_threshold: Optional[float] = None,
                        image_extensions: List[str] = None) -> Dict:
        """
        Procesa un directorio completo de frames para auto-labeling
        
        Args:
            frames_dir: Directorio con frames a etiquetar
            output_dir: Directorio donde guardar labels YOLO
            confidence_threshold: Umbral de confianza (opcional)
            image_extensions: Extensiones de imagen a procesar (default: ['.jpg', '.png'])
        
        Returns:
            Dict con estadísticas:
            {
                'total_frames': int,
                'labeled_frames': int,
                'total_detections': int,
                'errors': int
            }
        """
        if not self.enabled:
            return {'total_frames': 0, 'labeled_frames': 0, 'total_detections': 0, 'errors': 0}
        
        if not self.is_loaded:
            if not self.load_teacher_model():
                logger.error("No se pudo cargar modelo maestro")
                return {'total_frames': 0, 'labeled_frames': 0, 'total_detections': 0, 'errors': 0}
        
        if image_extensions is None:
            image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
        
        # Crear directorio de salida
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Buscar frames
        frame_files = []
        for ext in image_extensions:
            frame_files.extend(list(frames_dir.glob(f"*{ext}")))
            frame_files.extend(list(frames_dir.glob(f"*{ext.upper()}")))
        
        if not frame_files:
            logger.warning(f"No se encontraron frames en {frames_dir}")
            return {'total_frames': 0, 'labeled_frames': 0, 'total_detections': 0, 'errors': 0}
        
        logger.info(f"Procesando {len(frame_files)} frames para auto-labeling...")
        
        stats = {
            'total_frames': len(frame_files),
            'labeled_frames': 0,
            'total_detections': 0,
            'errors': 0
        }
        
        for frame_file in frame_files:
            try:
                # Cargar frame
                frame = cv2.imread(str(frame_file))
                if frame is None:
                    logger.warning(f"No se pudo cargar frame: {frame_file}")
                    stats['errors'] += 1
                    continue
                
                # Auto-labeling
                detections = self.auto_label_frame(frame, confidence_threshold)
                
                if detections:
                    # Guardar label YOLO
                    label_path = output_dir / frame_file.with_suffix('.txt').name
                    save_yolo_label(detections, label_path, frame.shape[:2])
                    
                    stats['labeled_frames'] += 1
                    stats['total_detections'] += len(detections)
                else:
                    # Crear archivo vacío si no hay detecciones
                    label_path = output_dir / frame_file.with_suffix('.txt').name
                    label_path.touch()
            
            except Exception as e:
                logger.error(f"Error procesando {frame_file}: {e}", exc_info=True)
                stats['errors'] += 1
        
        logger.info(f"Auto-labeling completado: {stats['labeled_frames']}/{stats['total_frames']} frames etiquetados, "
                   f"{stats['total_detections']} detecciones totales")
        
        return stats
    
    def is_available(self) -> bool:
        """Verifica si el modelo maestro está disponible"""
        return self.enabled and (self.model_path.exists() or self.auto_download)
    
    def get_model_info(self) -> Dict:
        """Retorna información del modelo maestro"""
        return {
            'enabled': self.enabled,
            'model_path': str(self.model_path),
            'exists': self.model_path.exists(),
            'is_loaded': self.is_loaded,
            'auto_download': self.auto_download,
            'confidence_threshold': self.confidence_threshold
        }
