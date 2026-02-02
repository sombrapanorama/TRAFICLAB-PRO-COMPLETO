"""
Auto-Asignador de Labels
Procesa frames de frames_por_asignar/ y genera labels automáticamente,
moviendo frames + labels a frames_por_revision/
"""

import shutil
from pathlib import Path
from typing import Optional
import logging
from PyQt6.QtCore import QThread, pyqtSignal, QTimer

from utils.yolo_utils import load_model, predict_frame, extract_detections, save_yolo_label, clear_gpu_cache
from utils.config_manager import get_config_manager
import cv2

logger = logging.getLogger(__name__)


class AutoAssigner(QThread):
    """Worker thread para auto-asignación de labels en segundo plano"""
    
    # Señales para comunicación con UI
    frame_assigned = pyqtSignal(str, str)  # (frame_path, label_path)
    progress_updated = pyqtSignal(int, int, str)  # (processed, total, status)
    finished_assigning = pyqtSignal(int)  # (total_assigned)
    error_occurred = pyqtSignal(str)
    
    def __init__(self, model_path: str, frames_por_asignar_dir: str, 
                 frames_por_revision_dir: str, conf_threshold: float = 0.25):
        super().__init__()
        self.model_path = model_path
        self.frames_por_asignar_dir = Path(frames_por_asignar_dir)
        self.frames_por_revision_dir = Path(frames_por_revision_dir)
        self.conf_threshold = conf_threshold
        
        self.config = get_config_manager()
        self.model = None
        self.is_running = False
        self.should_stop = False
        
        # Estadísticas
        self.total_assigned = 0
    
    def run(self):
        """Ejecuta la auto-asignación"""
        self.is_running = True
        self.should_stop = False
        
        try:
            # Crear directorios si no existen (asegurar rutas absolutas normalizadas)
            self.frames_por_asignar_dir = Path(self.frames_por_asignar_dir).resolve(strict=False)
            self.frames_por_revision_dir = Path(self.frames_por_revision_dir).resolve(strict=False)
            self.frames_por_asignar_dir.mkdir(parents=True, exist_ok=True)
            self.frames_por_revision_dir.mkdir(parents=True, exist_ok=True)
            
            logger.info(f"AutoAssigner: frames_por_asignar_dir: {self.frames_por_asignar_dir}")
            logger.info(f"AutoAssigner: frames_por_revision_dir: {self.frames_por_revision_dir}")
            
            # Verificar si ambos apuntan al mismo directorio
            if self.frames_por_asignar_dir.resolve(strict=False) == self.frames_por_revision_dir.resolve(strict=False):
                logger.info(f"AutoAssigner: Ambos apuntan a 'Frames por validar' - no se moverán archivos, solo se generarán labels")
            else:
                logger.info(f"AutoAssigner: Directorios diferentes - se moverán frames de {self.frames_por_asignar_dir} a {self.frames_por_revision_dir}")
            
            # Detectar GPU y forzar uso
            import torch
            if torch.cuda.is_available():
                device = self.config.get("training.device", 0)
                if device >= torch.cuda.device_count():
                    device = 0
                logger.info(f"[GPU] Auto-asignador usando GPU {device}: {torch.cuda.get_device_name(device)}")
            else:
                device = 'cpu'
                logger.warning("[CPU] GPU no disponible para auto-asignador")
            
            # Cargar modelo FORZANDO GPU si está disponible
            if device != 'cpu':
                self.model = load_model(self.model_path, device=device)
            else:
                self.model = load_model(self.model_path, device='cpu')
            
            if not self.model:
                self.error_occurred.emit("No se pudo cargar el modelo")
                return
            
            logger.info(f"Auto-asignador iniciado. Modelo: {Path(self.model_path).name}")
            
            # Procesar frames en lotes
            self._process_frames(device=device)  # Pasar device
            
            # Limpiar
            clear_gpu_cache()
            
            self.finished_assigning.emit(self.total_assigned)
            logger.info(f"Auto-asignación completada: {self.total_assigned} frames procesados")
            
        except Exception as e:
            logger.error(f"Error en auto-asignación: {e}", exc_info=True)
            self.error_occurred.emit(str(e))
        finally:
            self.is_running = False
    
    def stop(self):
        """Detiene la auto-asignación"""
        self.should_stop = True
    
    def _process_frames(self, device=None):
        """Procesa todos los frames sin labels en frames_por_asignar/"""
        # Buscar todos los frames sin labels
        frame_files = list(self.frames_por_asignar_dir.glob("*.jpg")) + \
                     list(self.frames_por_asignar_dir.glob("*.png"))
        
        frames_to_process = []
        for frame_file in frame_files:
            # Verificar que no tenga label
            label_file = frame_file.with_suffix('.txt')
            if not label_file.exists():
                frames_to_process.append(frame_file)
        
        total = len(frames_to_process)
        if total == 0:
            logger.info("No hay frames pendientes de asignación")
            return
        
        logger.info(f"Procesando {total} frames sin labels...")
        
        # Si device no se pasó, detectarlo
        if device is None:
            import torch
            if torch.cuda.is_available():
                device = self.config.get("training.device", 0)
                if device >= torch.cuda.device_count():
                    device = 0
            else:
                device = 'cpu'
        
        processed = 0
        for frame_file in frames_to_process:
            if self.should_stop:
                break
            
            try:
                # Cargar frame
                frame = cv2.imread(str(frame_file))
                if frame is None:
                    logger.warning(f"No se pudo cargar frame: {frame_file}")
                    continue
                
                # Predecir con modelo FORZANDO GPU
                results = predict_frame(
                    self.model, frame,
                    conf=self.conf_threshold,
                    device=device,  # Pasar device explícitamente, NO None
                    half=True if device != 'cpu' else False  # FP16 solo en GPU
                )
                
                if not results:
                    # Frame sin detecciones - aún así moverlo para revisión
                    detections = []
                else:
                    detections = extract_detections(results)
                
                # Generar label
                h, w = frame.shape[:2]
                label_path = frame_file.with_suffix('.txt')
                
                if detections:
                    # Guardar label con detecciones
                    save_yolo_label(detections, label_path, w, h)
                else:
                    # Crear label vacío
                    label_path.parent.mkdir(parents=True, exist_ok=True)
                    label_path.touch()
                
                # Como ambos directorios apuntan a "Frames por validar",
                # no es necesario mover archivos, solo generar el label en el mismo lugar
                # El label ya se guardó en label_path (mismo directorio que el frame)
                final_frame_path = str(frame_file)
                final_label_path = str(label_path)
                
                self.frame_assigned.emit(final_frame_path, final_label_path)
                self.total_assigned += 1
                processed += 1
                
                # Actualizar progreso cada 10 frames
                if processed % 10 == 0 or processed == total:
                    self.progress_updated.emit(
                        processed,
                        total,
                        f"Procesados: {processed}/{total}"
                    )
                
            except Exception as e:
                logger.error(f"Error al procesar frame {frame_file}: {e}")
                continue
    
    def process_single_frame(self, frame_path: Path) -> bool:
        """
        Procesa un solo frame (útil para procesamiento bajo demanda)
        
        Returns:
            True si se procesó exitosamente
        """
        try:
            # Detectar GPU y forzar uso
            import torch
            if torch.cuda.is_available():
                device = self.config.get("training.device", 0)
                if device >= torch.cuda.device_count():
                    device = 0
            else:
                device = 'cpu'
            
            if not self.model:
                self.model = load_model(self.model_path, device=device)
                if not self.model:
                    return False
            
            # Cargar frame
            frame = cv2.imread(str(frame_path))
            if frame is None:
                return False
            
            # Predecir FORZANDO GPU
            results = predict_frame(
                self.model, frame,
                conf=self.conf_threshold,
                device=device,  # Pasar device explícitamente
                half=True if device != 'cpu' else False
            )
            
            detections = extract_detections(results) if results else []
            
            # Generar label
            h, w = frame.shape[:2]
            label_path = frame_path.with_suffix('.txt')
            
            if detections:
                save_yolo_label(detections, label_path, w, h)
            else:
                label_path.parent.mkdir(parents=True, exist_ok=True)
                label_path.touch()
            
            # Como ambos directorios apuntan a "Frames por validar",
            # no es necesario mover archivos, solo generar el label en el mismo lugar
            # El label ya se guardó en label_path (mismo directorio que el frame)
            final_frame_path = str(frame_path)
            final_label_path = str(label_path)
            
            self.frame_assigned.emit(final_frame_path, final_label_path)
            return True
            
        except Exception as e:
            logger.error(f"Error al procesar frame único: {e}")
            return False

