"""
Extracción Inteligente de Frames
- Modo RANDOM: Extrae frames aleatorios
- Modo PROBLEMATIC: Detecta frames problemáticos
- Filtro de Énfasis: Filtra por clases específicas
- Auto-labeling: Genera anotaciones YOLO automáticamente
"""

import cv2
import numpy as np
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from datetime import datetime
import logging
import sys
from PyQt6.QtCore import QThread, pyqtSignal

# Agregar el directorio padre (trafficlab_pro) al path para importaciones
# Esto asegura que las importaciones funcionen independientemente de desde dónde se ejecute
_current_file = Path(__file__).resolve()
_project_root = _current_file.parent.parent  # trafficlab_pro/
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

# Importaciones con manejo de errores
try:
    from utils.video_utils import VideoProcessor, save_frame, calculate_iou
    from utils.yolo_utils import load_model, predict_frame, extract_detections, save_yolo_label, clear_gpu_cache, get_device_info, detect_gpu_type
    from utils.config_manager import get_config_manager
except ImportError as e:
    # Si falla, intentar agregar también el directorio padre del proyecto
    _parent_dir = _project_root.parent
    if str(_parent_dir) not in sys.path:
        sys.path.insert(0, str(_parent_dir))
    
    # Reintentar importaciones
    from utils.video_utils import VideoProcessor, save_frame, calculate_iou
    from utils.yolo_utils import load_model, predict_frame, extract_detections, save_yolo_label, clear_gpu_cache, get_device_info, detect_gpu_type
    from utils.config_manager import get_config_manager

logger = logging.getLogger(__name__)


class FrameMiner(QThread):
    """Worker thread para extracción de frames en segundo plano"""
    
    # Señales para comunicación con UI
    frame_extracted = pyqtSignal(str, str, dict)  # (frame_path, label_path, metadata)
    progress_updated = pyqtSignal(int, int, str)  # (processed, total, status)
    finished_mining = pyqtSignal(int, int)  # (total_extracted, total_processed)
    error_occurred = pyqtSignal(str)
    device_info = pyqtSignal(str, str)  # (device_type, device_name)
    estimated_time = pyqtSignal(str)  # tiempo estimado
    
    def __init__(self, video_path: str, model_path: str, output_dir: str,
                 mode: str = "AUTOMATIC", emphasis_classes: Optional[List[str]] = None,
                 confidence_range: Tuple[float, float] = (0.25, 0.50),
                 frame_skip: int = 11, auto_labeling: bool = False,
                 rigorosity_level: Optional[int] = None,
                 target_frames: Optional[int] = None,
                 use_ai_selector: bool = False, ai_selector_model: Optional[str] = None):
        super().__init__()
        # Si es URL de YouTube, mantener como string y normalizar
        # Si es ruta de archivo, convertir a Path
        try:
            from core.youtube_streamer import YouTubeStreamer
            if isinstance(video_path, str) and YouTubeStreamer.is_youtube_url(video_path):
                # Normalizar URL de YouTube
                self.video_path = YouTubeStreamer.normalize_url(video_path)
            else:
                self.video_path = Path(video_path)
        except (ImportError, AttributeError):
            # Si no hay soporte de YouTube, tratar como ruta normal
            if isinstance(video_path, str) and ('youtube.com' in video_path.lower() or 'youtu.be' in video_path.lower()):
                self.video_path = video_path  # Mantener como string para URLs
            else:
                self.video_path = Path(video_path)
        self.model_path = model_path
        # Convertir a Path y normalizar correctamente
        output_path = Path(output_dir)
        
        # Normalizar siempre, independientemente de si parece absoluto o relativo
        # Primero intentar como absoluto
        if output_path.is_absolute():
            # Normalizar la ruta absoluta sin depender del cwd
            self.output_dir = output_path.resolve(strict=False)
        else:
            # Si es relativo, hacerlo relativo al proyecto
            project_root = Path(__file__).parent.parent
            self.output_dir = (project_root / output_path).resolve(strict=False)

        # Asegurar que es una ruta absoluta normalizada usando el proyecto como base
        # Esto evita problemas con el cwd
        project_root = Path(__file__).parent.parent
        if not self.output_dir.is_absolute():
            self.output_dir = (project_root / self.output_dir).resolve(strict=False)
        else:
            # Si es absoluto, normalizarlo sin depender del cwd
            self.output_dir = self.output_dir.resolve(strict=False)
        
        self.mode = mode.upper()
        self.emphasis_classes = emphasis_classes or []
        self.confidence_range = confidence_range
        self.frame_skip = frame_skip
        self.auto_labeling = auto_labeling
        # Nivel de rigurosidad: 0 (muy flexible) a 4 (muy riguroso), None = medio (2)
        self.rigorosity_level = rigorosity_level if rigorosity_level is not None else 2
        # Número objetivo de frames para modo AUTOMATIC
        self.target_frames = target_frames
        
        self.config = get_config_manager()
        self.output_resolution = tuple(self.config.get("extraction.output_resolution", [1920, 1080]))
        
        self.model = None
        self.video_processor = None
        self.is_running = False
        self.should_stop = False
        self.device = None  # Almacenar dispositivo para usar en predicciones
        self.device_type = None  # Almacenar tipo de dispositivo
        
        # Estadísticas
        self.total_extracted = 0
        self.total_processed = 0
        
        # IA Frame Selector (opcional)
        self.use_ai_selector = use_ai_selector
        self.ai_selector = None
        
        # Intentar cargar modelo IA entrenado automáticamente si existe
        try:
            from core.ai_frame_selector import AIFrameSelector
            
            # Determinar ruta del modelo
            model_path = None
            if ai_selector_model:
                model_path = Path(ai_selector_model)
            else:
                # Buscar modelo entrenado automáticamente
                project_root = Path(__file__).parent.parent
                auto_model_path = project_root / "models" / "ai_frame_selector.pkl"
                if auto_model_path.exists():
                    model_path = auto_model_path
                    logger.info(f"Modelo IA entrenado encontrado: {auto_model_path}")
                    # Habilitar automáticamente si el modelo existe
                    if not use_ai_selector:
                        self.use_ai_selector = True
                        logger.info("AI Frame Selector habilitado automáticamente (modelo encontrado)")
            
            if model_path or use_ai_selector:
                self.ai_selector = AIFrameSelector(model_path)
                if self.ai_selector.is_available():
                    logger.info("AI Frame Selector habilitado y disponible")
                else:
                    logger.warning("AI Frame Selector habilitado pero no entrenado. Usará heurística básica.")
        except ImportError:
            logger.warning("AI Frame Selector no disponible. Continuando sin IA.")
            self.use_ai_selector = False
        except Exception as e:
            logger.warning(f"Error al cargar AI Frame Selector: {e}")
            self.use_ai_selector = False
        
        # Logs de depuración para verificar la ruta
        logger.info(f"FrameMiner: output_dir recibido como string: {output_dir}")
        logger.info(f"FrameMiner: output_dir normalizado: {self.output_dir}")
        logger.info(f"FrameMiner: output_dir existe: {self.output_dir.exists()}")
        logger.info(f"FrameMiner: output_dir es directorio: {self.output_dir.is_dir()}")
        logger.info(f"FrameMiner: Ruta absoluta normalizada: {self.output_dir.absolute()}")
    
    def run(self):
        """Ejecuta la extracción de frames"""
        self.is_running = True
        self.should_stop = False
        
        try:
            # Detectar y notificar dispositivo
            device_type, device_name = get_device_info()
            self.device_info.emit(device_type, device_name)
            
            # Determinar dispositivo a usar
            from utils.yolo_utils import detect_gpu_type
            gpu_type, gpu_name, device_str = detect_gpu_type()
            
            if gpu_type and gpu_type != "CPU" and device_str != "cpu":
                self.device = 0 if device_str.startswith("cuda") else device_str
                self.device_type = "GPU"
                logger.info(f"[GPU] Usando {gpu_type.upper()}: {gpu_name}")
            else:
                self.device = 'cpu'
                self.device_type = "CPU"
                logger.warning("[CPU] GPU no disponible, usando CPU (mas lento)")
            
            # Cargar modelo
            self.model = load_model(self.model_path, device=self.device)
            if not self.model:
                self.error_occurred.emit("No se pudo cargar el modelo")
                return
            
            # Abrir video
            # Si es URL de YouTube, pasar directamente como string
            # Si es Path, convertir a string
            video_path_str = self.video_path if isinstance(self.video_path, str) else str(self.video_path)
            self.video_processor = VideoProcessor(video_path_str)
            if not self.video_processor.open():
                self.error_occurred.emit("No se pudo abrir el video")
                return
            
            # Asegurar que el directorio existe (NO usar resolve aquí, ya es absoluto)
            self.output_dir.mkdir(parents=True, exist_ok=True)
            
            # Verificar que el directorio existe y es accesible
            if not self.output_dir.exists():
                self.error_occurred.emit(f"No se pudo crear directorio: {self.output_dir}")
                return
            
            if not self.output_dir.is_dir():
                self.error_occurred.emit(f"La ruta no es un directorio: {self.output_dir}")
                return
            
            logger.info(f"FrameMiner: Guardando frames en: {self.output_dir}")
            logger.info(f"FrameMiner: Ruta absoluta verificada: {self.output_dir.absolute()}")
            
            # Calcular tiempo estimado antes de procesar (para todos los modos)
            self._calculate_estimated_time()
            
            # Procesar según modo
            if self.mode == "AUTOMATIC":
                self._extract_automatic()
            elif self.mode == "RANDOM":
                self._extract_random()
            elif self.mode == "PROBLEMATIC":
                self._extract_problematic()
            elif self.mode == "EMPHASIS":
                self._extract_with_emphasis()
            else:
                self.error_occurred.emit(f"Modo desconocido: {self.mode}")
                return
            
            # Limpiar
            self.video_processor.close()
            clear_gpu_cache()
            
            self.finished_mining.emit(self.total_extracted, self.total_processed)
            
        except Exception as e:
            logger.error(f"Error en extracción: {e}", exc_info=True)
            self.error_occurred.emit(str(e))
        finally:
            self.is_running = False
    
    def stop(self):
        """Detiene la extracción"""
        self.should_stop = True
    
    def _calculate_estimated_time(self):
        """Calcula tiempo estimado de extracción"""
        if not hasattr(self, 'video_processor') or not self.video_processor:
            return
        
        # Estimaciones basadas en experiencia:
        # GPU: ~0.1-0.2 segundos por frame procesado
        # CPU: ~0.5-1.0 segundos por frame procesado
        
        device_type, device_name = get_device_info()
        total_frames = self.video_processor.total_frames
        
        # Calcular frames a procesar según el modo
        if self.mode == "EMPHASIS":
            # En modo EMPHASIS se procesan todos los frames (con frame_skip)
            frames_to_process = total_frames // self.frame_skip
        elif hasattr(self, 'target_frames') and self.target_frames:
            frames_to_process = min(self.target_frames, total_frames)
        else:
            # Estimación conservadora: procesar ~10% de frames
            frames_to_process = max(1, total_frames // 10)
        
        if device_type == "GPU":
            # GPU: ~0.15 segundos por frame en promedio
            estimated_seconds = frames_to_process * 0.15
        else:
            # CPU: ~0.75 segundos por frame en promedio
            estimated_seconds = frames_to_process * 0.75
        
        # Formatear tiempo
        if estimated_seconds < 60:
            time_str = f"{int(estimated_seconds)} segundos"
        elif estimated_seconds < 3600:
            minutes = int(estimated_seconds // 60)
            seconds = int(estimated_seconds % 60)
            time_str = f"{minutes} min {seconds} seg"
        else:
            hours = int(estimated_seconds // 3600)
            minutes = int((estimated_seconds % 3600) // 60)
            time_str = f"{hours}h {minutes}min"
        
        self.estimated_time.emit(time_str)
    
    def _extract_automatic(self):
        """Extrae frames automáticamente basado en duración del video"""
        if self.target_frames is None:
            # Calcular basado en duración si no se proporciona
            # NUEVO: Entre 20 y 50 frames según duración
            duration_minutes = self.video_processor.duration / 60
            if duration_minutes <= 10:
                self.target_frames = 20
            elif duration_minutes >= 60:
                self.target_frames = 50
            else:
                # Interpolación lineal entre 10 y 60 minutos (20 a 50 frames)
                ratio = (duration_minutes - 10) / (60 - 10)
                self.target_frames = int(20 + ratio * (50 - 20))
        
        logger.info(f"Modo AUTOMATIC: Extrayendo {self.target_frames} frames objetivo")
        
        # Calcular intervalo de frames para alcanzar el objetivo
        total_frames = self.video_processor.total_frames
        if total_frames <= self.target_frames:
            # Si hay menos frames que el objetivo, extraer todos
            interval_frames = 1
        else:
            interval_frames = max(1, total_frames // self.target_frames)
        
        logger.info(f"Intervalo calculado: cada {interval_frames} frames")
        
        min_conf, max_conf = self.confidence_range
        
        # Extraer frames con detección de problemas
        extracted_count = 0
        for frame_number, frame in self.video_processor.iterate_frames(skip=interval_frames):
            if self.should_stop:
                break
            
            if extracted_count >= self.target_frames:
                break
            
            self.total_processed += 1
            
            # Predecir con modelo - FORZAR GPU usando dispositivo almacenado
            results = predict_frame(
                self.model, frame,
                conf=min_conf,
                device=self.device,
                half=True if self.device != 'cpu' else False
            )
            
            should_extract = False
            reason = 'target'
            
            if results:
                detections = extract_detections(results)
                
                # Usar AI Frame Selector si está disponible
                if self.use_ai_selector and self.ai_selector:
                    video_metadata = {
                        'fps': self.video_processor.fps,
                        'duration': self.video_processor.duration,
                        'width': self.video_processor.width,
                        'height': self.video_processor.height
                    }
                    is_useful, probability = self.ai_selector.predict(frame, detections, video_metadata)
                    
                    if is_useful and probability > 0.5:
                        should_extract = True
                        reason = f'ai_selected({probability:.2f})'
                    elif extracted_count < self.target_frames * 0.7:
                        # Si IA no lo selecciona pero aún necesitamos frames, usar lógica normal
                        is_problematic, problem_reason = self._is_problematic_frame(detections, min_conf, max_conf)
                        if is_problematic:
                            should_extract = True
                            reason = problem_reason
                        else:
                            should_extract = True
                            reason = 'target'
                else:
                    # Lógica original sin IA
                    is_problematic, problem_reason = self._is_problematic_frame(detections, min_conf, max_conf)
                    
                    # Extraer si es problemático o si aún no hemos alcanzado el 70% del objetivo
                    if is_problematic:
                        should_extract = True
                        reason = problem_reason
                    elif extracted_count < self.target_frames * 0.7:
                        should_extract = True
                        reason = 'target'
            else:
                # Sin detecciones - extraer si aún no alcanzamos el objetivo
                if extracted_count < self.target_frames:
                    should_extract = True
                    reason = 'no_detections'
            
            # Guardar frame si corresponde
            if should_extract:
                filename = self._generate_filename(frame_number, "auto")
                frame_path = self.output_dir / f"{filename}.jpg"
                self.output_dir.mkdir(parents=True, exist_ok=True)
                
                success = save_frame(frame, frame_path, self.output_resolution)
                if success and frame_path.exists():
                    metadata = {
                        'mode': 'AUTOMATIC',
                        'frame_number': frame_number,
                        'time_seconds': self.video_processor.get_time_from_frame(frame_number),
                        'reason': reason
                    }
                    
                    self.frame_extracted.emit(str(frame_path), "", metadata)
                    self.total_extracted += 1
                    extracted_count += 1
                    
                    self.progress_updated.emit(
                        self.total_processed,
                        total_frames // interval_frames,
                        f"Extraídos: {extracted_count}/{self.target_frames}"
                    )
            
            # Si ya alcanzamos el objetivo, podemos parar
            if extracted_count >= self.target_frames:
                break
        
        logger.info(f"Extracción automática completada: {extracted_count} frames extraídos")
    
    def _extract_random(self):
        """Extrae frames aleatorios cada X segundos con límite de 20-50 frames según duración"""
        interval_seconds = self.frame_skip
        interval_frames = int(interval_seconds * self.video_processor.fps)
        
        # Calcular límite de frames según duración (20-50 frames máximo)
        duration_minutes = self.video_processor.duration / 60.0
        if duration_minutes <= 10:
            max_frames = 20
        elif duration_minutes >= 60:
            max_frames = 50
        else:
            # Interpolación lineal entre 10 y 60 minutos (20 a 50 frames)
            ratio = (duration_minutes - 10) / (60 - 10)
            max_frames = int(20 + ratio * (50 - 20))
        
        logger.info(f"Modo RANDOM: Límite de {max_frames} frames para video de {duration_minutes:.1f} minutos")
        
        extracted_count = 0
        frame_number = 0
        while frame_number < self.video_processor.total_frames and not self.should_stop:
            # Verificar si ya alcanzamos el límite máximo
            if extracted_count >= max_frames:
                logger.info(f"Límite de {max_frames} frames alcanzado para modo RANDOM")
                break
            
            frame = self.video_processor.get_frame(frame_number)
            if frame is None:
                break
            
            # Guardar frame (sin labels - se asignarán después)
            filename = self._generate_filename(frame_number, "random")
            # Construir ruta directamente usando el output_dir (ya es absoluto)
            frame_path = self.output_dir / f"{filename}.jpg"
            
            # Asegurar que el directorio existe
            self.output_dir.mkdir(parents=True, exist_ok=True)
            
            success = save_frame(frame, frame_path, self.output_resolution)
            
            if not success:
                logger.error(f"No se pudo guardar frame: {frame_path}")
                frame_number += interval_frames
                continue
            
            # Verificar que el archivo existe y está en la ubicación correcta
            if not frame_path.exists():
                logger.error(f"Frame no existe después de guardar: {frame_path}")
                frame_number += interval_frames
                continue
            
            # Verificar que está en el directorio correcto
            if frame_path.parent.resolve(strict=False) != self.output_dir.resolve(strict=False):
                logger.error(f"ERROR: Frame guardado en ubicación incorrecta! {frame_path.parent} != {self.output_dir}")
                frame_number += interval_frames
                continue
            
            logger.info(f"[OK] Frame guardado en: {frame_path} ({extracted_count + 1}/{max_frames})")
            
            metadata = {
                'mode': 'RANDOM',
                'frame_number': frame_number,
                'time_seconds': self.video_processor.get_time_from_frame(frame_number)
            }
            
            # Emitir sin label_path (se generará en auto-asignador)
            self.frame_extracted.emit(str(frame_path), "", metadata)
            self.total_extracted += 1
            self.total_processed += 1
            extracted_count += 1
            
            self.progress_updated.emit(
                self.total_processed,
                self.video_processor.total_frames // interval_frames,
                f"Extraídos: {extracted_count}/{max_frames}"
            )
            
            frame_number += interval_frames
        
        logger.info(f"Extracción RANDOM completada: {extracted_count}/{max_frames} frames extraídos")
    
    def _extract_problematic(self):
        """Extrae frames problemáticos basado en detecciones con límite de 20-50 frames según duración"""
        min_conf, max_conf = self.confidence_range
        
        # Calcular límite de frames según duración (20-50 frames máximo)
        duration_minutes = self.video_processor.duration / 60.0
        if duration_minutes <= 10:
            max_frames = 20
        elif duration_minutes >= 60:
            max_frames = 50
        else:
            # Interpolación lineal entre 10 y 60 minutos (20 a 50 frames)
            ratio = (duration_minutes - 10) / (60 - 10)
            max_frames = int(20 + ratio * (50 - 20))
        
        logger.info(f"Modo PROBLEMATIC: Límite de {max_frames} frames para video de {duration_minutes:.1f} minutos")
        
        extracted_count = 0
        for frame_number, frame in self.video_processor.iterate_frames(skip=self.frame_skip):
            if self.should_stop:
                break
            
            # Verificar si ya alcanzamos el límite máximo
            if extracted_count >= max_frames:
                logger.info(f"Límite de {max_frames} frames alcanzado para modo PROBLEMATIC")
                break
            
            self.total_processed += 1
            
            # Predecir - FORZAR GPU
            results = predict_frame(
                self.model, frame,
                conf=min_conf,
                device=self.device,
                half=True if self.device != 'cpu' else False
            )
            
            if not results:
                continue
            
            detections = extract_detections(results)
            
            # Verificar si es problemático
            is_problematic, reason = self._is_problematic_frame(detections, min_conf, max_conf)
            
            if is_problematic:
                # Guardar frame (sin labels - se asignarán después)
                filename = self._generate_filename(frame_number, reason)
                # Construir ruta directamente usando el output_dir (ya es absoluto)
                frame_path = self.output_dir / f"{filename}.jpg"
                
                # Asegurar que el directorio existe
                self.output_dir.mkdir(parents=True, exist_ok=True)
                
                success = save_frame(frame, frame_path, self.output_resolution)
                
                if not success:
                    logger.error(f"No se pudo guardar frame problemático: {frame_path}")
                    continue
                
                # Verificar que el archivo existe y está en la ubicación correcta
                if not frame_path.exists():
                    logger.error(f"Frame no existe después de guardar: {frame_path}")
                    continue
                
                # Verificar que está en el directorio correcto
                if frame_path.parent.resolve(strict=False) != self.output_dir.resolve(strict=False):
                    logger.error(f"ERROR: Frame guardado en ubicación incorrecta! {frame_path.parent} != {self.output_dir}")
                    continue
                
                logger.info(f"[OK] Frame problemático guardado: {frame_path} (razón: {reason}) ({extracted_count + 1}/{max_frames})")
                
                metadata = {
                    'mode': 'PROBLEMATIC',
                    'frame_number': frame_number,
                    'time_seconds': self.video_processor.get_time_from_frame(frame_number),
                    'reason': reason,
                    'detections_count': len(detections)
                }
                
                # Emitir sin label_path (se generará en auto-asignador)
                self.frame_extracted.emit(str(frame_path), "", metadata)
                self.total_extracted += 1
                extracted_count += 1
            
            # Actualizar progreso cada 100 frames
            if self.total_processed % 100 == 0:
                self.progress_updated.emit(
                    self.total_processed,
                    self.video_processor.total_frames // self.frame_skip,
                    f"Procesados: {self.total_processed}, Extraídos: {extracted_count}/{max_frames}"
                )
        
        logger.info(f"Extracción PROBLEMATIC completada: {extracted_count}/{max_frames} frames extraídos")
    
    def _extract_with_emphasis(self):
        """Extrae frames que contienen clases específicas con límite de 20-50 frames según duración"""
        if not self.emphasis_classes:
            self.error_occurred.emit("No se especificaron clases de énfasis")
            return
        
        # Mapear nombres a IDs de clase
        class_ids = []
        if hasattr(self.model, 'names'):
            for cls_name in self.emphasis_classes:
                for cls_id, name in self.model.names.items():
                    if name.lower() == cls_name.lower():
                        class_ids.append(cls_id)
                        break
        
        if not class_ids:
            self.error_occurred.emit(f"No se encontraron clases: {self.emphasis_classes}")
            return
        
        # Calcular límite de frames según duración del video
        duration_minutes = self.video_processor.duration / 60.0
        
        # Límite entre 20 y 50 frames según duración
        # Videos cortos (< 10 min): 20 frames
        # Videos largos (> 60 min): 50 frames
        # Interpolación lineal entre 10 y 60 minutos
        if duration_minutes <= 10:
            max_frames = 20
        elif duration_minutes >= 60:
            max_frames = 50
        else:
            # Interpolación lineal: 20 + (duración - 10) * (50-20) / (60-10)
            ratio = (duration_minutes - 10) / (60 - 10)
            max_frames = int(20 + ratio * (50 - 20))
        
        logger.info(f"Modo EMPHASIS: Límite de {max_frames} frames para video de {duration_minutes:.1f} minutos")
        
        # Calcular frames mínimos entre extracciones (10 segundos para mayor separación)
        min_seconds_between_frames = 10.0
        fps = self.video_processor.fps
        min_frames_between_extractions = int(fps * min_seconds_between_frames)
        logger.info(f"Espacio minimo entre frames: {min_seconds_between_frames}s ({min_frames_between_extractions} frames a {fps:.2f} FPS)")
        
        min_conf, max_conf = self.confidence_range
        extracted_count = 0
        last_extracted_frame = -min_frames_between_extractions - 1  # Inicializar para permitir el primer frame
        
        for frame_number, frame in self.video_processor.iterate_frames(skip=self.frame_skip):
            if self.should_stop:
                break
            
            # Si ya alcanzamos el límite, parar
            if extracted_count >= max_frames:
                logger.info(f"Limite de {max_frames} frames alcanzado para modo EMPHASIS")
                break
            
            self.total_processed += 1
            
            # Verificar que haya pasado el tiempo mínimo desde el último frame guardado
            # Usar valor absoluto para manejar casos donde frame_number < last_extracted_frame
            frames_since_last = abs(frame_number - last_extracted_frame)
            
            if frames_since_last < min_frames_between_extractions:
                # Aún no ha pasado el tiempo mínimo, saltar este frame sin procesarlo
                # Esto evita procesar frames innecesariamente cuando sabemos que no los vamos a guardar
                continue
            
            # Predecir - FORZAR GPU
            results = predict_frame(
                self.model, frame,
                conf=min_conf,
                device=self.device,
                half=True if self.device != 'cpu' else False
            )
            
            if not results:
                continue
            
            detections = extract_detections(results)
            
            # Verificar si contiene clases de énfasis
            has_emphasis = any(det['class_id'] in class_ids for det in detections)
            
            if has_emphasis:
                # Verificar nuevamente el intervalo antes de guardar (verificación final)
                frames_since_last = abs(frame_number - last_extracted_frame)
                if frames_since_last < min_frames_between_extractions:
                    # Aún no ha pasado el tiempo mínimo, saltar este frame
                    time_since_last = frames_since_last / fps
                    logger.info(f"Frame {frame_number} saltado: solo han pasado {time_since_last:.2f}s desde el ultimo (minimo: {min_seconds_between_frames}s)")
                    continue
                # Guardar frame (sin labels - se asignarán después)
                emphasis_str = "_".join(self.emphasis_classes)
                filename = self._generate_filename(frame_number, f"emphasis_{emphasis_str}")
                # Construir ruta directamente usando el output_dir (ya es absoluto)
                frame_path = self.output_dir / f"{filename}.jpg"
                
                # Asegurar que el directorio existe
                self.output_dir.mkdir(parents=True, exist_ok=True)
                
                success = save_frame(frame, frame_path, self.output_resolution)
                
                if not success:
                    logger.error(f"No se pudo guardar frame con énfasis: {frame_path}")
                    continue
                
                # Verificar que el archivo existe y está en la ubicación correcta
                if not frame_path.exists():
                    logger.error(f"Frame no existe después de guardar: {frame_path}")
                    continue
                
                # Verificar que está en el directorio correcto
                if frame_path.parent.resolve(strict=False) != self.output_dir.resolve(strict=False):
                    logger.error(f"ERROR: Frame guardado en ubicación incorrecta! {frame_path.parent} != {self.output_dir}")
                    continue
                
                logger.info(f"[OK] Frame con énfasis guardado: {frame_path} ({extracted_count + 1}/{max_frames})")
                
                metadata = {
                    'mode': 'EMPHASIS',
                    'frame_number': frame_number,
                    'time_seconds': self.video_processor.get_time_from_frame(frame_number),
                    'emphasis_classes': self.emphasis_classes,
                    'detections_count': len(detections)
                }
                
                # Emitir sin label_path (se generará en auto-asignador)
                self.frame_extracted.emit(str(frame_path), "", metadata)
                self.total_extracted += 1
                extracted_count += 1
                
                # Actualizar el último frame guardado para aplicar el intervalo mínimo
                last_extracted_frame = frame_number
                logger.debug(f"Frame guardado en {frame_number}, próximo frame mínimo: {last_extracted_frame + min_frames_between_extractions}")
            
            # Actualizar progreso
            if self.total_processed % 100 == 0:
                self.progress_updated.emit(
                    self.total_processed,
                    self.video_processor.total_frames // self.frame_skip,
                    f"Procesados: {self.total_processed}, Extraídos: {extracted_count}/{max_frames}"
                )
        
        logger.info(f"Extracción EMPHASIS completada: {extracted_count}/{max_frames} frames extraídos")
    
    def _is_problematic_frame(self, detections: List[Dict], 
                             min_conf: float, max_conf: float) -> Tuple[bool, str]:
        """
        Determina si un frame es problemático con criterios ajustables según rigurosidad
        
        Niveles de rigurosidad (0-4):
        0: Muy Flexible - Más frames (umbrales más bajos)
        1: Flexible - Muchos frames
        2: Medio - Balance (por defecto)
        3: Riguroso - Menos frames
        4: Muy Riguroso - Muy pocos frames (umbrales más altos)
        """
        if len(detections) == 0:
            return False, ""
        
        # Ajustar umbrales según nivel de rigurosidad
        rigor = self.rigorosity_level
        
        # Umbrales ajustables según rigurosidad
        false_positive_threshold = max(1, 4 - rigor)  # 4, 3, 2, 1, 1
        class_conflict_threshold = max(0, 2 - rigor)  # 2, 1, 0, 0, 0
        iou_pairs_threshold = max(1, 4 - rigor)  # 4, 3, 2, 1, 1
        uncertain_threshold = max(3, 7 - rigor)  # 7, 6, 5, 4, 3
        uncertain_detections_min = max(6, 12 - rigor * 2)  # 12, 10, 8, 6, 6
        many_low_min = max(8, 14 - rigor * 2)  # 14, 12, 10, 8, 8
        many_low_threshold = max(2, 5 - rigor)  # 5, 4, 3, 2, 2
        
        reasons = []
        
        # Contar por nivel de confianza
        false_positive_count = 0  # < 0.25 (confusión con fondo)
        very_low_count = 0         # 0.25 - 0.30 (muy baja confianza)
        low_count = 0              # 0.30 - 0.40
        medium_count = 0           # 0.40 - 0.50
        
        for det in detections:
            conf = det['confidence']
            if conf < 0.25:
                false_positive_count += 1
            elif conf < 0.30:
                very_low_count += 1
            elif conf < 0.40:
                low_count += 1
            elif conf < 0.50:
                medium_count += 1
        
        # CRITERIO 1: Falsos positivos (confusión con fondo)
        if false_positive_count >= false_positive_threshold:
            reasons.append(f"falsos_positivos({false_positive_count})")
        
        # CRITERIO 2: Conflicto de clases (mismo objeto con diferentes clases)
        class_conflicts = self._detect_class_conflicts(detections)
        if class_conflicts >= class_conflict_threshold:
            reasons.append(f"conflicto_clases({class_conflicts})")
        
        # CRITERIO 3: Muchas superposiciones (múltiples objetos en el mismo lugar)
        high_iou_pairs = self._count_high_iou_detections(detections, iou_threshold=0.6)
        if high_iou_pairs >= iou_pairs_threshold:
            reasons.append(f"superposiciones({high_iou_pairs})")
        
        # CRITERIO 4: Incertidumbre extrema (muchas detecciones con confianza baja)
        total_uncertain = false_positive_count + very_low_count + low_count
        if len(detections) >= uncertain_detections_min and total_uncertain >= uncertain_threshold:
            reasons.append(f"incertidumbre_extrema({total_uncertain}/{len(detections)})")
        
        # CRITERIO 5: Muchas detecciones con baja confianza (solo si es extremo)
        if len(detections) >= many_low_min and (false_positive_count + very_low_count) >= many_low_threshold:
            reasons.append(f"muchas_bajas({len(detections)}det)")
        
        # Solo retornar True si hay al menos una razón válida
        if reasons:
            # Priorizar razones más importantes
            priority_reasons = []
            if any("conflicto_clases" in r for r in reasons):
                priority_reasons.append([r for r in reasons if "conflicto_clases" in r][0])
            if any("falsos_positivos" in r for r in reasons):
                priority_reasons.append([r for r in reasons if "falsos_positivos" in r][0])
            if any("superposiciones" in r for r in reasons):
                priority_reasons.append([r for r in reasons if "superposiciones" in r][0])
            
            # Si no hay razones prioritarias, usar las primeras
            if not priority_reasons:
                priority_reasons = reasons[:1]
            
            return True, "_".join(priority_reasons[:2])  # Máximo 2 razones
        
        return False, ""
    
    def _count_high_iou_detections(self, detections: List[Dict], iou_threshold: float = 0.5) -> int:
        """Cuenta pares de detecciones con IoU alto (superposiciones)"""
        count = 0
        for i, det1 in enumerate(detections):
            for det2 in detections[i+1:]:
                iou = calculate_iou(np.array(det1['bbox']), np.array(det2['bbox']))
                if iou > iou_threshold:
                    count += 1
        return count
    
    def _detect_class_conflicts(self, detections: List[Dict], iou_threshold: float = 0.7) -> int:
        """
        Detecta conflictos de clases: mismo objeto detectado con diferentes clases
        
        Returns:
            Número de conflictos detectados
        """
        conflicts = 0
        processed_pairs = set()
        
        for i, det1 in enumerate(detections):
            for j, det2 in enumerate(detections[i+1:], start=i+1):
                # Evitar procesar el mismo par dos veces
                pair_key = tuple(sorted([i, j]))
                if pair_key in processed_pairs:
                    continue
                processed_pairs.add(pair_key)
                
                # Calcular IoU
                iou = calculate_iou(np.array(det1['bbox']), np.array(det2['bbox']))
                
                # Si hay alta superposición (mismo objeto) pero diferentes clases
                if iou > iou_threshold and det1['class_id'] != det2['class_id']:
                    conflicts += 1
                    logger.debug(
                        f"Conflicto de clases detectado: "
                        f"Clase {det1['class_id']} (conf={det1['confidence']:.2f}) vs "
                        f"Clase {det2['class_id']} (conf={det2['confidence']:.2f}), "
                        f"IoU={iou:.2f}"
                    )
        
        return conflicts
    
    def _generate_filename(self, frame_number: int, reason: str = "") -> str:
        """Genera nombre de archivo para frame"""
        time_seconds = self.video_processor.get_time_from_frame(frame_number)
        minutes = int(time_seconds // 60)
        seconds = int(time_seconds % 60)
        time_str = f"{minutes:02d}m{seconds:02d}s"
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        base = f"f{frame_number:06d}_t{time_str}"
        
        if reason:
            # Limpiar razón para nombre de archivo
            reason_clean = reason.replace("(", "_").replace(")", "").replace(",", "_")[:30]
            return f"{base}_{reason_clean}_{timestamp}"
        
        return f"{base}_{timestamp}"
    
    def _generate_label(self, frame: np.ndarray, frame_path: Path) -> Optional[Path]:
        """Genera archivo de etiqueta YOLO automáticamente"""
        try:
            # Predecir con confianza más alta para labels - FORZAR GPU
            results = predict_frame(
                self.model, frame,
                conf=0.25,
                device=self.device if hasattr(self, 'device') else None,
                half=True if (hasattr(self, 'device') and self.device != 'cpu') else False
            )
            
            if not results:
                return None
            
            detections = extract_detections(results)
            if not detections:
                return None
            
            # Guardar label
            label_path = frame_path.with_suffix('.txt')
            h, w = frame.shape[:2]
            save_yolo_label(detections, label_path, w, h)
            
            return label_path
            
        except Exception as e:
            logger.error(f"Error al generar label: {e}")
            return None

