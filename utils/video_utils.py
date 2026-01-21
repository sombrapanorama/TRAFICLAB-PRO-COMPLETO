"""
Utilidades para procesamiento de video
"""

import cv2
import numpy as np
from pathlib import Path
from typing import Tuple, Optional, Iterator
import logging
import subprocess
import tempfile
import shutil
import os

logger = logging.getLogger(__name__)

# Importar YouTubeStreamer si está disponible
try:
    from core.youtube_streamer import YouTubeStreamer
    YOUTUBE_SUPPORT = True
except ImportError:
    YOUTUBE_SUPPORT = False
    logger.warning("YouTube streaming no disponible (core.youtube_streamer no encontrado)")


def convert_video_with_ffmpeg(input_path: Path, output_path: Optional[Path] = None, 
                              output_format: str = "mp4") -> Optional[Path]:
    """
    Convierte un video problemático a un formato compatible usando ffmpeg
    
    Args:
        input_path: Ruta del video de entrada
        output_path: Ruta de salida (None = temporal)
        output_format: Formato de salida (mp4, mkv, avi)
    
    Returns:
        Path del video convertido o None si falla
    """
    # Verificar que ffmpeg esté disponible
    try:
        result = subprocess.run(
            ['ffmpeg', '-version'],
            capture_output=True,
            text=True,
            timeout=5
        )
        if result.returncode != 0:
            logger.error("ffmpeg no está disponible o no funciona correctamente")
            return None
    except (FileNotFoundError, subprocess.TimeoutExpired):
        logger.error("ffmpeg no está instalado. Instala ffmpeg para habilitar conversión de videos")
        return None
    
    # Crear ruta de salida si no se proporciona
    if output_path is None:
        temp_dir = Path(tempfile.gettempdir()) / "trafficlab_video_conversions"
        temp_dir.mkdir(parents=True, exist_ok=True)
        output_path = temp_dir / f"{input_path.stem}_converted.{output_format}"
    
    # Si el archivo de salida ya existe y es válido, reutilizarlo
    if output_path.exists():
        # Verificar que el archivo convertido sea válido
        test_cap = cv2.VideoCapture(str(output_path))
        if test_cap.isOpened():
            ret, _ = test_cap.read()
            test_cap.release()
            if ret:
                logger.info(f"Reutilizando video convertido existente: {output_path.name}")
                return output_path
    
    logger.info(f"Convirtiendo video problemático: {input_path.name} -> {output_path.name}")
    
    # Comando ffmpeg para convertir/reparar el video
    # -i: input
    # -c:v copy: copiar video sin re-encodificar (rápido)
    # -c:a copy: copiar audio sin re-encodificar
    # -movflags +faststart: mover metadata al inicio (mejor para streaming)
    # -y: sobrescribir archivo de salida
    # -loglevel error: solo mostrar errores
    cmd = [
        'ffmpeg',
        '-i', str(input_path),
        '-c:v', 'copy',  # Copiar video sin re-encodificar
        '-c:a', 'copy',  # Copiar audio sin re-encodificar
        '-movflags', '+faststart',  # Mover metadata al inicio
        '-y',  # Sobrescribir
        '-loglevel', 'error',  # Solo errores
        str(output_path)
    ]
    
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=300  # 5 minutos máximo
        )
        
        if result.returncode != 0:
            logger.error(f"Error al convertir video: {result.stderr}")
            # Si falla con copy, intentar re-encodificar (más lento pero más robusto)
            logger.info("Intentando re-encodificación completa...")
            cmd_reencode = [
                'ffmpeg',
                '-i', str(input_path),
                '-c:v', 'libx264',  # Re-encodificar video
                '-preset', 'fast',  # Balance velocidad/calidad
                '-crf', '23',  # Calidad (18-28, menor = mejor calidad)
                '-c:a', 'aac',  # Re-encodificar audio
                '-movflags', '+faststart',
                '-y',
                '-loglevel', 'error',
                str(output_path)
            ]
            
            result = subprocess.run(
                cmd_reencode,
                capture_output=True,
                text=True,
                timeout=600  # 10 minutos para re-encodificación
            )
            
            if result.returncode != 0:
                logger.error(f"Error al re-encodificar video: {result.stderr}")
                return None
        
        # Verificar que el archivo convertido sea válido
        test_cap = cv2.VideoCapture(str(output_path))
        if not test_cap.isOpened():
            logger.error(f"Video convertido no se puede abrir: {output_path}")
            test_cap.release()
            return None
        
        ret, _ = test_cap.read()
        test_cap.release()
        
        if not ret:
            logger.error(f"Video convertido no tiene frames válidos: {output_path}")
            return None
        
        logger.info(f"[OK] Video convertido exitosamente: {output_path.name}")
        return output_path
        
    except subprocess.TimeoutExpired:
        logger.error(f"Timeout al convertir video (más de 5-10 minutos)")
        return None
    except Exception as e:
        logger.error(f"Error inesperado al convertir video: {e}")
        return None


def is_video_corrupted(video_path: Path) -> bool:
    """
    Verifica si un video está corrupto o incompleto
    
    Returns:
        True si el video parece estar corrupto
    """
    try:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return True
        
        # Intentar leer algunas propiedades
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        
        # Si no se pueden obtener propiedades básicas, está corrupto
        if fps <= 0 or width <= 0 or height <= 0:
            cap.release()
            return True
        
        # Intentar leer el primer frame
        ret, frame = cap.read()
        cap.release()
        
        if not ret or frame is None:
            return True
        
        return False
        
    except Exception:
        return True


class VideoProcessor:
    """Procesador de video optimizado para RTX 4060 Ti"""
    
    def __init__(self, video_path: str, auto_convert: bool = True):
        self.video_path_input = video_path  # Puede ser ruta o URL
        self.is_youtube_url = False
        self.youtube_stream_url = None
        self.original_video_path = None
        self.video_path = None
        self.converted_video_path = None
        self.auto_convert = auto_convert
        self.cap = None
        self.fps = 30.0
        self.width = 0
        self.height = 0
        self.total_frames = 0
        self.duration = 0.0
        
        # Detectar si es URL de YouTube
        # Normalizar la URL primero para evitar problemas con backslashes
        if YOUTUBE_SUPPORT:
            normalized_path = YouTubeStreamer.normalize_url(video_path) if hasattr(YouTubeStreamer, 'normalize_url') else video_path
            if YouTubeStreamer.is_youtube_url(normalized_path):
                self.is_youtube_url = True
                self.video_path_input = normalized_path  # Usar URL normalizada
                logger.info(f"Detectada URL de YouTube: {normalized_path}")
            else:
                # Es una ruta de archivo normal
                self.original_video_path = Path(video_path)
                self.video_path = self.original_video_path
        else:
            # Es una ruta de archivo normal
            self.original_video_path = Path(video_path)
            self.video_path = self.original_video_path
        
    def open(self) -> bool:
        """Abre el video y obtiene propiedades, convirtiendo automáticamente si es necesario"""
        # Si es URL de YouTube, obtener stream URL primero
        if self.is_youtube_url:
            return self._open_youtube_stream()
        
        # Funcionalidad original para archivos locales
        if not self.original_video_path.exists():
            logger.error(f"Video no encontrado: {self.original_video_path}")
            return False
        
        # Intentar abrir el video original primero
        video_path_str = str(self.video_path)
        
        # Probar primero con backend por defecto
        self.cap = cv2.VideoCapture(video_path_str)
        
        if not self.cap.isOpened():
            # Si falla, intentar con backend específico para MP4
            logger.warning(f"Intento 1 falló, probando con backend FFMPEG para: {self.video_path.name}")
            self.cap = cv2.VideoCapture(video_path_str, cv2.CAP_FFMPEG)
        
        if not self.cap.isOpened():
            # Último intento: usar backend ANY
            logger.warning(f"Intento 2 falló, probando con backend ANY para: {self.video_path.name}")
            self.cap = cv2.VideoCapture(video_path_str, cv2.CAP_ANY)
        
        # Si todos los intentos fallan y auto_convert está habilitado, intentar conversión
        if not self.cap.isOpened() and self.auto_convert:
            logger.warning(f"No se pudo abrir el video original. Intentando conversión automática...")
            
            # Verificar si el video está corrupto
            if is_video_corrupted(self.original_video_path):
                logger.info(f"Video parece estar corrupto, convirtiendo a formato compatible...")
            
            # Intentar convertir el video
            converted_path = convert_video_with_ffmpeg(self.original_video_path, output_format="mp4")
            
            if converted_path and converted_path.exists():
                self.converted_video_path = converted_path
                self.video_path = converted_path
                video_path_str = str(converted_path)
                
                logger.info(f"Usando video convertido: {converted_path.name}")
                
                # Intentar abrir el video convertido
                self.cap = cv2.VideoCapture(video_path_str)
                
                if not self.cap.isOpened():
                    logger.error(f"No se pudo abrir el video convertido: {converted_path}")
                    return False
            else:
                logger.error(f"No se pudo convertir el video. Verifica que ffmpeg esté instalado")
                return False
        
        if not self.cap.isOpened():
            logger.error(f"No se pudo abrir el video con ningún método: {self.original_video_path}")
            logger.error(f"Verifica que el archivo no esté corrupto o incompleto")
            return False
        
        # Obtener propiedades
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        if self.fps <= 0:
            # Si no se puede obtener FPS, intentar leer un frame para verificar
            ret, frame = self.cap.read()
            if not ret:
                logger.error(f"Video abierto pero no se pueden leer frames. Posible archivo corrupto: {self.video_path}")
                self.cap.release()
                return False
            # Resetear posición
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            self.fps = 30.0  # Valor por defecto
            logger.warning(f"No se pudo obtener FPS, usando valor por defecto: 30.0")
        
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Si total_frames es 0, intentar calcularlo manualmente
        if self.total_frames <= 0:
            logger.warning(f"No se pudo obtener total_frames, calculando manualmente...")
            current_pos = self.cap.get(cv2.CAP_PROP_POS_FRAMES)
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            frame_count = 0
            while True:
                ret, _ = self.cap.read()
                if not ret:
                    break
                frame_count += 1
            self.total_frames = frame_count
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            logger.info(f"Total frames calculado manualmente: {self.total_frames}")
        
        self.duration = self.total_frames / self.fps if self.fps > 0 else 0
        
        logger.info(f"Video abierto: {self.width}x{self.height}, {self.fps:.2f} FPS, {self.duration:.2f}s, {self.total_frames} frames")
        return True
    
    def _open_youtube_stream(self) -> bool:
        """Abre un stream de YouTube usando yt-dlp"""
        if not YOUTUBE_SUPPORT:
            logger.error("Soporte de YouTube no disponible")
            return False
        
        try:
            # Asegurar que la URL esté normalizada antes de usarla
            normalized_url = YouTubeStreamer.normalize_url(self.video_path_input)
            logger.debug(f"URL normalizada para YouTube: {normalized_url}")
            
            # Obtener información del video primero
            video_info = YouTubeStreamer.get_video_info(normalized_url)
            if video_info:
                logger.info(f"Video de YouTube: {video_info.get('title', 'Unknown')}")
                self.duration = video_info.get('duration', 0)
                self.width = video_info.get('width', 0)
                self.height = video_info.get('height', 0)
                self.fps = video_info.get('fps', 30.0)
            
            # Obtener URL del stream usando la URL normalizada
            stream_url = YouTubeStreamer.get_stream_url(normalized_url)
            if not stream_url:
                logger.error("No se pudo obtener URL del stream de YouTube")
                return False
            
            self.youtube_stream_url = stream_url
            logger.info("Stream URL obtenido, abriendo con OpenCV...")
            
            # Abrir stream con OpenCV
            # OpenCV puede abrir streams HTTP directamente
            self.cap = cv2.VideoCapture(stream_url, cv2.CAP_FFMPEG)
            
            if not self.cap.isOpened():
                logger.error("No se pudo abrir el stream de YouTube con OpenCV")
                return False
            
            # Obtener propiedades del stream
            self.fps = self.cap.get(cv2.CAP_PROP_FPS)
            if self.fps <= 0:
                # Usar FPS de la info del video si está disponible
                if video_info and video_info.get('fps', 0) > 0:
                    self.fps = video_info['fps']
                else:
                    self.fps = 30.0
                logger.warning(f"No se pudo obtener FPS del stream, usando: {self.fps}")
            
            self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            
            # Para streams, total_frames puede no estar disponible
            # Usar duración si la tenemos
            if self.duration > 0:
                self.total_frames = int(self.duration * self.fps)
            else:
                # Intentar obtener del stream
                self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
                if self.total_frames <= 0:
                    # Calcular desde duración si tenemos info
                    if video_info and video_info.get('duration', 0) > 0:
                        self.duration = video_info['duration']
                        self.total_frames = int(self.duration * self.fps)
                    else:
                        logger.warning("No se pudo determinar duración total del video")
                        self.total_frames = 0
                        self.duration = 0
            
            logger.info(f"YouTube stream abierto: {self.width}x{self.height}, {self.fps:.2f} FPS, {self.duration:.2f}s, {self.total_frames} frames")
            return True
            
        except Exception as e:
            logger.error(f"Error al abrir stream de YouTube: {e}", exc_info=True)
            return False
    
    def close(self):
        """Cierra el video y limpia recursos"""
        if self.cap:
            self.cap.release()
            self.cap = None
        
        # Nota: No eliminamos el video convertido automáticamente aquí
        # porque puede ser reutilizado en futuras ejecuciones
        # Se puede limpiar manualmente o con una función de limpieza periódica
    
    def get_frame(self, frame_number: int) -> Optional[np.ndarray]:
        """Obtiene un frame específico"""
        if not self.cap or not self.cap.isOpened():
            return None
        
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        ret, frame = self.cap.read()
        return frame if ret else None
    
    def iterate_frames(self, skip: int = 1, start_frame: int = 0, 
                      end_frame: Optional[int] = None) -> Iterator[Tuple[int, np.ndarray]]:
        """
        Itera sobre frames del video
        
        Args:
            skip: Procesar cada N frames
            start_frame: Frame inicial
            end_frame: Frame final (None = hasta el final)
        
        Yields:
            (frame_number, frame)
        """
        if not self.cap or not self.cap.isOpened():
            return
        
        if end_frame is None:
            end_frame = self.total_frames
        
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        frame_number = start_frame
        
        while frame_number < end_frame:
            ret, frame = self.cap.read()
            if not ret:
                break
            
            if frame_number % skip == 0:
                yield frame_number, frame
            
            frame_number += 1
    
    def get_time_from_frame(self, frame_number: int) -> float:
        """Convierte número de frame a tiempo en segundos"""
        return frame_number / self.fps if self.fps > 0 else 0
    
    def get_frame_from_time(self, time_seconds: float) -> int:
        """Convierte tiempo a número de frame"""
        return int(time_seconds * self.fps) if self.fps > 0 else 0
    
    def __enter__(self):
        self.open()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
    
    def cleanup_converted_video(self):
        """Elimina el video convertido si existe (opcional)"""
        if self.converted_video_path and self.converted_video_path.exists():
            try:
                self.converted_video_path.unlink()
                logger.info(f"Video convertido eliminado: {self.converted_video_path.name}")
            except Exception as e:
                logger.warning(f"No se pudo eliminar video convertido: {e}")


def cleanup_old_converted_videos(max_age_days: int = 7):
    """
    Limpia videos convertidos antiguos de la carpeta temporal
    
    Args:
        max_age_days: Días máximos de antigüedad para mantener videos
    """
    try:
        temp_dir = Path(tempfile.gettempdir()) / "trafficlab_video_conversions"
        if not temp_dir.exists():
            return
        
        import time
        current_time = time.time()
        max_age_seconds = max_age_days * 24 * 60 * 60
        
        cleaned = 0
        for video_file in temp_dir.glob("*_converted.*"):
            try:
                file_age = current_time - video_file.stat().st_mtime
                if file_age > max_age_seconds:
                    video_file.unlink()
                    cleaned += 1
            except Exception as e:
                logger.warning(f"No se pudo eliminar {video_file.name}: {e}")
        
        if cleaned > 0:
            logger.info(f"Limpieza: {cleaned} videos convertidos antiguos eliminados")
    except Exception as e:
        logger.warning(f"Error en limpieza de videos convertidos: {e}")


def save_frame(frame: np.ndarray, output_path: Path, resolution: Optional[Tuple[int, int]] = None):
    """
    Guarda un frame manteniendo resolución original o redimensionando
    
    Args:
        frame: Frame a guardar
        output_path: Ruta de salida (debe ser absoluta)
        resolution: (width, height) para redimensionar, None para mantener original
    """
    import logging
    logger = logging.getLogger(__name__)
    
    # Convertir a Path si es string
    output_path = Path(output_path)
    
    # Normalizar ruta SIN depender del cwd
    if not output_path.is_absolute():
        logger.warning(f"Ruta relativa recibida, convirtiendo a absoluta: {output_path}")
        # Si es relativo, hacerlo relativo a trafficlab_pro/
        project_root = Path(__file__).parent.parent  # trafficlab_pro/
        output_path = (project_root / output_path).resolve(strict=False)
    else:
        # Normalizar ruta absoluta sin depender del cwd
        output_path = output_path.resolve(strict=False)
    
    # Crear directorio padre si no existe
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    if resolution:
        frame = cv2.resize(frame, resolution, interpolation=cv2.INTER_LINEAR)
    
    # Guardar frame usando ruta normalizada directamente
    abs_path = str(output_path)
    success = cv2.imwrite(abs_path, frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
    
    if success:
        # Verificar que el archivo existe en la ubicación correcta
        saved_path = Path(abs_path)
        if saved_path.exists():
            logger.debug(f"Frame guardado exitosamente en: {saved_path}")
            # Verificar que está en el directorio correcto
            if saved_path.parent.resolve(strict=False) != output_path.parent.resolve(strict=False):
                logger.error(f"ERROR: Frame guardado en ubicación incorrecta! {saved_path.parent} != {output_path.parent}")
                success = False
        else:
            logger.error(f"ERROR: El archivo no se creó en: {saved_path}")
            success = False
    else:
        logger.error(f"ERROR: No se pudo guardar frame en: {abs_path}")
    
    return success


def calculate_iou(box1: np.ndarray, box2: np.ndarray) -> float:
    """
    Calcula IoU entre dos cajas (formato: [x1, y1, x2, y2])
    
    Args:
        box1: Primera caja
        box2: Segunda caja
    
    Returns:
        IoU (0-1)
    """
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    
    if x2 <= x1 or y2 <= y1:
        return 0.0
    
    intersection = (x2 - x1) * (y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - intersection
    
    return intersection / union if union > 0 else 0.0


