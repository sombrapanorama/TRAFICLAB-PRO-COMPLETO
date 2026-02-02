"""
Módulo para procesamiento de videos desde YouTube
Utiliza yt-dlp para obtener el stream URL y permite procesamiento sin descargar el video completo
"""

import logging
import subprocess
import re
from pathlib import Path
from typing import Optional, Tuple
from urllib.parse import urlparse, parse_qs

logger = logging.getLogger(__name__)


class YouTubeStreamer:
    """Gestor para obtener streams de YouTube usando yt-dlp"""
    
    @staticmethod
    def is_youtube_url(url: str) -> bool:
        """
        Verifica si una URL es de YouTube
        
        Args:
            url: URL a verificar
            
        Returns:
            True si es URL de YouTube válida
        """
        if not url or not isinstance(url, str):
            return False
        
        youtube_patterns = [
            r'(?:https?://)?(?:www\.)?(?:youtube\.com|youtu\.be)',
            r'youtube\.com/watch',
            r'youtu\.be/',
            r'youtube\.com/embed/',
            r'youtube\.com/v/'
        ]
        
        url_lower = url.lower().strip()
        return any(re.search(pattern, url_lower) for pattern in youtube_patterns)
    
    @staticmethod
    def extract_video_id(url: str) -> Optional[str]:
        """
        Extrae el ID del video de una URL de YouTube
        
        Args:
            url: URL de YouTube
            
        Returns:
            ID del video o None si no se puede extraer
        """
        if not YouTubeStreamer.is_youtube_url(url):
            return None
        
        # Patrones comunes de YouTube
        patterns = [
            r'(?:youtube\.com/watch\?v=|youtu\.be/|youtube\.com/embed/|youtube\.com/v/)([a-zA-Z0-9_-]{11})',
            r'youtube\.com/watch\?.*v=([a-zA-Z0-9_-]{11})'
        ]
        
        for pattern in patterns:
            match = re.search(pattern, url)
            if match:
                return match.group(1)
        
        return None
    
    @staticmethod
    def normalize_url(url: str) -> str:
        """
        Normaliza una URL de YouTube, corrigiendo backslashes y otros problemas
        
        Args:
            url: URL a normalizar
            
        Returns:
            URL normalizada
        """
        if not url:
            return url
        
        # Limpiar espacios
        url = url.strip()
        
        # Convertir backslashes a forward slashes (problema común en Windows)
        url = url.replace('\\', '/')
        
        # Corregir protocolos mal formateados
        # https:/ -> https://
        url = url.replace('https:/', 'https://', 1)  # Solo la primera ocurrencia
        url = url.replace('http:/', 'http://', 1)  # Solo la primera ocurrencia
        
        # Corregir triple slash: https:/// -> https://
        url = url.replace('https:///', 'https://', 1)
        url = url.replace('http:///', 'http://', 1)
        
        # Asegurar que tenga protocolo correcto
        if not url.startswith(('http://', 'https://')):
            # Si empieza con //, agregar https:
            if url.startswith('//'):
                url = 'https:' + url
            # Si es una URL de YouTube sin protocolo, agregar https://
            elif any(url.startswith(prefix) for prefix in ['youtu.be/', 'www.youtube.com', 'youtube.com', 'youtu.be']):
                url = 'https://' + url
        
        # Asegurar que no haya múltiples slashes después del protocolo
        # https:/// -> https://
        if url.startswith('https:///'):
            url = 'https://' + url[9:]  # Remover https:///
        elif url.startswith('http:///'):
            url = 'http://' + url[8:]  # Remover http:///
        
        return url
    
    @staticmethod
    def get_stream_url(youtube_url: str, quality: str = "best") -> Optional[str]:
        """
        Obtiene la URL del stream de video usando yt-dlp
        
        Args:
            youtube_url: URL completa de YouTube
            quality: Calidad deseada ("best", "worst", "720p", "1080p", etc.)
            
        Returns:
            URL del stream o None si falla
        """
        # Normalizar URL primero
        youtube_url = YouTubeStreamer.normalize_url(youtube_url)
        
        if not YouTubeStreamer.is_youtube_url(youtube_url):
            logger.error(f"URL no es de YouTube: {youtube_url}")
            return None
        
        try:
            # Verificar que yt-dlp esté instalado
            result = subprocess.run(
                ['yt-dlp', '--version'],
                capture_output=True,
                text=True,
                timeout=5
            )
            if result.returncode != 0:
                logger.error("yt-dlp no está instalado o no funciona")
                return None
        except FileNotFoundError:
            logger.error("yt-dlp no está instalado. Instala con: pip install yt-dlp")
            return None
        except Exception as e:
            logger.error(f"Error al verificar yt-dlp: {e}")
            return None
        
        try:
            # Obtener URL del stream usando yt-dlp
            # -g: Solo obtener URL, no descargar
            # -f: Formato (bestvideo+bestaudio/best)
            cmd = [
                'yt-dlp',
                '-g',  # Solo obtener URL
                '-f', f'{quality}video+{quality}audio/{quality}',  # Formato
                '--no-playlist',  # Solo el video, no la playlist
                youtube_url
            ]
            
            logger.info(f"Obteniendo stream URL de YouTube: {youtube_url}")
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=30
            )
            
            if result.returncode != 0:
                logger.error(f"Error al obtener stream URL: {result.stderr}")
                # Intentar con formato más simple
                logger.info("Intentando con formato alternativo...")
                cmd_alt = ['yt-dlp', '-g', '-f', 'best', '--no-playlist', youtube_url]
                result = subprocess.run(
                    cmd_alt,
                    capture_output=True,
                    text=True,
                    timeout=30
                )
                
                if result.returncode != 0:
                    logger.error(f"Error alternativo: {result.stderr}")
                    return None
            
            stream_url = result.stdout.strip()
            
            # yt-dlp puede devolver múltiples URLs (video + audio)
            # Tomar la primera (video) o la única si solo hay una
            urls = [u.strip() for u in stream_url.split('\n') if u.strip()]
            if urls:
                stream_url = urls[0]
                logger.info(f"Stream URL obtenido exitosamente (longitud: {len(stream_url)} caracteres)")
                return stream_url
            else:
                logger.error("No se obtuvo ninguna URL del stream")
                return None
                
        except subprocess.TimeoutExpired:
            logger.error("Timeout al obtener stream URL (más de 30 segundos)")
            return None
        except Exception as e:
            logger.error(f"Error inesperado al obtener stream URL: {e}", exc_info=True)
            return None
    
    @staticmethod
    def get_video_info(youtube_url: str) -> Optional[dict]:
        """
        Obtiene información del video (duración, título, etc.) sin descargarlo
        
        Args:
            youtube_url: URL de YouTube
            
        Returns:
            Diccionario con información del video o None si falla
        """
        # Normalizar URL primero
        youtube_url = YouTubeStreamer.normalize_url(youtube_url)
        
        if not YouTubeStreamer.is_youtube_url(youtube_url):
            return None
        
        try:
            # Obtener información JSON del video
            cmd = [
                'yt-dlp',
                '--dump-json',  # Obtener info en JSON
                '--no-playlist',
                youtube_url
            ]
            
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=30
            )
            
            if result.returncode != 0:
                logger.error(f"Error al obtener info del video: {result.stderr}")
                return None
            
            import json
            info = json.loads(result.stdout)
            
            return {
                'title': info.get('title', 'Unknown'),
                'duration': info.get('duration', 0),
                'width': info.get('width', 0),
                'height': info.get('height', 0),
                'fps': info.get('fps', 30),
                'video_id': info.get('id', ''),
                'uploader': info.get('uploader', 'Unknown')
            }
            
        except Exception as e:
            logger.error(f"Error al obtener info del video: {e}")
            return None
    
    @staticmethod
    def validate_url(youtube_url: str) -> Tuple[bool, str]:
        """
        Valida que la URL de YouTube sea accesible
        
        Args:
            youtube_url: URL a validar
            
        Returns:
            (es_válida, mensaje)
        """
        # Normalizar URL primero
        youtube_url = YouTubeStreamer.normalize_url(youtube_url)
        
        if not YouTubeStreamer.is_youtube_url(youtube_url):
            return False, "La URL no es de YouTube"
        
        video_id = YouTubeStreamer.extract_video_id(youtube_url)
        if not video_id:
            return False, "No se pudo extraer el ID del video de la URL"
        
        # Intentar obtener información (esto valida que el video existe y es accesible)
        info = YouTubeStreamer.get_video_info(youtube_url)
        if info is None:
            return False, "No se pudo acceder al video. Verifica que la URL sea correcta y que el video no sea privado"
        
        return True, f"Video válido: {info.get('title', 'Unknown')}"
