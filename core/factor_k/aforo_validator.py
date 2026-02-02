"""
Validador de Aforos
===================

Compara aforos detectados por IA con aforos manuales de referencia
y calcula métricas de precisión.
"""

import logging
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from collections import defaultdict

logger = logging.getLogger(__name__)


class AforoValidator:
    """
    Valida aforos comparando con referencias manuales
    """
    
    def __init__(self, aforos_manuales_path: Optional[Path] = None):
        """
        Inicializa el validador
        
        Args:
            aforos_manuales_path: Ruta al archivo JSON con aforos manuales
        """
        self.aforos_manuales_path = aforos_manuales_path
        self.aforos_manuales: Dict = {}
        
        if aforos_manuales_path and aforos_manuales_path.exists():
            self.cargar_aforos_manuales()
    
    def cargar_aforos_manuales(self):
        """Carga aforos manuales desde archivo JSON"""
        try:
            with open(self.aforos_manuales_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # Intentar diferentes estructuras de archivo
            if 'aforos_manuales_auditados' in data:
                # Formato: TABLA_VERDAD_AFOROS_MANUALES_AUDITADOS.json
                aforos = data.get('aforos_manuales_auditados', {})
                for video_name, datos in aforos.items():
                    self.aforos_manuales[video_name] = datos.get('aforo_manual_auditado', 0)
            
            elif 'matriz_coherencia' in data:
                # Formato: MATRIZ_COHERENCIA_AFOROS_MANUALES.json
                matriz = data.get('matriz_coherencia', {})
                for video_name, datos in matriz.items():
                    self.aforos_manuales[video_name] = datos.get('volumen_validado_hcm_final', 0)
            
            elif 'aforos_manuales' in data:
                # Formato: aforos_manuales_simples.json
                self.aforos_manuales = data.get('aforos_manuales', {})
            
            elif isinstance(data, dict):
                # Formato simple: {video_name: aforo}
                # Verificar si es formato simple o tiene estructura
                if all(isinstance(v, (int, float)) for v in data.values() if not isinstance(v, dict)):
                    self.aforos_manuales = data
                else:
                    # Buscar aforos dentro de la estructura
                    for key, value in data.items():
                        if isinstance(value, dict) and 'aforo_manual_auditado' in value:
                            self.aforos_manuales[key] = value['aforo_manual_auditado']
                        elif isinstance(value, dict) and 'volumen_validado_hcm_final' in value:
                            self.aforos_manuales[key] = value['volumen_validado_hcm_final']
            
            logger.info(f"Cargados {len(self.aforos_manuales)} aforos manuales de referencia")
            
        except Exception as e:
            logger.error(f"Error cargando aforos manuales: {e}")
            self.aforos_manuales = {}
    
    def obtener_aforo_manual(self, video_name: str) -> Optional[int]:
        """
        Obtiene el aforo manual de referencia para un video
        
        Args:
            video_name: Nombre del video
            
        Returns:
            Aforo manual o None si no existe
        """
        # Limpiar nombre del video
        nombre_base = video_name.upper().replace('.MP4', '').replace('.MP4.MP4', '').strip()
        
        # Intentar diferentes variaciones del nombre
        nombres_variantes = [
            nombre_base,
            video_name.upper(),
            video_name.replace('.MP4', '').replace('.mp4', '').upper(),
            video_name.split('.')[0].upper(),  # Sin extensión
            nombre_base.replace('_', '').replace('-', ''),  # Sin guiones
        ]
        
        # También buscar por coincidencia parcial (ej: GX010319 en GX010319.MP4)
        for nombre in nombres_variantes:
            if nombre in self.aforos_manuales:
                aforo = self.aforos_manuales[nombre]
                if aforo and aforo > 0:
                    return int(aforo)
        
        # Buscar coincidencia parcial
        for key, value in self.aforos_manuales.items():
            if nombre_base in key.upper() or key.upper() in nombre_base:
                if value and value > 0:
                    logger.debug(f"Aforo encontrado por coincidencia parcial: {key} -> {value}")
                    return int(value)
        
        return None
    
    def comparar_aforos(self, video_name: str, aforo_ia: int, 
                       aforo_manual: Optional[int] = None) -> Dict:
        """
        Compara aforo de IA con aforo manual
        
        Args:
            video_name: Nombre del video
            aforo_ia: Aforo detectado por IA
            aforo_manual: Aforo manual (si no se proporciona, se busca)
            
        Returns:
            Dict con resultados de la comparación
        """
        if aforo_manual is None:
            aforo_manual = self.obtener_aforo_manual(video_name)
        
        resultado = {
            'video': video_name,
            'aforo_ia': aforo_ia,
            'aforo_manual': aforo_manual,
            'tiene_referencia': aforo_manual is not None,
            'error_absoluto': None,
            'error_porcentual': None,
            'precision': None
        }
        
        if aforo_manual is None:
            logger.warning(f"No se encontró aforo manual para {video_name}")
            return resultado
        
        # Calcular métricas
        error_absoluto = abs(aforo_ia - aforo_manual)
        error_porcentual = (error_absoluto / aforo_manual * 100) if aforo_manual > 0 else 0
        precision = (1 - abs(aforo_ia - aforo_manual) / aforo_manual) * 100 if aforo_manual > 0 else 0
        
        resultado['error_absoluto'] = error_absoluto
        resultado['error_porcentual'] = error_porcentual
        resultado['precision'] = precision
        
        logger.info(
            f"{video_name}: IA={aforo_ia}, Manual={aforo_manual}, "
            f"Error={error_absoluto} ({error_porcentual:.2f}%), Precisión={precision:.2f}%"
        )
        
        return resultado
    
    def validar_multiples_videos(self, resultados_ia: List[Dict]) -> Dict:
        """
        Valida múltiples videos
        
        Args:
            resultados_ia: Lista de resultados de IA
                Cada resultado debe tener: 'video', 'aforo_total' o 'aforo_ia'
            
        Returns:
            Dict con resumen de validación
        """
        comparaciones = []
        total_videos = len(resultados_ia)
        videos_con_referencia = 0
        
        for resultado in resultados_ia:
            video_name = resultado.get('video', 'unknown')
            aforo_ia = resultado.get('aforo_total', resultado.get('aforo_ia', 0))
            
            comparacion = self.comparar_aforos(video_name, aforo_ia)
            comparaciones.append(comparacion)
            
            if comparacion['tiene_referencia']:
                videos_con_referencia += 1
        
        # Calcular estadísticas
        errores_porcentuales = [
            c['error_porcentual'] for c in comparaciones 
            if c['tiene_referencia'] and c['error_porcentual'] is not None
        ]
        
        precisiones = [
            c['precision'] for c in comparaciones 
            if c['tiene_referencia'] and c['precision'] is not None
        ]
        
        resumen = {
            'total_videos': total_videos,
            'videos_con_referencia': videos_con_referencia,
            'videos_sin_referencia': total_videos - videos_con_referencia,
            'error_porcentual_promedio': sum(errores_porcentuales) / len(errores_porcentuales) if errores_porcentuales else None,
            'precision_promedio': sum(precisiones) / len(precisiones) if precisiones else None,
            'comparaciones': comparaciones
        }
        
        return resumen
