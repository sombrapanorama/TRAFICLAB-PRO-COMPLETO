"""
Exportador de Eventos para Factor K
===================================

Exporta eventos IN/OUT en formatos estructurados (JSON, CSV) y genera
tablas de resumen por intervalos para comparación con aforos manuales.
"""

import json
import csv
import logging
from pathlib import Path
from typing import List, Dict, Optional
from collections import defaultdict
from datetime import datetime, timedelta

logger = logging.getLogger(__name__)


class EventExporter:
    """
    Exporta eventos de tracking en formatos estructurados
    """
    
    def exportar_eventos_json(self, eventos: List[Dict], video_path: str, 
                              fps: float, output_path: str) -> str:
        """
        Exporta eventos a formato JSON estructurado
        
        Args:
            eventos: Lista de eventos con estructura:
                {
                    'timestamp': float,
                    'frame': int,
                    'direccion': str,  # 'IN' o 'OUT'
                    'id_objeto': int,
                    'clase': int,
                    'x': int,
                    'y': int,
                    'line_direction': str o None
                }
            video_path: Ruta al video procesado
            fps: FPS del video
            output_path: Ruta donde guardar el JSON
            
        Returns:
            Ruta del archivo guardado
        """
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        json_data = {
            'video_path': str(video_path),
            'fps': fps,
            'total_events': len(eventos),
            'timestamp_exportacion': datetime.now().isoformat(),
            'events': eventos
        }
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(json_data, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Eventos exportados a JSON: {output_file} ({len(eventos)} eventos)")
        return str(output_file)
    
    def exportar_eventos_csv(self, eventos: List[Dict], output_path: str) -> str:
        """
        Exporta eventos a formato CSV compatible con Excel
        
        Args:
            eventos: Lista de eventos (mismo formato que exportar_eventos_json)
            output_path: Ruta donde guardar el CSV
            
        Returns:
            Ruta del archivo guardado
        """
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        if not eventos:
            logger.warning("No hay eventos para exportar a CSV")
            return str(output_file)
        
        # Columnas del CSV
        columnas = ['timestamp', 'frame', 'direccion', 'id_objeto', 'clase', 'x', 'y', 'line_direction']
        
        with open(output_file, 'w', newline='', encoding='utf-8-sig') as f:
            writer = csv.DictWriter(f, fieldnames=columnas)
            writer.writeheader()
            
            for evento in eventos:
                row = {
                    'timestamp': evento.get('timestamp', ''),
                    'frame': evento.get('frame', ''),
                    'direccion': evento.get('direccion', ''),
                    'id_objeto': evento.get('id_objeto', ''),
                    'clase': evento.get('clase', ''),
                    'x': evento.get('x', ''),
                    'y': evento.get('y', ''),
                    'line_direction': evento.get('line_direction', '') or ''
                }
                writer.writerow(row)
        
        logger.info(f"Eventos exportados a CSV: {output_file} ({len(eventos)} eventos)")
        return str(output_file)
    
    def generar_tabla_resumen_intervalos(self, eventos: List[Dict], 
                                        intervalo_segundos: int = 900,
                                        aforos_manuales: Optional[Dict] = None,
                                        model_classes: Optional[Dict[int, str]] = None) -> List[Dict]:
        """
        Genera tabla de resumen agrupando eventos por intervalos de tiempo
        
        Args:
            eventos: Lista de eventos (mismo formato que exportar_eventos_json)
            intervalo_segundos: Duración de cada intervalo en segundos (default: 900 = 15 min)
            aforos_manuales: Dict opcional con aforos manuales por intervalo/clase/dirección
                Formato: {
                    intervalo_inicio: {
                        clase: {
                            direccion: count
                        }
                    }
                }
            model_classes: Dict opcional con clases del modelo YOLO {class_id: class_name}
            
        Returns:
            Lista de diccionarios con estructura:
            {
                'intervalo_inicio': float,
                'intervalo_fin': float,
                'clase': int,
                'clase_nombre': str,  # Nombre de la clase del modelo
                'direccion': str,
                'auto_count': int,
                'manual_count': int o None,
                'K': float o None
            }
        """
        if not eventos:
            logger.warning("No hay eventos para generar tabla de resumen")
            return []
        
        # Encontrar rango de tiempo
        timestamps = [e['timestamp'] for e in eventos if 'timestamp' in e]
        if not timestamps:
            logger.warning("No hay timestamps en los eventos")
            return []
        
        tiempo_inicio = min(timestamps)
        tiempo_fin = max(timestamps)
        
        # Agrupar eventos por intervalo, clase y dirección
        eventos_por_intervalo = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
        
        for evento in eventos:
            timestamp = evento.get('timestamp', 0)
            clase = evento.get('clase', 0)
            direccion = evento.get('line_direction', 'sin_gates')
            
            # Determinar intervalo
            intervalo_idx = int((timestamp - tiempo_inicio) / intervalo_segundos)
            intervalo_inicio = tiempo_inicio + (intervalo_idx * intervalo_segundos)
            intervalo_fin = intervalo_inicio + intervalo_segundos
            
            # Contar eventos automáticos
            eventos_por_intervalo[intervalo_inicio][clase][direccion] += 1
        
        # Generar tabla de resumen
        tabla = []
        
        for intervalo_inicio in sorted(eventos_por_intervalo.keys()):
            intervalo_fin = intervalo_inicio + intervalo_segundos
            
            for clase in sorted(eventos_por_intervalo[intervalo_inicio].keys()):
                for direccion in sorted(eventos_por_intervalo[intervalo_inicio][clase].keys()):
                    auto_count = eventos_por_intervalo[intervalo_inicio][clase][direccion]
                    
                    # Obtener aforo manual si está disponible
                    manual_count = None
                    if aforos_manuales:
                        intervalo_key = intervalo_inicio
                        if intervalo_key in aforos_manuales:
                            if clase in aforos_manuales[intervalo_key]:
                                if direccion in aforos_manuales[intervalo_key][clase]:
                                    manual_count = aforos_manuales[intervalo_key][clase][direccion]
                    
                    # Calcular K si hay aforo manual
                    factor_k = None
                    if manual_count is not None and auto_count > 0:
                        factor_k = manual_count / auto_count
                    
                    # Obtener nombre de la clase del modelo
                    clase_nombre = model_classes.get(clase, f"clase_{clase}") if model_classes else f"clase_{clase}"
                    
                    tabla.append({
                        'intervalo_inicio': intervalo_inicio,
                        'intervalo_fin': intervalo_fin,
                        'clase': clase,
                        'clase_nombre': clase_nombre,
                        'direccion': direccion,
                        'auto_count': auto_count,
                        'manual_count': manual_count,
                        'K': factor_k
                    })
        
        logger.info(
            f"Tabla de resumen generada: {len(tabla)} filas "
            f"(intervalos de {intervalo_segundos}s, desde {tiempo_inicio:.1f}s hasta {tiempo_fin:.1f}s)"
        )
        
        return tabla
    
    def exportar_tabla_resumen_csv(self, tabla_resumen: List[Dict], output_path: str) -> str:
        """
        Exporta tabla de resumen a CSV
        
        Args:
            tabla_resumen: Lista de diccionarios generada por generar_tabla_resumen_intervalos
            output_path: Ruta donde guardar el CSV
            
        Returns:
            Ruta del archivo guardado
        """
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        if not tabla_resumen:
            logger.warning("No hay datos en la tabla de resumen para exportar")
            return str(output_file)
        
        # Incluir nombre de clase si está disponible
        columnas = ['intervalo_inicio', 'intervalo_fin', 'clase', 'clase_nombre', 'direccion', 
                   'auto_count', 'manual_count', 'K']
        
        with open(output_file, 'w', newline='', encoding='utf-8-sig') as f:
            writer = csv.DictWriter(f, fieldnames=columnas)
            writer.writeheader()
            
            for fila in tabla_resumen:
                row = {
                    'intervalo_inicio': fila.get('intervalo_inicio', ''),
                    'intervalo_fin': fila.get('intervalo_fin', ''),
                    'clase': fila.get('clase', ''),
                    'clase_nombre': fila.get('clase_nombre', f"clase_{fila.get('clase', '')}"),
                    'direccion': fila.get('direccion', ''),
                    'auto_count': fila.get('auto_count', ''),
                    'manual_count': fila.get('manual_count', '') or '',
                    'K': f"{fila.get('K', ''):.4f}" if fila.get('K') is not None else ''
                }
                writer.writerow(row)
        
        logger.info(f"Tabla de resumen exportada a CSV: {output_file} ({len(tabla_resumen)} filas)")
        return str(output_file)
