#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Script Principal de Validación con Factor K
============================================

Ejecuta el modelo múltiples veces sobre videos de prueba,
verifica uso de GPU, compara con aforos manuales,
calcula Factor K y genera reportes completos.
"""

import argparse
import json
import sys
import logging
from pathlib import Path
from typing import Dict, List, Optional, Any
from datetime import datetime

if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')

# Configurar logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('validacion_factor_k.log', encoding='utf-8'),
        logging.StreamHandler(sys.stdout)
    ]
)

logger = logging.getLogger(__name__)

# Importar módulos del proyecto
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from core.model_validator import ModelValidator
from core.factor_k.factor_k_calibrator import FactorKCalibrator
from core.factor_k.aforo_validator import AforoValidator
from core.factor_k.report_generator import ReportGenerator
from core.factor_k.event_exporter import EventExporter

# Importar load_line_config de forma condicional
try:
    from gui.gates_configurator import load_line_config
except ImportError:
    # Si no está disponible (ejecutando desde script), usar función simple
    def load_line_config(video_path):
        """Carga configuración de gates si está disponible"""
        from pathlib import Path
        config_path = Path("datos_trabajo/config_lineas") / f"{Path(video_path).stem}_gates.json"
        if config_path.exists():
            import json
            with open(config_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                lines = []
                for line in data.get('lines', []):
                    if 'start' in line and 'end' in line:
                        lines.append((tuple(line['start']), tuple(line['end']), line.get('direction', 'sur')))
                return lines if lines else None
        return None


def cargar_configuracion() -> Dict:
    """Carga la configuración de validación"""
    config_path = PROJECT_ROOT / "data" / "validation" / "config_validacion.json"
    
    if not config_path.exists():
        logger.warning(f"No se encontró configuración en {config_path}, usando defaults")
        return {
            "ejecuciones_minimas": 5,
            "forzar_gpu": True,
            "detener_si_cpu": True,
            "videos_prueba": [],
            "modelo_path": "",
            "gates_config_path": None,
            "confidence_threshold": 0.68
        }
    
    with open(config_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def cargar_videos_prueba() -> List[Dict]:
    """Carga lista de videos de prueba"""
    indice_path = PROJECT_ROOT / "data" / "validation" / "videos_validacion.json"
    
    if not indice_path.exists():
        logger.error(f"No se encontró índice de videos en {indice_path}")
        return []
    
    with open(indice_path, 'r', encoding='utf-8') as f:
        indice = json.load(f)
    
    videos = []
    for video_info in indice.get('videos', []):
        videos.append({
            'video_path': video_info['ruta'],
            'nombre': video_info['nombre'],
            'lines_config': None  # Se cargará después si existe
        })
    
    return videos


def cargar_gates_config(video_path: str) -> Optional[List]:
    """Carga configuración de gates para un video"""
    try:
        return load_line_config(video_path)
    except Exception as e:
        logger.debug(f"No se encontró configuración de gates para {video_path}: {e}")
        return None


RESULTS_CONTEO_DIR = PROJECT_ROOT / "data" / "resultados_conteo"


def cargar_conteo_existente(stem: str) -> Optional[Dict[str, Any]]:
    """
    Carga el resultado de conteo más reciente para un video (por stem).
    Busca en data/resultados_conteo/{stem}_resultado_*.json.
    Retorna dict con total_vehiculos, fecha, etc. o None si no existe.
    """
    if not RESULTS_CONTEO_DIR.exists():
        return None
    archivos = list(RESULTS_CONTEO_DIR.glob(f"{stem}_resultado_*.json"))
    if not archivos:
        return None
    archivos.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    try:
        with open(archivos[0], "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def main():
    """Función principal de validación"""
    parser = argparse.ArgumentParser(description="Validación con Factor K")
    parser.add_argument(
        "--usar-conteos-existentes",
        action="store_true",
        help="Usar conteos ya guardados en data/resultados_conteo en lugar de ejecutar el modelo",
    )
    args = parser.parse_args()

    print("=" * 100)
    print("SISTEMA DE VALIDACIÓN CON FACTOR K")
    print("=" * 100)
    print()

    # Cargar configuración
    logger.info("Cargando configuración...")
    config = cargar_configuracion()

    usar_conteos_existentes = args.usar_conteos_existentes or config.get("usar_conteos_existentes", False)
    if usar_conteos_existentes:
        logger.info("Modo: usar conteos existentes (data/resultados_conteo)")

    ejecuciones_minimas = config.get("ejecuciones_minimas", 5)
    forzar_gpu = config.get("forzar_gpu", True)
    modelo_path = config.get("modelo_path", "")
    confidence_threshold = config.get("confidence_threshold", 0.68)
    
    # Configuración de Factor K
    factor_k_config = config.get("factor_k", {})
    umbral_minimo = factor_k_config.get("umbral_minimo", 30)
    k_min = factor_k_config.get("k_min", 0.7)
    k_max = factor_k_config.get("k_max", 1.5)
    intervalo_tiempo_segundos = factor_k_config.get("intervalo_tiempo_segundos", 900)
    
    if not usar_conteos_existentes and (not modelo_path or not Path(modelo_path).exists()):
        logger.error(f"Modelo no encontrado: {modelo_path}")
        print("Por favor, configure la ruta del modelo en data/validation/config_validacion.json")
        return 1
    if usar_conteos_existentes and not modelo_path:
        modelo_path = "(no requerido: usar-conteos-existentes)"

    # Cargar videos de prueba
    logger.info("Cargando videos de prueba...")
    videos = cargar_videos_prueba()
    
    if not videos:
        logger.error("No se encontraron videos de prueba")
        print("Ejecute primero: python scripts/consolidar_datos_validacion.py")
        return 1
    
    # Filtrar videos si hay configuración específica
    videos_prueba_config = config.get("videos_prueba", [])
    if videos_prueba_config:
        videos = [v for v in videos if v['nombre'] in videos_prueba_config or v['video_path'] in videos_prueba_config]
    
    if not videos:
        logger.error("No hay videos para validar después del filtrado")
        return 1
    
    logger.info(f"Videos a validar: {len(videos)}")
    
    # Cargar aforos manuales (usar el archivo simplificado que tiene los datos reales)
    aforos_path = PROJECT_ROOT / "data" / "validation" / "aforos_manuales_simples.json"
    if not aforos_path.exists():
        # Fallback al archivo de referencia
        aforos_path = PROJECT_ROOT / "data" / "validation" / "aforos_manuales_referencia.json"
    aforo_validator = AforoValidator(aforos_path if aforos_path.exists() else None)
    
    # Inicializar validadores
    model_validator = ModelValidator(
        ejecuciones_minimas=ejecuciones_minimas,
        forzar_gpu=forzar_gpu
    )
    factor_k_calibrator = FactorKCalibrator()
    event_exporter = EventExporter()
    
    # Crear directorio de resultados
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    resultados_dir = PROJECT_ROOT / "results" / "validation" / f"ejecucion_{timestamp}"
    resultados_dir.mkdir(parents=True, exist_ok=True)
    
    report_generator = ReportGenerator(resultados_dir)
    
    # Validar cada video
    logger.info("Iniciando validación de videos...")
    print()
    
    resultados_validacion = []
    resultados_factor_k = []
    
    for i, video_info in enumerate(videos, 1):
        video_path = video_info['video_path']
        video_name = Path(video_path).name
        
        print(f"[{i}/{len(videos)}] Validando: {video_name}")
        print("-" * 100)
        
        # Cargar gates si no están cargados
        if video_info['lines_config'] is None:
            video_info['lines_config'] = cargar_gates_config(video_path)
        
        try:
            stem = Path(video_path).stem
            resultado = None
            if usar_conteos_existentes:
                data = cargar_conteo_existente(stem)
                if data is not None:
                    total = data.get("total_vehiculos", 0)
                    logger.info(f"Usando conteo existente: {total} vehículos")
                    resultado = {
                        "video": video_name,
                        "video_path": str(video_path),
                        "model_path": modelo_path,
                        "ejecuciones": [],
                        "estadisticas": {
                            "total_ejecuciones": 1,
                            "ejecuciones_exitosas": 1,
                            "ejecuciones_fallidas": 0,
                            "aforo_promedio": total,
                            "aforo_mediana": total,
                            "aforo_min": total,
                            "aforo_max": total,
                            "aforo_std": 0,
                            "coeficiente_variacion": 0,
                            "tiempo_promedio_seg": None,
                            "tiempo_min_seg": None,
                            "tiempo_max_seg": None,
                        },
                        "gpu_summary": {},
                        "timestamp": datetime.now().isoformat(),
                        "conteo_desde_archivo": True,
                    }
            if resultado is None:
                # Validar video (ejecutar N veces)
                resultado = model_validator.validar_video(
                    video_path,
                    modelo_path,
                    video_info['lines_config'],
                    confidence_threshold
                )

            resultados_validacion.append(resultado)
            
            # Obtener aforo promedio
            aforo_promedio = resultado.get('estadisticas', {}).get('aforo_promedio', 0)
            
            # Comparar con aforo manual
            comparacion = aforo_validator.comparar_aforos(
                video_name,
                int(aforo_promedio) if aforo_promedio else 0
            )
            
            # Calcular Factor K si hay aforo manual
            if comparacion['tiene_referencia']:
                factor_k_result = {
                    'video': video_name,
                    'aforo_ia_crudo': int(aforo_promedio),
                    'aforo_manual_real': comparacion['aforo_manual']
                }
                
                # Obtener conteos promedio de entradas y salidas de todas las ejecuciones
                from collections import defaultdict
                from statistics import mean
                
                ejecuciones_exitosas = [e for e in resultado.get('ejecuciones', []) if 'line_entrance_counts' in e]
                entrance_counts_avg = {}
                exit_counts_avg = {}
                track_events_promedio = []
                
                if ejecuciones_exitosas:
                    # Recolectar todos los valores por dirección y clase
                    entrance_data = defaultdict(lambda: defaultdict(list))
                    exit_data = defaultdict(lambda: defaultdict(list))
                    
                    for ejecucion in ejecuciones_exitosas:
                        for direction, class_counts in ejecucion.get('line_entrance_counts', {}).items():
                            for class_id, count in class_counts.items():
                                entrance_data[direction][class_id].append(count)
                        
                        for direction, class_counts in ejecucion.get('line_exit_counts', {}).items():
                            for class_id, count in class_counts.items():
                                exit_data[direction][class_id].append(count)
                    
                    # Calcular promedio
                    entrance_counts_avg = {
                        direction: {
                            class_id: int(mean(counts)) if counts else 0
                            for class_id, counts in class_data.items()
                        }
                        for direction, class_data in entrance_data.items()
                    }
                    exit_counts_avg = {
                        direction: {
                            class_id: int(mean(counts)) if counts else 0
                            for class_id, counts in class_data.items()
                        }
                        for direction, class_data in exit_data.items()
                    }
                    
                    # Obtener eventos de la primera ejecución exitosa (para exportación)
                    if ejecuciones_exitosas and 'track_events' in ejecuciones_exitosas[0]:
                        track_events_promedio = ejecuciones_exitosas[0]['track_events']
                
                # Intentar calcular K por clase+dirección si hay datos suficientes
                factores_k_por_clase_dir = {}
                usar_k_por_clase_dir = False
                
                if entrance_counts_avg and exit_counts_avg:
                    # Preparar aforos manuales en formato dirección -> clase -> count
                    # Nota: Esto requiere que los aforos manuales estén estructurados por dirección/clase
                    # Por ahora, usamos el total manual y lo distribuimos proporcionalmente
                    aforos_manuales_por_dir = {}
                    total_auto = sum(
                        sum(counts.values()) for counts in entrance_counts_avg.values()
                    ) + sum(
                        sum(counts.values()) for counts in exit_counts_avg.values()
                    )
                    
                    if total_auto > 0:
                        # Distribuir aforo manual proporcionalmente
                        for direction in set(list(entrance_counts_avg.keys()) + list(exit_counts_avg.keys())):
                            total_dir_auto = (
                                sum(entrance_counts_avg.get(direction, {}).values()) +
                                sum(exit_counts_avg.get(direction, {}).values())
                            )
                            if total_dir_auto > 0:
                                proporcion = total_dir_auto / total_auto
                                aforo_manual_dir = int(comparacion['aforo_manual'] * proporcion)
                                
                                # Distribuir por clase proporcionalmente
                                aforos_manuales_por_dir[direction] = {}
                                for class_id in set(
                                    list(entrance_counts_avg.get(direction, {}).keys()) +
                                    list(exit_counts_avg.get(direction, {}).keys())
                                ):
                                    total_clase_auto = (
                                        entrance_counts_avg.get(direction, {}).get(class_id, 0) +
                                        exit_counts_avg.get(direction, {}).get(class_id, 0)
                                    )
                                    if total_clase_auto > 0:
                                        proporcion_clase = total_clase_auto / total_dir_auto
                                        aforos_manuales_por_dir[direction][class_id] = int(
                                            aforo_manual_dir * proporcion_clase
                                        )
                        
                        # Calcular K por clase+dirección
                        factores_k_por_clase_dir = factor_k_calibrator.calcular_factor_k_por_clase_direccion(
                            entrance_counts_avg,
                            exit_counts_avg,
                            aforos_manuales_por_dir,
                            umbral_minimo=umbral_minimo,
                            k_min=k_min,
                            k_max=k_max
                        )
                        
                        if factores_k_por_clase_dir:
                            usar_k_por_clase_dir = True
                            logger.info(f"Usando Factor K por clase+dirección ({len(factores_k_por_clase_dir)} combinaciones)")
                
                # Calcular K global como fallback o principal
                factor_k = factor_k_calibrator.calcular_factor_k(
                    factor_k_result['aforo_ia_crudo'],
                    factor_k_result['aforo_manual_real'],
                    umbral_minimo=umbral_minimo,
                    k_min=k_min,
                    k_max=k_max
                )
                
                if factor_k:
                    factor_k_result['factor_k'] = factor_k
                    factor_k_result['factor_k_por_clase_direccion'] = factores_k_por_clase_dir if usar_k_por_clase_dir else None
                    factor_k_result['usar_k_por_clase_dir'] = usar_k_por_clase_dir
                    
                    # Aplicar K según el método elegido
                    if usar_k_por_clase_dir and factores_k_por_clase_dir:
                        entrance_calibrado, exit_calibrado = factor_k_calibrator.aplicar_factor_k_por_clase_direccion(
                            entrance_counts_avg,
                            exit_counts_avg,
                            factores_k_por_clase_dir
                        )
                        # Calcular aforo total calibrado
                        aforo_calibrado = (
                            sum(sum(counts.values()) for counts in entrance_calibrado.values()) +
                            sum(sum(counts.values()) for counts in exit_calibrado.values())
                        )
                    else:
                        aforo_calibrado = factor_k_calibrator.aplicar_factor_k(
                            factor_k_result['aforo_ia_crudo'],
                            factor_k
                        )
                        # Calibrar movimientos proporcionalmente
                        entrance_calibrado, exit_calibrado = factor_k_calibrator.calibrar_movimientos(
                            entrance_counts_avg,
                            exit_counts_avg,
                            factor_k,
                            aforo_calibrado
                        )
                    
                    factor_k_result['aforo_calibrado'] = aforo_calibrado
                    
                    exacta, diferencia, porcentaje = factor_k_calibrator.validar_concordancia(
                        aforo_calibrado,
                        factor_k_result['aforo_manual_real']
                    )
                    factor_k_result['concordancia_exacta'] = exacta
                    factor_k_result['diferencia'] = diferencia
                    factor_k_result['porcentaje_diferencia'] = porcentaje
                    
                    factor_k_result['line_entrance_counts_crudo'] = entrance_counts_avg
                    factor_k_result['line_exit_counts_crudo'] = exit_counts_avg
                    factor_k_result['line_entrance_counts_calibrado'] = entrance_calibrado
                    factor_k_result['line_exit_counts_calibrado'] = exit_calibrado
                    
                    # Exportar eventos si están disponibles
                    if track_events_promedio:
                        video_stem = Path(video_path).stem
                        eventos_json_path = resultados_dir / f"{video_stem}_eventos.json"
                        eventos_csv_path = resultados_dir / f"{video_stem}_eventos.csv"
                        
                        # Obtener FPS del video (aproximado desde duración)
                        video_duration = resultado.get('ejecuciones', [{}])[0].get('video_duration', 0)
                        fps_estimado = 30.0  # Default, se puede mejorar obteniendo del video
                        if video_duration > 0 and track_events_promedio:
                            max_frame = max(e.get('frame', 0) for e in track_events_promedio)
                            if max_frame > 0:
                                fps_estimado = max_frame / video_duration
                        
                        event_exporter.exportar_eventos_json(
                            track_events_promedio,
                            str(video_path),
                            fps_estimado,
                            str(eventos_json_path)
                        )
                        event_exporter.exportar_eventos_csv(
                            track_events_promedio,
                            str(eventos_csv_path)
                        )
                        
                        # Generar tabla de resumen por intervalos
                        tabla_resumen = event_exporter.generar_tabla_resumen_intervalos(
                            track_events_promedio,
                            intervalo_segundos=intervalo_tiempo_segundos
                        )
                        if tabla_resumen:
                            tabla_csv_path = resultados_dir / f"{video_stem}_tabla_resumen.csv"
                            event_exporter.exportar_tabla_resumen_csv(
                                tabla_resumen,
                                str(tabla_csv_path)
                            )
                            factor_k_result['tabla_resumen_path'] = str(tabla_csv_path)
                        
                        factor_k_result['eventos_json_path'] = str(eventos_json_path)
                        factor_k_result['eventos_csv_path'] = str(eventos_csv_path)
                
                resultados_factor_k.append(factor_k_result)
            
            print(f"✅ Video {i} completado")
            print()
            
        except Exception as e:
            logger.error(f"Error validando {video_name}: {e}", exc_info=True)
            resultados_validacion.append({
                'video': video_name,
                'error': str(e),
                'timestamp': datetime.now().isoformat()
            })
            print(f"❌ Error en video {i}: {e}")
            print()
    
    # Generar reporte de Factor K
    logger.info("Generando reporte de Factor K...")
    factor_k_report = factor_k_calibrator.generar_reporte_factor_k(resultados_factor_k)
    
    # Generar reportes
    logger.info("Generando reportes...")
    
    # Cargar información del modelo si está disponible
    modelo_info = None
    try:
        modelos_dir = PROJECT_ROOT / "Modelos"
        modelo_name = Path(modelo_path).stem
        modelo_json = modelos_dir / f"{modelo_name}.json"
        if modelo_json.exists():
            with open(modelo_json, 'r', encoding='utf-8') as f:
                modelo_info = json.load(f)
    except Exception as e:
        logger.debug(f"No se pudo cargar información del modelo: {e}")
    
    # Reporte JSON completo
    reporte_completo = {
        'timestamp': datetime.now().isoformat(),
        'configuracion': config,
        'modelo_usado': {
            'modelo_path': modelo_path,
            'modelo_name': Path(modelo_path).stem,
            'modelo_info': modelo_info
        },
        'resultados_validacion': resultados_validacion,
        'reporte_factor_k': factor_k_report
    }
    report_generator.generar_reporte_json(reporte_completo, "reporte_completo")
    
    # Reporte CSV
    report_generator.generar_reporte_csv(resultados_validacion, "resultados_detallados")
    
    # Reporte HTML
    report_generator.generar_reporte_html(resultados_validacion, factor_k_report, "reporte_validez")
    
    # Resumen final
    print("=" * 100)
    print("RESUMEN DE VALIDACIÓN")
    print("=" * 100)
    print()
    print(f"Videos procesados: {len(resultados_validacion)}")
    print(f"Videos con Factor K: {len(resultados_factor_k)}")
    
    if factor_k_report.get('factor_k_promedio'):
        print(f"Factor K Promedio: {factor_k_report['factor_k_promedio']:.4f}")
        print(f"Concordancias Exactas: {factor_k_report['concordancias_exactas']}/{len(resultados_factor_k)}")
    
    print()
    print(f"Reportes guardados en: {resultados_dir}")
    print()
    print("=" * 100)
    print("✅ VALIDACIÓN COMPLETADA")
    print("=" * 100)
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
