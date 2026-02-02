#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Script de Consolidación de Historial del Factor K
==================================================

Consolida todas las ejecuciones de validación del Factor K,
vincula con información de modelos y genera análisis de rendimiento.
"""

import json
import sys
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from datetime import datetime
from collections import defaultdict
from statistics import mean, stdev, median

if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')

# Configurar logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('consolidacion_factor_k.log', encoding='utf-8'),
        logging.StreamHandler(sys.stdout)
    ]
)

logger = logging.getLogger(__name__)

# Importar módulos del proyecto
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from core.factor_k.factor_k_calibrator import FactorKCalibrator

try:
    from jinja2 import Template
    JINJA2_AVAILABLE = True
except ImportError:
    JINJA2_AVAILABLE = False
    logger.warning("Jinja2 no disponible, reporte HTML no se generará")


def cargar_modelos() -> Dict[str, Dict]:
    """Carga información de todos los modelos disponibles"""
    modelos_dir = PROJECT_ROOT / "Modelos"
    modelos = {}
    
    if not modelos_dir.exists():
        logger.warning(f"Directorio de modelos no encontrado: {modelos_dir}")
        return modelos
    
    for archivo in modelos_dir.glob("*.json"):
        try:
            with open(archivo, 'r', encoding='utf-8') as f:
                modelo_info = json.load(f)
                modelo_name = modelo_info.get('model_name', archivo.stem)
                modelos[modelo_name] = modelo_info
                logger.debug(f"Modelo cargado: {modelo_name}")
        except Exception as e:
            logger.warning(f"Error cargando modelo {archivo}: {e}")
    
    logger.info(f"Cargados {len(modelos)} modelos")
    return modelos


def encontrar_ejecuciones_validacion() -> List[Path]:
    """Encuentra todas las ejecuciones de validación"""
    results_dir = PROJECT_ROOT / "results" / "validation"
    
    if not results_dir.exists():
        logger.warning(f"Directorio de resultados no encontrado: {results_dir}")
        return []
    
    ejecuciones = []
    for ejecucion_dir in results_dir.iterdir():
        if ejecucion_dir.is_dir() and ejecucion_dir.name.startswith("ejecucion_"):
            reporte_path = ejecucion_dir / "reporte_completo.json"
            if reporte_path.exists():
                ejecuciones.append(reporte_path)
    
    # Ordenar por fecha (más reciente primero)
    ejecuciones.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    
    logger.info(f"Encontradas {len(ejecuciones)} ejecuciones de validación")
    return ejecuciones


def cargar_ejecucion(reporte_path: Path) -> Optional[Dict]:
    """Carga una ejecución de validación"""
    try:
        with open(reporte_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        logger.error(f"Error cargando ejecución {reporte_path}: {e}")
        return None


def extraer_info_modelo(configuracion: Dict) -> Dict:
    """Extrae información del modelo de la configuración"""
    modelo_path = configuracion.get('modelo_path', '')
    modelo_name = Path(modelo_path).stem if modelo_path else 'desconocido'
    
    return {
        'modelo_path': modelo_path,
        'modelo_name': modelo_name,
        'confidence_threshold': configuracion.get('confidence_threshold', 0.68),
        'ejecuciones_minimas': configuracion.get('ejecuciones_minimas', 5)
    }


def consolidar_ejecuciones(ejecuciones_paths: List[Path], modelos: Dict[str, Dict]) -> Dict:
    """Consolida todas las ejecuciones"""
    consolidado = {
        'total_ejecuciones': 0,
        'ejecuciones_procesadas': 0,
        'ejecuciones_fallidas': 0,
        'ejecuciones': [],
        'videos_unicos': set(),
        'modelos_usados': set(),
        'fechas': []
    }
    
    for ejecucion_path in ejecuciones_paths:
        ejecucion_data = cargar_ejecucion(ejecucion_path)
        if not ejecucion_data:
            consolidado['ejecuciones_fallidas'] += 1
            continue
        
        consolidado['total_ejecuciones'] += 1
        
        # Extraer información básica
        timestamp = ejecucion_data.get('timestamp', '')
        configuracion = ejecucion_data.get('configuracion', {})
        resultados_validacion = ejecucion_data.get('resultados_validacion', [])
        reporte_factor_k = ejecucion_data.get('reporte_factor_k', {})
        
        # Información del modelo
        info_modelo = extraer_info_modelo(configuracion)
        modelo_name = info_modelo['modelo_name']
        
        # Vincular con información del modelo si está disponible
        if modelo_name in modelos:
            info_modelo['modelo_metadata'] = modelos[modelo_name]
        
        # Procesar resultados
        videos_procesados = []
        for resultado in resultados_validacion:
            video_name = resultado.get('video', 'unknown')
            consolidado['videos_unicos'].add(video_name)
            
            # Buscar Factor K para este video
            factor_k_info = None
            if 'videos' in reporte_factor_k:
                for video_fk in reporte_factor_k['videos']:
                    if video_fk.get('video') == video_name:
                        factor_k_info = video_fk
                        break
            
            videos_procesados.append({
                'video': video_name,
                'estadisticas': resultado.get('estadisticas', {}),
                'factor_k': factor_k_info,
                'gpu_summary': resultado.get('gpu_summary', {})
            })
        
        ejecucion_consolidada = {
            'ejecucion_id': ejecucion_path.parent.name,
            'timestamp': timestamp,
            'fecha': datetime.fromisoformat(timestamp.replace('Z', '+00:00')).strftime('%Y-%m-%d %H:%M:%S') if timestamp else '',
            'modelo': info_modelo,
            'videos_procesados': len(videos_procesados),
            'videos': videos_procesados,
            'reporte_factor_k': reporte_factor_k,
            'factor_k_promedio': reporte_factor_k.get('factor_k_promedio'),
            'factor_k_std': reporte_factor_k.get('factor_k_std'),
            'videos_con_factor_k': reporte_factor_k.get('videos_con_factor_k', 0),
            'concordancias_exactas': reporte_factor_k.get('concordancias_exactas', 0)
        }
        
        consolidado['ejecuciones'].append(ejecucion_consolidada)
        consolidado['modelos_usados'].add(modelo_name)
        if timestamp:
            consolidado['fechas'].append(timestamp)
        consolidado['ejecuciones_procesadas'] += 1
    
    consolidado['videos_unicos'] = list(consolidado['videos_unicos'])
    consolidado['modelos_usados'] = list(consolidado['modelos_usados'])
    
    return consolidado


def analizar_rendimiento_modelo(consolidado: Dict) -> Dict:
    """Analiza el rendimiento del modelo basado en el historial"""
    calibrator = FactorKCalibrator()
    
    # Recolectar todos los factores K
    todos_factores_k = []
    factores_k_por_modelo = defaultdict(list)
    factores_k_por_video = defaultdict(list)
    
    for ejecucion in consolidado['ejecuciones']:
        reporte_fk = ejecucion.get('reporte_factor_k', {})
        modelo_name = ejecucion['modelo']['modelo_name']
        
        if 'videos' in reporte_fk:
            for video_fk in reporte_fk['videos']:
                factor_k = video_fk.get('factor_k')
                if factor_k:
                    todos_factores_k.append(factor_k)
                    factores_k_por_modelo[modelo_name].append(factor_k)
                    
                    video_name = video_fk.get('video', 'unknown')
                    factores_k_por_video[video_name].append(factor_k)
    
    # Análisis general
    analisis_general = {}
    if todos_factores_k:
        analisis_general = {
            'total_muestras': len(todos_factores_k),
            'factor_k_promedio': mean(todos_factores_k),
            'factor_k_mediana': median(todos_factores_k),
            'factor_k_std': stdev(todos_factores_k) if len(todos_factores_k) > 1 else 0,
            'factor_k_min': min(todos_factores_k),
            'factor_k_max': max(todos_factores_k),
            'rango': max(todos_factores_k) - min(todos_factores_k),
            'desviacion_de_uno': abs(mean(todos_factores_k) - 1.0),
            'porcentaje_desviacion': abs(mean(todos_factores_k) - 1.0) * 100
        }
        
        # Calcular calidad
        desviacion = analisis_general['desviacion_de_uno']
        if desviacion < 0.05:
            analisis_general['calidad'] = "Excelente"
        elif desviacion < 0.10:
            analisis_general['calidad'] = "Muy Buena"
        elif desviacion < 0.20:
            analisis_general['calidad'] = "Buena"
        elif desviacion < 0.50:
            analisis_general['calidad'] = "Aceptable"
        else:
            analisis_general['calidad'] = "Requiere Atención"
        
        # Tendencia
        factor_k_prom = analisis_general['factor_k_promedio']
        if factor_k_prom > 1.0:
            analisis_general['tendencia'] = "Subestima"
            analisis_general['descripcion_tendencia'] = f"El modelo detecta {((factor_k_prom - 1.0) * 100):.1f}% menos vehículos"
        elif factor_k_prom < 1.0:
            analisis_general['tendencia'] = "Sobreestima"
            analisis_general['descripcion_tendencia'] = f"El modelo detecta {((1.0 - factor_k_prom) * 100):.1f}% más vehículos"
        else:
            analisis_general['tendencia'] = "Perfecto"
            analisis_general['descripcion_tendencia'] = "El modelo detecta exactamente la misma cantidad"
    
    # Análisis por modelo
    analisis_por_modelo = {}
    for modelo_name, factores_k in factores_k_por_modelo.items():
        if factores_k:
            analisis_por_modelo[modelo_name] = {
                'muestras': len(factores_k),
                'factor_k_promedio': mean(factores_k),
                'factor_k_std': stdev(factores_k) if len(factores_k) > 1 else 0,
                'factor_k_min': min(factores_k),
                'factor_k_max': max(factores_k),
                'desviacion_de_uno': abs(mean(factores_k) - 1.0)
            }
    
    # Análisis por video (videos problemáticos)
    analisis_por_video = {}
    videos_problematicos = []
    for video_name, factores_k in factores_k_por_video.items():
        if len(factores_k) >= 2:  # Solo videos con múltiples mediciones
            fk_prom = mean(factores_k)
            fk_std = stdev(factores_k) if len(factores_k) > 1 else 0
            desviacion = abs(fk_prom - 1.0)
            
            analisis_por_video[video_name] = {
                'muestras': len(factores_k),
                'factor_k_promedio': fk_prom,
                'factor_k_std': fk_std,
                'desviacion_de_uno': desviacion
            }
            
            # Identificar videos problemáticos (desviación > 20%)
            if desviacion > 0.20:
                videos_problematicos.append({
                    'video': video_name,
                    'factor_k_promedio': fk_prom,
                    'desviacion': desviacion * 100
                })
    
    return {
        'analisis_general': analisis_general,
        'analisis_por_modelo': analisis_por_modelo,
        'analisis_por_video': analisis_por_video,
        'videos_problematicos': sorted(videos_problematicos, key=lambda x: x['desviacion'], reverse=True)
    }


def generar_reporte_consolidado(consolidado: Dict, analisis: Dict, output_path: Path):
    """Genera reporte consolidado en JSON"""
    reporte = {
        'fecha_generacion': datetime.now().isoformat(),
        'resumen': {
            'total_ejecuciones': consolidado['total_ejecuciones'],
            'ejecuciones_procesadas': consolidado['ejecuciones_procesadas'],
            'videos_unicos': len(consolidado['videos_unicos']),
            'modelos_usados': len(consolidado['modelos_usados']),
            'periodo': {
                'primera_ejecucion': min(consolidado['fechas']) if consolidado['fechas'] else None,
                'ultima_ejecucion': max(consolidado['fechas']) if consolidado['fechas'] else None
            }
        },
        'analisis_rendimiento': analisis,
        'ejecuciones': consolidado['ejecuciones'],
        'modelos': list(consolidado['modelos_usados']),
        'videos': consolidado['videos_unicos']
    }
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(reporte, f, indent=2, ensure_ascii=False)
    
    logger.info(f"Reporte consolidado guardado: {output_path}")


def generar_reporte_html(consolidado: Dict, analisis: Dict, output_path: Path):
    """Genera reporte HTML visual del historial consolidado"""
    if not JINJA2_AVAILABLE:
        logger.warning("Jinja2 no disponible, omitiendo reporte HTML")
        return
    
    template_html = """
<!DOCTYPE html>
<html lang="es">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Historial Consolidado - Factor K</title>
    <style>
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            margin: 0;
            padding: 20px;
            background-color: #f5f5f5;
        }
        .container {
            max-width: 1400px;
            margin: 0 auto;
            background: white;
            padding: 30px;
            border-radius: 8px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }
        h1 {
            color: #2c3e50;
            border-bottom: 3px solid #3498db;
            padding-bottom: 10px;
        }
        h2 {
            color: #34495e;
            margin-top: 30px;
        }
        .summary {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 15px;
            margin: 20px 0;
        }
        .summary-card {
            background: #ecf0f1;
            padding: 15px;
            border-radius: 5px;
            border-left: 4px solid #3498db;
        }
        .summary-card h3 {
            margin: 0 0 10px 0;
            color: #2c3e50;
            font-size: 14px;
        }
        .summary-card .value {
            font-size: 24px;
            font-weight: bold;
            color: #27ae60;
        }
        table {
            width: 100%;
            border-collapse: collapse;
            margin: 20px 0;
        }
        th, td {
            padding: 12px;
            text-align: left;
            border-bottom: 1px solid #ddd;
        }
        th {
            background-color: #3498db;
            color: white;
        }
        tr:hover {
            background-color: #f5f5f5;
        }
        .excelente { color: #27ae60; font-weight: bold; }
        .buena { color: #3498db; font-weight: bold; }
        .aceptable { color: #f39c12; font-weight: bold; }
        .problema { color: #e74c3c; font-weight: bold; }
    </style>
</head>
<body>
    <div class="container">
        <h1>📊 Historial Consolidado - Factor K</h1>
        <p><strong>Fecha de generación:</strong> {{ fecha_generacion }}</p>
        
        <h2>📈 Resumen General</h2>
        <div class="summary">
            <div class="summary-card">
                <h3>Total Ejecuciones</h3>
                <div class="value">{{ total_ejecuciones }}</div>
            </div>
            <div class="summary-card">
                <h3>Videos Únicos</h3>
                <div class="value">{{ videos_unicos }}</div>
            </div>
            <div class="summary-card">
                <h3>Modelos Analizados</h3>
                <div class="value">{{ modelos_usados }}</div>
            </div>
            {% if factor_k_promedio %}
            <div class="summary-card">
                <h3>Factor K Promedio</h3>
                <div class="value">{{ factor_k_promedio }}</div>
            </div>
            {% endif %}
        </div>
        
        {% if analisis_general %}
        <h2>🎯 Análisis General</h2>
        <table>
            <tr>
                <th>Métrica</th>
                <th>Valor</th>
            </tr>
            <tr>
                <td>Factor K Promedio</td>
                <td><strong>{{ analisis_general.factor_k_promedio }}</strong></td>
            </tr>
            <tr>
                <td>Desviación Estándar</td>
                <td>{{ analisis_general.factor_k_std }}</td>
            </tr>
            <tr>
                <td>Rango</td>
                <td>{{ analisis_general.factor_k_min }} - {{ analisis_general.factor_k_max }}</td>
            </tr>
            <tr>
                <td>Desviación de 1.0</td>
                <td>{{ analisis_general.porcentaje_desviacion }}%</td>
            </tr>
            <tr>
                <td>Calidad</td>
                <td><span class="{{ calidad_class }}">{{ analisis_general.calidad }}</span></td>
            </tr>
            <tr>
                <td>Tendencia</td>
                <td><strong>{{ analisis_general.tendencia }}</strong> - {{ analisis_general.descripcion_tendencia }}</td>
            </tr>
        </table>
        {% endif %}
        
        {% if analisis_por_modelo %}
        <h2>🤖 Análisis por Modelo</h2>
        <table>
            <thead>
                <tr>
                    <th>Modelo</th>
                    <th>Muestras</th>
                    <th>Factor K Promedio</th>
                    <th>Desviación Estándar</th>
                    <th>Rango</th>
                    <th>Desviación de 1.0</th>
                </tr>
            </thead>
            <tbody>
                {% for modelo_name, datos in analisis_por_modelo.items() %}
                <tr>
                    <td><strong>{{ modelo_name }}</strong></td>
                    <td>{{ datos.muestras }}</td>
                    <td>{{ "%.4f"|format(datos.factor_k_promedio) }}</td>
                    <td>{{ "%.4f"|format(datos.factor_k_std) }}</td>
                    <td>{{ "%.4f"|format(datos.factor_k_min) }} - {{ "%.4f"|format(datos.factor_k_max) }}</td>
                    <td>{{ "%.2f"|format(datos.desviacion_de_uno * 100) }}%</td>
                </tr>
                {% endfor %}
            </tbody>
        </table>
        {% endif %}
        
        {% if videos_problematicos %}
        <h2>⚠️ Videos Problemáticos (Desviación > 20%)</h2>
        <table>
            <thead>
                <tr>
                    <th>Video</th>
                    <th>Factor K Promedio</th>
                    <th>Desviación</th>
                </tr>
            </thead>
            <tbody>
                {% for video in videos_problematicos %}
                <tr>
                    <td>{{ video.video }}</td>
                    <td>{{ "%.4f"|format(video.factor_k_promedio) }}</td>
                    <td><span class="problema">{{ "%.2f"|format(video.desviacion) }}%</span></td>
                </tr>
                {% endfor %}
            </tbody>
        </table>
        {% endif %}
        
        <h2>📅 Últimas Ejecuciones</h2>
        <table>
            <thead>
                <tr>
                    <th>Fecha</th>
                    <th>Modelo</th>
                    <th>Videos</th>
                    <th>Factor K Promedio</th>
                    <th>Concordancias</th>
                </tr>
            </thead>
            <tbody>
                {% for ejecucion in ultimas_ejecuciones %}
                <tr>
                    <td>{{ ejecucion.fecha }}</td>
                    <td>{{ ejecucion.modelo.modelo_name }}</td>
                    <td>{{ ejecucion.videos_procesados }}</td>
                    <td>{{ "%.4f"|format(ejecucion.factor_k_promedio) if ejecucion.factor_k_promedio else "N/A" }}</td>
                    <td>{{ ejecucion.concordancias_exactas }}</td>
                </tr>
                {% endfor %}
            </tbody>
        </table>
    </div>
</body>
</html>
    """
    
    # Preparar datos
    fecha_generacion = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    total_ejecuciones = consolidado['ejecuciones_procesadas']
    videos_unicos = len(consolidado['videos_unicos'])
    modelos_usados = len(consolidado['modelos_usados'])
    
    analisis_general = analisis.get('analisis_general', {})
    factor_k_promedio = f"{analisis_general.get('factor_k_promedio', 0):.4f}" if analisis_general.get('factor_k_promedio') else None
    
    # Determinar clase CSS para calidad
    calidad_class = "excelente"
    if analisis_general.get('calidad') == "Muy Buena":
        calidad_class = "buena"
    elif analisis_general.get('calidad') in ["Buena", "Aceptable"]:
        calidad_class = "aceptable"
    elif analisis_general.get('calidad') == "Requiere Atención":
        calidad_class = "problema"
    
    analisis_por_modelo = analisis.get('analisis_por_modelo', {})
    videos_problematicos = analisis.get('videos_problematicos', [])
    ultimas_ejecuciones = consolidado['ejecuciones'][:20]  # Últimas 20
    
    template = Template(template_html)
    html_content = template.render(
        fecha_generacion=fecha_generacion,
        total_ejecuciones=total_ejecuciones,
        videos_unicos=videos_unicos,
        modelos_usados=modelos_usados,
        factor_k_promedio=factor_k_promedio,
        analisis_general=analisis_general,
        calidad_class=calidad_class,
        analisis_por_modelo=analisis_por_modelo,
        videos_problematicos=videos_problematicos,
        ultimas_ejecuciones=ultimas_ejecuciones
    )
    
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(html_content)
    
    logger.info(f"Reporte HTML guardado: {output_path}")


def generar_reporte_texto(consolidado: Dict, analisis: Dict, output_path: Path):
    """Genera reporte en texto legible"""
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write("=" * 100 + "\n")
        f.write("REPORTE CONSOLIDADO - HISTORIAL FACTOR K\n")
        f.write("=" * 100 + "\n\n")
        
        f.write("RESUMEN GENERAL\n")
        f.write("-" * 100 + "\n")
        f.write(f"Total ejecuciones encontradas: {consolidado['total_ejecuciones']}\n")
        f.write(f"Ejecuciones procesadas: {consolidado['ejecuciones_procesadas']}\n")
        f.write(f"Videos únicos procesados: {len(consolidado['videos_unicos'])}\n")
        f.write(f"Modelos usados: {len(consolidado['modelos_usados'])}\n")
        if consolidado['fechas']:
            f.write(f"Primera ejecución: {min(consolidado['fechas'])}\n")
            f.write(f"Última ejecución: {max(consolidado['fechas'])}\n")
        f.write("\n")
        
        # Análisis general
        if analisis.get('analisis_general'):
            ag = analisis['analisis_general']
            f.write("ANÁLISIS GENERAL DEL FACTOR K\n")
            f.write("-" * 100 + "\n")
            f.write(f"Total muestras: {ag['total_muestras']}\n")
            f.write(f"Factor K Promedio: {ag['factor_k_promedio']:.4f}\n")
            f.write(f"Factor K Mediana: {ag['factor_k_mediana']:.4f}\n")
            f.write(f"Desviación Estándar: {ag['factor_k_std']:.4f}\n")
            f.write(f"Rango: {ag['factor_k_min']:.4f} - {ag['factor_k_max']:.4f}\n")
            f.write(f"Desviación respecto a 1.0: {ag['porcentaje_desviacion']:.2f}%\n")
            f.write(f"Calidad: {ag['calidad']}\n")
            f.write(f"Tendencia: {ag['tendencia']} - {ag['descripcion_tendencia']}\n")
            f.write("\n")
        
        # Análisis por modelo
        if analisis.get('analisis_por_modelo'):
            f.write("ANÁLISIS POR MODELO\n")
            f.write("-" * 100 + "\n")
            for modelo_name, datos in analisis['analisis_por_modelo'].items():
                f.write(f"\nModelo: {modelo_name}\n")
                f.write(f"  Muestras: {datos['muestras']}\n")
                f.write(f"  Factor K Promedio: {datos['factor_k_promedio']:.4f}\n")
                f.write(f"  Desviación Estándar: {datos['factor_k_std']:.4f}\n")
                f.write(f"  Rango: {datos['factor_k_min']:.4f} - {datos['factor_k_max']:.4f}\n")
                f.write(f"  Desviación de 1.0: {datos['desviacion_de_uno']*100:.2f}%\n")
            f.write("\n")
        
        # Videos problemáticos
        if analisis.get('videos_problematicos'):
            f.write("VIDEOS PROBLEMÁTICOS (Desviación > 20%)\n")
            f.write("-" * 100 + "\n")
            for video in analisis['videos_problematicos']:
                f.write(f"  {video['video']}: Factor K = {video['factor_k_promedio']:.4f} "
                       f"(Desviación: {video['desviacion']:.2f}%)\n")
            f.write("\n")
        
        # Últimas ejecuciones
        f.write("ÚLTIMAS 10 EJECUCIONES\n")
        f.write("-" * 100 + "\n")
        for ejecucion in consolidado['ejecuciones'][:10]:
            f.write(f"\nEjecución: {ejecucion['ejecucion_id']}\n")
            f.write(f"  Fecha: {ejecucion['fecha']}\n")
            f.write(f"  Modelo: {ejecucion['modelo']['modelo_name']}\n")
            f.write(f"  Videos procesados: {ejecucion['videos_procesados']}\n")
            if ejecucion.get('factor_k_promedio'):
                f.write(f"  Factor K Promedio: {ejecucion['factor_k_promedio']:.4f}\n")
            f.write(f"  Concordancias exactas: {ejecucion.get('concordancias_exactas', 0)}\n")
    
    logger.info(f"Reporte texto guardado: {output_path}")


def main():
    """Función principal"""
    print("=" * 100)
    print("CONSOLIDACIÓN DE HISTORIAL - FACTOR K")
    print("=" * 100)
    print()
    
    logger.info("Iniciando consolidación de historial...")
    
    # Cargar modelos
    logger.info("Cargando información de modelos...")
    modelos = cargar_modelos()
    
    # Encontrar ejecuciones
    logger.info("Buscando ejecuciones de validación...")
    ejecuciones_paths = encontrar_ejecuciones_validacion()
    
    if not ejecuciones_paths:
        logger.error("No se encontraron ejecuciones de validación")
        print("No se encontraron ejecuciones en results/validation/")
        print("Ejecute primero: python scripts/validar_modelo_factor_k.py")
        return 1
    
    # Consolidar
    logger.info("Consolidando ejecuciones...")
    consolidado = consolidar_ejecuciones(ejecuciones_paths, modelos)
    
    # Analizar rendimiento
    logger.info("Analizando rendimiento del modelo...")
    analisis = analizar_rendimiento_modelo(consolidado)
    
    # Crear directorio de salida
    output_dir = PROJECT_ROOT / "results" / "historial_consolidado"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Generar reportes
    logger.info("Generando reportes...")
    generar_reporte_consolidado(
        consolidado,
        analisis,
        output_dir / f"historial_factor_k_{timestamp}.json"
    )
    
    generar_reporte_texto(
        consolidado,
        analisis,
        output_dir / f"historial_factor_k_{timestamp}.txt"
    )
    
    generar_reporte_html(
        consolidado,
        analisis,
        output_dir / f"historial_factor_k_{timestamp}.html"
    )
    
    # Mostrar resumen
    print()
    print("=" * 100)
    print("RESUMEN DE CONSOLIDACIÓN")
    print("=" * 100)
    print()
    print(f"Ejecuciones procesadas: {consolidado['ejecuciones_procesadas']}")
    print(f"Videos únicos: {len(consolidado['videos_unicos'])}")
    print(f"Modelos analizados: {len(consolidado['modelos_usados'])}")
    
    if analisis.get('analisis_general'):
        ag = analisis['analisis_general']
        print()
        print("ANÁLISIS GENERAL:")
        print(f"  Factor K Promedio: {ag['factor_k_promedio']:.4f}")
        print(f"  Calidad: {ag['calidad']}")
        print(f"  Tendencia: {ag['tendencia']} - {ag['descripcion_tendencia']}")
        print(f"  Desviación: {ag['porcentaje_desviacion']:.2f}%")
    
    if analisis.get('analisis_por_modelo'):
        print()
        print("ANÁLISIS POR MODELO:")
        for modelo_name, datos in analisis['analisis_por_modelo'].items():
            print(f"  {modelo_name}: Factor K = {datos['factor_k_promedio']:.4f} "
                  f"(±{datos['factor_k_std']:.4f}, n={datos['muestras']})")
    
    if analisis.get('videos_problematicos'):
        print()
        print(f"VIDEOS PROBLEMÁTICOS: {len(analisis['videos_problematicos'])}")
        for video in analisis['videos_problematicos'][:5]:  # Mostrar solo los 5 primeros
            print(f"  {video['video']}: {video['desviacion']:.2f}% de desviación")
    
    print()
    print(f"Reportes guardados en: {output_dir}")
    print()
    print("=" * 100)
    print("✅ CONSOLIDACIÓN COMPLETADA")
    print("=" * 100)
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
