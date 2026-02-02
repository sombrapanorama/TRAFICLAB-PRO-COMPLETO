"""
Generador de Reportes
=====================

Genera reportes HTML, JSON y CSV con los resultados de validación
y cálculo de Factor K.
"""

import logging
import json
import csv
from pathlib import Path
from typing import Dict, List
from datetime import datetime
from jinja2 import Template

logger = logging.getLogger(__name__)


class ReportGenerator:
    """
    Genera reportes de validación y Factor K
    """
    
    def __init__(self, output_dir: Path):
        """
        Inicializa el generador de reportes
        
        Args:
            output_dir: Directorio donde guardar los reportes
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def generar_reporte_json(self, resultados: Dict, nombre: str = "reporte_validacion") -> Path:
        """
        Genera reporte en formato JSON
        
        Args:
            resultados: Dict con resultados de validación
            nombre: Nombre del archivo (sin extensión)
            
        Returns:
            Ruta al archivo generado
        """
        archivo = self.output_dir / f"{nombre}.json"
        
        with open(archivo, 'w', encoding='utf-8') as f:
            json.dump(resultados, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Reporte JSON guardado: {archivo}")
        return archivo
    
    # Fieldnames fijos para CSV: cubren filas normales y filas de error
    CSV_FIELDNAMES = [
        'video', 'error', 'ejecuciones_exitosas', 'aforo_promedio', 'aforo_std',
        'coeficiente_variacion', 'tiempo_promedio_seg', 'gpu_used'
    ]

    def generar_reporte_csv(self, resultados: List[Dict], nombre: str = "resultados_detallados") -> Path:
        """
        Genera reporte en formato CSV
        
        Args:
            resultados: Lista de resultados de validación
            nombre: Nombre del archivo (sin extensión)
            
        Returns:
            Ruta al archivo generado
        """
        archivo = self.output_dir / f"{nombre}.csv"
        
        if not resultados:
            logger.warning("No hay resultados para generar CSV")
            return archivo
        
        fieldnames = self.CSV_FIELDNAMES
        filas = []
        for resultado in resultados:
            if 'error' in resultado:
                filas.append({
                    'video': resultado.get('video', 'unknown'),
                    'error': resultado.get('error', ''),
                    'ejecuciones_exitosas': 0,
                    'aforo_promedio': '',
                    'aforo_std': '',
                    'coeficiente_variacion': '',
                    'tiempo_promedio_seg': '',
                    'gpu_used': ''
                })
                continue
            
            estadisticas = resultado.get('estadisticas', {})
            filas.append({
                'video': resultado.get('video', 'unknown'),
                'error': '',
                'ejecuciones_exitosas': estadisticas.get('ejecuciones_exitosas', 0),
                'aforo_promedio': estadisticas.get('aforo_promedio', 0),
                'aforo_std': estadisticas.get('aforo_std', 0),
                'coeficiente_variacion': estadisticas.get('coeficiente_variacion', 0),
                'tiempo_promedio_seg': estadisticas.get('tiempo_promedio_seg', 0) or '',
                'gpu_used': resultado.get('gpu_summary', {}).get('gpu_used', False)
            })
        
        if filas:
            with open(archivo, 'w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
                writer.writeheader()
                writer.writerows(filas)
            
            logger.info(f"Reporte CSV guardado: {archivo}")
        
        return archivo
    
    def generar_reporte_html(self, resultados: List[Dict], factor_k_report: Dict,
                            nombre: str = "reporte_validez") -> Path:
        """
        Genera reporte HTML visual
        
        Args:
            resultados: Lista de resultados de validación
            factor_k_report: Reporte de Factor K
            nombre: Nombre del archivo (sin extensión)
            
        Returns:
            Ruta al archivo generado
        """
        archivo = self.output_dir / f"{nombre}.html"
        
        template_html = """
<!DOCTYPE html>
<html lang="es">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Reporte de Validación - Factor K</title>
    <style>
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            margin: 0;
            padding: 20px;
            background-color: #f5f5f5;
        }
        .container {
            max-width: 1200px;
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
        .success { color: #27ae60; font-weight: bold; }
        .warning { color: #f39c12; font-weight: bold; }
        .error { color: #e74c3c; font-weight: bold; }
        .gpu-ok { color: #27ae60; }
        .gpu-fail { color: #e74c3c; }
    </style>
</head>
<body>
    <div class="container">
        <h1>📊 Reporte de Validación - Factor K</h1>
        <p><strong>Fecha:</strong> {{ fecha }}</p>
        
        <h2>📈 Resumen General</h2>
        <div class="summary">
            <div class="summary-card">
                <h3>Total Videos</h3>
                <div class="value">{{ total_videos }}</div>
            </div>
            <div class="summary-card">
                <h3>Factor K Promedio</h3>
                <div class="value">{{ factor_k_promedio }}</div>
            </div>
            <div class="summary-card">
                <h3>Concordancias Exactas</h3>
                <div class="value">{{ concordancias_exactas }}</div>
            </div>
            <div class="summary-card">
                <h3>Precisión Promedio</h3>
                <div class="value">{{ precision_promedio }}%</div>
            </div>
        </div>
        
        <h2>🎯 Factor K por Video</h2>
        <table>
            <thead>
                <tr>
                    <th>Video</th>
                    <th>Aforo IA</th>
                    <th>Aforo Manual</th>
                    <th>Factor K</th>
                    <th>Aforo Calibrado</th>
                    <th>Diferencia</th>
                    <th>Estado</th>
                </tr>
            </thead>
            <tbody>
                {% for video in videos %}
                <tr>
                    <td>{{ video.video }}</td>
                    <td>{{ video.aforo_ia_crudo }}</td>
                    <td>{{ video.aforo_manual_real }}</td>
                    <td>{{ "%.4f"|format(video.factor_k) if video.factor_k else "N/A" }}</td>
                    <td>{{ video.aforo_calibrado or "N/A" }}</td>
                    <td>{{ video.diferencia or 0 }}</td>
                    <td>
                        {% if video.concordancia_exacta %}
                            <span class="success">✅ Exacta</span>
                        {% elif video.porcentaje_diferencia and video.porcentaje_diferencia <= 1 %}
                            <span class="warning">⚠️ Tolerancia</span>
                        {% else %}
                            <span class="error">❌ Diferencia</span>
                        {% endif %}
                    </td>
                </tr>
                {% endfor %}
            </tbody>
        </table>
        
        <h2>🖥️ Estado de GPU</h2>
        <table>
            <thead>
                <tr>
                    <th>Video</th>
                    <th>GPU Usada</th>
                    <th>Memoria Promedio (MB)</th>
                    <th>Estado</th>
                </tr>
            </thead>
            <tbody>
                {% for resultado in resultados_validacion %}
                {% set gpu = resultado.gpu_summary|default({}) %}
                <tr>
                    <td>{{ resultado.video }}</td>
                    <td>
                        {% if gpu.gpu_used|default(false) %}
                            <span class="gpu-ok">✅ Sí</span>
                        {% else %}
                            <span class="gpu-fail">❌ No</span>
                        {% endif %}
                    </td>
                    <td>{{ "%.2f"|format(gpu.avg_memory_mb) if gpu.avg_memory_mb else "N/A" }}</td>
                    <td>
                        {% if gpu.gpu_used|default(false) %}
                            <span class="success">Correcto</span>
                        {% else %}
                            <span class="error">Error</span>
                        {% endif %}
                    </td>
                </tr>
                {% endfor %}
            </tbody>
        </table>
    </div>
</body>
</html>
        """
        
        # Preparar datos para template
        fecha = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        total_videos = len(resultados)
        factor_k_promedio = f"{factor_k_report.get('factor_k_promedio', 0):.4f}" if factor_k_report.get('factor_k_promedio') else "N/A"
        concordancias_exactas = factor_k_report.get('concordancias_exactas', 0)
        precision_promedio = f"{factor_k_report.get('precision_promedio', 0):.2f}" if factor_k_report.get('precision_promedio') else "0.00"
        
        videos = factor_k_report.get('videos', [])
        resultados_validacion = resultados
        
        template = Template(template_html)
        html_content = template.render(
            fecha=fecha,
            total_videos=total_videos,
            factor_k_promedio=factor_k_promedio,
            concordancias_exactas=concordancias_exactas,
            precision_promedio=precision_promedio,
            videos=videos,
            resultados_validacion=resultados_validacion
        )
        
        with open(archivo, 'w', encoding='utf-8') as f:
            f.write(html_content)
        
        logger.info(f"Reporte HTML guardado: {archivo}")
        return archivo
