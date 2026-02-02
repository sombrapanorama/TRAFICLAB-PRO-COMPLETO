#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Sistema de Benchmarking y Análisis de Rendimiento
==================================================

Mide el rendimiento actual del sistema y proyecta mejoras
con diferentes configuraciones de hardware (servidores).
"""

import sys
import json
import time
import platform
import psutil
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional
from statistics import mean, stdev
import logging

if sys.platform == 'win32':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except:
        pass

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False

from core.model_validator import ModelValidator
from core.gates_counter import process_video_with_gates
from core.factor_k.factor_k_calibrator import FactorKCalibrator

try:
    import pandas as pd
    PANDAS_AVAILABLE = True
except ImportError:
    PANDAS_AVAILABLE = False


class SystemBenchmark:
    """Sistema completo de benchmarking"""
    
    def __init__(self):
        self.results = {}
        self.benchmark_data = {}
    
    def detect_hardware(self) -> Dict:
        """Detecta especificaciones del hardware actual"""
        hardware = {
            'cpu': {},
            'gpu': {},
            'ram': {},
            'storage': {},
            'os': {},
            'python': {}
        }
        
        # CPU
        cpu_info = {
            'name': platform.processor(),
            'cores_physical': psutil.cpu_count(logical=False),
            'cores_logical': psutil.cpu_count(logical=True),
            'frequency_mhz': psutil.cpu_freq().current if psutil.cpu_freq() else None,
            'architecture': platform.machine()
        }
        hardware['cpu'] = cpu_info
        
        # RAM
        ram = psutil.virtual_memory()
        hardware['ram'] = {
            'total_gb': ram.total / (1024**3),
            'available_gb': ram.available / (1024**3),
            'used_gb': ram.used / (1024**3),
            'percent_used': ram.percent
        }
        
        # GPU
        if TORCH_AVAILABLE and torch.cuda.is_available():
            gpu_count = torch.cuda.device_count()
            gpus = []
            for i in range(gpu_count):
                props = torch.cuda.get_device_properties(i)
                gpus.append({
                    'index': i,
                    'name': torch.cuda.get_device_name(i),
                    'memory_total_gb': props.total_memory / (1024**3),
                    'compute_capability': f"{props.major}.{props.minor}",
                    'multiprocessor_count': props.multi_processor_count
                })
            hardware['gpu'] = {
                'available': True,
                'count': gpu_count,
                'devices': gpus,
                'cuda_version': torch.version.cuda if hasattr(torch.version, 'cuda') else None
            }
        else:
            hardware['gpu'] = {'available': False}
        
        # Storage
        disk = psutil.disk_usage('/')
        hardware['storage'] = {
            'total_gb': disk.total / (1024**3),
            'used_gb': disk.used / (1024**3),
            'free_gb': disk.free / (1024**3),
            'percent_used': (disk.used / disk.total) * 100
        }
        
        # OS
        hardware['os'] = {
            'system': platform.system(),
            'release': platform.release(),
            'version': platform.version(),
            'architecture': platform.architecture()[0]
        }
        
        # Python
        hardware['python'] = {
            'version': platform.python_version(),
            'implementation': platform.python_implementation()
        }
        
        return hardware
    
    def leer_aforo_excel(self, excel_path: Path) -> dict:
        """Lee el aforo del Excel"""
        if not PANDAS_AVAILABLE:
            return {'error': 'pandas no está instalado'}
        
        logger.info(f"Leyendo Excel: {excel_path.name}")
        
        try:
            excel_file = pd.ExcelFile(excel_path)
            logger.info(f"Hojas disponibles: {excel_file.sheet_names}")
            
            aforo_info = {
                'excel_path': str(excel_path),
                'hojas': excel_file.sheet_names,
                'aforo_total': None,
                'metodo': None
            }
            
            # Método 1: Buscar fila "TOTAL"
            for sheet_name in excel_file.sheet_names:
                df = pd.read_excel(excel_path, sheet_name=sheet_name)
                
                for idx, row in df.iterrows():
                    row_str = ' '.join([str(v) for v in row.values if pd.notna(v)]).upper()
                    if 'TOTAL' in row_str:
                        for val in row.values:
                            if pd.notna(val) and isinstance(val, (int, float)) and val > 0:
                                aforo_info['aforo_total'] = int(val)
                                aforo_info['hoja'] = sheet_name
                                aforo_info['fila'] = idx + 1
                                aforo_info['metodo'] = f"Fila TOTAL en hoja {sheet_name}"
                                logger.info(f"Aforo encontrado: {val} vehículos")
                                return aforo_info
            
            # Método 2: Celda F17:O15
            for sheet_name in excel_file.sheet_names[:3]:
                try:
                    df = pd.read_excel(excel_path, sheet_name=sheet_name, header=None)
                    if len(df) > 16 and len(df.columns) > 14:
                        valor = df.iloc[16, 14]
                        if pd.notna(valor) and isinstance(valor, (int, float)) and valor > 0:
                            aforo_info['aforo_total'] = int(valor)
                            aforo_info['hoja'] = sheet_name
                            aforo_info['metodo'] = f"Celda F17:O15"
                            logger.info(f"Aforo encontrado: {valor} vehículos")
                            return aforo_info
                except:
                    continue
            
            return aforo_info
            
        except Exception as e:
            logger.error(f"Error leyendo Excel: {e}")
            return {'error': str(e)}
    
    def benchmark_video_processing(self, video_path: str, model_path: str, 
                                   num_runs: int = 3) -> Dict:
        """Mide el rendimiento de procesamiento de video"""
        logger.info(f"Iniciando benchmark con {num_runs} ejecuciones...")
        
        video_path = Path(video_path)
        if not video_path.exists():
            raise FileNotFoundError(f"Video no encontrado: {video_path}")
        
        # Obtener información del video
        import cv2
        cap = cv2.VideoCapture(str(video_path))
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        duration = total_frames / fps if fps > 0 else 0
        cap.release()
        
        video_info = {
            'name': video_path.name,
            'path': str(video_path),
            'fps': fps,
            'total_frames': total_frames,
            'resolution': f"{width}x{height}",
            'duration_seconds': duration,
            'duration_minutes': duration / 60,
            'size_mb': video_path.stat().st_size / (1024**2)
        }
        
        # Ejecutar benchmark
        times = []
        aforos = []
        
        for run in range(1, num_runs + 1):
            logger.info(f"Ejecución {run}/{num_runs}...")
            logger.info(f"  Esto puede tardar varios minutos dependiendo de la duración del video...")
            
            start_time = time.time()
            try:
                object_counts, line_cross_counts, video_duration, line_entrance_counts, line_exit_counts, track_events = process_video_with_gates(
                    str(video_path),
                    model_path,
                    lines_config=None,
                    confidence_threshold=0.68
                )
                end_time = time.time()
                
                processing_time = end_time - start_time
                aforo_total = sum(object_counts.values())
                
                times.append(processing_time)
                aforos.append(aforo_total)
                track_events_list.append(track_events)  # Guardar eventos de esta ejecución
                
                logger.info(f"  ✅ Ejecución {run} completada: {processing_time:.2f}s, Aforo IA: {aforo_total}, Eventos: {len(track_events)}")
                
            except Exception as e:
                logger.error(f"Error en ejecución {run}: {e}", exc_info=True)
                continue
        
        if not times:
            raise RuntimeError("No se completaron ejecuciones exitosas")
        
        # Calcular métricas
        avg_time = mean(times)
        std_time = stdev(times) if len(times) > 1 else 0
        min_time = min(times)
        max_time = max(times)
        avg_aforo = mean(aforos)
        
        # Velocidad de procesamiento
        speed_ratio = duration / avg_time
        fps_processing = total_frames / avg_time
        
        # Usar eventos de la primera ejecución exitosa para el benchmark
        track_events_representativos = track_events_list[0] if track_events_list else []
        
        benchmark_results = {
            'video_info': video_info,
            'runs': num_runs,
            'times_seconds': times,
            'aforos': aforos,
            'track_events': track_events_representativos,  # Eventos de la primera ejecución
            'total_events': len(track_events_representativos),
            'statistics': {
                'avg_time_seconds': avg_time,
                'std_time_seconds': std_time,
                'min_time_seconds': min_time,
                'max_time_seconds': max_time,
                'speed_ratio': speed_ratio,
                'fps_processing': fps_processing,
                'frames_per_second': fps_processing,
                'seconds_per_minute_video': avg_time / (duration / 60) if duration > 0 else 0,
                'avg_aforo_ia': avg_aforo
            }
        }
        
        return benchmark_results
    
    def project_server_performance(self, current_benchmark: Dict, 
                                   server_configs: List[Dict]) -> List[Dict]:
        """Proyecta rendimiento en diferentes configuraciones de servidor"""
        current_stats = current_benchmark['statistics']
        current_hw = self.benchmark_data.get('hardware', {})
        
        projections = []
        
        for server in server_configs:
            improvement_factor = self._calculate_improvement_factor(
                current_hw, server
            )
            
            projected_time = current_stats['avg_time_seconds'] / improvement_factor
            projected_speed_ratio = current_stats['speed_ratio'] * improvement_factor
            projected_fps = current_stats['fps_processing'] * improvement_factor
            
            gpu_count = server.get('gpu_count', 1)
            videos_parallel = gpu_count
            
            num_videos = 10
            sequential_time = projected_time * num_videos
            parallel_time = projected_time * (num_videos / videos_parallel) if videos_parallel > 0 else sequential_time
            
            projection = {
                'server_name': server.get('name', 'Unknown'),
                'specifications': server,
                'improvement_factor': improvement_factor,
                'projected_performance': {
                    'time_per_video_seconds': projected_time,
                    'time_per_video_minutes': projected_time / 60,
                    'speed_ratio': projected_speed_ratio,
                    'fps_processing': projected_fps,
                    'videos_parallel': videos_parallel
                },
                'batch_processing': {
                    '10_videos_sequential_minutes': sequential_time / 60,
                    '10_videos_parallel_minutes': parallel_time / 60,
                    'time_saved_minutes': (sequential_time - parallel_time) / 60,
                    'efficiency_gain': (sequential_time / parallel_time) if parallel_time > 0 else 1
                }
            }
            
            projections.append(projection)
        
        return projections
    
    def _calculate_improvement_factor(self, current_hw: Dict, server_hw: Dict) -> float:
        """Calcula factor de mejora basado en hardware"""
        factor = 1.0
        
        current_gpu = current_hw.get('gpu', {})
        server_gpu = server_hw.get('gpu', {})
        
        if current_gpu.get('available') and server_gpu.get('available'):
            current_memory = current_gpu.get('devices', [{}])[0].get('memory_total_gb', 8)
            server_memory = server_gpu.get('memory_gb', 24)
            current_count = current_gpu.get('count', 1)
            server_count = server_gpu.get('count', 1)
            
            memory_factor = min(server_memory / current_memory, 3.0)
            count_factor = server_count / current_count
            
            gpu_factor = (memory_factor * 0.7 + count_factor * 0.3)
            factor *= gpu_factor
        
        current_cpu_cores = current_hw.get('cpu', {}).get('cores_logical', 4)
        server_cpu_cores = server_hw.get('cpu', {}).get('cores', 16)
        cpu_factor = min(server_cpu_cores / current_cpu_cores, 2.0)
        factor *= (1 + (cpu_factor - 1) * 0.1)
        
        current_ram = current_hw.get('ram', {}).get('total_gb', 16)
        server_ram = server_hw.get('ram', {}).get('total_gb', 64)
        ram_factor = min(server_ram / current_ram, 2.0)
        factor *= (1 + (ram_factor - 1) * 0.05)
        
        return factor
    
    def generate_server_configs(self) -> List[Dict]:
        """Genera configuraciones de servidores comunes"""
        configs = [
            {
                'name': 'Servidor Básico (1x RTX 4060 Ti)',
                'cpu': {'cores': 8, 'frequency_ghz': 3.5},
                'gpu': {'count': 1, 'memory_gb': 16, 'model': 'RTX 4060 Ti'},
                'ram': {'total_gb': 32},
                'price_estimate_usd': 1500
            },
            {
                'name': 'Servidor Intermedio (1x RTX 4080)',
                'cpu': {'cores': 12, 'frequency_ghz': 3.8},
                'gpu': {'count': 1, 'memory_gb': 16, 'model': 'RTX 4080'},
                'ram': {'total_gb': 64},
                'price_estimate_usd': 2500
            },
            {
                'name': 'Servidor Avanzado (2x RTX 4090)',
                'cpu': {'cores': 16, 'frequency_ghz': 4.0},
                'gpu': {'count': 2, 'memory_gb': 24, 'model': 'RTX 4090'},
                'ram': {'total_gb': 128},
                'price_estimate_usd': 6000
            },
            {
                'name': 'Servidor Profesional (4x A6000)',
                'cpu': {'cores': 32, 'frequency_ghz': 3.5},
                'gpu': {'count': 4, 'memory_gb': 48, 'model': 'NVIDIA A6000'},
                'ram': {'total_gb': 256},
                'price_estimate_usd': 20000
            },
            {
                'name': 'Servidor Enterprise (8x A100)',
                'cpu': {'cores': 64, 'frequency_ghz': 3.0},
                'gpu': {'count': 8, 'memory_gb': 80, 'model': 'NVIDIA A100'},
                'ram': {'total_gb': 512},
                'price_estimate_usd': 100000
            }
        ]
        
        return configs
    
    def run_complete_benchmark(self, video_path: str, model_path: str, excel_path: Optional[str] = None, save_partial: bool = True) -> Dict:
        """Ejecuta benchmark completo con calibración"""
        logger.info("=" * 80)
        logger.info("INICIANDO BENCHMARK COMPLETO CON CALIBRACIÓN")
        logger.info("=" * 80)
        
        # Crear directorio de resultados desde el inicio
        output_dir = PROJECT_ROOT / "results" / "benchmark"
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # 1. Detectar hardware
        logger.info("\n[1/5] Detectando hardware...")
        hardware = self.detect_hardware()
        self.benchmark_data['hardware'] = hardware
        
        # Guardar resultado parcial (hardware)
        if save_partial:
            partial_results = {
                'timestamp': datetime.now().isoformat(),
                'status': 'in_progress',
                'step': 'hardware_detection',
                'hardware_current': hardware
            }
            partial_path = output_dir / "benchmark_partial.json"
            with open(partial_path, 'w', encoding='utf-8') as f:
                json.dump(partial_results, f, indent=2, ensure_ascii=False)
            logger.info(f"Resultado parcial guardado: {partial_path}")
        
        # 2. Leer aforo del Excel si está disponible
        aforo_excel = None
        if excel_path and Path(excel_path).exists():
            logger.info("\n[2/5] Leyendo aforo del Excel...")
            aforo_excel = self.leer_aforo_excel(Path(excel_path))
            if aforo_excel.get('aforo_total'):
                logger.info(f"Aforo Excel: {aforo_excel['aforo_total']} vehículos")
        
        # 3. Benchmark de procesamiento
        logger.info("\n[3/5] Ejecutando benchmark de procesamiento...")
        logger.info("NOTA: Esta fase puede tardar varios minutos (procesa el video 3 veces)")
        benchmark = self.benchmark_video_processing(video_path, model_path, num_runs=3)
        self.benchmark_data['benchmark'] = benchmark
        
        # Guardar resultado parcial (después del benchmark)
        if save_partial:
            partial_results = {
                'timestamp': datetime.now().isoformat(),
                'status': 'in_progress',
                'step': 'benchmark_completed',
                'hardware_current': hardware,
                'benchmark_results': benchmark,
                'aforo_excel': aforo_excel
            }
            partial_path = output_dir / "benchmark_partial.json"
            with open(partial_path, 'w', encoding='utf-8') as f:
                json.dump(partial_results, f, indent=2, ensure_ascii=False)
            logger.info(f"Resultado parcial actualizado: {partial_path}")
        
        # 4. Calcular Factor K si hay aforo Excel
        factor_k_data = None
        if aforo_excel and aforo_excel.get('aforo_total'):
            logger.info("\n[4/5] Calculando Factor K...")
            calibrator = FactorKCalibrator()
            aforo_ia = benchmark['statistics']['avg_aforo_ia']
            aforo_manual = aforo_excel['aforo_total']
            
            factor_k = calibrator.calcular_factor_k(int(aforo_ia), aforo_manual)
            aforo_calibrado = calibrator.aplicar_factor_k(int(aforo_ia), factor_k)
            exacta, diferencia, porcentaje = calibrator.validar_concordancia(
                aforo_calibrado, aforo_manual
            )
            
            factor_k_data = {
                'aforo_ia_crudo': aforo_ia,
                'aforo_manual_excel': aforo_manual,
                'factor_k': factor_k,
                'aforo_calibrado': aforo_calibrado,
                'concordancia_exacta': exacta,
                'diferencia': diferencia,
                'porcentaje_diferencia': porcentaje,
                'excel_info': aforo_excel
            }
            
            logger.info(f"Factor K: {factor_k:.4f}")
            logger.info(f"Aforo Calibrado: {aforo_calibrado} vs Manual: {aforo_manual}")
        
        # 5. Generar configuraciones de servidor
        logger.info("\n[5/5] Generando proyecciones de servidores...")
        server_configs = self.generate_server_configs()
        projections = self.project_server_performance(benchmark, server_configs)
        self.benchmark_data['projections'] = projections
        
        # Compilar resultados
        results = {
            'timestamp': datetime.now().isoformat(),
            'status': 'completed',
            'hardware_current': hardware,
            'benchmark_results': benchmark,
            'calibration': factor_k_data,
            'server_projections': projections,
            'summary': self._generate_summary(hardware, benchmark, projections, factor_k_data)
        }
        
        return results
    
    def _generate_summary(self, hardware: Dict, benchmark: Dict, projections: List[Dict], 
                         calibration: Optional[Dict]) -> Dict:
        """Genera resumen ejecutivo"""
        current_time = benchmark['statistics']['avg_time_seconds']
        current_speed = benchmark['statistics']['speed_ratio']
        
        summary = {
            'current_performance': {
                'time_per_video_seconds': current_time,
                'time_per_video_minutes': current_time / 60,
                'speed_ratio': current_speed,
                'fps_processing': benchmark['statistics']['fps_processing'],
                'avg_aforo_ia': benchmark['statistics']['avg_aforo_ia']
            },
            'calibration': calibration,
            'best_projection': None,
            'recommendations': []
        }
        
        if calibration:
            summary['calibration_summary'] = {
                'factor_k': calibration['factor_k'],
                'aforo_ia': calibration['aforo_ia_crudo'],
                'aforo_manual': calibration['aforo_manual_excel'],
                'aforo_calibrado': calibration['aforo_calibrado'],
                'concordancia': 'Exacta' if calibration['concordancia_exacta'] else f"{calibration['porcentaje_diferencia']:.2f}% diferencia"
            }
        
        if projections:
            best = None
            best_value = 0
            
            for proj in projections:
                improvement = proj['improvement_factor']
                price = proj['specifications'].get('price_estimate_usd', 999999)
                value = improvement / (price / 1000)
                
                if value > best_value:
                    best_value = value
                    best = proj
            
            if best:
                summary['best_projection'] = {
                    'server_name': best['server_name'],
                    'improvement_factor': best['improvement_factor'],
                    'projected_time_minutes': best['projected_performance']['time_per_video_minutes'],
                    'price_estimate': best['specifications'].get('price_estimate_usd', 0)
                }
        
        return summary
    
    def save_results(self, results: Dict, output_path: Path):
        """Guarda resultados en JSON"""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Resultados guardados en: {output_path}")
    
    def generate_comparison_table(self, results: Dict) -> str:
        """Genera tabla comparativa"""
        benchmark = results['benchmark_results']
        projections = results['server_projections']
        calibration = results.get('calibration')
        
        current_time = benchmark['statistics']['avg_time_seconds'] / 60
        current_speed = benchmark['statistics']['speed_ratio']
        current_aforo = benchmark['statistics']['avg_aforo_ia']
        
        table = "\n" + "=" * 120 + "\n"
        table += "TABLA COMPARATIVA DE RENDIMIENTO Y CALIBRACIÓN\n"
        table += "=" * 120 + "\n\n"
        
        # Información de calibración
        if calibration:
            table += "CALIBRACIÓN:\n"
            table += f"  Aforo IA Crudo: {calibration['aforo_ia_crudo']:.0f} vehículos\n"
            table += f"  Aforo Manual (Excel): {calibration['aforo_manual_excel']} vehículos\n"
            table += f"  Factor K: {calibration['factor_k']:.4f}\n"
            table += f"  Aforo Calibrado: {calibration['aforo_calibrado']} vehículos\n"
            table += f"  Diferencia: {calibration['diferencia']} vehículos ({calibration['porcentaje_diferencia']:.2f}%)\n"
            table += f"  Concordancia: {'✅ EXACTA' if calibration['concordancia_exacta'] else '⚠️ DIFERENCIA'}\n\n"
        
        # Encabezados
        table += f"{'Configuración':<40} {'Tiempo/Video':<15} {'Velocidad':<12} {'Paralelo':<10} {'10 Videos':<15} {'Precio':<12}\n"
        table += "-" * 120 + "\n"
        
        # Sistema actual
        table += f"{'SISTEMA ACTUAL':<40} "
        table += f"{current_time:.2f} min{'':<8} "
        table += f"{current_speed:.2f}x{'':<8} "
        table += f"1{'':<9} "
        table += f"{current_time * 10:.1f} min{'':<6} "
        table += f"$0{'':<10}\n"
        table += f"{'  (Aforo IA: ' + str(int(current_aforo)) + ' veh)':<40}\n"
        table += "-" * 120 + "\n"
        
        # Proyecciones
        for proj in projections:
            name = proj['server_name'][:38]
            time_vid = proj['projected_performance']['time_per_video_minutes']
            speed = proj['projected_performance']['speed_ratio']
            parallel = proj['projected_performance']['videos_parallel']
            time_10 = proj['batch_processing']['10_videos_parallel_minutes']
            price = proj['specifications'].get('price_estimate_usd', 0)
            
            table += f"{name:<40} "
            table += f"{time_vid:.2f} min{'':<8} "
            table += f"{speed:.2f}x{'':<8} "
            table += f"{int(parallel):<10} "
            table += f"{time_10:.1f} min{'':<6} "
            table += f"${price:,}{'':<8}\n"
        
        table += "=" * 120 + "\n"
        
        return table


def main():
    """Función principal"""
    # Rutas por defecto
    video_path = Path(r"D:\TraficLabPro\version 1\GX010665.MP4")
    excel_path = Path(r"D:\TraficLabPro\version 1\YAHUARA MAÑANA TIPICO CL 5A GX010665.xlsx")
    model_path = Path(r"D:\TraficLabPro\models\best V1.pt")
    
    # Verificar archivos
    if not video_path.exists():
        logger.error(f"Video no encontrado: {video_path}")
        return 1
    
    if not model_path.exists():
        logger.error(f"Modelo no encontrado: {model_path}")
        return 1
    
    # Crear benchmark
    benchmark = SystemBenchmark()
    
    # Ejecutar benchmark completo
    excel_str = str(excel_path) if excel_path.exists() else None
    results = benchmark.run_complete_benchmark(
        str(video_path), 
        str(model_path),
        excel_path=excel_str
    )
    
    # Guardar resultados
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_path = PROJECT_ROOT / "results" / "benchmark" / f"benchmark_{timestamp}.json"
    benchmark.save_results(results, output_path)
    
    # Mostrar tabla comparativa
    table = benchmark.generate_comparison_table(results)
    print(table)
    
    # Mostrar resumen
    summary = results['summary']
    print("\n" + "=" * 120)
    print("RESUMEN EJECUTIVO")
    print("=" * 120)
    print(f"\nRendimiento Actual:")
    print(f"  - Tiempo por video: {summary['current_performance']['time_per_video_minutes']:.2f} minutos")
    print(f"  - Velocidad: {summary['current_performance']['speed_ratio']:.2f}x tiempo real")
    print(f"  - FPS procesamiento: {summary['current_performance']['fps_processing']:.1f} fps")
    print(f"  - Aforo IA promedio: {summary['current_performance']['avg_aforo_ia']:.0f} vehículos")
    
    if summary.get('calibration_summary'):
        cal = summary['calibration_summary']
        print(f"\nCalibración:")
        print(f"  - Factor K: {cal['factor_k']:.4f}")
        print(f"  - Aforo IA: {cal['aforo_ia']:.0f} → Aforo Calibrado: {cal['aforo_calibrado']}")
        print(f"  - Aforo Manual: {cal['aforo_manual']}")
        print(f"  - Concordancia: {cal['concordancia']}")
    
    if summary['best_projection']:
        best = summary['best_projection']
        print(f"\nMejor Proyección: {best['server_name']}")
        print(f"  - Mejora: {best['improvement_factor']:.1f}x")
        print(f"  - Tiempo proyectado: {best['projected_time_minutes']:.2f} minutos/video")
        print(f"  - Precio estimado: ${best['price_estimate']:,}")
    
    print(f"\n✅ Benchmark completado. Resultados guardados en: {output_path}")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
