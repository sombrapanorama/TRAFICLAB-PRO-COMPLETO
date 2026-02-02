"""
Interfaz de Benchmark con Progreso
Permite ejecutar benchmarks con control de progreso y porcentaje
"""

import sys
import json
import time
from pathlib import Path
from typing import Dict, Optional
from statistics import mean, stdev
import logging
from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QPushButton, 
                             QLabel, QFileDialog, QMessageBox, QGroupBox, 
                             QProgressBar, QTextEdit, QSpinBox, QFormLayout, QComboBox)
from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtGui import QFont

from utils.config_manager import get_config_manager
from core.model_manager import ModelManager
from core.gates_counter import GatesCounter
from gui.styles import get_button_style, PANEL_STYLE

# Importar SystemBenchmark desde scripts
# No modificar sys.path globalmente, confiar en la configuración de main_window.py
try:
    from scripts.benchmark_system import SystemBenchmark
except ImportError:
    # Si falla, intentar con path relativo solo dentro de este módulo
    project_root = Path(__file__).parent.parent
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    from scripts.benchmark_system import SystemBenchmark

logger = logging.getLogger(__name__)


class BenchmarkWorker(QThread):
    """Worker thread para ejecutar benchmark con progreso"""
    
    # Señales de progreso
    progress_updated = pyqtSignal(int, str)  # (porcentaje, mensaje)
    phase_changed = pyqtSignal(str, int)  # (fase, total_fases)
    run_progress = pyqtSignal(int, int)  # (run_actual, total_runs)
    video_progress = pyqtSignal(int, int, str)  # (frames_procesados, total_frames, status)
    finished = pyqtSignal(dict)  # Resultados completos
    error_occurred = pyqtSignal(str)
    
    def __init__(self, video_path: str, model_path: str, excel_path: Optional[str] = None, num_runs: int = 3):
        super().__init__()
        self.video_path = video_path
        self.model_path = model_path
        self.excel_path = excel_path
        self.num_runs = num_runs
        self.should_stop = False
        self.current_counter = None
    
    def stop(self):
        """Detiene el benchmark"""
        self.should_stop = True
        if self.current_counter:
            self.current_counter.stop()
    
    def run(self):
        """Ejecuta el benchmark completo"""
        try:
            benchmark = SystemBenchmark()
            
            # Fase 1: Detectar hardware (5%)
            self.phase_changed.emit("Detectando hardware...", 1)
            self.progress_updated.emit(5, "Detectando hardware...")
            hardware = benchmark.detect_hardware()
            benchmark.benchmark_data['hardware'] = hardware
            
            if self.should_stop:
                return
            
            # Fase 2: Leer Excel (10%)
            aforo_excel = None
            if self.excel_path and Path(self.excel_path).exists():
                self.phase_changed.emit("Leyendo Excel...", 2)
                self.progress_updated.emit(10, "Leyendo aforo del Excel...")
                aforo_excel = benchmark.leer_aforo_excel(Path(self.excel_path))
                if aforo_excel.get('aforo_total'):
                    logger.info(f"Aforo Excel: {aforo_excel['aforo_total']} vehículos")
            else:
                # Si no hay Excel, avanzar directamente
                self.progress_updated.emit(10, "Excel no proporcionado, continuando...")
            
            if self.should_stop:
                return
            
            # Fase 3: Benchmark de procesamiento (15% - 85%)
            self.phase_changed.emit("Ejecutando benchmark...", 3)
            self.progress_updated.emit(15, "Iniciando procesamiento de video...")
            
            # Obtener información del video
            import cv2
            cap = cv2.VideoCapture(str(self.video_path))
            if not cap.isOpened():
                raise Exception(f"No se pudo abrir el video: {self.video_path}")
            
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            duration = total_frames / fps if fps > 0 else 0
            cap.release()
            
            video_info = {
                'name': Path(self.video_path).name,
                'path': str(self.video_path),
                'fps': fps,
                'total_frames': total_frames,
                'resolution': f"{width}x{height}",
                'duration_seconds': duration,
                'duration_minutes': duration / 60,
                'size_mb': Path(self.video_path).stat().st_size / (1024**2)
            }
            
            times = []
            aforos = []
            
            # Cada run representa ~23% del progreso (70% / 3 runs)
            progress_per_run = 70.0 / self.num_runs
            
            for run in range(1, self.num_runs + 1):
                if self.should_stop:
                    return
                
                self.run_progress.emit(run, self.num_runs)
                progress_base = 15 + (run - 1) * progress_per_run
                self.progress_updated.emit(
                    int(progress_base), 
                    f"Ejecución {run}/{self.num_runs}..."
                )
                
                start_time = time.time()
                
                # Log de inicio de ejecución con información detallada
                logger.info("=" * 80)
                logger.info(f"[BENCHMARK] Iniciando ejecución {run}/{self.num_runs}")
                logger.info(f"[BENCHMARK] Video: {Path(self.video_path).name}")
                logger.info(f"[BENCHMARK] Total frames: {total_frames:,}, Duración: {duration/60:.2f} minutos")
                logger.info(f"[BENCHMARK] Resolución: {width}x{height}, FPS: {fps:.2f}")
                logger.info(f"[BENCHMARK] Optimizaciones: imgsz=640, half=True (FP16), skip=2 frames (sin gates)")
                logger.info(f"[BENCHMARK] Estimado: ~{total_frames/2/30/60:.1f} minutos a 15 FPS procesamiento efectivo")
                logger.info("=" * 80)
                
                # Usar GatesCounter directamente para obtener progreso
                # Optimizaciones agresivas para velocidad:
                # - imgsz=640: Resolución mínima para mantener calidad pero máxima velocidad
                # - half=True: FP16 en GPU (2x más rápido)
                counter = GatesCounter(
                    str(self.video_path),
                    self.model_path,
                    lines_config=None,
                    confidence_threshold=0.68,
                    imgsz=640,   # Optimización AGRESIVA: 640 es más rápido que 1280 (4x menos píxeles)
                    half=True    # Optimización: FP16 para GPU (2x más rápido)
                )
                self.current_counter = counter
                
                # Variables para capturar resultados
                result_counts = {}
                result_line_counts = {}
                result_duration = 0.0
                error_msg = None
                
                # Variables para monitoreo de rendimiento
                frame_times = []
                start_run_time = time.time()
                last_progress_time = start_run_time
                last_processed = 0
                
                def on_progress(processed, total, status):
                    """Callback para progreso dentro de esta ejecución con monitoreo"""
                    nonlocal last_progress_time, frame_times, last_processed
                    
                    if total > 0 and not self.should_stop:
                        current_time = time.time()
                        
                        if processed > 0 and processed > last_processed:
                            # Calcular tiempo desde último progreso (cada 10 frames)
                            frames_processed = processed - last_processed
                            time_elapsed = current_time - last_progress_time
                            
                            if frames_processed > 0:
                                # Tiempo promedio por frame en este intervalo
                                avg_frame_time_interval = time_elapsed / frames_processed
                                frame_times.append(avg_frame_time_interval)
                                
                                # Mantener solo últimos 50 mediciones
                                if len(frame_times) > 50:
                                    frame_times.pop(0)
                                
                                # Calcular FPS de procesamiento promedio
                                if frame_times:
                                    avg_frame_time = sum(frame_times) / len(frame_times)
                                    fps_processing = 1.0 / avg_frame_time if avg_frame_time > 0 else 0
                                    
                                    # Tiempo estimado restante
                                    remaining_frames = total - processed
                                    eta_seconds = remaining_frames * avg_frame_time if avg_frame_time > 0 else 0
                                    eta_minutes = eta_seconds / 60
                                    
                                    # Tiempo transcurrido
                                    elapsed_seconds = current_time - start_run_time
                                    elapsed_minutes = elapsed_seconds / 60
                                    
                                    status_msg = f"{status} | Frame {processed}/{total} | FPS: {fps_processing:.1f} | T: {elapsed_minutes:.1f} min | ETA: {eta_minutes:.1f} min"
                                else:
                                    status_msg = f"{status} ({processed}/{total} frames)"
                            else:
                                status_msg = f"{status} ({processed}/{total} frames)"
                            
                            last_progress_time = current_time
                            last_processed = processed
                        else:
                            status_msg = f"{status} ({processed}/{total} frames)"
                        
                        # Progreso dentro de esta ejecución
                        run_progress_pct = (processed / total) * progress_per_run
                        total_progress = progress_base + run_progress_pct
                        self.progress_updated.emit(
                            int(total_progress),
                            f"Ejecución {run}/{self.num_runs}: {status_msg}"
                        )
                        self.video_progress.emit(processed, total, status)
                
                def on_finished(obj_counts, line_counts, duration):
                    nonlocal result_counts, result_line_counts, result_duration
                    result_counts = obj_counts
                    result_line_counts = line_counts
                    result_duration = duration
                
                def on_error(msg):
                    nonlocal error_msg
                    error_msg = msg
                
                counter.progress_updated.connect(on_progress)
                counter.counting_finished.connect(on_finished)
                counter.error_occurred.connect(on_error)
                
                counter.start()
                counter.wait()
                
                if error_msg:
                    raise Exception(error_msg)
                
                if self.should_stop:
                    return
                
                end_time = time.time()
                processing_time = end_time - start_time
                aforo_total = sum(result_counts.values())
                
                # Calcular métricas de rendimiento
                fps_processing = total_frames / processing_time if processing_time > 0 else 0
                speed_ratio = duration / processing_time if processing_time > 0 else 0
                avg_frame_time = processing_time / total_frames if total_frames > 0 else 0
                
                times.append(processing_time)
                aforos.append(aforo_total)
                
                # Log detallado
                logger.info(f"[BENCHMARK] Ejecución {run}/{self.num_runs} completada:")
                logger.info(f"  ⏱️  Tiempo: {processing_time:.2f}s ({processing_time/60:.2f} minutos)")
                logger.info(f"  🚗 Aforo: {aforo_total} vehículos")
                logger.info(f"  ⚡ FPS procesamiento: {fps_processing:.2f}")
                logger.info(f"  🎬 Velocidad: {speed_ratio:.2f}x tiempo real")
                logger.info(f"  📊 Tiempo por frame: {avg_frame_time*1000:.2f}ms")
                
                self.progress_updated.emit(
                    int(progress_base + progress_per_run),
                    f"Ejecución {run}/{self.num_runs} completada: {processing_time/60:.2f} min, Aforo: {aforo_total}, FPS: {fps_processing:.1f}"
                )
            
            if not times:
                raise RuntimeError("No se completaron ejecuciones exitosas")
            
            # Calcular métricas
            avg_time = mean(times)
            std_time = stdev(times) if len(times) > 1 else 0
            min_time = min(times)
            max_time = max(times)
            avg_aforo = mean(aforos)
            speed_ratio = duration / avg_time
            fps_processing = total_frames / avg_time
            
            benchmark_results = {
                'video_info': video_info,
                'runs': self.num_runs,
                'times_seconds': times,
                'aforos': aforos,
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
            benchmark.benchmark_data['benchmark'] = benchmark_results
            
            if self.should_stop:
                return
            
            # Fase 4: Calcular Factor K (85% - 90%)
            factor_k_data = None
            if aforo_excel and aforo_excel.get('aforo_total'):
                self.phase_changed.emit("Calculando Factor K...", 4)
                self.progress_updated.emit(85, "Calculando Factor K...")
                
                from core.factor_k.factor_k_calibrator import FactorKCalibrator
                calibrator = FactorKCalibrator()
                aforo_ia = avg_aforo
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
            else:
                # Si no hay Excel, avanzar directamente
                self.progress_updated.emit(85, "Factor K no calculado (sin Excel)")
            
            if self.should_stop:
                return
            
            # Fase 5: Generar proyecciones (90% - 100%)
            self.phase_changed.emit("Generando proyecciones...", 5)
            self.progress_updated.emit(90, "Generando proyecciones de servidores...")
            
            server_configs = benchmark.generate_server_configs()
            projections = benchmark.project_server_performance(benchmark_results, server_configs)
            benchmark.benchmark_data['projections'] = projections
            
            # Compilar resultados finales
            from datetime import datetime
            results = {
                'timestamp': datetime.now().isoformat(),
                'hardware_current': hardware,
                'benchmark_results': benchmark_results,
                'calibration': factor_k_data,
                'server_projections': projections,
                'summary': benchmark._generate_summary(hardware, benchmark_results, projections, factor_k_data)
            }
            
            self.progress_updated.emit(100, "✅ Benchmark completado")
            self.finished.emit(results)
            
        except Exception as e:
            logger.error(f"Error en benchmark: {e}", exc_info=True)
            self.error_occurred.emit(f"Error: {str(e)}")


class BenchmarkUI(QWidget):
    """Interfaz de Benchmark con control de progreso"""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.config = get_config_manager()
        self.model_manager = ModelManager()
        self.benchmark_worker = None
        self.current_results = None
        self.video_path = None
        self.excel_path = None
        
        self.setup_ui()
        self.load_models()
    
    def setup_ui(self):
        """Configura la interfaz"""
        layout = QVBoxLayout()
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(12)
        
        # Título con estilo idéntico a counting_ui.py
        title = QLabel("⚡ Benchmark de Rendimiento")
        title.setStyleSheet("""
            font-size: 20px;
            font-weight: 700;
            color: #212529;
            padding: 12px;
            background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                stop:0 #4a90e2, stop:1 #357abd);
            border-radius: 8px;
            color: white;
        """)
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(title)
        
        # Panel de configuración
        config_group = QGroupBox("Configuración")
        config_group.setStyleSheet(PANEL_STYLE)
        config_layout = QVBoxLayout()
        config_layout.setSpacing(8)
        
        # Video
        video_layout = QHBoxLayout()
        video_layout.setSpacing(8)
        video_label = QLabel("Video:")
        video_label.setMinimumWidth(100)
        video_label.setMaximumWidth(100)
        video_layout.addWidget(video_label)
        
        self.video_path_label = QLabel("No seleccionado")
        self.video_path_label.setStyleSheet("""
            border: 1px solid #dee2e6;
            border-radius: 6px;
            padding: 8px;
            background-color: #f8f9fa;
        """)
        self.video_path_label.setWordWrap(True)
        self.video_path_label.setMinimumHeight(30)
        video_layout.addWidget(self.video_path_label, 1)
        
        video_btn = QPushButton("📹 Seleccionar Video")
        video_btn.clicked.connect(self.select_video)
        video_btn.setStyleSheet(get_button_style('outline', 'medium'))
        video_btn.setFixedWidth(160)
        video_layout.addWidget(video_btn)
        config_layout.addLayout(video_layout)
        config_layout.addSpacing(8)
        
        # Modelo
        model_layout = QHBoxLayout()
        model_layout.setSpacing(8)
        model_label = QLabel("Modelo:")
        model_label.setMinimumWidth(100)
        model_label.setMaximumWidth(100)
        model_layout.addWidget(model_label)
        
        self.model_combo = QComboBox()
        self.model_combo.setMinimumWidth(200)
        self.model_combo.currentIndexChanged.connect(self.on_model_selected)
        model_layout.addWidget(self.model_combo, 1)
        
        model_browse_btn = QPushButton("📁 Seleccionar")
        model_browse_btn.clicked.connect(self.browse_model)
        model_browse_btn.setStyleSheet(get_button_style('outline', 'small'))
        model_browse_btn.setFixedWidth(120)
        model_browse_btn.setToolTip("Seleccionar modelo manualmente")
        model_layout.addWidget(model_browse_btn)
        
        model_btn = QPushButton("🔄 Actualizar")
        model_btn.clicked.connect(self.load_models)
        model_btn.setStyleSheet(get_button_style('outline', 'small'))
        model_btn.setFixedWidth(100)
        model_btn.setToolTip("Actualizar lista de modelos")
        model_layout.addWidget(model_btn)
        config_layout.addLayout(model_layout)
        
        # Label para mostrar modelo seleccionado
        self.model_path_label = QLabel("No hay modelo seleccionado")
        self.model_path_label.setStyleSheet("""
            border: 1px solid #dee2e6;
            border-radius: 6px;
            padding: 8px;
            background-color: #f8f9fa;
            color: #6c757d;
            font-size: 11px;
        """)
        self.model_path_label.setWordWrap(True)
        self.model_path_label.setMinimumHeight(30)
        config_layout.addWidget(self.model_path_label)
        config_layout.addSpacing(8)
        
        # Excel (opcional)
        excel_layout = QHBoxLayout()
        excel_layout.setSpacing(8)
        excel_label = QLabel("Excel (Aforo):")
        excel_label.setMinimumWidth(100)
        excel_label.setMaximumWidth(100)
        excel_layout.addWidget(excel_label)
        
        self.excel_path_label = QLabel("Opcional - No seleccionado")
        self.excel_path_label.setStyleSheet("""
            border: 1px solid #dee2e6;
            border-radius: 6px;
            padding: 8px;
            background-color: #f8f9fa;
            color: #6c757d;
        """)
        self.excel_path_label.setWordWrap(True)
        self.excel_path_label.setMinimumHeight(30)
        excel_layout.addWidget(self.excel_path_label, 1)
        
        excel_btn = QPushButton("📊 Seleccionar Excel")
        excel_btn.clicked.connect(self.select_excel)
        excel_btn.setStyleSheet(get_button_style('outline', 'medium'))
        excel_btn.setFixedWidth(160)
        excel_layout.addWidget(excel_btn)
        
        excel_clear_btn = QPushButton("✖️")
        excel_clear_btn.clicked.connect(self.clear_excel)
        excel_clear_btn.setStyleSheet(get_button_style('secondary', 'small'))
        excel_clear_btn.setFixedWidth(40)
        excel_clear_btn.setToolTip("Limpiar selección")
        excel_layout.addWidget(excel_clear_btn)
        config_layout.addLayout(excel_layout)
        config_layout.addSpacing(8)
        
        # Número de ejecuciones
        runs_layout = QHBoxLayout()
        runs_layout.setSpacing(8)
        runs_label = QLabel("Ejecuciones:")
        runs_label.setMinimumWidth(100)
        runs_label.setMaximumWidth(100)
        runs_layout.addWidget(runs_label)
        
        self.runs_spin = QSpinBox()
        self.runs_spin.setRange(1, 10)
        self.runs_spin.setValue(1)  # Por defecto 1 ejecución para monitoreo
        self.runs_spin.setMinimumWidth(100)
        runs_layout.addWidget(self.runs_spin)
        runs_layout.addStretch()
        config_layout.addLayout(runs_layout)
        
        config_group.setLayout(config_layout)
        layout.addWidget(config_group)
        
        # Barra de progreso
        progress_group = QGroupBox("Progreso")
        progress_group.setStyleSheet(PANEL_STYLE)
        progress_layout = QVBoxLayout()
        
        self.phase_label = QLabel("Listo para iniciar")
        self.phase_label.setStyleSheet("font-weight: 600; font-size: 14px;")
        progress_layout.addWidget(self.phase_label)
        
        self.progress_bar = QProgressBar()
        self.progress_bar.setMinimum(0)
        self.progress_bar.setMaximum(100)
        self.progress_bar.setValue(0)
        self.progress_bar.setFormat("%p% - %v/%m")
        progress_layout.addWidget(self.progress_bar)
        
        self.status_label = QLabel("")
        self.status_label.setStyleSheet("color: #6c757d; font-size: 12px;")
        progress_layout.addWidget(self.status_label)
        
        # Información de ejecución actual
        self.run_label = QLabel("")
        self.run_label.setStyleSheet("color: #495057; font-size: 11px;")
        progress_layout.addWidget(self.run_label)
        
        progress_group.setLayout(progress_layout)
        layout.addWidget(progress_group)
        
        # Botones de control
        btn_layout = QHBoxLayout()
        
        self.start_btn = QPushButton("🚀 Iniciar Benchmark")
        self.start_btn.clicked.connect(self.start_benchmark)
        self.start_btn.setStyleSheet(get_button_style('primary', 'large'))
        btn_layout.addWidget(self.start_btn)
        
        self.stop_btn = QPushButton("⏹️ Detener")
        self.stop_btn.clicked.connect(self.stop_benchmark)
        self.stop_btn.setEnabled(False)
        self.stop_btn.setStyleSheet(get_button_style('danger', 'medium'))
        btn_layout.addWidget(self.stop_btn)
        
        layout.addLayout(btn_layout)
        
        # Resultados
        results_group = QGroupBox("Resultados")
        results_group.setStyleSheet(PANEL_STYLE)
        results_layout = QVBoxLayout()
        
        self.results_text = QTextEdit()
        self.results_text.setReadOnly(True)
        self.results_text.setMinimumHeight(200)
        results_layout.addWidget(self.results_text)
        
        save_btn = QPushButton("💾 Guardar Resultados")
        save_btn.clicked.connect(self.save_results)
        save_btn.setStyleSheet(get_button_style('outline', 'medium'))
        results_layout.addWidget(save_btn)
        
        results_group.setLayout(results_layout)
        layout.addWidget(results_group)
        
        layout.addStretch()
        self.setLayout(layout)
    
    def load_models(self):
        """Carga modelos disponibles"""
        self.model_combo.clear()
        try:
            # Buscar modelos en D:\TraficLabPro\models primero
            models_dir = Path(r"D:\TraficLabPro\models")
            models_found = []
            
            # Escanear carpeta models directamente
            if models_dir.exists():
                for model_file in models_dir.glob("*.pt"):
                    model_info = self.model_manager.analyze_model(model_file)
                    if model_info:
                        models_found.append((str(model_file), model_info))
            
            # También obtener modelos del manager
            try:
                manager_models = self.model_manager.get_available_models()
                for model_path, model_info in manager_models:
                    # Evitar duplicados
                    if not any(m[0] == model_path for m in models_found):
                        models_found.append((model_path, model_info))
            except:
                pass
            
            # Ordenar por fecha de modificación (más reciente primero)
            models_found.sort(key=lambda x: Path(x[0]).stat().st_mtime if Path(x[0]).exists() else 0, reverse=True)
            
            # Agregar al combo
            for model_path, model_info in models_found:
                model_name = model_info.get('name', Path(model_path).stem)
                map50 = model_info.get('map50', 'N/A')
                if map50 != 'N/A' and isinstance(map50, (int, float)):
                    display_name = f"{model_name} (mAP50: {map50:.3f})"
                else:
                    display_name = f"{model_name}"
                self.model_combo.addItem(display_name, model_path)
            
            if models_found:
                # Seleccionar el primero (más reciente)
                self.model_combo.setCurrentIndex(0)
                self.on_model_selected()
            else:
                self.model_path_label.setText("No se encontraron modelos. Usa 'Seleccionar' para buscar manualmente.")
                self.model_path_label.setStyleSheet("""
                    border: 1px solid #ffc107;
                    border-radius: 6px;
                    padding: 8px;
                    background-color: #fff3cd;
                    color: #856404;
                    font-size: 11px;
                """)
        except Exception as e:
            logger.error(f"Error cargando modelos: {e}")
            QMessageBox.warning(self, "Error", f"No se pudieron cargar los modelos:\n{str(e)}")
    
    def browse_model(self):
        """Permite buscar un modelo manualmente"""
        # Buscar en D:\TraficLabPro\models primero
        start_dir = r"D:\TraficLabPro\models"
        if not Path(start_dir).exists():
            start_dir = ""
        
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Seleccionar Modelo YOLO",
            start_dir,
            "Modelos YOLO (*.pt);;Todos los archivos (*.*)"
        )
        
        if file_path:
            # Verificar que el archivo existe
            if not Path(file_path).exists():
                QMessageBox.warning(self, "Error", "El archivo seleccionado no existe")
                return
            
            # Agregar al combo si no está ya
            model_name = Path(file_path).name
            found = False
            for i in range(self.model_combo.count()):
                if self.model_combo.itemData(i) == file_path:
                    self.model_combo.setCurrentIndex(i)
                    found = True
                    break
            
            if not found:
                # Agregar al inicio
                self.model_combo.insertItem(0, model_name, file_path)
                self.model_combo.setCurrentIndex(0)
            
            self.on_model_selected()
    
    def on_model_selected(self):
        """Maneja la selección de modelo"""
        model_path = self.model_combo.currentData()
        
        if model_path and Path(model_path).exists():
            model_name = Path(model_path).name
            self.model_path_label.setText(f"Modelo seleccionado: {model_name}")
            self.model_path_label.setStyleSheet("""
                border: 2px solid #198754;
                border-radius: 6px;
                padding: 8px;
                background-color: #d1e7dd;
                color: #0f5132;
                font-size: 11px;
            """)
        else:
            self.model_path_label.setText("No hay modelo seleccionado o el archivo no existe")
            self.model_path_label.setStyleSheet("""
                border: 1px solid #dee2e6;
                border-radius: 6px;
                padding: 8px;
                background-color: #f8f9fa;
                color: #6c757d;
                font-size: 11px;
            """)
    
    def select_video(self):
        """Selecciona video para benchmark"""
        video_path, _ = QFileDialog.getOpenFileName(
            self,
            "Seleccionar Video",
            str(self.config.get_path("videos_sin_procesar")),
            "Videos (*.mp4 *.avi *.mov *.mkv);;Todos los archivos (*.*)"
        )
        if video_path:
            self.video_path = video_path
            self.video_path_label.setText(Path(video_path).name)
            self.video_path_label.setStyleSheet("""
                border: 2px solid #198754;
                border-radius: 6px;
                padding: 8px;
                background-color: #d1e7dd;
                color: #0f5132;
            """)
    
    def select_excel(self):
        """Selecciona archivo Excel con aforo"""
        excel_path, _ = QFileDialog.getOpenFileName(
            self,
            "Seleccionar Excel con Aforo",
            "",
            "Excel (*.xlsx *.xls);;Todos los archivos (*.*)"
        )
        if excel_path:
            self.excel_path = excel_path
            self.excel_path_label.setText(Path(excel_path).name)
            self.excel_path_label.setStyleSheet("""
                border: 2px solid #198754;
                border-radius: 6px;
                padding: 8px;
                background-color: #d1e7dd;
                color: #0f5132;
            """)
    
    def clear_excel(self):
        """Limpia selección de Excel"""
        self.excel_path = None
        self.excel_path_label.setText("Opcional - No seleccionado")
        self.excel_path_label.setStyleSheet("""
            border: 1px solid #dee2e6;
            border-radius: 6px;
            padding: 8px;
            background-color: #f8f9fa;
            color: #6c757d;
        """)
    
    def start_benchmark(self):
        """Inicia el benchmark"""
        if not self.video_path:
            QMessageBox.warning(self, "Error", "Selecciona un video primero")
            return
        
        if self.model_combo.count() == 0:
            QMessageBox.warning(self, "Error", "No hay modelos disponibles")
            return
        
        model_path = self.model_combo.currentData()
        if not model_path:
            QMessageBox.warning(self, "Error", "Selecciona un modelo válido")
            return
        
        num_runs = self.runs_spin.value()
        
        # Crear worker
        self.benchmark_worker = BenchmarkWorker(
            self.video_path,
            model_path,
            self.excel_path,
            num_runs
        )
        
        # Conectar señales
        self.benchmark_worker.progress_updated.connect(self.on_progress_updated)
        self.benchmark_worker.phase_changed.connect(self.on_phase_changed)
        self.benchmark_worker.run_progress.connect(self.on_run_progress)
        self.benchmark_worker.video_progress.connect(self.on_video_progress)
        self.benchmark_worker.finished.connect(self.on_benchmark_finished)
        self.benchmark_worker.error_occurred.connect(self.on_benchmark_error)
        
        # Actualizar UI
        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.progress_bar.setValue(0)
        self.results_text.clear()
        self.current_results = None
        
        # Iniciar
        self.benchmark_worker.start()
    
    def stop_benchmark(self):
        """Detiene el benchmark"""
        if self.benchmark_worker:
            self.benchmark_worker.stop()
            self.status_label.setText("⏹️ Deteniendo...")
    
    def on_progress_updated(self, porcentaje: int, mensaje: str):
        """Actualiza progreso"""
        self.progress_bar.setValue(porcentaje)
        self.status_label.setText(mensaje)
    
    def on_phase_changed(self, fase: str, fase_num: int):
        """Cambia de fase"""
        self.phase_label.setText(f"[{fase_num}/5] {fase}")
    
    def on_run_progress(self, run_actual: int, total_runs: int):
        """Actualiza progreso de ejecución"""
        self.run_label.setText(f"Ejecución {run_actual}/{total_runs}")
    
    def on_video_progress(self, frames_procesados: int, total_frames: int, status: str):
        """Actualiza progreso del video"""
        if total_frames > 0:
            pct = (frames_procesados / total_frames) * 100
            self.status_label.setText(f"{status} - Frame {frames_procesados}/{total_frames} ({pct:.1f}%)")
    
    def on_benchmark_finished(self, results: Dict):
        """Benchmark completado"""
        self.current_results = results
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.phase_label.setText("✅ Benchmark completado")
        
        # Mostrar resultados
        self.display_results(results)
        
        QMessageBox.information(
            self,
            "Benchmark Completado",
            "El benchmark se ha completado exitosamente.\n\n"
            "Revisa los resultados en la sección inferior."
        )
    
    def on_benchmark_error(self, error_msg: str):
        """Error en benchmark"""
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.phase_label.setText("❌ Error")
        self.status_label.setText(error_msg)
        
        QMessageBox.critical(
            self,
            "Error en Benchmark",
            f"Ocurrió un error durante el benchmark:\n\n{error_msg}"
        )
    
    def display_results(self, results: Dict):
        """Muestra resultados en el texto"""
        text = "=" * 80 + "\n"
        text += "RESULTADOS DEL BENCHMARK\n"
        text += "=" * 80 + "\n\n"
        
        # Hardware
        hw = results.get('hardware_current', {})
        text += "HARDWARE:\n"
        text += f"  CPU: {hw.get('cpu', {}).get('name', 'N/A')}\n"
        text += f"  Cores: {hw.get('cpu', {}).get('cores_logical', 'N/A')}\n"
        if hw.get('gpu', {}).get('available'):
            gpu = hw['gpu']['devices'][0] if hw['gpu'].get('devices') else {}
            text += f"  GPU: {gpu.get('name', 'N/A')}\n"
            text += f"  VRAM: {gpu.get('memory_total_gb', 'N/A'):.1f} GB\n"
        text += f"  RAM: {hw.get('ram', {}).get('total_gb', 'N/A'):.1f} GB\n\n"
        
        # Benchmark
        bench = results.get('benchmark_results', {}).get('statistics', {})
        text += "RENDIMIENTO:\n"
        text += f"  Tiempo promedio: {bench.get('avg_time_seconds', 0):.2f} segundos\n"
        text += f"  Tiempo por video: {bench.get('avg_time_seconds', 0) / 60:.2f} minutos\n"
        text += f"  Velocidad: {bench.get('speed_ratio', 0):.2f}x tiempo real\n"
        text += f"  FPS procesamiento: {bench.get('fps_processing', 0):.1f} fps\n"
        text += f"  Aforo IA promedio: {bench.get('avg_aforo_ia', 0):.0f} vehículos\n\n"
        
        # Calibración
        cal = results.get('calibration')
        if cal:
            text += "CALIBRACIÓN (Factor K):\n"
            text += f"  Aforo IA: {cal.get('aforo_ia_crudo', 0):.0f} vehículos\n"
            text += f"  Aforo Manual: {cal.get('aforo_manual_excel', 0)} vehículos\n"
            text += f"  Factor K: {cal.get('factor_k', 0):.4f}\n"
            text += f"  Aforo Calibrado: {cal.get('aforo_calibrado', 0)} vehículos\n"
            text += f"  Diferencia: {cal.get('diferencia', 0)} ({cal.get('porcentaje_diferencia', 0):.2f}%)\n\n"
        
        # Proyecciones
        projections = results.get('server_projections', [])
        if projections:
            text += "PROYECCIONES DE SERVIDORES:\n"
            for proj in projections[:3]:  # Mostrar solo los primeros 3
                name = proj.get('server_name', 'N/A')
                time_vid = proj.get('projected_performance', {}).get('time_per_video_minutes', 0)
                improvement = proj.get('improvement_factor', 0)
                text += f"  {name}:\n"
                text += f"    Tiempo: {time_vid:.2f} min/video\n"
                text += f"    Mejora: {improvement:.1f}x\n\n"
        
        self.results_text.setPlainText(text)
    
    def save_results(self):
        """Guarda resultados en JSON"""
        if not self.current_results:
            QMessageBox.warning(self, "Error", "No hay resultados para guardar")
            return
        
        output_path, _ = QFileDialog.getSaveFileName(
            self,
            "Guardar Resultados",
            f"benchmark_{time.strftime('%Y%m%d_%H%M%S')}.json",
            "JSON (*.json);;Todos los archivos (*.*)"
        )
        
        if output_path:
            try:
                # Usar el método save_results de SystemBenchmark si está disponible
                output_path_obj = Path(output_path)
                output_path_obj.parent.mkdir(parents=True, exist_ok=True)
                
                with open(output_path, 'w', encoding='utf-8') as f:
                    json.dump(self.current_results, f, indent=2, ensure_ascii=False)
                
                QMessageBox.information(self, "Éxito", f"Resultados guardados en:\n{output_path}")
            except Exception as e:
                logger.error(f"Error al guardar resultados: {e}", exc_info=True)
                QMessageBox.critical(self, "Error", f"Error al guardar:\n{str(e)}")
