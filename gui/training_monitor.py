"""
Monitor de Entrenamiento
Muestra progreso y métricas en tiempo real
"""

import csv
from pathlib import Path
from typing import Dict, Optional
from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QLabel, 
                             QProgressBar, QTextEdit, QPushButton)
from PyQt6.QtCore import Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QFont

from utils.yolo_utils import get_device_info

try:
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
    from matplotlib.figure import Figure
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False
    print("⚠️  Matplotlib no disponible. Instala: pip install matplotlib")


class TrainingMonitor(QWidget):
    """Widget para monitorear entrenamiento en tiempo real"""
    
    # Señales
    training_finished = pyqtSignal(dict)  # Métricas finales
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.results_dir = None
        self.monitoring = False
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_metrics)
        
        self.setup_ui()
    
    def setup_ui(self):
        """Configura la interfaz"""
        layout = QVBoxLayout()
        
        # Título
        title = QLabel("Monitor de Entrenamiento")
        title.setFont(QFont("Arial", 14, QFont.Weight.Bold))
        layout.addWidget(title)
        
        # Indicador de dispositivo (GPU/CPU)
        self.device_label = QLabel("Dispositivo: Detectando...")
        self.device_label.setStyleSheet("""
            font-weight: 500; 
            font-size: 11px; 
            color: #495057; 
            padding: 6px 8px; 
            background-color: #e9ecef; 
            border-radius: 4px;
        """)
        layout.addWidget(self.device_label)
        
        # Actualizar dispositivo al iniciar
        self._update_device_info()
        
        # Progreso de épocas
        self.epoch_label = QLabel("Época: 0/0")
        layout.addWidget(self.epoch_label)
        
        self.epoch_progress = QProgressBar()
        self.epoch_progress.setMinimum(0)
        self.epoch_progress.setMaximum(100)
        layout.addWidget(self.epoch_progress)
        
        # Métricas actuales
        metrics_layout = QHBoxLayout()
        
        self.map50_label = QLabel("mAP50: --")
        self.map50_label.setStyleSheet("font-weight: bold; color: blue;")
        metrics_layout.addWidget(self.map50_label)
        
        self.map50_95_label = QLabel("mAP50-95: --")
        metrics_layout.addWidget(self.map50_95_label)
        
        self.precision_label = QLabel("Precision: --")
        metrics_layout.addWidget(self.precision_label)
        
        self.recall_label = QLabel("Recall: --")
        metrics_layout.addWidget(self.recall_label)
        
        layout.addLayout(metrics_layout)
        
        # Gráfico de métricas
        if MATPLOTLIB_AVAILABLE:
            self.figure = Figure(figsize=(8, 4))
            self.canvas = FigureCanvas(self.figure)
            layout.addWidget(self.canvas)
        else:
            self.canvas = None
            layout.addWidget(QLabel("Matplotlib no disponible para gráficos"))
        
        # Log de entrenamiento
        log_label = QLabel("Log de Entrenamiento:")
        log_label.setFont(QFont("Arial", 10, QFont.Weight.Bold))
        layout.addWidget(log_label)
        
        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setMaximumHeight(150)
        layout.addWidget(self.log_text)
        
        # Botones
        btn_layout = QHBoxLayout()
        
        self.start_btn = QPushButton("Iniciar Monitoreo")
        self.start_btn.clicked.connect(self._on_start_clicked)
        btn_layout.addWidget(self.start_btn)
        
        self.stop_btn = QPushButton("Detener")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self.stop_monitoring)
        btn_layout.addWidget(self.stop_btn)
        
        layout.addLayout(btn_layout)
        
        self.setLayout(layout)
        
        # Inicializar gráfico
        if MATPLOTLIB_AVAILABLE:
            self._init_plot()
        else:
            self.ax = None
            self.epochs_data = []
            self.map50_data = []
            self.map50_95_data = []
    
    def _init_plot(self):
        """Inicializa el gráfico de métricas"""
        if not MATPLOTLIB_AVAILABLE:
            return
        
        self.ax = self.figure.add_subplot(111)
        self.ax.set_xlabel("Época")
        self.ax.set_ylabel("Métrica")
        self.ax.set_title("Evolución de Métricas")
        self.ax.grid(True)
        self.canvas.draw()
        
        self.epochs_data = []
        self.map50_data = []
        self.map50_95_data = []
    
    def _on_start_clicked(self):
        """Maneja click en botón de inicio (solicita directorio)"""
        from PyQt6.QtWidgets import QFileDialog
        results_dir = QFileDialog.getExistingDirectory(
            self, "Seleccionar directorio de resultados de entrenamiento"
        )
        if results_dir:
            self.start_monitoring(results_dir)
    
    def start_monitoring(self, results_dir):
        """Inicia monitoreo de un directorio de resultados"""
        # Validar que results_dir no sea None, booleano u otro tipo inválido
        if not results_dir or not isinstance(results_dir, (str, Path)):
            self.log_text.append(f"Error: Directorio inválido: {results_dir}")
            return
        
        try:
            self.results_dir = Path(results_dir) if isinstance(results_dir, str) else results_dir
            if not self.results_dir.exists():
                self.log_text.append(f"Error: Directorio no existe: {results_dir}")
                return
            
            self.monitoring = True
            self.start_btn.setEnabled(False)
            self.stop_btn.setEnabled(True)
            
            self.log_text.append(f"Monitoreando: {self.results_dir}")
            
            # Actualizar cada 2 segundos para mejor responsividad
            self.timer.start(2000)
            self.update_metrics()
        except Exception as e:
            self.log_text.append(f"Error al iniciar monitoreo: {e}")
    
    def stop_monitoring(self):
        """Detiene el monitoreo"""
        self.monitoring = False
        self.timer.stop()
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.log_text.append("Monitoreo detenido")
    
    def _update_device_info(self):
        """Actualiza información del dispositivo"""
        device_type, device_name = get_device_info()
        if device_type == "GPU":
            self.device_label.setText(f"🖥️ Dispositivo: {device_name} (GPU)")
            self.device_label.setStyleSheet("""
                font-weight: 500; 
                font-size: 11px; 
                color: #155724; 
                padding: 6px 8px; 
                background-color: #d4edda; 
                border-radius: 4px;
            """)
        else:
            self.device_label.setText("💻 Dispositivo: CPU")
            self.device_label.setStyleSheet("""
                font-weight: 500; 
                font-size: 11px; 
                color: #856404; 
                padding: 6px 8px; 
                background-color: #fff3cd; 
                border-radius: 4px;
            """)
    
    def update_metrics(self):
        """Actualiza métricas desde results.csv"""
        if not self.monitoring or not self.results_dir:
            return
        
        results_csv = self.results_dir / "results.csv"
        if not results_csv.exists():
            return
        
        try:
            with open(results_csv, 'r') as f:
                reader = csv.DictReader(f)
                rows = list(reader)
                
                if not rows:
                    return
                
                # Obtener última fila
                last_row = rows[-1]
                
                epoch = int(float(last_row.get('epoch', 0)))
                
                # Intentar obtener total_epochs desde args.yaml si está disponible
                total_epochs = epoch  # Por defecto, usar epoch actual
                args_yaml = self.results_dir / "args.yaml"
                if args_yaml.exists():
                    try:
                        import yaml
                        with open(args_yaml, 'r') as f:
                            args_data = yaml.safe_load(f)
                            if 'epochs' in args_data:
                                total_epochs = int(args_data['epochs'])
                    except:
                        pass
                
                # Si no se encontró, intentar desde la última fila
                if total_epochs == epoch and 'epochs' in last_row:
                    try:
                        total_epochs = int(float(last_row.get('epochs', epoch)))
                    except:
                        pass
                
                map50 = float(last_row.get('metrics/mAP50(B)', 0))
                map50_95 = float(last_row.get('metrics/mAP50-95(B)', 0))
                precision = float(last_row.get('metrics/precision(B)', 0))
                recall = float(last_row.get('metrics/recall(B)', 0))
                
                # Actualizar labels con porcentaje y tiempo estimado
                percentage = (epoch / total_epochs * 100) if total_epochs > 0 else 0
                remaining_epochs = total_epochs - epoch if total_epochs > 0 else 0
                
                # Calcular tiempo estimado (si hay datos de tiempo)
                time_str = ""
                if 'time' in last_row and epoch > 1:
                    try:
                        avg_time_per_epoch = float(last_row.get('time', 0)) / epoch
                        estimated_seconds = avg_time_per_epoch * remaining_epochs
                        if estimated_seconds > 0:
                            hours = int(estimated_seconds // 3600)
                            minutes = int((estimated_seconds % 3600) // 60)
                            if hours > 0:
                                time_str = f" | Tiempo estimado: {hours}h {minutes}m"
                            else:
                                time_str = f" | Tiempo estimado: {minutes}m"
                    except:
                        pass
                
                self.epoch_label.setText(
                    f"Época: {epoch}/{total_epochs} ({percentage:.1f}%){time_str}"
                )
                self.epoch_progress.setMaximum(total_epochs if total_epochs > 0 else 100)
                self.epoch_progress.setValue(epoch)
                
                self.map50_label.setText(f"mAP50: {map50:.4f}")
                self.map50_95_label.setText(f"mAP50-95: {map50_95:.4f}")
                self.precision_label.setText(f"Precision: {precision:.4f}")
                self.recall_label.setText(f"Recall: {recall:.4f}")
                
                # Actualizar gráfico
                self.epochs_data.append(epoch)
                self.map50_data.append(map50)
                self.map50_95_data.append(map50_95)
                
                self._update_plot()
                
                # Si es la última época, emitir señal
                if epoch >= total_epochs and total_epochs > 0:
                    self.training_finished.emit({
                        'map50': map50,
                        'map50_95': map50_95,
                        'precision': precision,
                        'recall': recall
                    })
                    self.stop_monitoring()
        
        except Exception as e:
            self.log_text.append(f"Error al leer métricas: {e}")
    
    def _update_plot(self):
        """Actualiza el gráfico"""
        if not MATPLOTLIB_AVAILABLE or self.ax is None:
            return
        
        self.ax.clear()
        self.ax.set_xlabel("Época")
        self.ax.set_ylabel("Métrica")
        self.ax.set_title("Evolución de Métricas")
        self.ax.grid(True)
        
        if self.epochs_data:
            self.ax.plot(self.epochs_data, self.map50_data, 'b-', label='mAP50', linewidth=2)
            self.ax.plot(self.epochs_data, self.map50_95_data, 'r-', label='mAP50-95', linewidth=2)
            self.ax.legend()
            self.ax.set_xlim(left=0)
            self.ax.set_ylim(bottom=0, top=1)
        
        self.canvas.draw()
    
    def add_log(self, message: str):
        """Añade mensaje al log"""
        self.log_text.append(message)

