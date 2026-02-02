"""
Ventana Principal de TrafficLab Pro
Integra todos los módulos en una interfaz unificada
"""

import sys
import logging
from pathlib import Path
from typing import Dict, List, Optional

# Configurar path para imports (compatible con ejecución directa y desde main.py)
if getattr(sys, 'frozen', False):
    # Ejecutando desde .exe
    if hasattr(sys, '_MEIPASS'):
        meipass_path = Path(sys._MEIPASS)
        if str(meipass_path) not in sys.path:
            sys.path.insert(0, str(meipass_path))
    exe_dir = Path(sys.executable).parent
    if str(exe_dir) not in sys.path:
        sys.path.insert(0, str(exe_dir))
else:
    # Ejecutando desde código fuente
    # Obtener el directorio padre (trafficlab_pro/)
    current_file = Path(__file__).resolve()
    project_root = current_file.parent.parent  # trafficlab_pro/
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

from PyQt6.QtWidgets import (QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
                             QTabWidget, QMenuBar, QStatusBar, QMessageBox,
                             QPushButton, QLabel, QFileDialog, QDialog,
                             QSpinBox, QFormLayout, QDialogButtonBox,
                             QComboBox, QDoubleSpinBox, QGroupBox,
                             QTableWidget, QTableWidgetItem, QCheckBox,
                             QHeaderView, QSizePolicy)
from PyQt6.QtGui import QColor
from PyQt6.QtCore import Qt, pyqtSignal, QThread
from PyQt6.QtGui import QAction, QIcon
from datetime import datetime

logger = logging.getLogger(__name__)

from gui.labeling_ui import LabelingUI
from gui.training_monitor import TrainingMonitor
from gui.drive_config_dialog import DriveConfigDialog
from gui.favorites_dialog import FavoritesDialog
from gui.drive_manager_ui import DriveManagerUI
from core.trainer_manager import TrainerManager
from core.collaborative_manager import CollaborativeTrainingManager
from core.cloud_sync import DriveManager
from core.model_manager import ModelManager
from utils.config_manager import get_config_manager


class TrainingThread(QThread):
    """Hilo para ejecutar entrenamiento en segundo plano"""
    finished = pyqtSignal(dict)  # Resultado del entrenamiento
    error = pyqtSignal(str)  # Error si ocurre
    
    def __init__(self, trainer_manager, model_path, data_yaml, checkpoint_path=None, learning_rate=None):
        super().__init__()
        self.trainer_manager = trainer_manager
        self.model_path = model_path
        self.data_yaml = data_yaml
        self.checkpoint_path = checkpoint_path
        self.learning_rate = learning_rate
    
    def run(self):
        """Ejecuta el entrenamiento"""
        try:
            result = self.trainer_manager.train_model(
                self.model_path, 
                self.data_yaml,
                checkpoint_path=self.checkpoint_path,
                learning_rate=self.learning_rate
            )
            self.finished.emit(result)
        except Exception as e:
            import traceback
            error_msg = f"{str(e)}\n\n{traceback.format_exc()}"
            self.error.emit(error_msg)


class DatasetDistributionDialog(QDialog):
    """Diálogo para configurar la distribución del dataset"""
    
    def __init__(self, total_frames: int, parent=None):
        super().__init__(parent)
        self.total_frames = total_frames
        self.setWindowTitle("Distribuir Dataset")
        self.setModal(True)
        
        layout = QVBoxLayout()
        
        # Información de frames disponibles
        info_label = QLabel(
            f"<b>Frames disponibles:</b> {total_frames}<br>"
            f"<b>Origen:</b> datasets_anotaciones<br>"
            f"<b>Destino:</b> roboflow_dataset"
        )
        layout.addWidget(info_label)
        
        # Formulario para porcentajes
        form_layout = QFormLayout()
        
        self.train_spin = QSpinBox()
        self.train_spin.setRange(0, 100)
        self.train_spin.setValue(70)
        self.train_spin.setSuffix("%")
        self.train_spin.valueChanged.connect(self._update_percentages)
        form_layout.addRow("Train:", self.train_spin)
        
        self.val_spin = QSpinBox()
        self.val_spin.setRange(0, 100)
        self.val_spin.setValue(20)
        self.val_spin.setSuffix("%")
        self.val_spin.valueChanged.connect(self._update_percentages)
        form_layout.addRow("Validación:", self.val_spin)
        
        self.test_spin = QSpinBox()
        self.test_spin.setRange(0, 100)
        self.test_spin.setValue(10)
        self.test_spin.setSuffix("%")
        self.test_spin.valueChanged.connect(self._update_percentages)
        form_layout.addRow("Test:", self.test_spin)
        
        self.total_label = QLabel("Total: 100%")
        form_layout.addRow("", self.total_label)
        
        layout.addLayout(form_layout)
        
        # Botones
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        
        self.setLayout(layout)
        self._update_percentages()
    
    def _update_percentages(self):
        """Actualiza el total y ajusta los porcentajes si exceden 100%"""
        total = self.train_spin.value() + self.val_spin.value() + self.test_spin.value()
        
        if total > 100:
            # Ajustar el último modificado
            excess = total - 100
            if self.test_spin.value() > 0:
                self.test_spin.setValue(max(0, self.test_spin.value() - excess))
            elif self.val_spin.value() > 0:
                self.val_spin.setValue(max(0, self.val_spin.value() - excess))
            else:
                self.train_spin.setValue(100)
            total = 100
        
        # Calcular cantidades aproximadas
        if self.total_frames > 0:
            train_count = int(self.total_frames * self.train_spin.value() / 100)
            val_count = int(self.total_frames * self.val_spin.value() / 100)
            test_count = self.total_frames - train_count - val_count
            
            self.total_label.setText(
                f"Total: {total}% | "
                f"Train: ~{train_count} | Val: ~{val_count} | Test: ~{test_count}"
            )
        else:
            self.total_label.setText(f"Total: {total}%")
    
    def get_percentages(self):
        """Retorna los porcentajes configurados"""
        return {
            'train': self.train_spin.value(),
            'val': self.val_spin.value(),
            'test': self.test_spin.value()
        }


class ContinueTrainingDialog(QDialog):
    """Diálogo para continuar entrenamiento desde un checkpoint"""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Continuar Entrenamiento (Fine-tuning)")
        self.setModal(True)
        self.checkpoint_path = None
        self.learning_rate = None
        
        layout = QVBoxLayout()
        
        # Información
        info_label = QLabel(
            "<b>Continuar entrenamiento desde un checkpoint</b><br>"
            "Selecciona un modelo pre-entrenado y ajusta el learning rate para fine-tuning."
        )
        layout.addWidget(info_label)
        
        # Selección de checkpoint
        checkpoint_group = QGroupBox("Modelo Base (Checkpoint)")
        checkpoint_layout = QVBoxLayout()
        
        checkpoint_btn_layout = QHBoxLayout()
        self.checkpoint_label = QLabel("No seleccionado")
        self.checkpoint_label.setStyleSheet("color: gray;")
        checkpoint_btn = QPushButton("Seleccionar Modelo...")
        checkpoint_btn.clicked.connect(self.select_checkpoint)
        checkpoint_btn_layout.addWidget(self.checkpoint_label)
        checkpoint_btn_layout.addWidget(checkpoint_btn)
        checkpoint_layout.addLayout(checkpoint_btn_layout)
        
        checkpoint_group.setLayout(checkpoint_layout)
        layout.addWidget(checkpoint_group)
        
        # Learning Rate
        lr_group = QGroupBox("Learning Rate")
        lr_layout = QVBoxLayout()
        
        # Combo con valores recomendados
        lr_combo_layout = QHBoxLayout()
        lr_combo_layout.addWidget(QLabel("Tipo de entrenamiento:"))
        self.lr_type_combo = QComboBox()
        self.lr_type_combo.addItems([
            "Entrenamiento desde cero (0.001)",
            "Fine-tuning conservador (0.0001)",
            "Fine-tuning moderado (0.0005)",
            "Fine-tuning agresivo (0.0002)",
            "Personalizado"
        ])
        self.lr_type_combo.currentIndexChanged.connect(self.on_lr_type_changed)
        lr_combo_layout.addWidget(self.lr_type_combo)
        lr_layout.addLayout(lr_combo_layout)
        
        # SpinBox para valor personalizado
        custom_lr_layout = QHBoxLayout()
        custom_lr_layout.addWidget(QLabel("Learning Rate personalizado:"))
        self.lr_spin = QDoubleSpinBox()
        self.lr_spin.setRange(0.00001, 0.1)
        self.lr_spin.setDecimals(5)
        self.lr_spin.setSingleStep(0.0001)
        self.lr_spin.setValue(0.001)
        self.lr_spin.setEnabled(False)
        custom_lr_layout.addWidget(self.lr_spin)
        lr_layout.addLayout(custom_lr_layout)
        
        # Descripción
        self.lr_description = QLabel("")
        self.lr_description.setWordWrap(True)
        self.lr_description.setStyleSheet("color: #666; font-size: 9pt;")
        lr_layout.addWidget(self.lr_description)
        
        lr_group.setLayout(lr_layout)
        layout.addWidget(lr_group)
        
        # Botones
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.validate_and_accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        
        self.setLayout(layout)
        self.on_lr_type_changed()
    
    def select_checkpoint(self):
        """Selecciona un archivo de checkpoint"""
        checkpoint_path, _ = QFileDialog.getOpenFileName(
            self,
            "Seleccionar Modelo Pre-entrenado",
            "",
            "Modelos YOLO (*.pt);;Todos los archivos (*)"
        )
        
        if checkpoint_path:
            self.checkpoint_path = checkpoint_path
            path_obj = Path(checkpoint_path)
            # Mostrar nombre relativo si es posible
            try:
                rel_path = path_obj.relative_to(Path.cwd())
                self.checkpoint_label.setText(f"✓ {rel_path}")
            except:
                self.checkpoint_label.setText(f"✓ {path_obj.name}")
            self.checkpoint_label.setStyleSheet("color: green;")
    
    def on_lr_type_changed(self):
        """Actualiza el learning rate según la selección"""
        index = self.lr_type_combo.currentIndex()
        
        lr_values = {
            0: 0.001,   # Entrenamiento desde cero
            1: 0.0001,  # Fine-tuning conservador
            2: 0.0005,  # Fine-tuning moderado
            3: 0.0002,  # Fine-tuning agresivo
            4: 0.001    # Personalizado (se puede cambiar)
        }
        
        descriptions = {
            0: "Recomendado para entrenar desde cero o con un modelo base pre-entrenado (YOLOv8n, YOLOv8s, etc.)",
            1: "Recomendado para continuar entrenamiento desde un checkpoint. Preserva el conocimiento previo.",
            2: "Balance entre preservar conocimiento y permitir ajustes. Útil para datasets similares.",
            3: "Permite más cambios pero aún preserva conocimiento. Útil cuando el dataset ha cambiado significativamente.",
            4: "Define tu propio learning rate. Valores muy bajos (<0.00005) pueden ser demasiado conservadores."
        }
        
        self.lr_spin.setValue(lr_values[index])
        self.lr_spin.setEnabled(index == 4)  # Solo habilitar si es personalizado
        self.lr_description.setText(descriptions[index])
    
    def validate_and_accept(self):
        """Valida y acepta el diálogo"""
        if not self.checkpoint_path:
            QMessageBox.warning(
                self,
                "Advertencia",
                "Por favor selecciona un modelo pre-entrenado."
            )
            return
        
        if not Path(self.checkpoint_path).exists():
            QMessageBox.warning(
                self,
                "Error",
                "El archivo seleccionado no existe."
            )
            return
        
        self.learning_rate = self.lr_spin.value()
        self.accept()
    
    def get_checkpoint_and_lr(self):
        """Retorna el checkpoint y learning rate seleccionados"""
        return self.checkpoint_path, self.learning_rate


class MetricsComparisonDialog(QDialog):
    """Diálogo para comparar métricas y decidir sobre el dataset"""
    
    def __init__(self, comparison: Dict, backup_manager, new_metrics: Dict, parent=None):
        super().__init__(parent)
        self.comparison = comparison
        self.backup_manager = backup_manager
        self.new_metrics = new_metrics
        self.decision = None
        self.selected_model_id = None
        self.current_old_metrics = comparison["map50"]["old"]  # Guardar métricas iniciales
        self.setWindowTitle("Comparación de Métricas - Decisión sobre Dataset")
        self.setModal(True)
        self.resize(750, 650)
        
        layout = QVBoxLayout()
        
        # Título
        title = QLabel("<b>Comparación de Métricas</b>")
        title.setStyleSheet("font-size: 16px; font-weight: bold;")
        layout.addWidget(title)
        
        # Selector de modelo a comparar
        model_selection_group = QGroupBox("Seleccionar Modelo para Comparar")
        model_selection_layout = QVBoxLayout()
        
        model_selection_label = QLabel("<b>Comparar nuevo modelo con:</b>")
        model_selection_layout.addWidget(model_selection_label)
        
        self.model_combo = QComboBox()
        model_history = backup_manager.get_model_history()
        
        # Agregar opción de "Modelo Anterior" (por defecto)
        if len(model_history) >= 2:
            previous_model = backup_manager.get_previous_model()
            if previous_model:
                model_name = previous_model.get('experiment_name', 'N/A')
                model_date = previous_model.get('date', '')[:10] if previous_model.get('date') else 'N/A'
                map50 = previous_model.get('metrics', {}).get('map50', 0)
                self.model_combo.addItem(
                    f"📊 Modelo Anterior: {model_name} ({model_date}) - mAP50: {map50:.4f}",
                    previous_model["id"]
                )
        
        # Agregar otros modelos del historial
        for model in reversed(model_history[:-1]):  # Todos excepto el último (que es el actual)
            model_name = model.get('experiment_name', 'N/A')
            model_date = model.get('date', '')[:10] if model.get('date') else 'N/A'
            map50 = model.get('metrics', {}).get('map50', 0)
            self.model_combo.addItem(
                f"📈 {model_name} ({model_date}) - mAP50: {map50:.4f}",
                model["id"]
            )
        
        if self.model_combo.count() == 0:
            self.model_combo.addItem("No hay modelos anteriores", None)
            self.model_combo.setEnabled(False)
        
        self.model_combo.currentIndexChanged.connect(self.on_model_selected)
        model_selection_layout.addWidget(self.model_combo)
        
        # Mostrar métricas del modelo seleccionado
        self.metrics_display = QLabel()
        self.update_metrics_display()
        self.metrics_display.setStyleSheet("padding: 8px; background-color: #f5f5f5; border-radius: 4px;")
        model_selection_layout.addWidget(self.metrics_display)
        
        model_selection_group.setLayout(model_selection_layout)
        layout.addWidget(model_selection_group)
        
        # Recomendación
        self.recommendation_label = QLabel()
        self.update_recommendation()
        layout.addWidget(self.recommendation_label)
        
        # Tabla de comparación
        self.comparison_table = QTableWidget(4, 4)
        self.comparison_table.setHorizontalHeaderLabels(["Métrica", "Modelo Seleccionado", "Nuevo Modelo", "Cambio"])
        self.comparison_table.verticalHeader().setVisible(False)
        self.update_comparison_table()
        layout.addWidget(self.comparison_table)
        
        # Información adicional
        self.info_text = QLabel()
        self.update_info_text()
        self.info_text.setWordWrap(True)
        layout.addWidget(self.info_text)
        
        # Botones de decisión
        buttons_layout = QHBoxLayout()
        
        keep_btn = QPushButton("✅ Mantener Dataset Nuevo")
        keep_btn.setStyleSheet("background-color: #4caf50; color: white; font-weight: bold; padding: 10px;")
        keep_btn.clicked.connect(lambda: self.accept_decision("keep"))
        buttons_layout.addWidget(keep_btn)
        
        revert_btn = QPushButton("↩️ Revertir al Dataset Anterior")
        revert_btn.setStyleSheet("background-color: #f44336; color: white; font-weight: bold; padding: 10px;")
        revert_btn.clicked.connect(lambda: self.accept_decision("revert"))
        buttons_layout.addWidget(revert_btn)
        
        cancel_btn = QPushButton("Cancelar")
        cancel_btn.clicked.connect(self.reject)
        buttons_layout.addWidget(cancel_btn)
        
        layout.addLayout(buttons_layout)
        self.setLayout(layout)
    
    def on_model_selected(self, index):
        """Actualiza la comparación cuando se selecciona otro modelo"""
        model_id = self.model_combo.currentData()
        if not model_id:
            return
        
        selected_model = self.backup_manager.get_model_by_id(model_id)
        if not selected_model:
            return
        
        # Recalcular comparación con el modelo seleccionado
        old_metrics = selected_model.get("metrics", {})
        self.comparison = self.backup_manager.compare_metrics(old_metrics, self.new_metrics)
        
        # Actualizar todas las visualizaciones
        self.update_metrics_display()
        self.update_recommendation()
        self.update_comparison_table()
        self.update_info_text()
    
    def update_metrics_display(self):
        """Actualiza la visualización de métricas del modelo seleccionado"""
        model_id = self.model_combo.currentData()
        if not model_id:
            self.metrics_display.setText("<b>Modelo Seleccionado:</b> No disponible")
            return
        
        selected_model = self.backup_manager.get_model_by_id(model_id)
        if selected_model:
            metrics = selected_model.get("metrics", {})
            model_name = selected_model.get('experiment_name', 'N/A')
            model_date = selected_model.get('date', '')[:19] if selected_model.get('date') else 'N/A'
            self.metrics_display.setText(
                f"<b>Modelo Seleccionado:</b> {model_name}<br>"
                f"<b>Fecha:</b> {model_date}<br>"
                f"<b>Métricas:</b> mAP50: {metrics.get('map50', 0):.4f} | "
                f"mAP50-95: {metrics.get('map50_95', 0):.4f} | "
                f"Precision: {metrics.get('precision', 0):.4f} | "
                f"Recall: {metrics.get('recall', 0):.4f}"
            )
    
    def update_recommendation(self):
        """Actualiza la recomendación basada en la comparación actual"""
        recommendation = self.comparison.get("recommendation", "REVISAR")
        self.recommendation_label.setText(f"<b>Recomendación:</b> {recommendation}")
        if "MANTENER" in recommendation:
            self.recommendation_label.setStyleSheet("color: green; font-weight: bold; padding: 10px; background-color: #e8f5e9;")
        elif "REVERTIR" in recommendation:
            self.recommendation_label.setStyleSheet("color: red; font-weight: bold; padding: 10px; background-color: #ffebee;")
        else:
            self.recommendation_label.setStyleSheet("color: orange; font-weight: bold; padding: 10px; background-color: #fff3e0;")
    
    def update_comparison_table(self):
        """Actualiza la tabla de comparación"""
        self.comparison_table.clearContents()
        
        metrics_data = [
            ("mAP50", self.comparison["map50"]),
            ("mAP50-95", self.comparison["map50_95"]),
            ("Precision", self.comparison["precision"]),
            ("Recall", self.comparison["recall"])
        ]
        
        for row, (metric_name, metric_data) in enumerate(metrics_data):
            self.comparison_table.setItem(row, 0, QTableWidgetItem(metric_name))
            self.comparison_table.setItem(row, 1, QTableWidgetItem(f"{metric_data['old']:.4f}"))
            self.comparison_table.setItem(row, 2, QTableWidgetItem(f"{metric_data['new']:.4f}"))
            
            change = metric_data['change']
            change_pct = metric_data['change_percent']
            change_text = f"{change:+.4f} ({change_pct:+.2f}%)"
            change_item = QTableWidgetItem(change_text)
            
            if change > 0:
                change_item.setForeground(QColor("green"))
            elif change < 0:
                change_item.setForeground(QColor("red"))
            
            self.comparison_table.setItem(row, 3, change_item)
        
        self.comparison_table.resizeColumnsToContents()
    
    def update_info_text(self):
        """Actualiza el texto de información adicional"""
        self.info_text.setText(
            f"<b>Análisis:</b><br>"
            f"• mAP50 cambió: {self.comparison['map50']['change']:+.4f} ({self.comparison['map50']['change_percent']:+.2f}%)<br>"
            f"• {'Mejora' if self.comparison['improved'] else 'Pérdida'} detectada<br>"
            f"• {'Mejora significativa' if self.comparison['significant_improvement'] else 'Cambio no significativo'}"
        )
    
    def accept_decision(self, decision: str):
        """Acepta la decisión del usuario"""
        self.decision = decision
        self.selected_model_id = self.model_combo.currentData()
        self.accept()
    
    def get_decision(self) -> Optional[str]:
        """Retorna la decisión del usuario"""
        return self.decision
    
    def get_selected_model_id(self) -> Optional[str]:
        """Retorna el ID del modelo seleccionado para comparar"""
        return self.selected_model_id


class MainWindow(QMainWindow):
    """Ventana principal de TrafficLab Pro"""
    
    def __init__(self):
        super().__init__()
        self.config = get_config_manager()
        self.model_manager = ModelManager()
        self.trainer_manager = TrainerManager()
        self.collab_manager = CollaborativeTrainingManager()
        self.training_thread = None  # Hilo de entrenamiento
        self.dark_mode = False  # Estado del modo oscuro
        
        self.setup_ui()
        self.setup_menus()
        self.setup_statusbar()
        
        self.setWindowTitle("TrafficLab Pro - Suite de Ingeniería de Tránsito AI")
        self.setMinimumSize(1200, 700)  # Tamaño mínimo para evitar compresión
        self.resize(1600, 1000)
        
        # Deshabilitar redimensionamiento desde esquinas (solo permitir desde bordes)
        # Esto se hace estableciendo un tamaño mínimo razonable
        
        # Sincronizar estado de videos si Drive está configurado
        self.sync_drive_status_on_startup()
    
    def setup_ui(self):
        """Configura la interfaz principal"""
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        layout = QVBoxLayout()
        
        # Header moderno con azul más suave
        header_widget = QWidget()
        header_widget.setStyleSheet("""
            QWidget {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:0 #4a90e2, stop:1 #357abd);
                border-radius: 12px;
                padding: 20px;
            }
        """)
        header_layout = QVBoxLayout()
        header_layout.setContentsMargins(20, 20, 20, 20)
        
        # Layout horizontal para título y selector de usuario
        title_layout = QHBoxLayout()
        title_layout.setContentsMargins(0, 0, 0, 0)
        
        # Título a la izquierda
        title = QLabel("🚦 TrafficLab Pro")
        title.setStyleSheet("""
            font-size: 28px; 
            font-weight: 700; 
            color: white;
            padding: 0px;
        """)
        title_layout.addWidget(title)
        title_layout.addStretch()
        
        # Selector de usuario a la derecha
        user_container = QWidget()
        user_container.setStyleSheet("background-color: rgba(255, 255, 255, 0.2); border-radius: 8px; padding: 8px;")
        user_layout = QHBoxLayout()
        user_layout.setContentsMargins(8, 4, 8, 4)
        user_layout.setSpacing(8)
        
        user_label = QLabel("Trabajador:")
        user_label.setStyleSheet("color: white; font-weight: 500; font-size: 12px;")
        user_layout.addWidget(user_label)
        
        self.user_combo = QComboBox()
        self.user_combo.setEditable(False)
        self.user_combo.setMaximumHeight(28)
        self.user_combo.setMinimumWidth(120)
        self.user_combo.setStyleSheet("""
            QComboBox {
                background-color: white;
                border: 1px solid rgba(255, 255, 255, 0.3);
                border-radius: 6px;
                padding: 4px 8px;
                font-size: 12px;
                color: #212529;
            }
            QComboBox:focus {
                border: 2px solid white;
            }
            QComboBox::drop-down {
                border: none;
            }
        """)
        self.user_combo.currentIndexChanged.connect(self.on_user_changed)
        self._update_user_list()
        user_layout.addWidget(self.user_combo)
        
        # Botón para agregar trabajador
        from gui.styles import get_button_style
        add_worker_btn = QPushButton("➕")
        add_worker_btn.setToolTip("Agregar nuevo trabajador")
        add_worker_btn.setMaximumSize(28, 28)
        add_worker_btn.setStyleSheet("""
            QPushButton {
                background-color: rgba(255, 255, 255, 0.3);
                border: 1px solid rgba(255, 255, 255, 0.5);
                border-radius: 6px;
                color: white;
                font-weight: bold;
                font-size: 14px;
            }
            QPushButton:hover {
                background-color: rgba(255, 255, 255, 0.4);
            }
            QPushButton:pressed {
                background-color: rgba(255, 255, 255, 0.5);
            }
        """)
        add_worker_btn.clicked.connect(self.add_new_worker)
        user_layout.addWidget(add_worker_btn)
        
        user_container.setLayout(user_layout)
        title_layout.addWidget(user_container)
        
        header_layout.addLayout(title_layout)
        
        subtitle = QLabel("Suite de Ingeniería de Tránsito AI")
        subtitle.setStyleSheet("""
            font-size: 14px; 
            font-weight: 400; 
            color: rgba(255, 255, 255, 0.9);
            padding: 0px;
        """)
        subtitle.setAlignment(Qt.AlignmentFlag.AlignCenter)
        header_layout.addWidget(subtitle)
        
        header_widget.setLayout(header_layout)
        layout.addWidget(header_widget)
        
        # Tabs para diferentes módulos
        self.tabs = QTabWidget()
        
        # Tab 1: Etiquetado
        self.labeling_tab = LabelingUI()
        self.tabs.addTab(self.labeling_tab, "📝 Etiquetado")
        
        # Tab 2: Entrenamiento
        self.training_tab = self._create_training_tab()
        self.tabs.addTab(self.training_tab, "🚀 Entrenamiento")
        
        # Tab 3: Colaborativo
        self.collab_tab = self._create_collaborative_tab()
        self.tabs.addTab(self.collab_tab, "🤝 Colaborativo")
        
        # Tab 4: Modelos
        self.models_tab = self._create_models_tab()
        self.tabs.addTab(self.models_tab, "📦 Modelos")
        
        # Tab 5: Google Drive
        self.drive_tab = DriveManagerUI(self.trainer_manager.drive_manager)
        self.tabs.addTab(self.drive_tab, "☁️ Drive")
        
        # Tab 6: Automatización IA
        try:
            from gui.ai_automation_ui import AIAutomationUI
            self.ai_tab = AIAutomationUI()
            self.tabs.addTab(self.ai_tab, "🤖 Automatización IA")
            logger.info("Pestaña de Automatización IA cargada correctamente")
        except Exception as e:
            logger.error(f"No se pudo cargar pestaña de Automatización IA: {e}", exc_info=True)
        
        # Tab 7: Análisis de Tráfico
        try:
            from gui.traffic_analysis_ui import TrafficAnalysisUI
            self.analysis_tab = TrafficAnalysisUI()
            self.tabs.addTab(self.analysis_tab, "📊 Análisis de Tráfico")
            logger.info("Pestaña de Análisis de Tráfico cargada correctamente")
        except Exception as e:
            logger.error(f"No se pudo cargar pestaña de Análisis de Tráfico: {e}", exc_info=True)
        
        # Tab 8: Conteo por Gates
        try:
            logger.info("Intentando cargar pestaña de Conteo...")
            from gui.counting_ui import CountingUI
            logger.info("Import de CountingUI exitoso")
            self.counting_tab = CountingUI()
            logger.info("Instancia de CountingUI creada exitosamente")
            self.tabs.addTab(self.counting_tab, "🔢 Conteo")
            logger.info("Pestaña de Conteo agregada correctamente")
        except ImportError as e:
            logger.error(f"Error de importación al cargar pestaña de Conteo: {e}", exc_info=True)
            import traceback
            logger.error(f"Traceback completo:\n{traceback.format_exc()}")
        except Exception as e:
            logger.error(f"No se pudo cargar pestaña de Conteo: {e}", exc_info=True)
            import traceback
            logger.error(f"Traceback completo:\n{traceback.format_exc()}")
            # No fallar la aplicación completa, solo registrar el error
        
        # Tab 9: Benchmark
        try:
            logger.info("Intentando cargar pestaña de Benchmark...")
            from gui.benchmark_ui import BenchmarkUI
            logger.info("Import de BenchmarkUI exitoso")
            self.benchmark_tab = BenchmarkUI()
            logger.info("Instancia de BenchmarkUI creada exitosamente")
            self.tabs.addTab(self.benchmark_tab, "⚡ Benchmark")
            logger.info("Pestaña de Benchmark agregada correctamente")
        except ImportError as e:
            logger.error(f"Error de importación al cargar pestaña de Benchmark: {e}", exc_info=True)
            import traceback
            logger.error(f"Traceback completo:\n{traceback.format_exc()}")
        except Exception as e:
            logger.error(f"No se pudo cargar pestaña de Benchmark: {e}", exc_info=True)
            import traceback
            logger.error(f"Traceback completo:\n{traceback.format_exc()}")
            # No fallar la aplicación completa, solo registrar el error
        
        layout.addWidget(self.tabs)
        central_widget.setLayout(layout)
    
    def _create_training_tab(self) -> QWidget:
        """Crea tab de entrenamiento"""
        widget = QWidget()
        layout = QVBoxLayout()
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(12)
        
        # Monitor de entrenamiento
        self.training_monitor = TrainingMonitor()
        self.training_monitor.training_finished.connect(self.on_training_finished)
        layout.addWidget(self.training_monitor)
        
        # Controles de entrenamiento
        controls_layout = QHBoxLayout()
        
        from gui.styles import get_button_style
        
        self.start_training_btn = QPushButton("🚀 Iniciar Entrenamiento")
        self.start_training_btn.clicked.connect(self.start_training)
        self.start_training_btn.setToolTip("Inicia un nuevo entrenamiento desde cero usando el modelo base seleccionado")
        self.start_training_btn.setStyleSheet(get_button_style('primary', 'medium'))
        controls_layout.addWidget(self.start_training_btn)
        
        self.continue_training_btn = QPushButton("🔄 Continuar Entrenamiento")
        self.continue_training_btn.clicked.connect(self.continue_training)
        self.continue_training_btn.setToolTip("Continúa el entrenamiento desde un checkpoint existente (fine-tuning)")
        self.continue_training_btn.setStyleSheet(get_button_style('secondary', 'medium'))
        controls_layout.addWidget(self.continue_training_btn)
        
        self.distribute_btn = QPushButton("📊 Distribuir Dataset")
        self.distribute_btn.clicked.connect(self.distribute_dataset)
        self.distribute_btn.setToolTip("Distribuye frames y labels de datasets_anotaciones a roboflow_dataset (train/val/test)")
        self.distribute_btn.setStyleSheet(get_button_style('outline', 'medium'))
        controls_layout.addWidget(self.distribute_btn)
        
        self.restore_dataset_btn = QPushButton("📦 Restaurar Dataset Anterior")
        self.restore_dataset_btn.clicked.connect(self.restore_previous_dataset)
        self.restore_dataset_btn.setToolTip("Restaura un dataset anterior desde los backups guardados")
        self.restore_dataset_btn.setStyleSheet(get_button_style('outline', 'medium'))
        controls_layout.addWidget(self.restore_dataset_btn)
        
        layout.addLayout(controls_layout)
        layout.addStretch()
        
        widget.setLayout(layout)
        return widget
    
    def _create_collaborative_tab(self) -> QWidget:
        """Crea tab de trabajo colaborativo"""
        widget = QWidget()
        layout = QVBoxLayout()
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(12)
        
        # Título
        title = QLabel("Trabajo Colaborativo")
        title.setStyleSheet("font-size: 18px; font-weight: bold;")
        layout.addWidget(title)
        
        # Botones
        submit_btn = QPushButton("📤 Enviar Modelo")
        submit_btn.clicked.connect(self.submit_model)
        layout.addWidget(submit_btn)
        
        view_btn = QPushButton("📥 Ver Modelos Recibidos")
        view_btn.clicked.connect(self.view_received_models)
        layout.addWidget(view_btn)
        
        combine_btn = QPushButton("🔗 Combinar Modelos")
        combine_btn.clicked.connect(self.combine_models)
        layout.addWidget(combine_btn)
        
        layout.addStretch()
        
        widget.setLayout(layout)
        return widget
    
    def _create_models_tab(self) -> QWidget:
        """Crea tab de gestión de modelos"""
        widget = QWidget()
        layout = QVBoxLayout()
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(12)
        
        # Título
        title = QLabel("Gestión de Modelos")
        title.setStyleSheet("font-size: 18px; font-weight: bold;")
        layout.addWidget(title)
        
        # Barra de herramientas
        toolbar_layout = QHBoxLayout()
        
        from gui.styles import get_button_style
        
        refresh_btn = QPushButton("🔄 Actualizar Lista")
        refresh_btn.clicked.connect(self.refresh_models_table)
        refresh_btn.setToolTip("Actualiza la lista de modelos escaneando runs/*/weights/best.pt")
        refresh_btn.setStyleSheet(get_button_style('outline', 'medium'))
        toolbar_layout.addWidget(refresh_btn)
        
        config_drive_btn = QPushButton("⚙️ Configurar Google Drive")
        config_drive_btn.clicked.connect(self.configure_drive)
        config_drive_btn.setToolTip("Configura las credenciales y folder_id de Google Drive para sincronización")
        config_drive_btn.setStyleSheet(get_button_style('outline', 'medium'))
        toolbar_layout.addWidget(config_drive_btn)
        
        sync_btn = QPushButton("☁️ Sincronizar con Drive")
        sync_btn.clicked.connect(self.sync_drive)
        sync_btn.setToolTip("Sincroniza modelos entre local y Google Drive")
        sync_btn.setStyleSheet(get_button_style('primary', 'medium'))
        toolbar_layout.addWidget(sync_btn)
        
        favorites_btn = QPushButton("⭐ Gestionar Favoritos")
        favorites_btn.clicked.connect(self.manage_favorites)
        favorites_btn.setToolTip("Gestiona tus modelos favoritos para acceso rápido")
        favorites_btn.setStyleSheet(get_button_style('secondary', 'medium'))
        toolbar_layout.addWidget(favorites_btn)
        
        toolbar_layout.addStretch()
        
        # Estado de Google Drive
        self.drive_status_label = QLabel("Estado Drive: No configurado")
        self.drive_status_label.setStyleSheet("color: gray;")
        toolbar_layout.addWidget(self.drive_status_label)
        
        layout.addLayout(toolbar_layout)
        
        # Filtros
        filters_layout = QHBoxLayout()
        self.only_favorites_checkbox = QCheckBox("Solo Favoritos")
        self.only_favorites_checkbox.stateChanged.connect(self.refresh_models_table)
        filters_layout.addWidget(self.only_favorites_checkbox)
        filters_layout.addStretch()
        layout.addLayout(filters_layout)
        
        # Tabla de modelos con estilo moderno
        self.models_table = QTableWidget()
        self.models_table.setColumnCount(8)
        self.models_table.setHorizontalHeaderLabels([
            "⭐", "Nombre", "Experimento", "mAP50", "mAP50-95", 
            "Precision", "Recall", "Fecha"
        ])
        self.models_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.models_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.models_table.setAlternatingRowColors(True)
        self.models_table.setStyleSheet("""
            QTableWidget {
                background-color: #ffffff;
                border: 1px solid #dee2e6;
                border-radius: 8px;
                gridline-color: #e9ecef;
                selection-background-color: #cfe2ff;
            }
            QTableWidget::item {
                padding: 10px;
                border: none;
            }
            QTableWidget::item:selected {
                background-color: #cfe2ff;
                color: #212529;
            }
            QTableWidget::item:hover {
                background-color: #f8f9fa;
            }
            QHeaderView::section {
                background-color: #f1f3f5;
                color: #212529;
                padding: 12px;
                border: none;
                border-bottom: 2px solid #dee2e6;
                font-weight: 600;
                font-size: 12px;
            }
        """)
        layout.addWidget(self.models_table)
        
        widget.setLayout(layout)
        
        # Cargar modelos al abrir la pestaña
        self.refresh_models_table()
        self.update_drive_status()
        
        return widget
    
    def setup_menus(self):
        """Configura menús"""
        menubar = self.menuBar()
        
        # Menú Archivo
        file_menu = menubar.addMenu("Archivo")
        
        exit_action = QAction("Salir", self)
        exit_action.setShortcut("Ctrl+Q")
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)
        
        # Menú Configuración
        config_menu = menubar.addMenu("Configuración")
        
        # Toggle modo oscuro
        dark_mode_action = QAction("🌙 Modo Oscuro", self)
        dark_mode_action.setCheckable(True)
        dark_mode_action.setChecked(self.dark_mode)
        dark_mode_action.triggered.connect(self.toggle_dark_mode)
        config_menu.addAction(dark_mode_action)
        
        config_menu.addSeparator()
        
        settings_action = QAction("Ajustes", self)
        settings_action.triggered.connect(self.show_settings)
        config_menu.addAction(settings_action)
        
        # Menú Ayuda
        help_menu = menubar.addMenu("Ayuda")
        
        about_action = QAction("Acerca de", self)
        about_action.triggered.connect(self.show_about)
        help_menu.addAction(about_action)
    
    def setup_statusbar(self):
        """Configura barra de estado"""
        self.statusBar().showMessage("Listo")
    
    def toggle_dark_mode(self, checked: bool):
        """Alterna entre modo claro y oscuro"""
        from gui.styles import DARK_STYLE, GLOBAL_STYLE, DARK_PANEL_STYLE, PANEL_STYLE
        from PyQt6.QtWidgets import QApplication
        
        self.dark_mode = checked
        
        # Aplicar estilo según el modo
        if self.dark_mode:
            QApplication.instance().setStyleSheet(DARK_STYLE)
            # Actualizar header
            self._update_header_style(True)
            # Actualizar paneles en labeling_ui
            self._update_panels_style(True)
        else:
            QApplication.instance().setStyleSheet(GLOBAL_STYLE)
            # Actualizar header
            self._update_header_style(False)
            # Actualizar paneles en labeling_ui
            self._update_panels_style(False)
    
    def _update_header_style(self, dark: bool):
        """Actualiza el estilo del header según el modo"""
        # Buscar el header widget y actualizar su estilo
        for widget in self.findChildren(QWidget):
            if hasattr(widget, 'styleSheet') and 'qlineargradient' in widget.styleSheet():
                if dark:
                    widget.setStyleSheet("""
                        QWidget {
                            background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                                stop:0 #5a9de8, stop:1 #4a8dd8);
                            border-radius: 12px;
                            padding: 20px;
                        }
                    """)
                else:
                    widget.setStyleSheet("""
                        QWidget {
                            background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                                stop:0 #4a90e2, stop:1 #357abd);
                            border-radius: 12px;
                            padding: 20px;
                        }
                    """)
                break
    
    def _update_panels_style(self, dark: bool):
        """Actualiza el estilo de los paneles según el modo"""
        from gui.styles import DARK_PANEL_STYLE, PANEL_STYLE
        
        # Actualizar paneles en la pestaña de etiquetado
        if hasattr(self, 'labeling_tab'):
            style = DARK_PANEL_STYLE if dark else PANEL_STYLE
            # Buscar paneles con PANEL_STYLE
            for widget in self.labeling_tab.findChildren(QWidget):
                if hasattr(widget, 'styleSheet') and 'background-color: #ffffff' in widget.styleSheet():
                    widget.setStyleSheet(style)
    
    def start_training(self):
        """Inicia entrenamiento"""
        # Obtener frames aceptados desde datasets_anotaciones/
        frames_dir = self.config.get_path("frames_aceptados")
        
        if not frames_dir.exists():
            QMessageBox.warning(
                self, 
                "Advertencia", 
                f"La carpeta 'datasets_anotaciones' no existe.\n"
                "Acepta frames en la pestaña de Etiquetado primero."
            )
            return
        
        # Buscar frames en la carpeta
        frame_files = list(frames_dir.glob("*.jpg")) + list(frames_dir.glob("*.png"))
        
        if not frame_files:
            QMessageBox.warning(
                self,
                "Advertencia",
                f"No hay frames aceptados en 'datasets_anotaciones'.\n"
                "Acepta frames en la pestaña de Etiquetado primero."
            )
            return
        
        # Verificar que hay labels correspondientes
        labels_dir = frames_dir
        frames_with_labels = []
        for frame_file in frame_files:
            label_file = frame_file.with_suffix('.txt')
            if label_file.exists():
                frames_with_labels.append(frame_file)
        
        if not frames_with_labels:
            QMessageBox.warning(
                self,
                "Advertencia",
                f"No se encontraron labels (.txt) para los frames.\n"
                "Asegúrate de que los frames tengan sus anotaciones."
            )
            return
        
        # Obtener porcentajes de distribución desde configuración
        train_percent = self.config.get("dataset_distribution.train_percent", 70)
        val_percent = self.config.get("dataset_distribution.val_percent", 20)
        test_percent = self.config.get("dataset_distribution.test_percent", 10)
        
        # Preguntar al usuario si quiere usar todos los frames o seleccionar
        reply = QMessageBox.question(
            self,
            "Confirmar Entrenamiento",
            f"Se encontraron {len(frames_with_labels)} frames con labels.\n\n"
            f"¿Deseas usar todos para entrenar?\n\n"
            f"Se distribuirán en:\n"
            f"  - Train: {train_percent}%\n"
            f"  - Val: {val_percent}%\n"
            f"  - Test: {test_percent}%",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
        )
        
        if reply != QMessageBox.StandardButton.Yes:
            return
        
        # Directorio de dataset (dentro del proyecto)
        output_dataset = self.config.get_path("dataset_folder")
        output_dataset.mkdir(parents=True, exist_ok=True)
        
        # Distribuir dataset con porcentajes configurables
        try:
            stats = self.trainer_manager.distribute_dataset(
                frames_dir,
                labels_dir,
                output_dataset,
                train_percent=train_percent,
                val_percent=val_percent,
                test_percent=test_percent
            )
            
            if stats['train'] == 0:
                QMessageBox.warning(self, "Advertencia", "No se pudo distribuir el dataset")
                return
            
            QMessageBox.information(
                self,
                "Dataset Distribuido",
                f"Dataset distribuido exitosamente:\n"
                f"Train: {stats['train']} frames ({train_percent}%)\n"
                f"Val: {stats['val']} frames ({val_percent}%)\n"
                f"Test: {stats['test']} frames ({test_percent}%)\n\n"
                f"Ubicación: {output_dataset}"
            )
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Error al distribuir dataset:\n{e}")
            return
        
        # Crear backup del dataset ANTES de entrenar (si existe)
        from core.dataset_backup_manager import DatasetBackupManager
        project_root = Path(__file__).parent.parent
        backup_manager = DatasetBackupManager(project_root)
        
        if output_dataset.exists():
            # Verificar que tiene estructura de dataset (train/val/test)
            has_structure = (output_dataset / "train" / "images").exists() or (output_dataset / "train").exists()
            if has_structure:
                # Obtener métricas del último modelo si existen
                last_metrics = backup_manager.get_last_model_metrics()
                try:
                    backup_id = backup_manager.create_backup(output_dataset, last_metrics)
                    logger.info(f"Respaldo creado antes de entrenar: {backup_id}")
                except Exception as e:
                    logger.warning(f"Error al crear backup antes de entrenar: {e}")
        
        # Verificar que el dataset existe y tiene estructura correcta
        if not output_dataset.exists():
            QMessageBox.critical(
                self,
                "Error",
                f"El directorio del dataset no existe:\n{output_dataset}\n\n"
                f"Por favor, distribuye el dataset primero usando el botón 'Distribuir Dataset'."
            )
            return
        
        # Verificar estructura del dataset
        train_images = output_dataset / "train" / "images"
        val_images = output_dataset / "val" / "images"
        test_images = output_dataset / "test" / "images"
        
        if not train_images.exists():
            QMessageBox.critical(
                self,
                "Error",
                f"El dataset no tiene la estructura correcta.\n\n"
                f"Falta: {train_images}\n\n"
                f"Por favor, distribuye el dataset primero usando el botón 'Distribuir Dataset'."
            )
            return
        
        if not val_images.exists():
            QMessageBox.critical(
                self,
                "Error",
                f"El dataset no tiene la estructura correcta.\n\n"
                f"Falta: {val_images}\n\n"
                f"Por favor, distribuye el dataset primero usando el botón 'Distribuir Dataset'."
            )
            return
        
        # Crear data.yaml con validación
        classes = self.config.get("classes.custom_classes", ['Auto', 'Bus', 'Camion', 'Ciclista', 'Moto', 'Peaton'])
        try:
            data_yaml = self.trainer_manager.create_data_yaml(
                output_dataset, classes, output_dataset / "data.yaml"
            )
        except (FileNotFoundError, ValueError) as e:
            QMessageBox.critical(
                self,
                "Error en Dataset",
                f"Error al crear data.yaml:\n\n{str(e)}\n\n"
                f"Por favor, verifica que el dataset esté correctamente distribuido."
            )
            return
        
        # Obtener modelo base
        model_path = self.labeling_tab.current_model_path
        if not model_path:
            # Intentar obtener del combo de modelos
            model_path = self.labeling_tab.model_combo.currentData()
            if not model_path:
                QMessageBox.warning(self, "Advertencia", "Selecciona un modelo base en la pestaña de Etiquetado")
                return
        
        # Crear nombre de experimento para predecir el directorio de resultados
        experiment_name = f"trafficlab_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        # Predecir directorio de resultados (YOLO guarda en trafficlab_pro/runs/experiment_name)
        # Obtener directorio del proyecto (trafficlab_pro)
        project_root = Path(__file__).parent.parent
        runs_dir = project_root / "runs"
        save_dir = runs_dir / experiment_name
        save_dir.mkdir(parents=True, exist_ok=True)
        
        # Iniciar monitoreo ANTES del entrenamiento
        try:
            self.training_monitor.start_monitoring(str(save_dir))
            logger.info(f"Monitoreo iniciado en: {save_dir}")
        except Exception as e:
            logger.warning(f"Error al iniciar monitoreo: {e}")
            self.statusBar().showMessage(f"Error al iniciar monitoreo: {e}", 5000)
        
        # Crear y configurar hilo de entrenamiento
        self.training_thread = TrainingThread(
            self.trainer_manager,
            model_path,
            str(data_yaml)
        )
        
        # Conectar señales
        self.training_thread.finished.connect(self.on_training_finished_thread)
        self.training_thread.error.connect(self.on_training_error)
        
        # Iniciar entrenamiento en hilo separado
        self.training_thread.start()
        
        # Deshabilitar botones durante entrenamiento
        self.start_training_btn.setEnabled(False)
        self.continue_training_btn.setEnabled(False)
        self.statusBar().showMessage("Entrenamiento iniciado en segundo plano...", 0)
        
        QMessageBox.information(
            self,
            "Entrenamiento Iniciado",
            f"Entrenamiento iniciado en segundo plano.\n\n"
            f"Frames: {stats['train']} train / {stats['val']} val / {stats['test']} test\n"
            f"Modelo base: {Path(model_path).name}\n"
            f"Dataset: {output_dataset.name}\n\n"
            f"Puedes seguir usando la aplicación mientras entrena.\n"
            f"El progreso se mostrará en el monitor de entrenamiento."
        )
    
    def on_training_finished_thread(self, result: Dict):
        """Maneja finalización del entrenamiento desde el hilo"""
        try:
            # Importar al inicio para evitar UnboundLocalError
            from core.dataset_backup_manager import DatasetBackupManager
            
            self.start_training_btn.setEnabled(True)
            self.continue_training_btn.setEnabled(True)
            self.statusBar().showMessage("Entrenamiento completado", 5000)
            
            metrics = result.get('metrics', {})
            model_path = result.get('model_path', 'N/A')
            
            # Actualizar monitoreo con el directorio real
            save_dir = result.get('save_dir')
            if save_dir and isinstance(save_dir, (str, Path)):
                try:
                    self.training_monitor.start_monitoring(save_dir)
                except Exception as e:
                    logger.warning(f"Error al actualizar monitoreo: {e}")
            
            # Obtener backup manager
            project_root = Path(__file__).parent.parent
            backup_manager = DatasetBackupManager(project_root)
            
            # Guardar métricas del nuevo modelo en el historial
            if metrics.get('map50') is not None:
                try:
                    experiment_name = result.get('experiment_name', f"model_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
                    backup_manager.save_model_metrics(model_path, metrics, experiment_name)
                    logger.info(f"Modelo guardado en historial: {experiment_name}")
                except Exception as e:
                    logger.warning(f"Error al guardar métricas del modelo: {e}")
            
            # Obtener métricas del último modelo (ahora desde el historial)
            last_metrics = backup_manager.get_last_model_metrics()
            
            # Procesar feedback loop si está habilitado
            feedback_result = result.get('feedback_result')
            if feedback_result == 'negativo' and result.get('feedback', {}).get('requires_user_confirmation'):
                # Mostrar diálogo de confirmación para resultado negativo
                from PyQt6.QtWidgets import QMessageBox
                
                comparison = result.get('feedback', {}).get('comparison', {})
                map50_change = comparison.get('map50', {}).get('change', 0)
                
                reply = QMessageBox.question(
                    self,
                    "Resultado Negativo Detectado",
                    f"El modelo entrenado empeoró respecto al anterior:\n\n"
                    f"Cambio en mAP50: {map50_change:.4f} ({comparison.get('map50', {}).get('change_percent', 0):.1f}%)\n\n"
                    f"¿Deseas regresar los frames problemáticos al Dataset Interno?\n\n"
                    f"Esto moverá los frames del último entrenamiento de vuelta a 'datasets_anotaciones/' "
                    f"para revisión manual.",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.No
                )
                
                if reply == QMessageBox.StandardButton.Yes:
                    # Usuario confirmó: procesar resultado negativo
                    try:
                        feedback_result_processed = self.trainer_manager.feedback_manager.process_negative_result(
                            metrics,
                            model_path,
                            result.get('experiment_name'),
                            user_confirmed=True
                        )
                        logger.info("Usuario confirmó regresar frames problemáticos")
                        QMessageBox.information(
                            self,
                            "Frames Regresados",
                            "Los frames problemáticos han sido regresados al Dataset Interno para revisión."
                        )
                    except Exception as e:
                        logger.error(f"Error al procesar resultado negativo: {e}")
                        QMessageBox.warning(
                            self,
                            "Error",
                            f"Error al regresar frames: {e}"
                        )
                else:
                    logger.info("Usuario decidió mantener el modelo a pesar del resultado negativo")
            
            # Si hay métricas anteriores, comparar
            if last_metrics and metrics.get('map50') is not None:
                try:
                    # Obtener modelo anterior por defecto
                    previous_model = backup_manager.get_previous_model()
                    if previous_model:
                        old_metrics = previous_model.get("metrics", {})
                    else:
                        old_metrics = last_metrics
                    
                    comparison = backup_manager.compare_metrics(old_metrics, metrics)
                    
                    # Mostrar diálogo de comparación con selector de modelo
                    dialog = MetricsComparisonDialog(comparison, backup_manager, metrics, self)
                    if dialog.exec() == QDialog.DialogCode.Accepted:
                        decision = dialog.get_decision()
                        
                        if decision == "revert":
                            # Restaurar dataset anterior
                            output_dataset = self.config.get_path("dataset_folder")
                            last_backup = backup_manager.get_last_backup()
                            
                            if last_backup:
                                if backup_manager.restore_backup(last_backup["id"], output_dataset):
                                    QMessageBox.information(
                                        self,
                                        "Dataset Restaurado",
                                        f"Dataset anterior restaurado exitosamente.\n\n"
                                        f"El nuevo dataset se descartó debido a la pérdida de métricas.\n\n"
                                        f"Respaldo restaurado: {last_backup['id']}"
                                    )
                                else:
                                    QMessageBox.warning(
                                        self,
                                        "Error",
                                        "No se pudo restaurar el dataset anterior."
                                    )
                        elif decision == "keep":
                            # Las métricas ya se guardaron en el historial arriba
                            selected_model_id = dialog.get_selected_model_id()
                            selected_model = backup_manager.get_model_by_id(selected_model_id) if selected_model_id else None
                            
                            if selected_model:
                                old_map50 = selected_model.get("metrics", {}).get("map50", 0)
                            else:
                                old_map50 = old_metrics.get('map50', 0)
                            
                            QMessageBox.information(
                                self,
                                "Dataset Confirmado",
                                f"El nuevo dataset se mantiene.\n\n"
                                f"Las métricas mejoraron o se mantuvieron estables.\n\n"
                                f"mAP50: {metrics.get('map50', 0):.4f} (anterior: {old_map50:.4f})"
                            )
                except Exception as e:
                    logger.error(f"Error al comparar métricas: {e}", exc_info=True)
                    # Continuar sin comparación si hay error
            else:
                # Primera vez, las métricas ya se guardaron arriba
                logger.info("Primer modelo entrenado, métricas guardadas en historial")
            
            # Mostrar métricas
            QMessageBox.information(
                self,
                "Entrenamiento Completado",
                f"Entrenamiento finalizado exitosamente.\n\n"
                f"mAP50: {metrics.get('map50', 0):.4f}\n"
                f"mAP50-95: {metrics.get('map50_95', 0):.4f}\n"
                f"Precision: {metrics.get('precision', 0):.4f}\n"
                f"Recall: {metrics.get('recall', 0):.4f}\n\n"
                f"Modelo guardado en:\n{model_path}"
            )
            
            # Comparar y subir si mejora
            if model_path != 'N/A':
                try:
                    self.trainer_manager.compare_and_upload(
                        model_path,
                        metrics,
                        user_name="usuario"
                    )
                except Exception as e:
                    logger.warning(f"Error al comparar/subir modelo: {e}")
        except Exception as e:
            logger.error(f"Error crítico en on_training_finished_thread: {e}", exc_info=True)
            # Asegurar que los botones se habiliten incluso si hay error
            self.start_training_btn.setEnabled(True)
            self.continue_training_btn.setEnabled(True)
            self.statusBar().showMessage("Entrenamiento completado (con errores)", 5000)
            
            # Mostrar mensaje de error al usuario
            QMessageBox.warning(
                self,
                "Error al procesar resultados",
                f"El entrenamiento completó, pero hubo un error al procesar los resultados:\n\n{str(e)}\n\n"
                f"Revisa los logs para más detalles."
            )
    
    def continue_training(self):
        """Continúa entrenamiento desde un checkpoint con fine-tuning"""
        # Verificar que hay dataset distribuido
        output_dataset = self.config.get_path("dataset_folder")
        
        # Verificar que el dataset existe y tiene estructura correcta
        if not output_dataset.exists():
            QMessageBox.critical(
                self,
                "Error",
                f"El directorio del dataset no existe:\n{output_dataset}\n\n"
                f"Por favor, distribuye el dataset primero usando el botón 'Distribuir Dataset'."
            )
            return
        
        # Verificar estructura del dataset
        train_images = output_dataset / "train" / "images"
        val_images = output_dataset / "val" / "images"
        test_images = output_dataset / "test" / "images"
        
        if not train_images.exists() or not val_images.exists():
            QMessageBox.critical(
                self,
                "Error",
                f"El dataset no tiene la estructura correcta.\n\n"
                f"Faltan carpetas: train/images o val/images\n\n"
                f"Por favor, distribuye el dataset primero usando el botón 'Distribuir Dataset'."
            )
            return
        
        # Regenerar data.yaml para asegurar rutas correctas
        data_yaml = output_dataset / "data.yaml"
        classes = self.config.get("classes.custom_classes", ['Auto', 'Bus', 'Camion', 'Ciclista', 'Moto', 'Peaton'])
        try:
            data_yaml = self.trainer_manager.create_data_yaml(
                output_dataset, classes, data_yaml
            )
        except (FileNotFoundError, ValueError) as e:
            QMessageBox.critical(
                self,
                "Error en Dataset",
                f"Error al crear data.yaml:\n\n{str(e)}\n\n"
                f"Por favor, verifica que el dataset esté correctamente distribuido."
            )
            return
        
        # Crear backup del dataset ANTES de continuar entrenamiento (si existe)
        from core.dataset_backup_manager import DatasetBackupManager
        project_root = Path(__file__).parent.parent
        backup_manager = DatasetBackupManager(project_root)
        
        if output_dataset.exists():
            # Verificar que tiene estructura de dataset (train/val/test)
            has_structure = (output_dataset / "train" / "images").exists() or (output_dataset / "train").exists()
            if has_structure:
                # Obtener métricas del último modelo si existen
                last_metrics = backup_manager.get_last_model_metrics()
                try:
                    backup_id = backup_manager.create_backup(output_dataset, last_metrics)
                    logger.info(f"Respaldo creado antes de continuar entrenamiento: {backup_id}")
                except Exception as e:
                    logger.warning(f"Error al crear backup antes de continuar entrenamiento: {e}")
        
        # Mostrar diálogo para seleccionar checkpoint y learning rate
        dialog = ContinueTrainingDialog(self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        
        checkpoint_path, learning_rate = dialog.get_checkpoint_and_lr()
        
        # Crear nombre de experimento
        experiment_name = f"trafficlab_continue_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        # Predecir directorio de resultados
        project_root = Path(__file__).parent.parent
        save_dir = project_root / "runs" / experiment_name
        save_dir.mkdir(parents=True, exist_ok=True)
        
        # Iniciar monitoreo ANTES del entrenamiento
        try:
            self.training_monitor.start_monitoring(str(save_dir))
        except Exception as e:
            self.statusBar().showMessage(f"Error al iniciar monitoreo: {e}", 5000)
        
        # Crear y configurar hilo de entrenamiento
        self.training_thread = TrainingThread(
            self.trainer_manager,
            checkpoint_path,  # Usar checkpoint como modelo base
            str(data_yaml),
            checkpoint_path=checkpoint_path,
            learning_rate=learning_rate
        )
        
        # Conectar señales
        self.training_thread.finished.connect(self.on_training_finished_thread)
        self.training_thread.error.connect(self.on_training_error)
        
        # Iniciar entrenamiento en hilo separado
        self.training_thread.start()
        
        # Deshabilitar botones durante entrenamiento
        self.start_training_btn.setEnabled(False)
        self.continue_training_btn.setEnabled(False)
        self.statusBar().showMessage("Fine-tuning iniciado en segundo plano...", 0)
        
        QMessageBox.information(
            self,
            "Fine-tuning Iniciado",
            f"Continuando entrenamiento desde:\n{Path(checkpoint_path).name}\n\n"
            f"Learning Rate: {learning_rate}\n\n"
            f"Puedes seguir usando la aplicación mientras entrena.\n"
            f"El progreso se mostrará en el monitor de entrenamiento."
        )
    
    def on_training_error(self, error_msg: str):
        """Maneja errores del entrenamiento"""
        self.start_training_btn.setEnabled(True)
        self.continue_training_btn.setEnabled(True)
        self.statusBar().showMessage("Error en entrenamiento", 5000)
        QMessageBox.critical(
            self, 
            "Error en Entrenamiento", 
            f"Error durante el entrenamiento:\n\n{error_msg}"
        )
    
    def restore_previous_dataset(self):
        """Restaura el dataset anterior manualmente"""
        from core.dataset_backup_manager import DatasetBackupManager
        
        project_root = Path(__file__).parent.parent
        backup_manager = DatasetBackupManager(project_root)
        
        last_backup = backup_manager.get_last_backup()
        
        if not last_backup:
            QMessageBox.warning(
                self,
                "Advertencia",
                "No hay respaldos disponibles.\n\n"
                "Los respaldos se crean automáticamente cuando distribuyes un nuevo dataset."
            )
            return
        
        # Mostrar información del respaldo
        backup_info = f"<b>Respaldo:</b> {last_backup['id']}<br>"
        backup_info += f"<b>Fecha:</b> {last_backup['date']}<br>"
        if last_backup.get('stats'):
            stats = last_backup['stats']
            backup_info += f"<b>Estadísticas:</b><br>"
            backup_info += f"  • Train: {stats.get('train_images', 0)} imágenes<br>"
            backup_info += f"  • Val: {stats.get('val_images', 0)} imágenes<br>"
            backup_info += f"  • Test: {stats.get('test_images', 0)} imágenes<br>"
        
        reply = QMessageBox.question(
            self,
            "Confirmar Restauración",
            f"¿Restaurar dataset desde respaldo?\n\n{backup_info}\n\n"
            f"Esto reemplazará el dataset actual.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
        )
        
        if reply == QMessageBox.StandardButton.Yes:
            output_dataset = self.config.get_path("dataset_folder")
            if backup_manager.restore_backup(last_backup["id"], output_dataset):
                QMessageBox.information(
                    self,
                    "Éxito",
                    f"Dataset restaurado exitosamente desde:\n{last_backup['id']}\n\n"
                    f"El dataset actual ha sido reemplazado por el respaldo."
                )
            else:
                QMessageBox.critical(
                    self,
                    "Error",
                    "No se pudo restaurar el dataset.\n\n"
                    "Verifica que el respaldo existe y que tienes permisos de escritura."
                )
    
    def restore_previous_dataset(self):
        """Restaura el dataset anterior manualmente"""
        from core.dataset_backup_manager import DatasetBackupManager
        
        project_root = Path(__file__).parent.parent
        backup_manager = DatasetBackupManager(project_root)
        
        last_backup = backup_manager.get_last_backup()
        
        if not last_backup:
            QMessageBox.warning(
                self,
                "Advertencia",
                "No hay respaldos disponibles.\n\n"
                "Los respaldos se crean automáticamente cuando distribuyes un nuevo dataset."
            )
            return
        
        # Mostrar información del respaldo
        backup_info = f"<b>Respaldo:</b> {last_backup['id']}<br>"
        backup_info += f"<b>Fecha:</b> {last_backup['date']}<br>"
        if last_backup.get('stats'):
            stats = last_backup['stats']
            backup_info += f"<b>Estadísticas:</b><br>"
            backup_info += f"  • Train: {stats.get('train_images', 0)} imágenes<br>"
            backup_info += f"  • Val: {stats.get('val_images', 0)} imágenes<br>"
            backup_info += f"  • Test: {stats.get('test_images', 0)} imágenes<br>"
        
        reply = QMessageBox.question(
            self,
            "Confirmar Restauración",
            f"¿Restaurar dataset desde respaldo?\n\n{backup_info}\n\n"
            f"Esto reemplazará el dataset actual.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
        )
        
        if reply == QMessageBox.StandardButton.Yes:
            output_dataset = self.config.get_path("dataset_folder")
            if backup_manager.restore_backup(last_backup["id"], output_dataset):
                QMessageBox.information(
                    self,
                    "Éxito",
                    f"Dataset restaurado exitosamente desde:\n{last_backup['id']}\n\n"
                    f"El dataset actual ha sido reemplazado por el respaldo."
                )
            else:
                QMessageBox.critical(
                    self,
                    "Error",
                    "No se pudo restaurar el dataset.\n\n"
                    "Verifica que el respaldo existe y que tienes permisos de escritura."
                )
    
    def on_training_finished(self, metrics: Dict):
        """Maneja finalización de entrenamiento desde el monitor"""
        # Este método se llama cuando el monitor detecta que terminó
        # Ya se maneja en on_training_finished_thread, pero lo dejamos por compatibilidad
        pass
    
    def distribute_dataset(self):
        """Distribuye dataset automáticamente desde datasets_anotaciones a roboflow_dataset"""
        # Obtener carpeta de frames aceptados (datasets_anotaciones)
        frames_dir = self.config.get_path("frames_aceptados")
        
        if not frames_dir.exists():
            QMessageBox.warning(
                self,
                "Advertencia",
                f"La carpeta 'datasets_anotaciones' no existe.\n"
                "Acepta frames en la pestaña de Etiquetado primero."
            )
            return
        
        # Buscar frames en la carpeta
        frame_files = list(frames_dir.glob("*.jpg")) + list(frames_dir.glob("*.png"))
        
        if not frame_files:
            QMessageBox.warning(
                self,
                "Advertencia",
                "No hay frames aceptados en 'datasets_anotaciones'.\n"
                "Acepta frames en la pestaña de Etiquetado primero."
            )
            return
        
        # Verificar que hay labels correspondientes
        frames_with_labels = []
        for frame_file in frame_files:
            label_file = frame_file.with_suffix('.txt')
            if label_file.exists():
                frames_with_labels.append(frame_file)
        
        if not frames_with_labels:
            QMessageBox.warning(
                self,
                "Advertencia",
                "No se encontraron labels (.txt) para los frames.\n"
                "Asegúrate de que los frames tengan sus anotaciones."
            )
            return
        
        # Obtener porcentajes actuales de configuración
        current_train = self.config.get("dataset_distribution.train_percent", 70)
        current_val = self.config.get("dataset_distribution.val_percent", 20)
        current_test = self.config.get("dataset_distribution.test_percent", 10)
        
        # Mostrar diálogo para configurar distribución
        dialog = DatasetDistributionDialog(len(frames_with_labels), self)
        dialog.train_spin.setValue(current_train)
        dialog.val_spin.setValue(current_val)
        dialog.test_spin.setValue(current_test)
        
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        
        # Obtener porcentajes del diálogo
        percentages = dialog.get_percentages()
        train_percent = percentages['train']
        val_percent = percentages['val']
        test_percent = percentages['test']
        
        # Validar que sumen 100%
        if train_percent + val_percent + test_percent != 100:
            QMessageBox.warning(
                self,
                "Error",
                f"Los porcentajes deben sumar 100%.\n"
                f"Actual: {train_percent + val_percent + test_percent}%"
            )
            return
        
        # Guardar porcentajes en configuración
        self.config.set("dataset_distribution.train_percent", train_percent)
        self.config.set("dataset_distribution.val_percent", val_percent)
        self.config.set("dataset_distribution.test_percent", test_percent)
        
        # Directorio de destino (roboflow_dataset)
        output_dataset = self.config.get_path("dataset_folder")
        output_dataset.mkdir(parents=True, exist_ok=True)
        
        # Confirmar distribución
        reply = QMessageBox.question(
            self,
            "Confirmar Distribución",
            f"Se distribuirán {len(frames_with_labels)} frames:\n\n"
            f"  - Train: {train_percent}%\n"
            f"  - Val: {val_percent}%\n"
            f"  - Test: {test_percent}%\n\n"
            f"Destino: {output_dataset}\n\n"
            f"¿Continuar?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
        )
        
        if reply != QMessageBox.StandardButton.Yes:
            return
        
        # Distribuir dataset
        try:
            stats = self.trainer_manager.distribute_dataset(
                frames_dir,  # Frames y labels están en la misma carpeta
                frames_dir,  # Labels también están aquí
                output_dataset,
                train_percent=train_percent,
                val_percent=val_percent,
                test_percent=test_percent
            )
            
            if stats['train'] == 0:
                QMessageBox.warning(self, "Advertencia", "No se pudo distribuir el dataset")
                return
            
            QMessageBox.information(
                self,
                "Distribución Completada",
                f"Dataset distribuido exitosamente:\n\n"
                f"Train: {stats['train']} frames ({train_percent}%)\n"
                f"Val: {stats['val']} frames ({val_percent}%)\n"
                f"Test: {stats['test']} frames ({test_percent}%)\n\n"
                f"Ubicación: {output_dataset}"
            )
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Error al distribuir dataset:\n{e}")
    
    def submit_model(self):
        """Envía modelo al sistema colaborativo"""
        from gui.model_selection_dialog import ModelSelectionDialog
        
        # Abrir diálogo de selección
        dialog = ModelSelectionDialog(self)
        
        if dialog.exec():
            model_path, custom_name = dialog.get_selected_model()
            
            if not model_path:
                return
            
            # Obtener usuario actual
            user_id = self.collab_manager.config.get('current_user', 'persona1')
            
            try:
                submitted_path = self.collab_manager.submit_model(
                    model_path, 
                    user_id, 
                    custom_name=custom_name if custom_name else None
                )
                
                model_name = custom_name if custom_name else Path(submitted_path).stem
                QMessageBox.information(
                    self, 
                    "Éxito", 
                    f"Modelo enviado exitosamente:\n\n"
                    f"Nombre: {model_name}\n"
                    f"Ubicación: {Path(submitted_path).parent}\n"
                    f"Archivo: {Path(submitted_path).name}"
                )
            except Exception as e:
                logger.error(f"Error al enviar modelo: {e}", exc_info=True)
                QMessageBox.critical(
                    self, 
                    "Error", 
                    f"Error al enviar modelo:\n{str(e)}"
                )
    
    def view_received_models(self):
        """Muestra modelos recibidos desde Google Drive (sincronizados localmente)"""
        try:
            # Sincronizar desde Drive antes de mostrar
            models = self.collab_manager.get_submitted_models(sync_from_drive=True)
            
            if not models:
                # Verificar si hay problema de autenticación
                if not self.collab_manager.drive_manager or not self.collab_manager.drive_manager.authenticated:
                    QMessageBox.warning(
                        self,
                        "No autenticado",
                        "No estás autenticado con Google Drive.\n\n"
                        "Por favor configura Google Drive desde la pestaña 'Modelos' para poder ver y compartir modelos."
                    )
                else:
                    QMessageBox.information(
                        self, 
                        "Sin modelos", 
                        "No hay modelos en la carpeta compartida de Google Drive.\n\n"
                        "Los modelos compartidos aparecerán aquí cuando otros miembros del equipo los envíen."
                    )
                return
            
            # Crear ventana de lista mejorada
            from PyQt6.QtWidgets import QDialog, QVBoxLayout, QHBoxLayout, QPushButton, QTableWidget, QTableWidgetItem, QHeaderView, QLabel
            
            dialog = QDialog(self)
            dialog.setWindowTitle("Modelos Recibidos")
            dialog.setMinimumWidth(800)
            dialog.setMinimumHeight(500)
            
            layout = QVBoxLayout()
            
            # Título
            title = QLabel(f"Modelos en carpeta compartida ({len(models)} encontrados)")
            title.setStyleSheet("font-size: 16px; font-weight: bold; padding: 8px;")
            layout.addWidget(title)
            
            # Tabla de modelos
            table = QTableWidget()
            table.setColumnCount(5)
            table.setHorizontalHeaderLabels(["Nombre", "Usuario", "Fecha", "mAP50", "Tamaño"])
            table.horizontalHeader().setStretchLastSection(True)
            table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
            table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
            table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
            table.setAlternatingRowColors(True)
            table.setStyleSheet("""
                QTableWidget {
                    border: 1px solid #dee2e6;
                    border-radius: 6px;
                    gridline-color: #e9ecef;
                }
                QTableWidget::item {
                    padding: 4px;
                }
                QTableWidget::item:selected {
                    background-color: #4a90e2;
                    color: white;
                }
            """)
            
            # Ajustar ancho de columnas
            header = table.horizontalHeader()
            header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
            header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
            header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
            header.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
            header.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
            
            # Llenar tabla
            table.setRowCount(len(models))
            for row_idx, model in enumerate(models):
                # Nombre
                model_name = model.get('model_name', Path(model['model_path']).stem)
                name_item = QTableWidgetItem(model_name)
                table.setItem(row_idx, 0, name_item)
                
                # Usuario
                user_item = QTableWidgetItem(model.get('user_name', 'Desconocido'))
                table.setItem(row_idx, 1, user_item)
                
                # Fecha
                submitted_at = model.get('submitted_at', '')
                if submitted_at:
                    try:
                        from datetime import datetime
                        dt = datetime.fromisoformat(submitted_at.replace('Z', '+00:00'))
                        date_str = dt.strftime("%Y-%m-%d %H:%M")
                    except:
                        date_str = submitted_at[:16] if len(submitted_at) > 16 else submitted_at
                else:
                    date_str = "N/A"
                date_item = QTableWidgetItem(date_str)
                table.setItem(row_idx, 2, date_item)
                
                # mAP50
                map50 = model.get('map50')
                map50_str = f"{map50:.4f}" if map50 is not None else "N/A"
                map50_item = QTableWidgetItem(map50_str)
                table.setItem(row_idx, 3, map50_item)
                
                # Tamaño
                size_mb = model.get('size_mb', 0)
                size_str = f"{size_mb:.2f} MB" if size_mb > 0 else "N/A"
                size_item = QTableWidgetItem(size_str)
                table.setItem(row_idx, 4, size_item)
            
            layout.addWidget(table)
            
            # Botones
            btn_layout = QHBoxLayout()
            
            use_btn = QPushButton("📥 Usar Modelo Seleccionado")
            use_btn.clicked.connect(lambda: self._use_selected_model_from_table(
                table, models, dialog
            ))
            use_btn.setStyleSheet("""
                QPushButton {
                    background-color: #4a90e2;
                    color: white;
                    border: none;
                    border-radius: 6px;
                    padding: 8px 16px;
                    font-size: 12px;
                }
                QPushButton:hover {
                    background-color: #357abd;
                }
            """)
            btn_layout.addWidget(use_btn)
            
            refresh_btn = QPushButton("🔄 Actualizar")
            refresh_btn.clicked.connect(lambda: self._refresh_models_table(table, dialog))
            refresh_btn.setStyleSheet("""
                QPushButton {
                    background-color: #6c757d;
                    color: white;
                    border: none;
                    border-radius: 6px;
                    padding: 8px 16px;
                    font-size: 12px;
                }
                QPushButton:hover {
                    background-color: #5a6268;
                }
            """)
            btn_layout.addWidget(refresh_btn)
            
            close_btn = QPushButton("Cerrar")
            close_btn.clicked.connect(dialog.accept)
            btn_layout.addWidget(close_btn)
            
            layout.addLayout(btn_layout)
            
            dialog.setLayout(layout)
            dialog.exec()
            
        except Exception as e:
            logger.error(f"Error al ver modelos recibidos: {e}", exc_info=True)
            QMessageBox.critical(
                self,
                "Error",
                f"Error al cargar modelos:\n{str(e)}"
            )
    
    def _use_selected_model_from_table(self, table, models, dialog):
        """Usa el modelo seleccionado en la tabla"""
        selected_row = table.currentRow()
        if selected_row < 0:
            QMessageBox.warning(
                self,
                "Sin selección",
                "Por favor selecciona un modelo de la tabla."
            )
            return
        
        if selected_row >= len(models):
            QMessageBox.warning(
                self,
                "Error",
                "Índice de modelo inválido."
            )
            return
        
        model_path = models[selected_row]['model_path']
        self._use_selected_model(model_path)
        dialog.accept()
    
    def _refresh_models_table(self, table, dialog):
        """Actualiza la tabla de modelos sincronizando desde Drive"""
        try:
            models = self.collab_manager.get_submitted_models(sync_from_drive=True)
            
            # Limpiar tabla
            table.setRowCount(0)
            table.setRowCount(len(models))
            
            # Llenar tabla
            for row_idx, model in enumerate(models):
                # Nombre
                model_name = model.get('model_name', Path(model['model_path']).stem)
                name_item = QTableWidgetItem(model_name)
                table.setItem(row_idx, 0, name_item)
                
                # Usuario
                user_item = QTableWidgetItem(model.get('user_name', 'Desconocido'))
                table.setItem(row_idx, 1, user_item)
                
                # Fecha
                submitted_at = model.get('submitted_at', '')
                if submitted_at:
                    try:
                        from datetime import datetime
                        dt = datetime.fromisoformat(submitted_at.replace('Z', '+00:00'))
                        date_str = dt.strftime("%Y-%m-%d %H:%M")
                    except:
                        date_str = submitted_at[:16] if len(submitted_at) > 16 else submitted_at
                else:
                    date_str = "N/A"
                date_item = QTableWidgetItem(date_str)
                table.setItem(row_idx, 2, date_item)
                
                # mAP50
                map50 = model.get('map50')
                map50_str = f"{map50:.4f}" if map50 is not None else "N/A"
                map50_item = QTableWidgetItem(map50_str)
                table.setItem(row_idx, 3, map50_item)
                
                # Tamaño
                size_mb = model.get('size_mb', 0)
                size_str = f"{size_mb:.2f} MB" if size_mb > 0 else "N/A"
                size_item = QTableWidgetItem(size_str)
                table.setItem(row_idx, 4, size_item)
            
            # Actualizar título
            title_widget = dialog.findChild(QLabel)
            if title_widget:
                title_widget.setText(f"Modelos en carpeta compartida ({len(models)} encontrados)")
            
        except Exception as e:
            logger.error(f"Error al actualizar tabla: {e}", exc_info=True)
            QMessageBox.warning(
                self,
                "Error",
                f"Error al actualizar modelos:\n{str(e)}"
            )
    
    def _use_selected_model(self, model_path: str):
        """Usa modelo seleccionado"""
        if model_path:
            self.labeling_tab.current_model_path = model_path
            self.labeling_tab._update_model_list()
            QMessageBox.information(self, "Éxito", f"Modelo seleccionado: {Path(model_path).name}")
    
    def combine_models(self):
        """Combina modelos"""
        models = self.collab_manager.get_submitted_models()
        
        if len(models) < 2:
            QMessageBox.warning(self, "Advertencia", "Se necesitan al menos 2 modelos para combinar")
            return
        
        # Crear diálogo de selección
        from PyQt6.QtWidgets import QDialog, QListWidget, QVBoxLayout, QPushButton, QRadioButton, QButtonGroup
        
        dialog = QDialog(self)
        dialog.setWindowTitle("Combinar Modelos")
        dialog.resize(700, 500)
        
        layout = QVBoxLayout()
        
        list_widget = QListWidget()
        list_widget.setSelectionMode(list_widget.SelectionMode.MultiSelection)
        for model in models:
            list_widget.addItem(f"{Path(model['model_path']).name} - {model['user_name']}")
        layout.addWidget(list_widget)
        
        # Método de combinación
        method_group = QButtonGroup()
        weighted_radio = QRadioButton("Promedio Ponderado")
        weighted_radio.setChecked(True)
        method_group.addButton(weighted_radio, 0)
        layout.addWidget(weighted_radio)
        
        sequential_radio = QRadioButton("Secuencial")
        method_group.addButton(sequential_radio, 1)
        layout.addWidget(sequential_radio)
        
        ensemble_radio = QRadioButton("Ensemble")
        method_group.addButton(ensemble_radio, 2)
        layout.addWidget(ensemble_radio)
        
        btn_layout = QHBoxLayout()
        combine_btn = QPushButton("Combinar")
        combine_btn.clicked.connect(lambda: self._do_combine(
            [models[i]['model_path'] for i in [idx.row() for idx in list_widget.selectedIndexes()]],
            method_group.checkedId()
        ))
        btn_layout.addWidget(combine_btn)
        
        close_btn = QPushButton("Cancelar")
        close_btn.clicked.connect(dialog.close)
        btn_layout.addWidget(close_btn)
        
        layout.addLayout(btn_layout)
        dialog.setLayout(layout)
        dialog.exec()
    
    def _do_combine(self, model_paths: List[str], method: int):
        """Ejecuta combinación de modelos"""
        if len(model_paths) < 2:
            QMessageBox.warning(self, "Advertencia", "Selecciona al menos 2 modelos")
            return
        
        try:
            if method == 0:  # Weighted average
                output = self.collab_manager.combine_models_weighted_average(model_paths)
            elif method == 1:  # Sequential
                output = self.collab_manager.combine_models_sequential(model_paths)
            else:  # Ensemble
                output = self.collab_manager.create_ensemble_config(model_paths)
            
            QMessageBox.information(
                self, "Éxito", f"Modelos combinados:\n{Path(output).name}"
            )
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Error al combinar:\n{e}")
    
    def refresh_models_table(self):
        """Actualiza la tabla de modelos"""
        # Obtener modelos
        models = self.model_manager.scan_best_models()
        
        # Si no hay modelos best, usar scan_models normal
        if not models:
            models = self.model_manager.scan_models()
        
        # Filtrar solo favoritos si está activado
        if self.only_favorites_checkbox.isChecked():
            models = [m for m in models if m.get('is_favorite', False)]
        
        # Limpiar tabla
        self.models_table.setRowCount(0)
        
        # Poblar tabla
        for model in models:
            row = self.models_table.rowCount()
            self.models_table.insertRow(row)
            
            # Checkbox de favorito
            favorite_checkbox = QCheckBox()
            favorite_checkbox.setChecked(model.get('is_favorite', False))
            favorite_checkbox.setProperty('model_path', model['path'])
            favorite_checkbox.stateChanged.connect(
                lambda state, path=model['path']: self.toggle_favorite(path, state)
            )
            self.models_table.setCellWidget(row, 0, favorite_checkbox)
            
            # Nombre
            name_item = QTableWidgetItem(model.get('name', Path(model['path']).name))
            self.models_table.setItem(row, 1, name_item)
            
            # Experimento
            experiment_item = QTableWidgetItem(model.get('experiment_name', 'N/A'))
            self.models_table.setItem(row, 2, experiment_item)
            
            # mAP50
            map50 = model.get('map50')
            map50_str = f"{map50:.3f}" if map50 is not None else "N/A"
            map50_item = QTableWidgetItem(map50_str)
            # Color según mAP50
            if map50 is not None:
                if map50 > 0.8:
                    map50_item.setBackground(QColor(200, 255, 200))  # Verde claro
                elif map50 > 0.6:
                    map50_item.setBackground(QColor(255, 255, 200))  # Amarillo claro
                else:
                    map50_item.setBackground(QColor(255, 200, 200))  # Rojo claro
            self.models_table.setItem(row, 3, map50_item)
            
            # mAP50-95
            map50_95 = model.get('map50_95')
            map50_95_str = f"{map50_95:.3f}" if map50_95 is not None else "N/A"
            self.models_table.setItem(row, 4, QTableWidgetItem(map50_95_str))
            
            # Precision
            precision = model.get('precision')
            precision_str = f"{precision:.3f}" if precision is not None else "N/A"
            self.models_table.setItem(row, 5, QTableWidgetItem(precision_str))
            
            # Recall
            recall = model.get('recall')
            recall_str = f"{recall:.3f}" if recall is not None else "N/A"
            self.models_table.setItem(row, 6, QTableWidgetItem(recall_str))
            
            # Fecha
            modified_date = model.get('modified_date', '')
            if modified_date:
                try:
                    from datetime import datetime
                    dt = datetime.fromisoformat(modified_date.replace('Z', '+00:00'))
                    date_str = dt.strftime('%Y-%m-%d %H:%M')
                except:
                    date_str = modified_date
            else:
                date_str = "N/A"
            self.models_table.setItem(row, 7, QTableWidgetItem(date_str))
    
    def toggle_favorite(self, model_path: str, state: int):
        """Agrega o remueve un modelo de favoritos"""
        if state == Qt.CheckState.Checked.value or state == 2:
            self.model_manager.add_favorite(model_path)
        else:
            self.model_manager.remove_favorite(model_path)
    
    def show_model_details(self, model_path: str):
        """Muestra detalles de un modelo"""
        model_info = self.model_manager.analyze_model(Path(model_path))
        if not model_info:
            QMessageBox.warning(self, "Error", "No se pudo analizar el modelo")
            return
        
        details = f"""
        <b>Nombre:</b> {model_info.get('name', 'N/A')}<br>
        <b>Ruta:</b> {model_path}<br>
        <b>Experimento:</b> {model_info.get('experiment_name', 'N/A')}<br>
        <b>mAP50:</b> {model_info.get('map50', 'N/A')}<br>
        <b>mAP50-95:</b> {model_info.get('map50_95', 'N/A')}<br>
        <b>Precision:</b> {model_info.get('precision', 'N/A')}<br>
        <b>Recall:</b> {model_info.get('recall', 'N/A')}<br>
        <b>Tamaño:</b> {model_info.get('size_mb', 0):.2f} MB<br>
        <b>Fecha:</b> {model_info.get('modified_date', 'N/A')}<br>
        <b>Válido:</b> {'Sí' if model_info.get('is_valid', False) else 'No'}<br>
        """
        
        if model_info.get('validation_errors'):
            details += f"<b>Errores:</b> {', '.join(model_info['validation_errors'])}<br>"
        
        QMessageBox.information(self, "Detalles del Modelo", details)
    
    def scan_models(self):
        """Escanea modelos disponibles (legacy, ahora usa refresh_models_table)"""
        self.refresh_models_table()
    
    def manage_favorites(self):
        """Gestiona favoritos"""
        dialog = FavoritesDialog(self)
        if dialog.exec():
            # Actualizar tabla después de guardar
            self.refresh_models_table()
    
    def configure_drive(self):
        """Configura Google Drive"""
        dialog = DriveConfigDialog(self)
        if dialog.exec():
            # Recrear DriveManager con nueva configuración
            credentials_file = self.config.get("google_drive.credentials_file", "credentials.json")
            folder_id = self.config.get("google_drive.folder_id", "")
            auth_type = self.config.get("google_drive.auth_type", "oauth")
            token_file = self.config.get("google_drive.token_file", "token.json")
            
            # Normalizar ruta de credenciales
            project_root = Path(__file__).parent.parent  # Ya es trafficlab_pro/
            creds_path = Path(credentials_file)
            if not creds_path.is_absolute():
                # Normalizar: remover "trafficlab_pro/" del inicio si está presente
                path_str = str(creds_path).replace("\\", "/")
                if path_str.startswith("trafficlab_pro/"):
                    path_str = path_str[len("trafficlab_pro/"):]
                
                # project_root ya es trafficlab_pro/, solo agregar el path restante
                if path_str:
                    credentials_file = str(project_root / path_str)
                else:
                    credentials_file = str(project_root / creds_path.name)
            
            # Normalizar ruta de token
            token_path = Path(token_file)
            if not token_path.is_absolute():
                path_str = str(token_path).replace("\\", "/")
                if path_str.startswith("trafficlab_pro/"):
                    path_str = path_str[len("trafficlab_pro/"):]
                if path_str:
                    token_file = str(project_root / path_str)
                else:
                    token_file = str(project_root / token_path.name)
            
            try:
                self.trainer_manager.drive_manager = DriveManager(
                    credentials_file=credentials_file,
                    folder_id=folder_id,
                    auth_type=auth_type,
                    token_file=token_file
                )
                
                # Actualizar DriveManagerUI con el nuevo drive_manager
                if hasattr(self, 'drive_tab'):
                    # Usar el método set_drive_manager que actualiza todo correctamente
                    self.drive_tab.set_drive_manager(self.trainer_manager.drive_manager)
                
                self.update_drive_status()
                QMessageBox.information(self, "Éxito", "Google Drive configurado correctamente")
            except Exception as e:
                QMessageBox.warning(self, "Advertencia", f"Error al configurar Drive:\n{e}")
    
    def update_drive_status(self):
        """Actualiza el label de estado de Google Drive"""
        if self.trainer_manager.drive_manager:
            status = self.trainer_manager.drive_manager.get_connection_status()
            if status['authenticated']:
                self.drive_status_label.setText("Estado Drive: ✅ Conectado")
                self.drive_status_label.setStyleSheet("color: green;")
            elif status['has_credentials']:
                self.drive_status_label.setText("Estado Drive: ⚠️ No autenticado")
                self.drive_status_label.setStyleSheet("color: orange;")
            else:
                self.drive_status_label.setText("Estado Drive: ❌ No configurado")
                self.drive_status_label.setStyleSheet("color: red;")
    
    def _update_user_list(self):
        """Actualiza la lista de usuarios en el combo"""
        if not hasattr(self, 'user_combo'):
            return
        
        self.user_combo.clear()
        
        try:
            import json
            from utils.config_manager import get_base_path
            
            project_root = get_base_path()
            config_file = project_root / "collaborative_config.json"
            
            # Si no existe, buscar en la raíz (compatibilidad)
            if not config_file.exists():
                root_config = project_root.parent / "collaborative_config.json"
                if root_config.exists():
                    config_file = root_config
            
            if config_file.exists():
                with open(config_file, 'r', encoding='utf-8') as f:
                    config_data = json.load(f)
                
                team_members = config_data.get('team_members', {})
                current_user_id = config_data.get('current_user', 'persona1')
                
                # Mapeo de nombres por defecto
                default_names = {
                    'persona1': 'Diego',
                    'persona2': 'Ashley',
                    'persona3': 'David'
                }
                
                logger.debug(f"Cargando usuarios desde {config_file}")
                logger.debug(f"Team members encontrados: {list(team_members.keys())}")
                
                # Agregar usuarios al combo
                for user_id, user_info in team_members.items():
                    # Verificar que user_info sea un diccionario
                    if isinstance(user_info, dict):
                        user_name = user_info.get('name', '')
                        # Si no hay nombre o está vacío, usar el mapeo por defecto
                        if not user_name:
                            user_name = default_names.get(user_id, user_id)
                        logger.debug(f"Usuario {user_id}: nombre='{user_name}' (desde config)")
                    else:
                        # Si no es diccionario, usar el mapeo por defecto
                        user_name = default_names.get(user_id, user_id)
                        logger.warning(f"Usuario {user_id}: user_info no es diccionario, usando nombre por defecto")
                    
                    # Asegurar que siempre tengamos un nombre válido (no igual al ID)
                    if not user_name or user_name == user_id:
                        user_name = default_names.get(user_id, user_id)
                        logger.debug(f"Usuario {user_id}: usando nombre por defecto '{user_name}'")
                    
                    self.user_combo.addItem(user_name, user_id)
                    logger.debug(f"Agregado al combo: '{user_name}' (ID: {user_id})")
                
                # Seleccionar usuario actual
                index = self.user_combo.findData(current_user_id)
                if index >= 0:
                    self.user_combo.setCurrentIndex(index)
                else:
                    # Si no se encuentra, seleccionar el primero
                    if self.user_combo.count() > 0:
                        self.user_combo.setCurrentIndex(0)
            else:
                # Si no existe el archivo, agregar usuarios por defecto
                self.user_combo.addItem("Diego", "persona1")
                self.user_combo.addItem("Ashley", "persona2")
                self.user_combo.addItem("David", "persona3")
                self.user_combo.setCurrentIndex(0)
        except Exception as e:
            logger.error(f"Error al cargar lista de usuarios: {e}")
            # Fallback a usuarios por defecto
            self.user_combo.addItem("Diego", "persona1")
            self.user_combo.addItem("Ashley", "persona2")
            self.user_combo.addItem("David", "persona3")
            self.user_combo.setCurrentIndex(0)
    
    def on_user_changed(self):
        """Maneja cambio de selección de usuario"""
        if not hasattr(self, 'user_combo'):
            return
        
        try:
            selected_user_id = self.user_combo.currentData()
            if not selected_user_id:
                return
            
            import json
            from utils.config_manager import get_base_path
            
            project_root = get_base_path()
            config_file = project_root / "collaborative_config.json"
            
            # Si no existe, buscar en la raíz (compatibilidad)
            if not config_file.exists():
                root_config = project_root.parent / "collaborative_config.json"
                if root_config.exists():
                    config_file = root_config
            
            if config_file.exists():
                with open(config_file, 'r', encoding='utf-8') as f:
                    config_data = json.load(f)
                
                # Actualizar usuario actual
                config_data['current_user'] = selected_user_id
                
                # Guardar configuración
                with open(config_file, 'w', encoding='utf-8') as f:
                    json.dump(config_data, f, indent=2, ensure_ascii=False)
                
                logger.info(f"Usuario cambiado a: {selected_user_id}")
                
                # Actualizar también en labeling_ui si existe
                if hasattr(self, 'labeling_tab') and hasattr(self.labeling_tab, '_update_user_list'):
                    self.labeling_tab._update_user_list()
                
                QMessageBox.information(
                    self,
                    "Usuario Actualizado",
                    f"Usuario cambiado exitosamente.\n\n"
                    f"Trabajador actual: {self.user_combo.currentText()}\n\n"
                    f"Los próximos trabajos se asociarán a este usuario."
                )
            else:
                logger.warning("No se encontró archivo de configuración para guardar el cambio de usuario")
        except Exception as e:
            logger.error(f"Error al cambiar usuario: {e}", exc_info=True)
            QMessageBox.warning(
                self,
                "Error",
                f"No se pudo cambiar el usuario:\n{str(e)}"
            )
    
    def add_new_worker(self):
        """Abre diálogo para agregar nuevo trabajador"""
        try:
            from gui.add_worker_dialog import AddWorkerDialog
            
            dialog = AddWorkerDialog(self)
            if dialog.exec():
                # Recargar lista de usuarios
                self._update_user_list()
                
                # Actualizar también en labeling_ui si existe
                if hasattr(self, 'labeling_tab') and hasattr(self.labeling_tab, '_update_user_list'):
                    self.labeling_tab._update_user_list()
                
                # Seleccionar el nuevo trabajador si se agregó
                new_worker_id = dialog.get_new_worker_id()
                if new_worker_id:
                    index = self.user_combo.findData(new_worker_id)
                    if index >= 0:
                        self.user_combo.setCurrentIndex(index)
                        # Cambiar al nuevo usuario automáticamente
                        self.on_user_changed()
        except Exception as e:
            logger.error(f"Error al abrir diálogo de agregar trabajador: {e}", exc_info=True)
            QMessageBox.critical(
                self,
                "Error",
                f"No se pudo abrir el diálogo para agregar trabajador:\n{str(e)}"
            )
        else:
            self.drive_status_label.setText("Estado Drive: ❌ No configurado")
            self.drive_status_label.setStyleSheet("color: gray;")
    
    def sync_drive_status_on_startup(self):
        """Sincroniza el estado de videos al iniciar la aplicación"""
        if not self.trainer_manager.drive_manager:
            return
        
        if not self.trainer_manager.drive_manager.authenticated:
            return
        
        try:
            # Sincronizar estado de videos en segundo plano
            if hasattr(self, 'drive_tab') and self.drive_tab:
                # Usar QTimer para ejecutar después de que la UI esté lista
                from PyQt6.QtCore import QTimer
                QTimer.singleShot(1000, self.drive_tab.sync_status)
        except Exception as e:
            logger.warning(f"Error al sincronizar estado de Drive al iniciar: {e}")
    
    def sync_drive(self):
        """Sincroniza con Google Drive"""
        if not self.trainer_manager.drive_manager:
            reply = QMessageBox.question(
                self, "Google Drive no configurado",
                "Google Drive no está configurado. ¿Deseas configurarlo ahora?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
            )
            if reply == QMessageBox.StandardButton.Yes:
                self.configure_drive()
            return
        
        if not self.trainer_manager.drive_manager.authenticated:
            QMessageBox.warning(
                self, "Advertencia", 
                "Google Drive no está autenticado. Por favor configura las credenciales."
            )
            return
        
        try:
            stats = self.trainer_manager.drive_manager.sync_models()
            message = f"Sincronización completada:\n\n"
            message += f"Descargados: {stats['downloaded']}\n"
            message += f"Subidos: {stats['uploaded']}\n"
            message += f"Errores: {stats['errors']}"
            
            QMessageBox.information(self, "Sincronización", message)
            self.update_drive_status()
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Error en sincronización:\n{e}")
    
    def show_settings(self):
        """Muestra ventana de ajustes"""
        QMessageBox.information(self, "Ajustes", "Ventana de ajustes (por implementar)")
    
    def show_about(self):
        """Muestra información sobre la aplicación"""
        QMessageBox.about(
            self,
            "Acerca de TrafficLab Pro",
            "TrafficLab Pro v1.0.0\n\n"
            "Suite Completa de Ingeniería de Tránsito AI\n"
            "Desarrollado para RTX 4060 Ti"
        )

