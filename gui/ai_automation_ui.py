"""
Interfaz de Automatización IA
Configuración y monitoreo de modelos IA para selección de frames y validación de labels
"""

import logging
from pathlib import Path
from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QLabel, 
                             QPushButton, QGroupBox, QProgressBar, QTextEdit,
                             QSpinBox, QCheckBox, QFormLayout, QMessageBox)
from PyQt6.QtCore import Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QFont

from core.ai_model_trainer import AIModelTrainerManager
from gui.styles import get_button_style, PANEL_STYLE

logger = logging.getLogger(__name__)


class AIAutomationUI(QWidget):
    """Interfaz para automatización de IA"""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.trainer_manager = AIModelTrainerManager()
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_status)
        self.timer.start(5000)  # Actualizar cada 5 segundos
        
        self.setup_ui()
        self.update_status()
    
    def setup_ui(self):
        """Configura la interfaz"""
        layout = QVBoxLayout()
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(12)
        
        # Título
        title = QLabel("🤖 Automatización de IA")
        title.setFont(QFont("Arial", 16, QFont.Weight.Bold))
        layout.addWidget(title)
        
        subtitle = QLabel("Entrenamiento automático de modelos IA basado en tus decisiones")
        subtitle.setStyleSheet("color: #6c757d; font-size: 12px;")
        layout.addWidget(subtitle)
        
        # Estado de modelos
        status_group = QGroupBox("Estado de Modelos IA")
        status_group.setStyleSheet(PANEL_STYLE)
        status_layout = QVBoxLayout()
        
        # Frame Selector
        self.frame_selector_status = self._create_model_status_widget("Frame Selector")
        status_layout.addWidget(self.frame_selector_status)
        
        # Label Validator
        self.label_validator_status = self._create_model_status_widget("Label Validator")
        status_layout.addWidget(self.label_validator_status)
        
        status_group.setLayout(status_layout)
        layout.addWidget(status_group)
        
        # Configuración
        config_group = QGroupBox("Configuración")
        config_group.setStyleSheet(PANEL_STYLE)
        config_layout = QFormLayout()
        
        self.frame_min_samples = QSpinBox()
        self.frame_min_samples.setMinimum(10)
        self.frame_min_samples.setMaximum(1000)
        self.frame_min_samples.setValue(100)
        config_layout.addRow("Mínimo muestras (Frame Selector):", self.frame_min_samples)
        
        self.label_min_samples = QSpinBox()
        self.label_min_samples.setMinimum(10)
        self.label_min_samples.setMaximum(1000)
        self.label_min_samples.setValue(50)
        config_layout.addRow("Mínimo muestras (Label Validator):", self.label_min_samples)
        
        self.auto_train_check = QCheckBox("Entrenar automáticamente cuando haya suficientes datos")
        self.auto_train_check.setChecked(True)
        config_layout.addRow("", self.auto_train_check)
        
        config_group.setLayout(config_layout)
        layout.addWidget(config_group)
        
        # Acciones
        actions_layout = QHBoxLayout()
        
        self.train_button = QPushButton("🚀 Entrenar Modelos IA Ahora")
        self.train_button.setStyleSheet(get_button_style('primary', 'large'))
        self.train_button.clicked.connect(self.train_models_manually)
        actions_layout.addWidget(self.train_button)
        
        self.check_button = QPushButton("🔄 Verificar Estado")
        self.check_button.setStyleSheet(get_button_style('outline', 'medium'))
        self.check_button.clicked.connect(self.update_status)
        actions_layout.addWidget(self.check_button)
        
        actions_layout.addStretch()
        layout.addLayout(actions_layout)
        
        # Log de actividad
        log_group = QGroupBox("Actividad")
        log_group.setStyleSheet(PANEL_STYLE)
        log_layout = QVBoxLayout()
        
        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setMaximumHeight(200)
        self.log_text.setStyleSheet("""
            background-color: #f8f9fa;
            border: 1px solid #dee2e6;
            border-radius: 4px;
            font-family: 'Consolas', 'Monaco', monospace;
            font-size: 11px;
        """)
        log_layout.addWidget(self.log_text)
        
        log_group.setLayout(log_layout)
        layout.addWidget(log_group)
        
        layout.addStretch()
        self.setLayout(layout)
    
    def _create_model_status_widget(self, model_name: str) -> QWidget:
        """Crea widget de estado para un modelo"""
        widget = QWidget()
        layout = QHBoxLayout()
        layout.setContentsMargins(8, 8, 8, 8)
        
        # Nombre
        name_label = QLabel(f"{model_name}:")
        name_label.setStyleSheet("font-weight: 600; min-width: 150px;")
        layout.addWidget(name_label)
        
        # Estado
        status_label = QLabel("Verificando...")
        status_label.setObjectName(f"{model_name.lower().replace(' ', '_')}_status")
        status_label.setStyleSheet("""
            padding: 4px 12px;
            border-radius: 4px;
            font-weight: 500;
        """)
        layout.addWidget(status_label)
        
        # Datos
        data_label = QLabel("")
        data_label.setObjectName(f"{model_name.lower().replace(' ', '_')}_data")
        data_label.setStyleSheet("color: #6c757d; font-size: 11px;")
        layout.addWidget(data_label)
        
        layout.addStretch()
        widget.setLayout(layout)
        return widget
    
    def update_status(self):
        """Actualiza el estado de los modelos"""
        try:
            status = self.trainer_manager.get_status()
            
            # Frame Selector
            fs_status = status['frame_selector']
            fs_widget = self.findChild(QLabel, "frame_selector_status")
            fs_data = self.findChild(QLabel, "frame_selector_data")
            
            if fs_status['trained']:
                if fs_widget:
                    fs_widget.setText("✅ Entrenado")
                    fs_widget.setStyleSheet("""
                        padding: 4px 12px;
                        border-radius: 4px;
                        font-weight: 500;
                        background-color: #d1e7dd;
                        color: #198754;
                    """)
            else:
                if fs_widget:
                    if fs_status['ready']:
                        fs_widget.setText("⚠️ Listo para entrenar")
                        fs_widget.setStyleSheet("""
                            padding: 4px 12px;
                            border-radius: 4px;
                            font-weight: 500;
                            background-color: #fff3cd;
                            color: #856404;
                        """)
                    else:
                        fs_widget.setText("⏳ Esperando datos")
                        fs_widget.setStyleSheet("""
                            padding: 4px 12px;
                            border-radius: 4px;
                            font-weight: 500;
                            background-color: #e9ecef;
                            color: #6c757d;
                        """)
            
            if fs_data:
                fs_data.setText(f"{fs_status['data_count']}/{fs_status['min_samples']} muestras")
            
            # Label Validator
            lv_status = status['label_validator']
            lv_widget = self.findChild(QLabel, "label_validator_status")
            lv_data = self.findChild(QLabel, "label_validator_data")
            
            if lv_status['trained']:
                if lv_widget:
                    lv_widget.setText("✅ Entrenado")
                    lv_widget.setStyleSheet("""
                        padding: 4px 12px;
                        border-radius: 4px;
                        font-weight: 500;
                        background-color: #d1e7dd;
                        color: #198754;
                    """)
            else:
                if lv_widget:
                    if lv_status['ready']:
                        lv_widget.setText("⚠️ Listo para entrenar")
                        lv_widget.setStyleSheet("""
                            padding: 4px 12px;
                            border-radius: 4px;
                            font-weight: 500;
                            background-color: #fff3cd;
                            color: #856404;
                        """)
                    else:
                        lv_widget.setText("⏳ Esperando datos")
                        lv_widget.setStyleSheet("""
                            padding: 4px 12px;
                            border-radius: 4px;
                            font-weight: 500;
                            background-color: #e9ecef;
                            color: #6c757d;
                        """)
            
            if lv_data:
                lv_data.setText(f"{lv_status['data_count']}/{lv_status['min_samples']} muestras")
            
            # Verificar entrenamiento automático
            if self.auto_train_check.isChecked():
                self.trainer_manager.check_and_train()
                
        except Exception as e:
            logger.error(f"Error al actualizar estado: {e}")
    
    def train_models_manually(self):
        """Inicia entrenamiento manual de modelos"""
        try:
            if self.trainer_manager.trainer.isRunning():
                QMessageBox.warning(self, "Advertencia", "El entrenamiento ya está en progreso")
                return
            
            # Conectar señales
            self.trainer_manager.trainer.training_started.connect(
                lambda model: self.log_text.append(f"▶️ Iniciando entrenamiento: {model}")
            )
            self.trainer_manager.trainer.training_finished.connect(
                lambda model, success, msg: self.log_text.append(
                    f"{'✅' if success else '❌'} {model}: {msg}"
                )
            )
            
            # Iniciar entrenamiento
            self.trainer_manager.train_manually()
            self.log_text.append("🚀 Entrenamiento iniciado...")
            self.train_button.setEnabled(False)
            
            # Habilitar botón cuando termine
            def reenable_button():
                self.train_button.setEnabled(True)
            
            # Conectar señal de finalización
            self.trainer_manager.trainer.finished.connect(reenable_button)
            
        except Exception as e:
            logger.error(f"Error al entrenar modelos: {e}")
            QMessageBox.critical(self, "Error", f"Error al iniciar entrenamiento:\n{e}")
