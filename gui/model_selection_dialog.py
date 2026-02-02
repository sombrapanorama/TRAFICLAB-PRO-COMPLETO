"""
Diálogo para seleccionar modelo y asignarle un nombre personalizado
"""

from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, 
    QFileDialog, QLineEdit, QMessageBox, QDialogButtonBox
)
from PyQt6.QtCore import Qt
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


class ModelSelectionDialog(QDialog):
    """Diálogo para seleccionar un modelo y asignarle un nombre"""
    
    def __init__(self, parent=None, default_model_path: str = None):
        super().__init__(parent)
        self.setWindowTitle("Enviar Modelo")
        self.setMinimumWidth(500)
        
        self.selected_model_path = None
        self.model_name = ""
        
        self.setup_ui()
        
        # Si hay un modelo por defecto, establecerlo
        if default_model_path:
            self.model_path_edit.setText(default_model_path)
            self._update_model_name_from_path(default_model_path)
    
    def setup_ui(self):
        """Configura la interfaz del diálogo"""
        layout = QVBoxLayout()
        
        # Título
        title = QLabel("Enviar Modelo al Sistema Colaborativo")
        title.setStyleSheet("font-size: 16px; font-weight: bold; padding: 8px;")
        layout.addWidget(title)
        
        # Selección de modelo
        model_label = QLabel("Modelo:")
        model_label.setStyleSheet("font-weight: 500; font-size: 13px; color: #495057;")
        layout.addWidget(model_label)
        
        model_layout = QHBoxLayout()
        self.model_path_edit = QLineEdit()
        self.model_path_edit.setPlaceholderText("Selecciona un archivo .pt")
        self.model_path_edit.setReadOnly(True)
        self.model_path_edit.setStyleSheet("""
            QLineEdit {
                background-color: #f8f9fa;
                border: 1px solid #dee2e6;
                border-radius: 6px;
                padding: 8px 12px;
                font-size: 12px;
            }
        """)
        model_layout.addWidget(self.model_path_edit)
        
        browse_btn = QPushButton("📁 Buscar")
        browse_btn.clicked.connect(self.browse_model)
        browse_btn.setStyleSheet("""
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
        model_layout.addWidget(browse_btn)
        layout.addLayout(model_layout)
        
        # Nombre personalizado
        name_label = QLabel("Nombre del modelo (opcional):")
        name_label.setStyleSheet("font-weight: 500; font-size: 13px; color: #495057; margin-top: 12px;")
        layout.addWidget(name_label)
        
        self.name_edit = QLineEdit()
        self.name_edit.setPlaceholderText("Ej: modelo_mejorado_v2")
        self.name_edit.setStyleSheet("""
            QLineEdit {
                background-color: #ffffff;
                border: 1px solid #dee2e6;
                border-radius: 6px;
                padding: 8px 12px;
                font-size: 12px;
            }
            QLineEdit:focus {
                border: 2px solid #4a90e2;
            }
        """)
        layout.addWidget(self.name_edit)
        
        # Información
        info_label = QLabel(
            "💡 El modelo se enviará a la carpeta 'Modelos' compartida.\n"
            "Si no especificas un nombre, se usará el nombre del archivo."
        )
        info_label.setStyleSheet("""
            font-size: 11px;
            color: #6c757d;
            padding: 8px;
            background-color: #e9ecef;
            border-radius: 6px;
            margin-top: 8px;
        """)
        info_label.setWordWrap(True)
        layout.addWidget(info_label)
        
        # Botones
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.on_accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        
        self.setLayout(layout)
    
    def browse_model(self):
        """Abre diálogo para seleccionar modelo"""
        # Buscar en carpetas comunes de modelos
        import sys
        from pathlib import Path
        
        # Obtener ruta base del proyecto (compatible con PyInstaller)
        if getattr(sys, 'frozen', False):
            project_root = Path(sys.executable).parent
        else:
            project_root = Path(__file__).parent.parent
        
        start_dir = ""
        # Intentar encontrar carpeta de modelos
        possible_dirs = [
            project_root / "models",
            project_root / "runs" / "detect",
            project_root.parent / "models",
        ]
        
        for dir_path in possible_dirs:
            if dir_path.exists():
                start_dir = str(dir_path)
                break
        
        model_path, _ = QFileDialog.getOpenFileName(
            self,
            "Seleccionar Modelo",
            start_dir,
            "Modelos YOLO (*.pt);;Todos los archivos (*.*)"
        )
        
        if model_path:
            self.model_path_edit.setText(model_path)
            self._update_model_name_from_path(model_path)
    
    def _update_model_name_from_path(self, path: str):
        """Actualiza el nombre sugerido desde la ruta del modelo"""
        model_name = Path(path).stem  # Nombre sin extensión
        # Remover prefijos comunes
        if model_name.startswith("best"):
            model_name = "mejor_modelo"
        elif model_name.startswith("last"):
            model_name = "ultimo_modelo"
        
        self.name_edit.setText(model_name)
    
    def on_accept(self):
        """Se llama cuando se acepta el diálogo"""
        model_path = self.model_path_edit.text().strip()
        
        if not model_path:
            QMessageBox.warning(
                self,
                "Modelo requerido",
                "Por favor selecciona un modelo para enviar."
            )
            return
        
        if not Path(model_path).exists():
            QMessageBox.warning(
                self,
                "Modelo no encontrado",
                f"El archivo no existe:\n{model_path}"
            )
            return
        
        # Validar que sea un archivo .pt
        if not model_path.lower().endswith('.pt'):
            QMessageBox.warning(
                self,
                "Archivo inválido",
                "Por favor selecciona un archivo .pt (modelo YOLO)."
            )
            return
        
        self.selected_model_path = model_path
        self.model_name = self.name_edit.text().strip()
        
        self.accept()
    
    def get_selected_model(self) -> tuple:
        """
        Obtiene el modelo seleccionado y su nombre
        
        Returns:
            (model_path, model_name)
        """
        return self.selected_model_path, self.model_name
