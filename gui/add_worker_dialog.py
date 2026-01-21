"""
Diálogo para agregar nuevos trabajadores al equipo
"""

import json
import logging
from pathlib import Path
from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QLineEdit, 
    QPushButton, QDialogButtonBox, QMessageBox
)
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QFont

logger = logging.getLogger(__name__)


class AddWorkerDialog(QDialog):
    """Diálogo para agregar un nuevo trabajador al equipo"""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.new_worker_id = None
        self.new_worker_name = None
        self.config_file = None
        self.config_data = None
        self.setup_ui()
        self.load_config()
    
    def setup_ui(self):
        """Configura la interfaz del diálogo"""
        self.setWindowTitle("Agregar Nuevo Trabajador")
        self.setMinimumWidth(400)
        self.setMinimumHeight(200)
        self.setModal(True)
        
        layout = QVBoxLayout()
        layout.setSpacing(20)
        
        # Título
        title = QLabel("Agregar Nuevo Trabajador")
        title_font = QFont()
        title_font.setPointSize(14)
        title_font.setBold(True)
        title.setFont(title_font)
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(title)
        
        # Descripción
        description = QLabel(
            "Ingresa el nombre del nuevo trabajador. Se generará un ID automáticamente."
        )
        description.setWordWrap(True)
        description.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(description)
        
        # Campo de nombre
        name_label = QLabel("Nombre del trabajador:")
        name_label.setStyleSheet("font-weight: bold;")
        layout.addWidget(name_label)
        
        self.name_input = QLineEdit()
        self.name_input.setPlaceholderText("Ej: Juan, María, etc.")
        self.name_input.setMaxLength(50)
        layout.addWidget(self.name_input)
        
        # Información adicional
        info_label = QLabel(
            "El trabajador será agregado al equipo y podrá ser seleccionado inmediatamente."
        )
        info_label.setWordWrap(True)
        info_label.setStyleSheet("color: gray; font-size: 10px;")
        layout.addWidget(info_label)
        
        layout.addStretch()
        
        # Botones
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept_worker)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        
        self.setLayout(layout)
    
    def load_config(self):
        """Carga la configuración colaborativa"""
        try:
            from utils.config_manager import get_base_path
            
            project_root = get_base_path()
            self.config_file = project_root / "collaborative_config.json"
            
            # Si no existe, buscar en la raíz (compatibilidad)
            if not self.config_file.exists():
                root_config = project_root.parent / "collaborative_config.json"
                if root_config.exists():
                    self.config_file = root_config
            
            if self.config_file.exists():
                with open(self.config_file, 'r', encoding='utf-8') as f:
                    self.config_data = json.load(f)
            else:
                # Crear configuración por defecto
                self.config_data = {
                    'team_members': {
                        'persona1': {'name': 'Diego', 'pc_id': 'PC1'},
                        'persona2': {'name': 'Ashley', 'pc_id': 'PC2'},
                        'persona3': {'name': 'David', 'pc_id': 'PC3'}
                    },
                    'current_user': 'persona1',
                    'sync_method': 'drive',
                    'sync_folder_path': str(project_root / "modelos_compartidos"),
                    'model_combination_method': 'weighted_average',
                    'combination_weights': None,
                    'version_history': []
                }
        except Exception as e:
            logger.error(f"Error al cargar configuración: {e}")
            self.config_data = None
    
    def accept_worker(self):
        """Agrega el nuevo trabajador"""
        if not self.config_data:
            QMessageBox.warning(
                self,
                "Error",
                "No se pudo cargar la configuración. No se puede agregar el trabajador."
            )
            return
        
        worker_name = self.name_input.text().strip()
        
        if not worker_name:
            QMessageBox.warning(
                self,
                "Error",
                "Por favor, ingresa un nombre para el trabajador."
            )
            return
        
        # Generar ID único para el nuevo trabajador
        team_members = self.config_data.get('team_members', {})
        existing_ids = list(team_members.keys())
        
        # Buscar el siguiente ID disponible (persona4, persona5, etc.)
        next_num = len(existing_ids) + 1
        new_id = f"persona{next_num}"
        
        # Verificar que el nombre no esté duplicado
        existing_names = [member.get('name', '').lower() for member in team_members.values()]
        if worker_name.lower() in existing_names:
            QMessageBox.warning(
                self,
                "Error",
                f"Ya existe un trabajador con el nombre '{worker_name}'."
            )
            return
        
        # Agregar nuevo trabajador
        team_members[new_id] = {
            'name': worker_name,
            'pc_id': f'PC{next_num}'
        }
        
        self.config_data['team_members'] = team_members
        
        # Guardar configuración
        try:
            if not self.config_file:
                from utils.config_manager import get_base_path
                project_root = get_base_path()
                self.config_file = project_root / "collaborative_config.json"
            
            # Crear directorio si no existe
            self.config_file.parent.mkdir(parents=True, exist_ok=True)
            
            with open(self.config_file, 'w', encoding='utf-8') as f:
                json.dump(self.config_data, f, indent=2, ensure_ascii=False)
            
            self.new_worker_id = new_id
            self.new_worker_name = worker_name
            
            logger.info(f"Nuevo trabajador agregado: {worker_name} ({new_id})")
            QMessageBox.information(
                self,
                "Éxito",
                f"Trabajador '{worker_name}' agregado exitosamente.\n\n"
                f"ID: {new_id}\n\n"
                f"Ya puedes seleccionarlo en el selector de usuario."
            )
            self.accept()
            
        except Exception as e:
            logger.error(f"Error al guardar configuración: {e}")
            QMessageBox.critical(
                self,
                "Error",
                f"No se pudo guardar el nuevo trabajador:\n{str(e)}"
            )
    
    def get_new_worker_id(self) -> str:
        """Retorna el ID del nuevo trabajador agregado"""
        return self.new_worker_id or ""
    
    def get_new_worker_name(self) -> str:
        """Retorna el nombre del nuevo trabajador agregado"""
        return self.new_worker_name or ""
