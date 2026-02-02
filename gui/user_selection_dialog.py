"""
Diálogo para selección de usuario al inicio de la aplicación
"""

import json
import logging
from pathlib import Path
from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QLabel, QComboBox, 
    QPushButton, QDialogButtonBox, QMessageBox
)
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QFont

logger = logging.getLogger(__name__)


class UserSelectionDialog(QDialog):
    """Diálogo para seleccionar el usuario del equipo"""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.selected_user_id = None
        self.config_file = None
        self.config_data = None
        self.setup_ui()
        self.load_config()
    
    def setup_ui(self):
        """Configura la interfaz del diálogo"""
        self.setWindowTitle("Seleccionar Usuario")
        self.setMinimumWidth(400)
        self.setMinimumHeight(250)
        self.setModal(True)
        
        layout = QVBoxLayout()
        layout.setSpacing(20)
        
        # Título
        title = QLabel("Bienvenido a TrafficLab Pro")
        title_font = QFont()
        title_font.setPointSize(16)
        title_font.setBold(True)
        title.setFont(title_font)
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(title)
        
        # Descripción
        description = QLabel(
            "Por favor, selecciona tu nombre para identificar tus trabajos en el sistema."
        )
        description.setWordWrap(True)
        description.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(description)
        
        # Selector de usuario
        user_label = QLabel("Selecciona tu nombre:")
        user_label.setStyleSheet("font-weight: bold;")
        layout.addWidget(user_label)
        
        self.user_combo = QComboBox()
        # Los items se cargarán en load_config()
        layout.addWidget(self.user_combo)
        
        # Información adicional
        info_label = QLabel(
            "Esta selección se guardará y se usará para identificar quién procesó cada video."
        )
        info_label.setWordWrap(True)
        info_label.setStyleSheet("color: gray; font-size: 10px;")
        layout.addWidget(info_label)
        
        layout.addStretch()
        
        # Botones
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept_selection)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        
        self.setLayout(layout)
    
    def load_config(self):
        """Carga la configuración colaborativa"""
        try:
            # Buscar collaborative_config.json en trafficlab_pro/ primero
            project_root = Path(__file__).parent.parent  # trafficlab_pro/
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
                # Asegurar que project_root sea trafficlab_pro/
                if project_root.name != "trafficlab_pro":
                    project_root = project_root / "trafficlab_pro"
                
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
            
            # Cargar usuarios en el combo
            self._load_users_to_combo()
            
        except Exception as e:
            logger.error(f"Error al cargar configuración: {e}")
            self.config_data = None
            # Cargar usuarios por defecto si hay error
            self._load_users_to_combo(use_defaults=True)
    
    def _load_users_to_combo(self, use_defaults: bool = False):
        """Carga los usuarios en el combo box"""
        self.user_combo.clear()
        
        # Mapeo de nombres por defecto
        default_names = {
            'persona1': 'Diego',
            'persona2': 'Ashley',
            'persona3': 'David'
        }
        
        if use_defaults or not self.config_data:
            # Usar valores por defecto
            for user_id, user_name in default_names.items():
                self.user_combo.addItem(user_name, user_id)
        else:
            # Cargar desde configuración
            team_members = self.config_data.get('team_members', {})
            for user_id, user_info in team_members.items():
                # Verificar que user_info sea un diccionario
                if isinstance(user_info, dict):
                    user_name = user_info.get('name', default_names.get(user_id, user_id))
                else:
                    # Si no es diccionario, usar el mapeo por defecto
                    user_name = default_names.get(user_id, user_id)
                
                # Asegurar que siempre tengamos un nombre válido
                if not user_name or user_name == user_id:
                    user_name = default_names.get(user_id, user_id)
                
                self.user_combo.addItem(user_name, user_id)
        
        # Agregar opción de invitado
        self.user_combo.addItem("Invitado", "invitado")
        
        # Seleccionar usuario actual si existe
        if self.config_data and not use_defaults:
            current_user_id = self.config_data.get('current_user', 'persona1')
            index = self.user_combo.findData(current_user_id)
            if index >= 0:
                self.user_combo.setCurrentIndex(index)
            else:
                self.user_combo.setCurrentIndex(0)  # Diego por defecto
        else:
            self.user_combo.setCurrentIndex(0)  # Diego por defecto
    
    def accept_selection(self):
        """Guarda la selección del usuario"""
        if not self.config_data:
            QMessageBox.warning(
                self,
                "Error",
                "No se pudo cargar la configuración. No se guardará la selección."
            )
            self.reject()
            return
        
        # Obtener el ID del usuario seleccionado
        self.selected_user_id = self.user_combo.currentData()
        
        # Si es "invitado", usar "persona1" pero marcar como invitado
        if self.selected_user_id == "invitado":
            self.selected_user_id = "persona1"
            # Cambiar temporalmente el nombre en team_members para que aparezca como "Invitado"
            # Esto se revertirá si el usuario cambia manualmente después
            if 'persona1' in self.config_data.get('team_members', {}):
                # Guardar el nombre original si existe
                if 'original_name' not in self.config_data['team_members']['persona1']:
                    self.config_data['team_members']['persona1']['original_name'] = \
                        self.config_data['team_members']['persona1'].get('name', 'Diego')
                self.config_data['team_members']['persona1']['name'] = 'Invitado'
        
        # Actualizar configuración
        self.config_data['current_user'] = self.selected_user_id
        
        # Guardar configuración
        try:
            if not self.config_file:
                project_root = Path(__file__).parent.parent  # trafficlab_pro/
                self.config_file = project_root / "collaborative_config.json"
            
            # Crear directorio si no existe
            self.config_file.parent.mkdir(parents=True, exist_ok=True)
            
            with open(self.config_file, 'w', encoding='utf-8') as f:
                json.dump(self.config_data, f, indent=2, ensure_ascii=False)
            
            logger.info(f"Usuario seleccionado guardado: {self.selected_user_id}")
            self.accept()
            
        except Exception as e:
            logger.error(f"Error al guardar configuración: {e}")
            QMessageBox.warning(
                self,
                "Error",
                f"No se pudo guardar la selección:\n{str(e)}\n\n"
                "Puedes continuar, pero deberás configurar el usuario manualmente."
            )
            self.accept()  # Aceptar de todas formas para continuar
    
    def get_selected_user_id(self) -> str:
        """Retorna el ID del usuario seleccionado"""
        return self.selected_user_id or "persona1"
