"""
Diálogo para gestionar modelos favoritos
"""

from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, 
    QPushButton, QListWidget, QListWidgetItem, QCheckBox,
    QMessageBox, QWidget
)
from PyQt6.QtCore import Qt
from pathlib import Path
from core.model_manager import ModelManager


class FavoritesDialog(QDialog):
    """Diálogo para gestionar favoritos"""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.model_manager = ModelManager()
        self.setup_ui()
        self.load_models()
    
    def setup_ui(self):
        """Configura la interfaz del diálogo"""
        self.setWindowTitle("Gestionar Favoritos")
        self.setMinimumWidth(600)
        self.setMinimumHeight(400)
        
        layout = QVBoxLayout()
        
        # Título
        title = QLabel("Selecciona modelos favoritos")
        title.setStyleSheet("font-size: 16px; font-weight: bold;")
        layout.addWidget(title)
        
        # Lista de modelos
        self.models_list = QListWidget()
        layout.addWidget(self.models_list)
        
        # Botones
        buttons_layout = QHBoxLayout()
        buttons_layout.addStretch()
        
        save_btn = QPushButton("💾 Guardar")
        save_btn.clicked.connect(self.save_favorites)
        buttons_layout.addWidget(save_btn)
        
        cancel_btn = QPushButton("Cancelar")
        cancel_btn.clicked.connect(self.reject)
        buttons_layout.addWidget(cancel_btn)
        
        layout.addLayout(buttons_layout)
        
        self.setLayout(layout)
    
    def load_models(self):
        """Carga la lista de modelos"""
        models = self.model_manager.scan_best_models()
        
        # Si no hay modelos best, usar scan_models normal
        if not models:
            models = self.model_manager.scan_models()
        
        self.models_list.clear()
        
        for model in models:
            item = QListWidgetItem()
            
            # Crear widget personalizado con checkbox y info
            widget = QWidget()
            widget_layout = QHBoxLayout()
            widget_layout.setContentsMargins(5, 5, 5, 5)
            
            # Checkbox
            checkbox = QCheckBox()
            checkbox.setChecked(model.get('is_favorite', False))
            checkbox.setProperty('model_path', model['path'])
            widget_layout.addWidget(checkbox)
            
            # Información del modelo
            info_label = QLabel()
            name = model.get('name', Path(model['path']).name)
            experiment = model.get('experiment_name', 'N/A')
            map50 = model.get('map50')
            map50_str = f"mAP50: {map50:.3f}" if map50 else "mAP50: N/A"
            
            info_text = f"{name} | {experiment} | {map50_str}"
            info_label.setText(info_text)
            widget_layout.addWidget(info_label)
            
            widget_layout.addStretch()
            widget.setLayout(widget_layout)
            
            item.setSizeHint(widget.sizeHint())
            self.models_list.addItem(item)
            self.models_list.setItemWidget(item, widget)
    
    def save_favorites(self):
        """Guarda los favoritos seleccionados"""
        favorites = []
        
        for i in range(self.models_list.count()):
            item = self.models_list.item(i)
            widget = self.models_list.itemWidget(item)
            
            if widget:
                checkbox = widget.findChild(QCheckBox)
                if checkbox and checkbox.isChecked():
                    model_path = checkbox.property('model_path')
                    if model_path:
                        favorites.append(model_path)
        
        # Actualizar favoritos en ModelManager
        current_favorites = self.model_manager.config.get('favorites', [])
        
        # Remover todos los favoritos actuales
        for fav in current_favorites:
            self.model_manager.remove_favorite(fav)
        
        # Agregar nuevos favoritos
        for fav_path in favorites:
            self.model_manager.add_favorite(fav_path)
        
        QMessageBox.information(self, "Éxito", f"Se guardaron {len(favorites)} modelos favoritos")
        self.accept()
