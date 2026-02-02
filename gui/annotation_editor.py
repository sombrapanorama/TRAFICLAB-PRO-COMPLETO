"""
Editor de Anotaciones
Permite editar bounding boxes arrastrando y redimensionando
"""

import cv2
import numpy as np
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QPushButton, 
                             QComboBox, QLabel, QMessageBox, QDialog, QListWidget, 
                             QListWidgetItem, QInputDialog, QDialogButtonBox)
from PyQt6.QtCore import Qt, QPoint, pyqtSignal
from PyQt6.QtGui import (QPainter, QPen, QColor, QMouseEvent, QFont, QImage, QPixmap, 
                         QCursor, QKeyEvent, QWheelEvent)

from gui.frame_viewer import FrameViewer


class AnnotationEditor(FrameViewer):
    """Editor de anotaciones con capacidad de editar bboxes"""
    
    # Señales
    annotation_changed = pyqtSignal(list)  # Lista de detecciones actualizadas
    next_frame_requested = pyqtSignal()  # Solicitud de siguiente frame
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.selected_box_idx = None
        self.dragging = False
        self.resizing = False
        self.drag_start = QPoint()
        self.edit_mode = False
        self.adding_box = False
        self.new_box_start = None
        self.new_box_end = None
        self.resize_handle = None  # 'nw', 'ne', 'sw', 'se', 'n', 's', 'e', 'w'
        
        # Zoom y Pan
        self.zoom_factor = 1.0
        self.pan_offset = QPoint(0, 0)
        self.panning = False
        self.pan_start = QPoint()
        
        self.setup_editor_ui()
        self.setMouseTracking(True)
    
    def setup_editor_ui(self):
        """Añade controles de edición"""
        # Panel de controles
        controls_layout = QHBoxLayout()
        
        # Botón modo edición
        self.edit_btn = QPushButton("Editar Anotaciones")
        self.edit_btn.setCheckable(True)
        self.edit_btn.toggled.connect(self.toggle_edit_mode)
        self.edit_btn.setToolTip("Activa/desactiva el modo de edición para modificar bounding boxes")
        controls_layout.addWidget(self.edit_btn)
        
        # Selector de clase
        controls_layout.addWidget(QLabel("Clase:"))
        self.class_combo = QComboBox()
        # Cargar clases desde configuración
        from utils.config_manager import get_config_manager
        config = get_config_manager()
        classes = config.get("classes.custom_classes", ['Auto', 'Bus', 'Camion', 'Ciclista', 'Moto', 'Peaton'])
        self.class_combo.addItems(classes)
        self.class_combo.setToolTip("Selecciona la clase para nuevas anotaciones. Usa números 1-6 para seleccionar rápidamente")
        controls_layout.addWidget(self.class_combo)
        
        # Botón para gestionar clases
        manage_classes_btn = QPushButton("⚙️ Gestionar Clases")
        manage_classes_btn.clicked.connect(self.manage_classes)
        manage_classes_btn.setToolTip("Abre diálogo para agregar, eliminar o modificar clases")
        controls_layout.addWidget(manage_classes_btn)
        
        # Botones de acción
        self.add_btn = QPushButton("Añadir")
        self.add_btn.clicked.connect(self.start_add_mode)
        self.add_btn.setToolTip("Activa el modo para añadir nuevas anotaciones. Click y arrastra en la imagen")
        controls_layout.addWidget(self.add_btn)
        
        self.delete_btn = QPushButton("Eliminar Seleccionada")
        self.delete_btn.clicked.connect(self.delete_selected)
        self.delete_btn.setToolTip("Elimina la anotación seleccionada (también: Suprimir o Delete)")
        controls_layout.addWidget(self.delete_btn)
        
        self.save_btn = QPushButton("Guardar")
        self.save_btn.clicked.connect(self.save_annotations)
        self.save_btn.setToolTip("Guarda las anotaciones en el archivo .txt (Ctrl+S)")
        controls_layout.addWidget(self.save_btn)
        
        # Botones de zoom
        zoom_layout = QHBoxLayout()
        zoom_in_btn = QPushButton("🔍+")
        zoom_in_btn.clicked.connect(lambda: self.set_zoom(self.zoom_factor * 1.2))
        zoom_in_btn.setToolTip("Acercar (Rueda del mouse arriba)")
        zoom_layout.addWidget(zoom_in_btn)
        
        zoom_out_btn = QPushButton("🔍-")
        zoom_out_btn.clicked.connect(lambda: self.set_zoom(self.zoom_factor / 1.2))
        zoom_out_btn.setToolTip("Alejar (Rueda del mouse abajo)")
        zoom_layout.addWidget(zoom_out_btn)
        
        reset_zoom_btn = QPushButton("🔍↺")
        reset_zoom_btn.clicked.connect(self.reset_zoom)
        reset_zoom_btn.setToolTip("Resetear zoom (Doble clic en rueda)")
        zoom_layout.addWidget(reset_zoom_btn)
        
        controls_layout.addLayout(zoom_layout)
        
        # Añadir al layout principal
        main_layout = self.layout()
        main_layout.insertLayout(0, controls_layout)
    
    def toggle_edit_mode(self, enabled: bool):
        """Activa/desactiva modo de edición"""
        self.edit_mode = enabled
        if enabled:
            self.edit_btn.setText("Modo Edición (ON)")
            self.info_label.setText("Modo edición activado. Click y arrastra para mover, esquinas para redimensionar")
        else:
            self.edit_btn.setText("Editar Anotaciones")
            self.info_label.setText("Modo edición desactivado")
            self.selected_box_idx = None
            self._draw_frame_with_boxes()
    
    def start_add_mode(self):
        """Inicia modo de añadir nueva anotación"""
        if not self.edit_mode:
            QMessageBox.warning(self, "Advertencia", "Activa el modo edición primero")
            return
        
        self.adding_box = True
        self.info_label.setText("Click y arrastra en la imagen para crear nueva anotación. Se te pedirá seleccionar la clase después.")
        # El mousePressEvent manejará la creación
    
    def delete_selected(self):
        """Elimina la anotación seleccionada"""
        if self.selected_box_idx is not None:
            self.current_detections.pop(self.selected_box_idx)
            self.selected_box_idx = None
            self._draw_frame_with_boxes()
            self.annotation_changed.emit(self.current_detections)
            self.info_label.setText("Anotación eliminada")
    
    def keyPressEvent(self, event: QKeyEvent):
        """Maneja teclas presionadas"""
        # Tecla Suprimir o Delete para eliminar cuadro seleccionado
        if self.edit_mode and self.selected_box_idx is not None:
            if event.key() == Qt.Key.Key_Delete or event.key() == Qt.Key.Key_Backspace:
                self.delete_selected()
                return
        
        # Ctrl+S para guardar
        if event.modifiers() == Qt.KeyboardModifier.ControlModifier and event.key() == Qt.Key.Key_S:
            self.save_annotations()
            return
        
        # Espacio para siguiente frame
        if event.key() == Qt.Key.Key_Space:
            self.next_frame_requested.emit()
            return
        
        # Números 1-6 para seleccionar clase rápidamente
        if event.key() >= Qt.Key.Key_1 and event.key() <= Qt.Key.Key_6:
            class_idx = event.key() - Qt.Key.Key_1
            if class_idx < self.class_combo.count():
                self.class_combo.setCurrentIndex(class_idx)
                if self.selected_box_idx is not None:
                    # Cambiar clase del cuadro seleccionado
                    self.current_detections[self.selected_box_idx]['class_id'] = class_idx
                    self._draw_frame_with_boxes()
                    self.annotation_changed.emit(self.current_detections)
                return
        
        super().keyPressEvent(event)
    
    def manage_classes(self):
        """Abre diálogo para gestionar clases"""
        from utils.config_manager import get_config_manager
        from PyQt6.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout, QPushButton, 
                                     QLabel, QListWidget, QListWidgetItem, QInputDialog,
                                     QMessageBox, QDialogButtonBox)
        from PyQt6.QtGui import QColor
        
        config = get_config_manager()
        current_classes = config.get("classes.custom_classes", ['Auto', 'Bus', 'Camion', 'Ciclista', 'Moto', 'Peaton'])
        
        # Obtener colores de las clases (usar el mismo método que frame_viewer)
        class_colors = self._get_class_colors(current_classes)
        
        # Crear diálogo
        dialog = QDialog(self)
        dialog.setWindowTitle("Gestionar Clases")
        dialog.setMinimumWidth(500)
        dialog.setMinimumHeight(400)
        
        layout = QVBoxLayout()
        
        # Título
        title_label = QLabel("Clases disponibles:")
        title_label.setStyleSheet("font-size: 14px; font-weight: bold; margin-bottom: 10px;")
        layout.addWidget(title_label)
        
        # Lista de clases con colores uniformes y separación
        classes_list = QListWidget()
        classes_list.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        classes_list.setSpacing(8)  # Espaciado entre items
        classes_list.setStyleSheet("""
            QListWidget {
                border: 1px solid #dee2e6;
                border-radius: 8px;
                padding: 8px;
                background-color: #ffffff;
            }
            QListWidget::item {
                padding: 12px 16px;
                border-radius: 8px;
                margin: 4px 0px;
                border: 2px solid #e9ecef;
                background-color: #f8f9fa;
                min-height: 20px;
            }
            QListWidget::item:selected {
                background-color: #e3f2fd;
                border: 2px solid #4a90e2;
                color: #212529;
            }
            QListWidget::item:hover {
                background-color: #e9ecef;
                border: 2px solid #dee2e6;
            }
        """)
        
        for i, class_name in enumerate(current_classes):
            item = QListWidgetItem(class_name)
            # Color uniforme para todas las clases
            item.setBackground(QColor(248, 249, 250))  # Color uniforme #f8f9fa
            item.setForeground(QColor(33, 37, 41))  # Texto oscuro uniforme
            classes_list.addItem(item)
        
        layout.addWidget(classes_list)
        
        # Botones de acción
        buttons_layout = QHBoxLayout()
        
        add_btn = QPushButton("➕ Añadir Clase")
        add_btn.setStyleSheet("""
            QPushButton {
                background-color: #198754;
                color: white;
                border: none;
                border-radius: 6px;
                padding: 8px 16px;
                font-weight: 500;
            }
            QPushButton:hover {
                background-color: #157347;
            }
        """)
        add_btn.clicked.connect(lambda: self._add_class_dialog(dialog, classes_list, class_colors, current_classes))
        buttons_layout.addWidget(add_btn)
        
        remove_btn = QPushButton("🗑️ Eliminar Seleccionadas")
        remove_btn.setStyleSheet("""
            QPushButton {
                background-color: #dc3545;
                color: white;
                border: none;
                border-radius: 6px;
                padding: 8px 16px;
                font-weight: 500;
            }
            QPushButton:hover {
                background-color: #bb2d3b;
            }
        """)
        remove_btn.clicked.connect(lambda: self._remove_selected_classes(classes_list, class_colors, current_classes))
        buttons_layout.addWidget(remove_btn)
        
        buttons_layout.addStretch()
        layout.addLayout(buttons_layout)
        
        # Botones de diálogo
        button_box = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        button_box.accepted.connect(dialog.accept)
        button_box.rejected.connect(dialog.reject)
        layout.addWidget(button_box)
        
        dialog.setLayout(layout)
        
        if dialog.exec() == QDialog.DialogCode.Accepted:
            # Obtener clases actualizadas
            new_classes = []
            for i in range(classes_list.count()):
                new_classes.append(classes_list.item(i).text())
            
            if new_classes != current_classes:
                config.set("classes.custom_classes", new_classes)
                config.save()
                self.class_combo.clear()
                self.class_combo.addItems(new_classes)
                QMessageBox.information(
                    self,
                    "Clases Actualizadas",
                    f"Se actualizaron las clases.\nTotal: {len(new_classes)} clases."
                )
    
    def _get_class_colors(self, classes: List[str]) -> Dict[int, QColor]:
        """Obtiene colores para las clases (mismo método que frame_viewer)"""
        from PyQt6.QtGui import QColor
        
        # Paleta de colores suaves y modernos (misma que frame_viewer usa)
        color_palette = [
            QColor(66, 133, 244),   # Azul
            QColor(52, 168, 83),    # Verde
            QColor(251, 188, 5),    # Amarillo
            QColor(234, 67, 53),    # Rojo
            QColor(155, 81, 224),   # Púrpura
            QColor(255, 152, 0),     # Naranja
            QColor(0, 188, 212),    # Cyan
            QColor(233, 30, 99),     # Rosa
        ]
        
        class_colors = {}
        for i in range(len(classes)):
            class_colors[i] = color_palette[i % len(color_palette)]
        
        return class_colors
    
    def _add_class_dialog(self, parent_dialog: QDialog, classes_list: QListWidget, 
                          class_colors: Dict[int, QColor], current_classes: List[str]):
        """Abre diálogo para añadir nueva clase"""
        from PyQt6.QtWidgets import QInputDialog
        from PyQt6.QtGui import QColor
        
        text, ok = QInputDialog.getText(
            parent_dialog,
            "Añadir Clase",
            "Nombre de la nueva clase:",
            text=""
        )
        
        if ok and text and text.strip():
            class_name = text.strip()
            # Verificar que no exista
            existing_names = [classes_list.item(i).text() for i in range(classes_list.count())]
            if class_name in existing_names:
                QMessageBox.warning(
                    parent_dialog,
                    "Clase Duplicada",
                    f"La clase '{class_name}' ya existe."
                )
                return
            
            # Añadir a la lista
            item = QListWidgetItem(class_name)
            # Color uniforme para todas las clases
            item.setBackground(QColor(248, 249, 250))  # Color uniforme #f8f9fa
            item.setForeground(QColor(33, 37, 41))  # Texto oscuro uniforme
            classes_list.addItem(item)
    
    def _remove_selected_classes(self, classes_list: QListWidget, 
                                 class_colors: Dict[int, QColor], current_classes: List[str]):
        """Elimina las clases seleccionadas"""
        selected_items = classes_list.selectedItems()
        
        if not selected_items:
            QMessageBox.warning(
                self,
                "Ninguna Selección",
                "Por favor, selecciona al menos una clase para eliminar."
            )
            return
        
        # Confirmar eliminación
        class_names = [item.text() for item in selected_items]
        reply = QMessageBox.question(
            self,
            "Confirmar Eliminación",
            f"¿Estás seguro de eliminar {len(class_names)} clase(s)?\n\n" + 
            "\n".join(f"• {name}" for name in class_names),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
        )
        
        if reply == QMessageBox.StandardButton.Yes:
            for item in selected_items:
                row = classes_list.row(item)
                classes_list.takeItem(row)
    
    def save_annotations(self):
        """Guarda las anotaciones en archivo .txt"""
        if not hasattr(self, 'current_label_path') or not self.current_label_path:
            QMessageBox.warning(self, "Advertencia", "No hay archivo de label asociado")
            return
        
        try:
            self._save_yolo_labels(self.current_label_path)
            QMessageBox.information(self, "Éxito", "Anotaciones guardadas")
            self.annotation_changed.emit(self.current_detections)
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Error al guardar: {e}")
    
    def _save_yolo_labels(self, label_path: str):
        """Guarda anotaciones en formato YOLO"""
        if self.current_frame is None:
            return
        
        h, w = self.current_frame.shape[:2]
        label_path = Path(label_path)
        label_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(label_path, 'w') as f:
            for det in self.current_detections:
                x1, y1, x2, y2 = det['bbox']
                
                # Convertir a formato YOLO normalizado
                cx = ((x1 + x2) / 2) / w
                cy = ((y1 + y2) / 2) / h
                width = (x2 - x1) / w
                height = (y2 - y1) / h
                
                # Asegurar rango [0, 1]
                cx = max(0, min(1, cx))
                cy = max(0, min(1, cy))
                width = max(0, min(1, width))
                height = max(0, min(1, height))
                
                cls_id = det['class_id']
                f.write(f"{cls_id} {cx:.6f} {cy:.6f} {width:.6f} {height:.6f}\n")
    
    def load_frame(self, frame_path: str, label_path: Optional[str] = None):
        """Carga frame y label, guarda ruta del label"""
        super().load_frame(frame_path, label_path)
        self.current_label_path = label_path
        # Resetear zoom y pan al cargar nuevo frame
        self.zoom_factor = 1.0
        self.pan_offset = QPoint(0, 0)
    
    def mouseDoubleClickEvent(self, event: QMouseEvent):
        """Maneja doble clic del mouse - cambiar clase del cuadro"""
        if not self.edit_mode or self.current_frame is None:
            return
        
        if event.button() == Qt.MouseButton.LeftButton:
            img_pos = self._widget_to_image_pos(event.pos())
            if img_pos:
                x, y = img_pos
                clicked_idx = self._get_box_at_position(x, y)
                if clicked_idx is not None:
                    self.selected_box_idx = clicked_idx
                    # Mostrar diálogo para cambiar clase
                    new_class = self._show_class_selection_dialog()
                    if new_class is not None:
                        self.current_detections[clicked_idx]['class_id'] = new_class
                        self._draw_frame_with_boxes()
                        self.annotation_changed.emit(self.current_detections)
                    return
        
        super().mouseDoubleClickEvent(event)
    
    def mousePressEvent(self, event: QMouseEvent):
        """Maneja clicks del mouse"""
        # Pan con clic derecho
        if event.button() == Qt.MouseButton.RightButton and not self.edit_mode:
            self.panning = True
            self.pan_start = event.pos()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            return
        
        if not self.edit_mode or self.current_frame is None:
            return
        
        if event.button() == Qt.MouseButton.LeftButton:
            # Convertir coordenadas del widget a coordenadas de imagen
            img_pos = self._widget_to_image_pos(event.pos())
            if img_pos is None:
                return
            
            x, y = img_pos
            
            # PRIMERO: Verificar si click está en un handle de redimensionamiento
            if self.selected_box_idx is not None:
                handle = self._get_resize_handle_at(x, y)
                if handle:
                    self.resizing = True
                    self.resize_handle = handle
                    self.drag_start = QPoint(x, y)
                    self._draw_frame_with_boxes()
                    return
            
            # SEGUNDO: Verificar si click está en una caja existente
            clicked_idx = self._get_box_at_position(x, y)
            
            if clicked_idx is not None:
                # Validar que el índice sea válido
                if not self.current_detections or clicked_idx >= len(self.current_detections):
                    return
                
                self.selected_box_idx = clicked_idx
                # Verificar si el click está en el borde de la caja (para arrastrar)
                det = self.current_detections[clicked_idx]
                if not det or 'bbox' not in det:
                    return
                x1, y1, x2, y2 = det['bbox']
                
                # Si el click está cerca del borde pero no en un handle, arrastrar
                margin = 5
                on_edge = (
                    abs(x - x1) < margin or abs(x - x2) < margin or
                    abs(y - y1) < margin or abs(y - y2) < margin
                )
                
                if on_edge:
                    # Verificar si es un handle
                    handle = self._get_resize_handle_at(x, y)
                    if handle:
                        self.resizing = True
                        self.resize_handle = handle
                    else:
                        self.dragging = True
                else:
                    # Click en el centro, arrastrar toda la caja
                    self.dragging = True
                
                self.drag_start = QPoint(x, y)
                self._draw_frame_with_boxes()
            else:
                # Deseleccionar si se hace click fuera
                self.selected_box_idx = None
                self._draw_frame_with_boxes()
                
                # Iniciar creación de nueva caja
                if hasattr(self, 'adding_box') and self.adding_box and self.new_box_start is not None:
                    # Finalizar creación solo si ya hay un punto de inicio
                    self._finish_add_box(x, y)
                else:
                    # Iniciar creación
                    self.adding_box = True
                    self.new_box_start = QPoint(x, y)
                    self.new_box_end = QPoint(x, y)
    
    def mouseMoveEvent(self, event: QMouseEvent):
        """Maneja movimiento del mouse"""
        # Pan con clic derecho
        if self.panning:
            delta = event.pos() - self.pan_start
            self.pan_offset += delta
            self.pan_start = event.pos()
            self._draw_frame_with_boxes()
            return
        
        img_pos = self._widget_to_image_pos(event.pos())
        
        if not self.edit_mode:
            # Cambiar cursor incluso si no está en modo edición
            if img_pos:
                x, y = img_pos
                if self.selected_box_idx is not None:
                    handle = self._get_resize_handle_at(x, y)
                    if handle:
                        self._set_resize_cursor(handle)
                        return
            self.setCursor(Qt.CursorShape.ArrowCursor)
            return
        
        if img_pos is None:
            self.setCursor(Qt.CursorShape.ArrowCursor)
            return
        
        x, y = img_pos
        
        # Cambiar cursor si está sobre un handle
        if self.selected_box_idx is not None and not self.resizing and not self.dragging:
            handle = self._get_resize_handle_at(x, y)
            if handle:
                self._set_resize_cursor(handle)
            else:
                # Verificar si está sobre la caja
                clicked_idx = self._get_box_at_position(x, y)
                if clicked_idx == self.selected_box_idx:
                    self.setCursor(Qt.CursorShape.SizeAllCursor)
                else:
                    self.setCursor(Qt.CursorShape.ArrowCursor)
        
        if self.resizing and self.selected_box_idx is not None and self.resize_handle:
            # Redimensionar caja
            det = self.current_detections[self.selected_box_idx]
            x1, y1, x2, y2 = det['bbox']
            dx = x - self.drag_start.x()
            dy = y - self.drag_start.y()
            
            # Guardar posición original para límites
            orig_x1, orig_y1, orig_x2, orig_y2 = x1, y1, x2, y2
            
            if self.resize_handle == 'nw':
                x1 = orig_x1 + dx
                y1 = orig_y1 + dy
            elif self.resize_handle == 'ne':
                x2 = orig_x2 + dx
                y1 = orig_y1 + dy
            elif self.resize_handle == 'sw':
                x1 = orig_x1 + dx
                y2 = orig_y2 + dy
            elif self.resize_handle == 'se':
                x2 = orig_x2 + dx
                y2 = orig_y2 + dy
            elif self.resize_handle == 'n':
                y1 = orig_y1 + dy
            elif self.resize_handle == 's':
                y2 = orig_y2 + dy
            elif self.resize_handle == 'w':
                x1 = orig_x1 + dx
            elif self.resize_handle == 'e':
                x2 = orig_x2 + dx
            
            # Asegurar que x1 < x2 y y1 < y2 y tamaño mínimo
            if x1 > x2:
                x1, x2 = x2, x1
            if y1 > y2:
                y1, y2 = y2, y1
            
            # Tamaño mínimo
            min_size = 10
            if abs(x2 - x1) < min_size:
                if self.resize_handle in ['nw', 'w', 'sw']:
                    x1 = x2 - min_size
                else:
                    x2 = x1 + min_size
            if abs(y2 - y1) < min_size:
                if self.resize_handle in ['nw', 'n', 'ne']:
                    y1 = y2 - min_size
                else:
                    y2 = y1 + min_size
            
            # Limitar a los bordes de la imagen
            h, w = self.current_frame.shape[:2]
            x1 = max(0, min(w, x1))
            y1 = max(0, min(h, y1))
            x2 = max(0, min(w, x2))
            y2 = max(0, min(h, y2))
            
            det['bbox'] = [int(x1), int(y1), int(x2), int(y2)]
            self.drag_start = QPoint(x, y)
            self._draw_frame_with_boxes()
        
        elif self.dragging and self.selected_box_idx is not None:
            # Mover caja
            dx = x - self.drag_start.x()
            dy = y - self.drag_start.y()
            
            det = self.current_detections[self.selected_box_idx]
            x1, y1, x2, y2 = det['bbox']
            
            # Calcular nueva posición
            new_x1 = x1 + dx
            new_y1 = y1 + dy
            new_x2 = x2 + dx
            new_y2 = y2 + dy
            
            # Limitar a los bordes de la imagen
            h, w = self.current_frame.shape[:2]
            box_w = x2 - x1
            box_h = y2 - y1
            
            new_x1 = max(0, min(w - box_w, new_x1))
            new_y1 = max(0, min(h - box_h, new_y1))
            new_x2 = new_x1 + box_w
            new_y2 = new_y1 + box_h
            
            det['bbox'] = [int(new_x1), int(new_y1), int(new_x2), int(new_y2)]
            
            self.drag_start = QPoint(x, y)
            self._draw_frame_with_boxes()
        
        elif self.adding_box:
            # Actualizar caja en creación
            self.new_box_end = QPoint(x, y)
            self._draw_frame_with_boxes()
    
    def mouseReleaseEvent(self, event: QMouseEvent):
        """Maneja liberación del mouse"""
        if self.panning:
            self.panning = False
            self.setCursor(Qt.CursorShape.ArrowCursor)
            return
        
        if self.resizing:
            self.resizing = False
            self.resize_handle = None
            self.annotation_changed.emit(self.current_detections)
        elif self.dragging:
            self.dragging = False
            self.annotation_changed.emit(self.current_detections)
        elif self.adding_box and self.new_box_start and self.new_box_end:
            # Finalizar creación de caja
            x1 = min(self.new_box_start.x(), self.new_box_end.x())
            y1 = min(self.new_box_start.y(), self.new_box_end.y())
            x2 = max(self.new_box_start.x(), self.new_box_end.x())
            y2 = max(self.new_box_start.y(), self.new_box_end.y())
            
            # Solo crear si tiene un tamaño mínimo
            if abs(x2 - x1) > 10 and abs(y2 - y1) > 10:
                # MOSTRAR DIÁLOGO PARA SELECCIONAR CLASE
                selected_class = self._show_class_selection_dialog()
                
                if selected_class is not None:
                    new_detection = {
                        'class_id': selected_class,
                        'bbox': [x1, y1, x2, y2],
                        'confidence': 1.0
                    }
                    self.current_detections.append(new_detection)
                    self.selected_box_idx = len(self.current_detections) - 1
                    self.annotation_changed.emit(self.current_detections)
            
            self.adding_box = False
            self.new_box_start = None
            self.new_box_end = None
            self._draw_frame_with_boxes()
    
    def _show_class_selection_dialog(self) -> Optional[int]:
        """Muestra diálogo rápido para seleccionar clase"""
        from utils.config_manager import get_config_manager
        config = get_config_manager()
        classes = config.get("classes.custom_classes", ['Auto', 'Bus', 'Camion', 'Ciclista', 'Moto', 'Peaton'])
        
        # Colores suaves y profesionales para cada clase
        soft_colors = [
            (220, 100, 100),   # Rojo suave - Auto
            (100, 180, 120),   # Verde suave - Bus
            (100, 140, 220),   # Azul suave - Camion
            (240, 200, 100),   # Amarillo suave - Ciclista
            (200, 120, 200),   # Magenta suave - Moto
            (100, 200, 220),   # Cyan suave - Peaton
        ]
        
        dialog = QDialog(self)
        dialog.setWindowTitle("Seleccionar Clase")
        dialog.setModal(True)
        dialog.setMinimumWidth(280)
        dialog.setMinimumHeight(400)
        
        # Estilo general del diálogo
        dialog.setStyleSheet("""
            QDialog {
                background-color: #f5f5f5;
            }
        """)
        
        layout = QVBoxLayout()
        layout.setSpacing(10)
        layout.setContentsMargins(20, 20, 20, 20)
        
        # Título
        title = QLabel("Selecciona la clase:")
        title.setStyleSheet("""
            font-weight: bold; 
            font-size: 14px; 
            color: #333;
            padding: 5px;
        """)
        layout.addWidget(title)
        
        selected_class = None
        
        def on_class_selected(idx):
            nonlocal selected_class
            selected_class = idx
            dialog.accept()
        
        # Crear botones para cada clase con colores suaves
        for i, cls_name in enumerate(classes):
            btn = QPushButton(cls_name)
            btn.setMinimumHeight(45)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            
            # Obtener color suave (usar el índice o un color por defecto)
            if i < len(soft_colors):
                r, g, b = soft_colors[i]
            else:
                # Color gris suave por defecto para clases adicionales
                r, g, b = 180, 180, 180
            
            # Estilo con colores suaves, bordes redondeados y mejor contraste
            btn.setStyleSheet(f"""
                QPushButton {{
                    background-color: rgb({r}, {g}, {b});
                    color: #ffffff;
                    font-weight: bold;
                    font-size: 13px;
                    border: 2px solid rgb({max(0, r-30)}, {max(0, g-30)}, {max(0, b-30)});
                    border-radius: 8px;
                    padding: 8px;
                    text-align: center;
                }}
                QPushButton:hover {{
                    background-color: rgb({min(255, r+20)}, {min(255, g+20)}, {min(255, b+20)});
                    border: 2px solid rgb({max(0, r-20)}, {max(0, g-20)}, {max(0, b-20)});
                }}
                QPushButton:pressed {{
                    background-color: rgb({max(0, r-20)}, {max(0, g-20)}, {max(0, b-20)});
                    border: 2px solid rgb({max(0, r-40)}, {max(0, g-40)}, {max(0, b-40)});
                }}
            """)
            
            btn.clicked.connect(lambda checked, idx=i: on_class_selected(idx))
            layout.addWidget(btn)
        
        # Espaciador
        layout.addStretch()
        
        # Botón cancelar con estilo diferente
        cancel_btn = QPushButton("Cancelar")
        cancel_btn.setMinimumHeight(40)
        cancel_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        cancel_btn.setStyleSheet("""
            QPushButton {
                background-color: #e0e0e0;
                color: #333;
                font-weight: bold;
                font-size: 12px;
                border: 2px solid #b0b0b0;
                border-radius: 8px;
                padding: 8px;
            }
            QPushButton:hover {
                background-color: #d0d0d0;
                border: 2px solid #a0a0a0;
            }
            QPushButton:pressed {
                background-color: #c0c0c0;
                border: 2px solid #909090;
            }
        """)
        cancel_btn.clicked.connect(dialog.reject)
        layout.addWidget(cancel_btn)
        
        dialog.setLayout(layout)
        
        # Permitir cancelar con ESC
        dialog.setWindowFlags(Qt.WindowType.Dialog | Qt.WindowType.WindowCloseButtonHint)
        
        if dialog.exec() == QDialog.DialogCode.Accepted:
            return selected_class
        return None
    
    def _widget_to_image_pos(self, widget_pos: QPoint) -> Optional[Tuple[int, int]]:
        """Convierte posición del widget a posición en imagen (considerando zoom y pan)"""
        if self.current_frame is None or self.image_label.pixmap() is None:
            return None
        
        # Obtener posición relativa al label
        label_pos = self.image_label.mapFrom(self, widget_pos)
        pixmap = self.image_label.pixmap()
        
        if pixmap is None:
            return None
        
        img_h, img_w = self.current_frame.shape[:2]
        
        # Si hay zoom o pan, ajustar coordenadas
        if self.zoom_factor != 1.0 or self.pan_offset != QPoint(0, 0):
            # Calcular tamaño escalado
            scaled_w = int(img_w * self.zoom_factor)
            scaled_h = int(img_h * self.zoom_factor)
            
            # Ajustar por pan offset
            adjusted_x = label_pos.x() - self.pan_offset.x()
            adjusted_y = label_pos.y() - self.pan_offset.y()
            
            # Convertir a coordenadas de imagen original
            img_x = int(adjusted_x / self.zoom_factor)
            img_y = int(adjusted_y / self.zoom_factor)
        else:
            # Sin zoom/pan, usar lógica original
            pixmap_size = pixmap.size()
            scale_x = pixmap_size.width() / img_w
            scale_y = pixmap_size.height() / img_h
            
            # Calcular offset (centrado)
            offset_x = (self.image_label.width() - pixmap_size.width()) / 2
            offset_y = (self.image_label.height() - pixmap_size.height()) / 2
            
            # Convertir coordenadas
            img_x = int((label_pos.x() - offset_x) / scale_x)
            img_y = int((label_pos.y() - offset_y) / scale_y)
        
        # Verificar límites
        if 0 <= img_x < img_w and 0 <= img_y < img_h:
            return (img_x, img_y)
        
        return None
    
    def _get_box_at_position(self, x: int, y: int) -> Optional[int]:
        """Obtiene índice de caja en posición (x, y)"""
        # Buscar de atrás hacia adelante para encontrar la caja superior
        for i in range(len(self.current_detections) - 1, -1, -1):
            det = self.current_detections[i]
            x1, y1, x2, y2 = det['bbox']
            if x1 <= x <= x2 and y1 <= y <= y2:
                return i
        return None
    
    def _get_resize_handle_at(self, x: int, y: int) -> Optional[str]:
        """Encuentra el handle de redimensionamiento en la posición (x, y)"""
        if self.selected_box_idx is None:
            return None
        
        # Validar que el índice sea válido
        if not self.current_detections or self.selected_box_idx >= len(self.current_detections):
            return None
        
        det = self.current_detections[self.selected_box_idx]
        if not det or 'bbox' not in det:
            return None
        
        x1, y1, x2, y2 = det['bbox']
        
        # Tamaño del handle (aumentado para mejor detección)
        handle_size = 12
        
        # Calcular distancias
        dist_nw = ((x - x1) ** 2 + (y - y1) ** 2) ** 0.5
        dist_ne = ((x - x2) ** 2 + (y - y1) ** 2) ** 0.5
        dist_sw = ((x - x1) ** 2 + (y - y2) ** 2) ** 0.5
        dist_se = ((x - x2) ** 2 + (y - y2) ** 2) ** 0.5
        
        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2
        
        # Handles en las esquinas (prioridad)
        if dist_nw < handle_size:
            return 'nw'
        elif dist_ne < handle_size:
            return 'ne'
        elif dist_sw < handle_size:
            return 'sw'
        elif dist_se < handle_size:
            return 'se'
        # Handles en los bordes (solo si no está en una esquina)
        elif abs(x - center_x) < handle_size and abs(y - y1) < handle_size:
            return 'n'
        elif abs(x - center_x) < handle_size and abs(y - y2) < handle_size:
            return 's'
        elif abs(y - center_y) < handle_size and abs(x - x1) < handle_size:
            return 'w'
        elif abs(y - center_y) < handle_size and abs(x - x2) < handle_size:
            return 'e'
        
        return None
    
    def _set_resize_cursor(self, handle: str):
        """Establece el cursor apropiado según el handle"""
        cursors = {
            'nw': Qt.CursorShape.SizeFDiagCursor,
            'ne': Qt.CursorShape.SizeBDiagCursor,
            'sw': Qt.CursorShape.SizeBDiagCursor,
            'se': Qt.CursorShape.SizeFDiagCursor,
            'n': Qt.CursorShape.SizeVerCursor,
            's': Qt.CursorShape.SizeVerCursor,
            'w': Qt.CursorShape.SizeHorCursor,
            'e': Qt.CursorShape.SizeHorCursor,
        }
        self.setCursor(cursors.get(handle, Qt.CursorShape.ArrowCursor))
    
    def _finish_add_box(self, x: int, y: int):
        """Finaliza creación de nueva caja"""
        if not hasattr(self, 'new_box_start') or self.new_box_start is None:
            self.adding_box = False
            self.new_box_start = None
            self.new_box_end = None
            return
        
        x1 = min(self.new_box_start.x(), x)
        y1 = min(self.new_box_start.y(), y)
        x2 = max(self.new_box_start.x(), x)
        y2 = max(self.new_box_start.y(), y)
        
        # Validar tamaño mínimo
        if abs(x2 - x1) < 10 or abs(y2 - y1) < 10:
            self.adding_box = False
            return
        
        # Añadir nueva detección
        cls_id = self.class_combo.currentIndex()
        self.current_detections.append({
            'class_id': cls_id,
            'bbox': [x1, y1, x2, y2],
            'confidence': 1.0
        })
        
        self.adding_box = False
        self._draw_frame_with_boxes()
        self.annotation_changed.emit(self.current_detections)
    
    def _draw_frame_with_boxes(self):
        """Dibuja frame con bboxes, resaltando la seleccionada y mostrando preview"""
        if self.current_frame is None:
            return
        
        frame_rgb = cv2.cvtColor(self.current_frame.copy(), cv2.COLOR_BGR2RGB)
        h, w = frame_rgb.shape[:2]
        
        q_image = QImage(frame_rgb.data, w, h, QImage.Format.Format_RGB888)
        pixmap = QPixmap.fromImage(q_image)
        
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        
        font = QFont()
        font.setPointSize(12)
        font.setBold(True)
        painter.setFont(font)
        
        # Cargar nombres de clases desde configuración
        from utils.config_manager import get_config_manager
        config = get_config_manager()
        class_names_list = config.get("classes.custom_classes", ['Auto', 'Bus', 'Camion', 'Ciclista', 'Moto', 'Peaton'])
        class_names = {i: name for i, name in enumerate(class_names_list)}
        
        # Dibujar todas las cajas
        for i, det in enumerate(self.current_detections):
            cls_id = det['class_id']
            x1, y1, x2, y2 = det['bbox']
            conf = det.get('confidence', 1.0)
            
            # Color de la clase
            color = self.class_colors.get(cls_id, QColor(255, 255, 255))
            
            # Resaltar caja seleccionada con borde más grueso y color más brillante
            if i == self.selected_box_idx:
                # Borde grueso y brillante
                pen = QPen(color.lighter(150), 4)
                painter.setPen(pen)
                # Fondo semitransparente
                painter.setBrush(QColor(color.red(), color.green(), color.blue(), 30))
                painter.drawRect(x1, y1, x2 - x1, y2 - y1)
                
                # Dibujar handles de redimensionamiento (más grandes y visibles)
                handle_size = 12
                handle_color = color.lighter(150)
                
                # Fondo blanco para mejor visibilidad
                painter.setBrush(QColor(255, 255, 255))
                painter.setPen(QPen(QColor(0, 0, 0), 2))
                
                # Esquinas (más grandes)
                painter.drawEllipse(x1 - handle_size//2, y1 - handle_size//2, handle_size, handle_size)
                painter.drawEllipse(x2 - handle_size//2, y1 - handle_size//2, handle_size, handle_size)
                painter.drawEllipse(x1 - handle_size//2, y2 - handle_size//2, handle_size, handle_size)
                painter.drawEllipse(x2 - handle_size//2, y2 - handle_size//2, handle_size, handle_size)
                
                # Relleno de color en las esquinas
                painter.setBrush(handle_color)
                painter.setPen(QPen(handle_color, 1))
                painter.drawEllipse(x1 - handle_size//2 + 2, y1 - handle_size//2 + 2, handle_size - 4, handle_size - 4)
                painter.drawEllipse(x2 - handle_size//2 + 2, y1 - handle_size//2 + 2, handle_size - 4, handle_size - 4)
                painter.drawEllipse(x1 - handle_size//2 + 2, y2 - handle_size//2 + 2, handle_size - 4, handle_size - 4)
                painter.drawEllipse(x2 - handle_size//2 + 2, y2 - handle_size//2 + 2, handle_size - 4, handle_size - 4)
                
                # Bordes (más pequeños)
                center_x = (x1 + x2) // 2
                center_y = (y1 + y2) // 2
                edge_handle_size = 10
                
                painter.setBrush(QColor(255, 255, 255))
                painter.setPen(QPen(QColor(0, 0, 0), 2))
                painter.drawEllipse(center_x - edge_handle_size//2, y1 - edge_handle_size//2, edge_handle_size, edge_handle_size)
                painter.drawEllipse(center_x - edge_handle_size//2, y2 - edge_handle_size//2, edge_handle_size, edge_handle_size)
                painter.drawEllipse(x1 - edge_handle_size//2, center_y - edge_handle_size//2, edge_handle_size, edge_handle_size)
                painter.drawEllipse(x2 - edge_handle_size//2, center_y - edge_handle_size//2, edge_handle_size, edge_handle_size)
                
                # Relleno de color en los bordes
                painter.setBrush(handle_color)
                painter.setPen(QPen(handle_color, 1))
                painter.drawEllipse(center_x - edge_handle_size//2 + 2, y1 - edge_handle_size//2 + 2, edge_handle_size - 4, edge_handle_size - 4)
                painter.drawEllipse(center_x - edge_handle_size//2 + 2, y2 - edge_handle_size//2 + 2, edge_handle_size - 4, edge_handle_size - 4)
                painter.drawEllipse(x1 - edge_handle_size//2 + 2, center_y - edge_handle_size//2 + 2, edge_handle_size - 4, edge_handle_size - 4)
                painter.drawEllipse(x2 - edge_handle_size//2 + 2, center_y - edge_handle_size//2 + 2, edge_handle_size - 4, edge_handle_size - 4)
            else:
                # Caja normal
                pen = QPen(color, 2)
                painter.setPen(pen)
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawRect(x1, y1, x2 - x1, y2 - y1)
            
            # Dibujar etiqueta
            class_name = class_names.get(cls_id, f'Class{cls_id}')
            if conf < 1.0:
                label = f"{class_name} {conf:.2f}"
            else:
                label = class_name
            
            # Fondo para texto
            text_rect = painter.fontMetrics().boundingRect(label)
            painter.fillRect(x1, y1 - text_rect.height() - 4,
                           text_rect.width() + 4, text_rect.height() + 4,
                           QColor(0, 0, 0, 180))
            
            # Texto
            painter.setPen(QPen(QColor(255, 255, 255), 1))
            painter.drawText(x1 + 2, y1 - 4, label)
        
        # Dibujar preview de caja en creación
        if self.adding_box and self.new_box_start and self.new_box_end:
            x1 = min(self.new_box_start.x(), self.new_box_end.x())
            y1 = min(self.new_box_start.y(), self.new_box_end.y())
            x2 = max(self.new_box_start.x(), self.new_box_end.x())
            y2 = max(self.new_box_start.y(), self.new_box_end.y())
            
            # Preview con línea punteada y color verde
            pen = QPen(QColor(0, 255, 0), 2, Qt.PenStyle.DashLine)
            painter.setPen(pen)
            painter.setBrush(QColor(0, 255, 0, 30))
            painter.drawRect(x1, y1, x2 - x1, y2 - y1)
            
            # Etiqueta de preview
            class_name = class_names.get(self.class_combo.currentIndex(), 'Nueva')
            label = f"{class_name} (Preview)"
            text_rect = painter.fontMetrics().boundingRect(label)
            painter.fillRect(x1, y1 - text_rect.height() - 4,
                           text_rect.width() + 4, text_rect.height() + 4,
                           QColor(0, 255, 0, 180))
            painter.setPen(QPen(QColor(255, 255, 255), 1))
            painter.drawText(x1 + 2, y1 - 4, label)
        
        painter.end()
        
        # Aplicar zoom y pan
        if self.zoom_factor != 1.0 or self.pan_offset != QPoint(0, 0):
            # Escalar según zoom
            scaled_size = QPoint(int(pixmap.width() * self.zoom_factor), int(pixmap.height() * self.zoom_factor))
            scaled_pixmap = pixmap.scaled(
                scaled_size.x(), scaled_size.y(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation
            )
            
            # Crear pixmap final con pan
            final_pixmap = QPixmap(self.image_label.size())
            final_pixmap.fill(QColor(0, 0, 0))
            final_painter = QPainter(final_pixmap)
            final_painter.drawPixmap(self.pan_offset, scaled_pixmap)
            final_painter.end()
            
            self.image_label.setPixmap(final_pixmap)
        else:
            # Mostrar en label sin zoom/pan
            scaled_pixmap = pixmap.scaled(
                self.image_label.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation
            )
            self.image_label.setPixmap(scaled_pixmap)
    
    def wheelEvent(self, event: QWheelEvent):
        """Maneja rueda del mouse para zoom"""
        if self.current_frame is None:
            return
        
        # Zoom con Ctrl + rueda, o solo rueda si está en modo edición
        if event.modifiers() == Qt.KeyboardModifier.ControlModifier or self.edit_mode:
            delta = event.angleDelta().y()
            if delta > 0:
                self.set_zoom(self.zoom_factor * 1.1)
            else:
                self.set_zoom(self.zoom_factor / 1.1)
            return
        
        super().wheelEvent(event)
    
    def set_zoom(self, factor: float):
        """Establece el nivel de zoom"""
        self.zoom_factor = max(0.1, min(5.0, factor))  # Limitar entre 0.1x y 5.0x
        self._draw_frame_with_boxes()
        self.info_label.setText(f"Zoom: {self.zoom_factor:.1f}x")
    
    def reset_zoom(self):
        """Resetea zoom y pan"""
        self.zoom_factor = 1.0
        self.pan_offset = QPoint(0, 0)
        self._draw_frame_with_boxes()
        self.info_label.setText("Zoom reseteado")

