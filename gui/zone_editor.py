"""
Editor Gráfico de Zonas RILSA
Permite dibujar líneas y polígonos sobre video para definir zonas de conteo
"""

import cv2
import numpy as np
import logging
from pathlib import Path
from typing import List, Tuple, Optional
from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QLabel, 
                             QPushButton, QComboBox, QLineEdit, QListWidget,
                             QListWidgetItem, QMessageBox, QDialog, QDialogButtonBox,
                             QGroupBox, QScrollArea)
from PyQt6.QtCore import Qt, pyqtSignal, QPoint, QRect
from PyQt6.QtGui import QImage, QPixmap, QPainter, QPen, QColor, QMouseEvent

from core.zone_manager import ZoneManager
from gui.styles import get_button_style, PANEL_STYLE

logger = logging.getLogger(__name__)


class ZoneEditor(QWidget):
    """Editor gráfico para dibujar zonas sobre video"""
    
    # Señales
    zone_added = pyqtSignal(str)  # zone_id
    zone_removed = pyqtSignal(str)  # zone_id
    zones_saved = pyqtSignal()
    
    def __init__(self, zone_manager: ZoneManager, parent=None):
        super().__init__(parent)
        self.zone_manager = zone_manager
        
        # Estado de dibujo
        self.drawing_mode = None  # 'polygon', None
        self.current_points = []
        self.zones_to_draw = []
        
        # Frame actual
        self.current_frame = None
        self.frame_pixmap = None
        
        # Zonas seleccionadas
        self.selected_zone_id = None
        self.current_polygon_id = None  # Zona poligonal direccional seleccionada para configurar
        
        self.setup_ui()
        self.load_zones()
    
    def setup_ui(self):
        """Configura la interfaz"""
        layout = QVBoxLayout()
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(12)
        
        # Instrucciones
        instructions = QLabel(
            "Configura POLÍGONOS direccionales (Norte/Sur/Este/Oeste) para conteo Origen-Destino.\n"
            "1) Crea una nueva zona poligonal, 2) Selecciónala del menú, 3) Haz clic en 3+ puntos del video, 4) Pulsa 'Finalizar Polígono'.\n"
            "Usa la lista para activar/desactivar polígonos individualmente (solo los activos se usan en el conteo)."
        )
        instructions.setStyleSheet("color: #495057; font-size: 11px; padding: 8px; background-color: #e9ecef; border-radius: 4px;")
        instructions.setWordWrap(True)
        layout.addWidget(instructions)
        
        # Selección de polígono
        polygon_selection_layout = QHBoxLayout()
        polygon_label = QLabel("Polígono a configurar:")
        polygon_label.setMinimumWidth(140)
        polygon_selection_layout.addWidget(polygon_label)

        self.add_polygon_button = QPushButton("🟦 Nueva Zona (Polígono)")
        self.add_polygon_button.setStyleSheet(get_button_style('outline', 'small'))
        self.add_polygon_button.setToolTip("Crea una zona poligonal direccional (N/S/E/O) para conteo OD.")
        self.add_polygon_button.clicked.connect(self.create_new_direction_polygon)
        polygon_selection_layout.addWidget(self.add_polygon_button)
        
        self.polygon_combo = QComboBox()
        self.polygon_combo.addItem("-- Seleccionar polígono --", None)
        
        # Agregar polígonos direccionales
        direction_polys = self.zone_manager.get_direction_polygons_filtered(include_disabled=True)
        for zone_id, zone in direction_polys.items():
            md = zone.metadata or {}
            enabled = md.get('enabled', True)
            direction = (md.get('direction') or '').strip().capitalize()
            configured = md.get('configured', len(zone.points) >= 3)
            prefix = "☑" if enabled else "☐"
            status = "✓" if configured else "⚠"
            self.polygon_combo.addItem(f"{prefix} {status} {zone.name} [{direction}]", zone_id)
        
        self.polygon_combo.currentIndexChanged.connect(self.on_polygon_selected)
        polygon_selection_layout.addWidget(self.polygon_combo, 1)
        
        layout.addLayout(polygon_selection_layout)
        
        # Barra de herramientas
        toolbar = QHBoxLayout()
        
        toolbar.addStretch()
        
        # Botones
        self.save_button = QPushButton("💾 Guardar Configuración")
        self.save_button.setStyleSheet(get_button_style('primary', 'medium'))
        self.save_button.clicked.connect(self.save_zones)
        toolbar.addWidget(self.save_button)
        
        self.delete_polygon_button = QPushButton("🗑️ Eliminar Polígono")
        self.delete_polygon_button.setStyleSheet(get_button_style('outline', 'medium'))
        self.delete_polygon_button.setToolTip("Elimina el polígono seleccionado.")
        self.delete_polygon_button.clicked.connect(self.delete_selected_polygon)
        toolbar.addWidget(self.delete_polygon_button)

        self.edit_polygon_button = QPushButton("✏️ Editar Zona")
        self.edit_polygon_button.setStyleSheet(get_button_style('outline', 'medium'))
        self.edit_polygon_button.setToolTip("Permite renombrar/cambiar dirección y redibujar el polígono seleccionado.")
        self.edit_polygon_button.clicked.connect(self.edit_selected_polygon)
        toolbar.addWidget(self.edit_polygon_button)

        self.finish_polygon_button = QPushButton("✅ Finalizar Polígono")
        self.finish_polygon_button.setStyleSheet(get_button_style('outline', 'medium'))
        self.finish_polygon_button.setToolTip("Guarda la zona poligonal con los puntos actuales (3+).")
        self.finish_polygon_button.clicked.connect(self.finish_direction_polygon)
        toolbar.addWidget(self.finish_polygon_button)

        self.clear_button = QPushButton("🗑️ Limpiar Selección")
        self.clear_button.setStyleSheet(get_button_style('outline', 'medium'))
        self.clear_button.clicked.connect(self.clear_current_drawing)
        toolbar.addWidget(self.clear_button)
        
        layout.addLayout(toolbar)
        
        # Área de dibujo
        self.drawing_label = QLabel("Carga un frame para comenzar")
        self.drawing_label.setMinimumSize(800, 600)
        self.drawing_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.drawing_label.setStyleSheet("""
            background-color: #f8f9fa;
            border: 2px dashed #dee2e6;
            border-radius: 8px;
        """)
        self.drawing_label.setMouseTracking(True)
        self.drawing_label.mousePressEvent = self.on_mouse_press
        self.drawing_label.mouseMoveEvent = self.on_mouse_move
        layout.addWidget(self.drawing_label)
        
        # Lista de polígonos configurados
        zones_group = QGroupBox("Polígonos (activar/desactivar)")
        zones_group.setStyleSheet(PANEL_STYLE)
        zones_layout = QVBoxLayout()
        
        self.zones_list = QListWidget()
        self.zones_list.setMaximumHeight(200)
        self.zones_list.itemClicked.connect(self.on_zone_selected)
        self.zones_list.itemChanged.connect(self.on_zone_item_changed)
        zones_layout.addWidget(self.zones_list)
        
        zones_group.setLayout(zones_layout)
        layout.addWidget(zones_group)
        
        layout.addStretch()
        self.setLayout(layout)
    
    def load_frame(self, frame_path: str, video_path: Optional[str] = None, seconds_offset: float = 3.0):
        """
        Carga un frame para dibujar zonas
        
        Args:
            frame_path: Ruta al frame (imagen) o None si se debe extraer del video
            video_path: Ruta al video (opcional, si se proporciona, extrae frame de aquí)
            seconds_offset: Segundos desde el inicio del video para extraer el frame (default: 3.0)
        """
        try:
            frame = None
            
            # Si se proporciona video_path, extraer frame del video
            if video_path and Path(video_path).exists():
                cap = cv2.VideoCapture(str(video_path))
                if cap.isOpened():
                    fps = cap.get(cv2.CAP_PROP_FPS)
                    if fps > 0:
                        # Calcular frame número basado en segundos
                        frame_number = int(fps * seconds_offset)
                        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
                        ret, frame = cap.read()
                        if ret and frame is not None:
                            logger.info(f"Frame extraído del video en {seconds_offset}s (frame {frame_number})")
                        else:
                            # Si falla, intentar con el primer frame
                            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                            ret, frame = cap.read()
                    else:
                        # Si no hay FPS válido, usar primer frame
                        ret, frame = cap.read()
                    cap.release()
            
            # Si no se pudo extraer del video o no se proporcionó video_path, intentar cargar desde frame_path
            if frame is None and frame_path:
                frame = cv2.imread(frame_path)
            
            if frame is None:
                if video_path:
                    QMessageBox.warning(self, "Error", f"No se pudo extraer frame del video:\n{video_path}")
                else:
                    QMessageBox.warning(self, "Error", f"No se pudo cargar frame: {frame_path}")
                return
            
            self.current_frame = frame
            self.update_frame_display()
            
        except Exception as e:
            logger.error(f"Error al cargar frame: {e}")
            QMessageBox.critical(self, "Error", f"Error al cargar frame:\n{e}")
    
    def update_frame_display(self):
        """Actualiza la visualización del frame con zonas dibujadas"""
        if self.current_frame is None:
            return
        
        # Convertir BGR a RGB
        frame_rgb = cv2.cvtColor(self.current_frame, cv2.COLOR_BGR2RGB)
        h, w, ch = frame_rgb.shape
        bytes_per_line = ch * w
        
        # Crear QImage
        q_image = QImage(frame_rgb.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
        
        # Dibujar zonas sobre el frame
        painter = QPainter(q_image)
        
        # Dibujar polígonos existentes
        for zone_id, zone in self.zone_manager.get_all_zones().items():
            if zone.zone_type == 'polygon' and len(zone.points) >= 3:
                md = zone.metadata or {}
                enabled = md.get('enabled', True)
                direction = (md.get('direction') or '').strip().capitalize()

                if not enabled:
                    outline = QColor(150, 150, 150)
                    fill = QColor(150, 150, 150, 40)
                elif direction == "Norte":
                    outline = QColor(0, 180, 255)
                    fill = QColor(0, 180, 255, 45)
                elif direction == "Sur":
                    outline = QColor(255, 80, 180)
                    fill = QColor(255, 80, 180, 45)
                elif direction == "Este":
                    outline = QColor(255, 200, 0)
                    fill = QColor(255, 200, 0, 45)
                elif direction == "Oeste":
                    outline = QColor(255, 140, 0)
                    fill = QColor(255, 140, 0, 45)
                else:
                    outline = QColor(255, 0, 0)
                    fill = QColor(255, 0, 0, 45)

                pen = QPen(outline, 2)
                painter.setPen(pen)
                painter.setBrush(fill)
                
                from PyQt6.QtGui import QPolygon
                polygon = QPolygon()
                for point in zone.points:
                    polygon.append(QPoint(int(point[0]), int(point[1])))
                painter.drawPolygon(polygon)

                # Etiqueta
                try:
                    cx = int(sum(p[0] for p in zone.points) / len(zone.points))
                    cy = int(sum(p[1] for p in zone.points) / len(zone.points))
                    suffix = "" if enabled else " (INACTIVA)"
                    painter.setPen(QPen(QColor(255, 255, 255), 3))
                    painter.drawText(cx + 5, cy - 5, f"{zone.name}{suffix}")
                except Exception:
                    pass
        
        # Dibujar puntos actuales (en coordenadas del frame original)
        if self.current_points:
            pen = QPen(QColor(0, 0, 255), 8)  # Azul para puntos
            painter.setPen(pen)
            for point in self.current_points:
                x = int(point[0])
                y = int(point[1])
                painter.drawEllipse(x - 8, y - 8, 16, 16)
        
        painter.end()
        
        # Escalar para mostrar
        pixmap = QPixmap.fromImage(q_image)
        scaled_pixmap = pixmap.scaled(
            self.drawing_label.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation
        )
        
        self.frame_pixmap = scaled_pixmap
        self.drawing_label.setPixmap(scaled_pixmap)
    
    def on_polygon_selected(self, index: int):
        """Maneja la selección de polígono direccional"""
        polygon_id = self.polygon_combo.currentData()
        if polygon_id:
            self.current_polygon_id = polygon_id
            self.drawing_mode = 'polygon'
            self.current_points = []
            logger.info(f"Polígono seleccionado para configurar: {polygon_id}")
            
            # Si el polígono ya está configurado, mostrar sus puntos actuales
            zone = self.zone_manager.get_zone(polygon_id)
            if zone and zone.metadata and zone.metadata.get('configured') and len(zone.points) >= 3:
                # Cargar los puntos existentes para edición
                self.current_points = zone.points.copy()
                self.update_frame_display()
        else:
            self.current_polygon_id = None
            self.drawing_mode = None
            self.current_points = []
    
    def select_polygon_in_combo(self, polygon_id: str):
        """Selecciona un polígono específico en el combo del editor"""
        for i in range(self.polygon_combo.count()):
            if self.polygon_combo.itemData(i) == polygon_id:
                self.polygon_combo.setCurrentIndex(i)
                self.on_polygon_selected(i)
                break
    
    def on_mode_changed(self, index: int):
        """Cambia el modo de dibujo (legacy, ahora se usa on_line_selected)"""
        if index == 0:
            self.drawing_mode = None
        elif index == 1:
            self.drawing_mode = 'line'
            self.current_points = []
        elif index == 2:
            self.drawing_mode = 'polygon'
            self.current_points = []
    
    def on_mouse_press(self, event: QMouseEvent):
        """Maneja clicks del mouse"""
        if self.current_frame is None or self.drawing_mode is None:
            return

        # Validar selección según modo
        if self.drawing_mode == 'polygon' and not self.current_polygon_id:
            QMessageBox.information(
                self,
                "Información",
                "Primero crea o selecciona un polígono del menú desplegable."
            )
            return
        
        # Obtener coordenadas relativas al frame
        if self.frame_pixmap:
            pixmap_rect = self.frame_pixmap.rect()
            label_rect = self.drawing_label.rect()
            
            # Calcular escala
            scale_x = self.current_frame.shape[1] / pixmap_rect.width()
            scale_y = self.current_frame.shape[0] / pixmap_rect.height()
            
            # Coordenadas relativas al pixmap
            x = (event.position().x() - (label_rect.width() - pixmap_rect.width()) / 2) * scale_x
            y = (event.position().y() - (label_rect.height() - pixmap_rect.height()) / 2) * scale_y
            
            if self.drawing_mode == 'polygon':
                self.current_points.append((x, y))
                self.update_frame_display()
        
        self.update_frame_display()
    
    def on_mouse_move(self, event: QMouseEvent):
        """Maneja movimiento del mouse (para preview)"""
        # Puede implementarse preview de línea/polígono
        pass
    
    def finish_predefined_line(self):
        """Termina de configurar una línea predefinida"""
        if len(self.current_points) < 2 or not self.current_line_id:
            return
        
        try:
            # Configurar la línea predefinida con los puntos
            success = self.zone_manager.configure_predefined_line(
                self.current_line_id,
                self.current_points[:2]
            )
            
            if success:
                zone = self.zone_manager.get_zone(self.current_line_id)
                QMessageBox.information(
                    self,
                    "Éxito",
                    f"Línea '{zone.name}' configurada correctamente.\n\n"
                    f"Punto 1: ({self.current_points[0][0]:.0f}, {self.current_points[0][1]:.0f})\n"
                    f"Punto 2: ({self.current_points[1][0]:.0f}, {self.current_points[1][1]:.0f})"
                )
                self.zone_added.emit(self.current_line_id)
                self.current_points = []
                self.current_line_id = None
                self.line_combo.setCurrentIndex(0)
                self.update_frame_display()
            else:
                QMessageBox.warning(self, "Error", "No se pudo configurar la línea")
                
        except Exception as e:
            logger.error(f"Error al configurar línea: {e}", exc_info=True)
            QMessageBox.critical(self, "Error", f"Error al configurar línea:\n{e}")
    
    def finish_line(self):
        """Termina de dibujar una línea (legacy)"""
        if len(self.current_points) < 2:
            return
        
        # Diálogo para nombre
        from PyQt6.QtWidgets import QInputDialog
        name, ok = QInputDialog.getText(
            self, "Nombre de Zona", "Ingresa un nombre para esta zona:"
        )
        
        if not ok or not name:
            self.current_points = []
            return
        
        # Crear zona
        zone_id = f"line_{len(self.zone_manager.get_all_zones())}"
        success = self.zone_manager.add_line_zone(
            zone_id, self.current_points[:2], name
        )
        
        if success:
            self.zone_added.emit(zone_id)
            self.load_zones()
            self.current_points = []
            if hasattr(self, 'mode_combo'):
                self.mode_combo.setCurrentIndex(0)
        else:
            QMessageBox.warning(self, "Error", "No se pudo crear la zona")
    
    def finish_polygon(self):
        """Termina de dibujar un polígono (doble click o botón)"""
        if len(self.current_points) < 3:
            QMessageBox.warning(self, "Advertencia", "Un polígono necesita al menos 3 puntos")
            return
        
        # Diálogo para nombre
        from PyQt6.QtWidgets import QInputDialog
        name, ok = QInputDialog.getText(
            self, "Nombre de Zona", "Ingresa un nombre para esta zona:"
        )
        
        if not ok or not name:
            self.current_points = []
            return
        
        # Crear zona
        zone_id = f"polygon_{len(self.zone_manager.get_all_zones())}"
        success = self.zone_manager.add_polygon_zone(
            zone_id, self.current_points, name
        )
        
        if success:
            self.zone_added.emit(zone_id)
            self.load_zones()
            self.current_points = []
            self.mode_combo.setCurrentIndex(0)
        else:
            QMessageBox.warning(self, "Error", "No se pudo crear la zona")
    
    def clear_current_drawing(self):
        """
        Limpia la selección actual del editor:
        - Borra puntos temporales
        - Quita el polígono seleccionado del combo (sale del modo edición)
        """
        self.current_points = []
        self.selected_zone_id = None
        self.current_polygon_id = None
        self.drawing_mode = None
        if hasattr(self, 'polygon_combo'):
            self.polygon_combo.setCurrentIndex(0)
        self.update_frame_display()

    def delete_selected_polygon(self):
        """Elimina el polígono actualmente seleccionado en el combo (o el seleccionado en la lista)."""
        # Priorizar el polígono seleccionado en el combo
        zone_id = self.current_polygon_id or self.selected_zone_id
        if not zone_id:
            QMessageBox.information(self, "Info", "Selecciona un polígono primero.")
            return

        zone = self.zone_manager.get_zone(zone_id)
        if not zone or zone.zone_type != 'polygon':
            QMessageBox.warning(self, "Advertencia", "La selección actual no es un polígono direccional.")
            return

        reply = QMessageBox.question(
            self,
            "Confirmar",
            f"¿Eliminar la zona poligonal?\n\n{zone.name}\n\nSe eliminará completamente.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        
        self.zone_manager.remove_zone(zone_id)
        # Guardar + refrescar UI
        try:
            self.zone_manager.save_zones()
        except Exception:
            pass
        self.load_zones()
        self.refresh_polygon_combo()
        self.clear_current_drawing()
    
    def load_zones(self):
        """Carga polígonos en la lista"""
        self.zones_list.clear()
        for zone_id, zone in self.zone_manager.get_all_zones().items():
            if zone.zone_type != 'polygon':
                continue
            md = zone.metadata or {}
            enabled = md.get('enabled', True)
            configured = md.get('configured', len(zone.points) >= 3)
            direction = (md.get('direction') or '').strip().capitalize()
            if direction not in ['Norte', 'Sur', 'Este', 'Oeste']:
                continue
            status = "✓" if configured else "⚠"
            prefix = "☑" if enabled else "☐"
            item = QListWidgetItem(f"{prefix} {status} {zone.name} [{direction}]")
            item.setData(Qt.ItemDataRole.UserRole, zone_id)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked if enabled else Qt.CheckState.Unchecked)
            self.zones_list.addItem(item)

    def on_zone_item_changed(self, item: QListWidgetItem):
        """Activa/desactiva una línea desde la lista."""
        zone_id = item.data(Qt.ItemDataRole.UserRole)
        if not zone_id:
            return
        enabled = item.checkState() == Qt.CheckState.Checked
        self.zone_manager.set_zone_enabled(zone_id, enabled)
        # Guardar inmediatamente para que se respete en análisis
        try:
            self.zone_manager.save_zones()
        except Exception:
            pass
        self.refresh_polygon_combo()
        self.update_frame_display()

    def create_new_direction_polygon(self):
        """Crea una nueva zona poligonal direccional (N/S/E/O) y entra en modo dibujo."""
        from PyQt6.QtWidgets import QInputDialog
        direction, ok = QInputDialog.getItem(
            self,
            "Dirección",
            "Selecciona la dirección para la zona:",
            ["Norte", "Sur", "Este", "Oeste"],
            0,
            False
        )
        if not ok:
            return
        name, ok2 = QInputDialog.getText(
            self,
            "Nombre",
            "Nombre para la zona (opcional):"
        )
        if not ok2:
            return
        name = name.strip() if name else None

        zone_id = self.zone_manager.create_custom_direction_polygon(direction, name=name)
        try:
            self.zone_manager.save_zones()
        except Exception:
            pass
        self.load_zones()
        self.refresh_polygon_combo()
        self.select_polygon_in_combo(zone_id)

        self.current_polygon_id = zone_id
        self.drawing_mode = 'polygon'
        self.current_points = []
        QMessageBox.information(
            self,
            "Nueva zona creada",
            "Haz clic en 3 o más puntos del video para dibujar el polígono.\n"
            "Luego pulsa 'Finalizar Polígono' para guardar."
        )

    def finish_direction_polygon(self):
        """Guarda el polígono actual (zona direccional) con los puntos dibujados."""
        if not self.current_polygon_id:
            QMessageBox.information(self, "Info", "Primero crea una Zona (Polígono).")
            return
        if len(self.current_points) < 3:
            QMessageBox.warning(self, "Advertencia", "Un polígono necesita al menos 3 puntos.")
            return

        ok = self.zone_manager.configure_polygon(self.current_polygon_id, self.current_points)
        if ok:
            try:
                self.zone_manager.save_zones()
            except Exception:
                pass
            zone = self.zone_manager.get_zone(self.current_polygon_id)
            QMessageBox.information(self, "Éxito", f"Zona '{zone.name if zone else self.current_polygon_id}' configurada correctamente.")
            self.zone_added.emit(self.current_polygon_id)
            self.current_points = []
            self.current_polygon_id = None
            self.drawing_mode = None
            self.load_zones()
            self.update_frame_display()
        else:
            QMessageBox.warning(self, "Error", "No se pudo configurar la zona poligonal.")

    def refresh_polygon_combo(self):
        """Recarga el combo de polígonos preservando selección si es posible."""
        current = self.polygon_combo.currentData()
        self.polygon_combo.blockSignals(True)
        self.polygon_combo.clear()
        self.polygon_combo.addItem("-- Seleccionar polígono --", None)
        
        # Agregar polígonos direccionales
        direction_polys = self.zone_manager.get_direction_polygons_filtered(include_disabled=True)
        for zone_id, zone in direction_polys.items():
            md = zone.metadata or {}
            enabled = md.get('enabled', True)
            direction = (md.get('direction') or '').strip().capitalize()
            configured = md.get('configured', len(zone.points) >= 3)
            prefix = "☑" if enabled else "☐"
            status = "✓" if configured else "⚠"
            self.polygon_combo.addItem(f"{prefix} {status} {zone.name} [{direction}]", zone_id)
        
        # Restaurar selección
        if current:
            for i in range(self.polygon_combo.count()):
                if self.polygon_combo.itemData(i) == current:
                    self.polygon_combo.setCurrentIndex(i)
                    break
        self.polygon_combo.blockSignals(False)

    
    def on_zone_selected(self, item: QListWidgetItem):
        """Maneja selección de zona"""
        self.selected_zone_id = item.data(Qt.ItemDataRole.UserRole)
        zone = self.zone_manager.get_zone(self.selected_zone_id) if self.selected_zone_id else None

        # Si selecciona un polígono direccional, permitir redibujarlo/reemplazarlo
        if zone and zone.zone_type == 'polygon':
            md = zone.metadata or {}
            direction = (md.get('direction') or '').strip().capitalize()
            if direction in ['Norte', 'Sur', 'Este', 'Oeste']:
                self.current_polygon_id = self.selected_zone_id
                self.drawing_mode = 'polygon'
                # Seleccionar en el combo también
                self.select_polygon_in_combo(self.selected_zone_id)
                # Para editar, se redibuja: limpiamos puntos y el usuario vuelve a marcar 3+ puntos
                self.current_points = []
                QMessageBox.information(
                    self,
                    "Editar zona poligonal",
                    "Zona seleccionada para edición.\n\n"
                    "Haz clic en 3 o más puntos del video para REDIBUJAR el polígono,\n"
                    "y luego pulsa 'Finalizar Polígono' para reemplazarlo.\n\n"
                    "Tip: si solo quieres borrar, usa 'Eliminar Polígono'."
                )
        self.update_frame_display()

    def edit_selected_polygon(self):
        """Edita metadatos del polígono seleccionado (nombre/dirección) y habilita redibujo."""
        if not self.selected_zone_id:
            QMessageBox.information(self, "Info", "Selecciona una zona primero.")
            return
        zone = self.zone_manager.get_zone(self.selected_zone_id)
        if not zone or zone.zone_type != 'polygon':
            QMessageBox.information(self, "Info", "Selecciona una zona poligonal para editar.")
            return

        md = zone.metadata or {}
        direction = (md.get('direction') or '').strip().capitalize()
        if direction not in ['Norte', 'Sur', 'Este', 'Oeste']:
            QMessageBox.information(self, "Info", "Este polígono no es direccional (N/S/E/O).")
            return

        from PyQt6.QtWidgets import QInputDialog
        new_dir, ok = QInputDialog.getItem(
            self,
            "Dirección",
            "Dirección de la zona:",
            ["Norte", "Sur", "Este", "Oeste"],
            ["Norte", "Sur", "Este", "Oeste"].index(direction) if direction in ["Norte", "Sur", "Este", "Oeste"] else 0,
            False
        )
        if not ok:
            return
        new_name, ok2 = QInputDialog.getText(
            self,
            "Nombre",
            "Nombre de la zona:",
            text=zone.name or ""
        )
        if not ok2:
            return

        zone.name = (new_name.strip() if new_name else zone.name)
        if zone.metadata is None:
            zone.metadata = {}
        zone.metadata['direction'] = new_dir
        zone.metadata.setdefault('enabled', True)
        zone.metadata.setdefault('configured', len(zone.points) >= 3)

        try:
            self.zone_manager.save_zones()
        except Exception:
            pass
        self.load_zones()
        self.update_frame_display()
    
    def delete_selected_zone(self):
        """Elimina la zona seleccionada"""
        if not self.selected_zone_id:
            QMessageBox.warning(self, "Advertencia", "Selecciona una zona primero")
            return
        
        reply = QMessageBox.question(
            self, "Confirmar", 
            f"¿Eliminar la zona seleccionada?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
        )
        
        if reply == QMessageBox.StandardButton.Yes:
            self.zone_manager.remove_zone(self.selected_zone_id)
            self.zone_removed.emit(self.selected_zone_id)
            self.selected_zone_id = None
            self.load_zones()
            self.update_frame_display()
    
    def save_zones(self):
        """Guarda las zonas"""
        try:
            self.zone_manager.save_zones()
            self.zones_saved.emit()
            QMessageBox.information(self, "Éxito", "Zonas guardadas correctamente")
        except Exception as e:
            logger.error(f"Error al guardar zonas: {e}")
            QMessageBox.critical(self, "Error", f"Error al guardar zonas:\n{e}")
