"""
Configurador de Líneas de Gates (Entrada/Salida) para Conteo
Adaptado de scripts/configurar_lineas_conteo.py a PyQt6
"""

import cv2
import json
import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional
from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QPushButton, 
                             QLabel, QMessageBox, QDialog, QDialogButtonBox,
                             QScrollArea)
from PyQt6.QtCore import Qt, QPoint, pyqtSignal
from PyQt6.QtGui import (QPainter, QPen, QColor, QMouseEvent, QImage, QPixmap,
                         QFont, QWheelEvent)

from utils.config_manager import get_config_manager
import logging

logger = logging.getLogger(__name__)


class GatesConfigurator(QWidget):
    """Widget para configurar líneas de entrada/salida sobre un frame"""
    
    # Señal emitida cuando se guarda la configuración
    configuration_saved = pyqtSignal(list)  # Lista de líneas configuradas
    
    def __init__(self, video_path: str, frame: np.ndarray, parent=None):
        super().__init__(parent)
        self.video_path = Path(video_path)
        self.frame = np.ascontiguousarray(frame.copy())
        self.height, self.width = self.frame.shape[:2]
        
        # Líneas: (start_point, end_point, direction)
        # direction puede ser: 'sur', 'norte', 'occidente', 'oriente', 'acceso_alterno'
        # Cada línea física tiene dos sentidos: entrada y salida (detectados automáticamente)
        self.lines: List[Tuple[Tuple[int, int], Tuple[int, int], str]] = []
        self.current_line: Optional[List[Tuple[int, int]]] = None
        self.drawing = False
        self.current_direction = 'sur'  # Dirección por defecto
        
        # Cargar configuración existente
        self.config = get_config_manager()
        self.config_folder = Path("datos_trabajo/config_lineas")
        # Usar el nombre del frame para el archivo de configuración
        frame_name = Path(video_path).stem if isinstance(video_path, (str, Path)) else "default"
        self.config_path = self.config_folder / f"{frame_name}_gates.json"
        self.load_config()
        
        # Para dibujar
        self.scale_factor = 1.0
        self.pan_offset = QPoint(0, 0)
        self.original_pixmap = None  # Guardar pixmap original para cálculos
        
        self.setup_ui()
        self.setMouseTracking(True)
    
    def setup_ui(self):
        """Configura la interfaz"""
        layout = QVBoxLayout()
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)
        
        # Título
        title = QLabel("Configuración de Líneas de Gates")
        title.setStyleSheet("""
            font-size: 18px;
            font-weight: 600;
            color: #212529;
            padding: 8px;
        """)
        layout.addWidget(title)
        
        # Instrucciones
        instructions = QLabel(
            "Dibuja líneas de gates para análisis de tráfico.\n"
            "Cada línea física tiene dos sentidos (entrada y salida) que se detectan automáticamente.\n"
            "Selecciona una dirección y dibuja la línea. Puedes dibujar hasta 5 líneas (una por dirección)."
        )
        instructions.setWordWrap(True)
        instructions.setStyleSheet("""
            font-size: 12px;
            color: #6c757d;
            padding: 8px;
            background-color: #f8f9fa;
            border-radius: 6px;
        """)
        layout.addWidget(instructions)
        
        # Controles
        controls_layout = QHBoxLayout()
        
        # Botones para las 5 direcciones de gates
        directions = [
            ('sur', '#198754', 'Sur'),  # Verde
            ('norte', '#dc3545', 'Norte'),  # Rojo
            ('occidente', '#0dcaf0', 'Occidente'),  # Cyan
            ('oriente', '#ffc107', 'Oriente'),  # Amarillo
            ('acceso_alterno', '#6f42c1', 'Acceso Alterno'),  # Púrpura
        ]
        
        self.direction_buttons = []
        for direction, color, label in directions:
            btn = QPushButton(label)
            btn.setCheckable(True)
            if direction == 'sur':
                btn.setChecked(True)
            btn.clicked.connect(lambda checked, d=direction: self.set_direction(d))
            btn.setStyleSheet(f"""
                QPushButton {{
                    background-color: {color};
                    color: white;
                    font-weight: 600;
                    padding: 8px 16px;
                    font-size: 12px;
                }}
                QPushButton:checked {{
                    border: 3px solid #000000;
                    font-weight: 700;
                }}
            """)
            controls_layout.addWidget(btn)
            self.direction_buttons.append((btn, direction))
        
        controls_layout.addStretch()
        
        # Botón eliminar última
        delete_last_btn = QPushButton("Eliminar Última")
        delete_last_btn.clicked.connect(self.delete_last_line)
        controls_layout.addWidget(delete_last_btn)
        
        # Botón limpiar todo
        clear_btn = QPushButton("Limpiar Todo")
        clear_btn.clicked.connect(self.clear_all_lines)
        controls_layout.addWidget(clear_btn)
        
        layout.addLayout(controls_layout)
        
        # Área de dibujo (ScrollArea)
        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setAlignment(Qt.AlignmentFlag.AlignCenter)
        
        # Label para mostrar la imagen
        self.image_label = QLabel()
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_label.setMinimumSize(640, 480)
        self.image_label.setScaledContents(False)
        self.image_label.mousePressEvent = self.on_mouse_press
        self.image_label.mouseMoveEvent = self.on_mouse_move
        self.image_label.mouseReleaseEvent = self.on_mouse_release
        
        scroll_area.setWidget(self.image_label)
        layout.addWidget(scroll_area, 1)  # Stretch factor 1
        
        # Información
        self.info_label = QLabel(f"Líneas: {len(self.lines)} | Dirección: {self.current_direction.upper()}")
        self.info_label.setStyleSheet("""
            font-size: 12px;
            color: #495057;
            padding: 8px;
            background-color: #e9ecef;
            border-radius: 6px;
        """)
        layout.addWidget(self.info_label)
        
        # Botones de acción
        buttons_layout = QHBoxLayout()
        buttons_layout.addStretch()
        
        cancel_btn = QPushButton("Cancelar")
        cancel_btn.clicked.connect(self.reject)
        buttons_layout.addWidget(cancel_btn)
        
        save_btn = QPushButton("Guardar Configuración")
        save_btn.clicked.connect(self.save_configuration)
        save_btn.setStyleSheet("""
            QPushButton {
                background-color: #4a90e2;
                color: white;
                font-weight: 600;
            }
        """)
        buttons_layout.addWidget(save_btn)
        
        layout.addLayout(buttons_layout)
        
        self.setLayout(layout)
        
        # Dibujar frame inicial
        self.update_display()
    
    def set_direction(self, direction: str):
        """Cambia la dirección actual para dibujar"""
        self.current_direction = direction
        # Actualizar estado de todos los botones
        for btn, d in self.direction_buttons:
            btn.setChecked(d == direction)
        self.update_info()
    
    def update_info(self):
        """Actualiza la etiqueta de información"""
        direction_counts = {}
        direction_names = {
            'sur': 'Sur',
            'norte': 'Norte',
            'occidente': 'Occidente',
            'oriente': 'Oriente',
            'acceso_alterno': 'Acceso Alterno'
        }
        
        for _, _, direction in self.lines:
            direction_counts[direction] = direction_counts.get(direction, 0) + 1
        
        counts_str = ", ".join([f"{direction_names.get(d, d)}: {count}" 
                                for d, count in sorted(direction_counts.items())])
        current_direction_name = direction_names.get(self.current_direction, self.current_direction).title()
        self.info_label.setText(
            f"Líneas dibujadas: {len(self.lines)} "
            f"({counts_str if counts_str else 'ninguna'}) | "
            f"Dirección actual: {current_direction_name}"
        )
    
    def widget_to_image_pos(self, widget_pos: QPoint) -> Optional[Tuple[int, int]]:
        """Convierte posición del widget a posición en la imagen"""
        if not hasattr(self, 'image_label') or self.image_label.pixmap() is None:
            return None
        
        scaled_pixmap = self.image_label.pixmap()
        if scaled_pixmap is None or self.original_pixmap is None:
            return None
        
        # widget_pos ya está en coordenadas del label (porque viene de event.pos() del label)
        label_pos = widget_pos
        
        # Obtener tamaños
        scaled_pixmap_size = scaled_pixmap.size()  # Tamaño del pixmap escalado mostrado
        original_pixmap_size = self.original_pixmap.size()  # Tamaño original del pixmap (imagen)
        label_size = self.image_label.size()  # Tamaño del widget label
        
        # Calcular posición del pixmap escalado dentro del label (centrado)
        pixmap_x = (label_size.width() - scaled_pixmap_size.width()) / 2
        pixmap_y = (label_size.height() - scaled_pixmap_size.height()) / 2
        
        # Convertir posición del mouse a posición en el pixmap escalado
        x_in_scaled = label_pos.x() - pixmap_x
        y_in_scaled = label_pos.y() - pixmap_y
        
        # Verificar que el clic esté dentro del pixmap escalado
        if x_in_scaled < 0 or y_in_scaled < 0 or x_in_scaled >= scaled_pixmap_size.width() or y_in_scaled >= scaled_pixmap_size.height():
            return None
        
        # Calcular escala: pixmap escalado -> pixmap original
        # El pixmap fue escalado manteniendo aspecto, así que ambas escalas deberían ser iguales
        scale_x = original_pixmap_size.width() / scaled_pixmap_size.width() if scaled_pixmap_size.width() > 0 else 1.0
        scale_y = original_pixmap_size.height() / scaled_pixmap_size.height() if scaled_pixmap_size.height() > 0 else 1.0
        
        # Convertir a coordenadas de imagen original
        img_x = int(x_in_scaled * scale_x)
        img_y = int(y_in_scaled * scale_y)
        
        # Validar que esté dentro de los límites
        if 0 <= img_x < self.width and 0 <= img_y < self.height:
            return (img_x, img_y)
        return None
    
    def on_mouse_press(self, event: QMouseEvent):
        """Maneja presión del mouse"""
        if event.button() == Qt.MouseButton.LeftButton:
            pos = self.widget_to_image_pos(event.pos())
            if pos:
                self.drawing = True
                self.current_line = [pos, pos]
                self.update_display()
    
    def on_mouse_move(self, event: QMouseEvent):
        """Maneja movimiento del mouse"""
        if self.drawing and self.current_line:
            pos = self.widget_to_image_pos(event.pos())
            if pos:
                self.current_line[1] = pos
                self.update_display()
    
    def on_mouse_release(self, event: QMouseEvent):
        """Maneja liberación del mouse"""
        if event.button() == Qt.MouseButton.LeftButton and self.drawing:
            pos = self.widget_to_image_pos(event.pos())
            if pos and self.current_line:
                self.current_line[1] = pos
                start, end = self.current_line[0], self.current_line[1]
                
                # Verificar longitud mínima
                dist = ((end[0] - start[0])**2 + (end[1] - start[1])**2)**0.5
                
                if dist > 10:
                    # Verificar que no haya ya una línea para esta dirección
                    existing_directions = [d for _, _, d in self.lines]
                    if self.current_direction in existing_directions:
                        reply = QMessageBox.question(
                            self, "Dirección ya existe",
                            f"Ya existe una línea para {self.current_direction.upper()}.\n"
                            f"¿Deseas reemplazarla?",
                            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
                        )
                        if reply == QMessageBox.StandardButton.Yes:
                            # Eliminar línea existente de esta dirección
                            self.lines = [(s, e, d) for s, e, d in self.lines if d != self.current_direction]
                        else:
                            self.current_line = None
                            self.drawing = False
                            self.update_display()
                            return
                    
                    self.lines.append((start, end, self.current_direction))
                    self.update_info()
                else:
                    QMessageBox.warning(self, "Línea muy corta", 
                                      f"La línea es muy corta ({dist:.1f}px). Debe ser al menos 10px.")
                
                self.current_line = None
                self.drawing = False
                self.update_display()
    
    def delete_last_line(self):
        """Elimina la última línea agregada"""
        if self.lines:
            self.lines.pop()
            self.update_info()
            self.update_display()
        else:
            QMessageBox.information(self, "Sin líneas", "No hay líneas para eliminar")
    
    def clear_all_lines(self):
        """Limpia todas las líneas"""
        if self.lines:
            reply = QMessageBox.question(
                self, "Confirmar", 
                f"¿Eliminar todas las {len(self.lines)} líneas?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
            )
            if reply == QMessageBox.StandardButton.Yes:
                self.lines = []
                self.update_info()
                self.update_display()
        else:
            QMessageBox.information(self, "Sin líneas", "No hay líneas para eliminar")
    
    def update_display(self):
        """Actualiza la visualización del frame con las líneas"""
        # Convertir frame a QPixmap
        frame_rgb = cv2.cvtColor(self.frame.copy(), cv2.COLOR_BGR2RGB)
        h, w = frame_rgb.shape[:2]
        
        # Dibujar líneas sobre el frame
        display_frame = frame_rgb.copy()
        
        # Colores para cada dirección
        direction_colors_map = {
            'sur': (0, 255, 0),           # Verde
            'norte': (0, 0, 255),         # Rojo
            'occidente': (255, 255, 0),   # Cyan (BGR)
            'oriente': (0, 255, 255),     # Amarillo (BGR)
            'acceso_alterno': (255, 0, 255),  # Magenta
        }
        
        direction_names_map = {
            'sur': 'SUR',
            'norte': 'NORTE',
            'occidente': 'OCC',
            'oriente': 'ORI',
            'acceso_alterno': 'ALT',
        }
        
        for start, end, direction in self.lines:
            color = direction_colors_map.get(direction, (255, 255, 255))
            cv2.line(display_frame, start, end, color, 3)
            
            # Etiqueta en el centro
            mid_x = (start[0] + end[0]) // 2
            mid_y = (start[1] + end[1]) // 2
            label = direction_names_map.get(direction, direction.upper())
            cv2.putText(display_frame, label, 
                       (mid_x - 25, mid_y - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            
            # Círculo en inicio
            cv2.circle(display_frame, start, 5, color, -1)
        
        # Dibujar línea actual en proceso
        if self.current_line and len(self.current_line) == 2:
            color = direction_colors_map.get(self.current_direction, (255, 255, 255))
            cv2.line(display_frame, self.current_line[0], self.current_line[1], color, 2)
            cv2.circle(display_frame, self.current_line[0], 5, color, -1)
            cv2.circle(display_frame, self.current_line[1], 5, color, -1)
        
        # Convertir a QImage y luego QPixmap
        q_image = QImage(display_frame.data, w, h, QImage.Format.Format_RGB888)
        pixmap = QPixmap.fromImage(q_image)
        
        # Guardar pixmap original para cálculos de coordenadas
        self.original_pixmap = pixmap
        
        # Escalar para que quepa en el label manteniendo aspecto
        label_size = self.image_label.size()
        if label_size.width() > 0 and label_size.height() > 0:
            scaled_pixmap = pixmap.scaled(
                label_size, 
                Qt.AspectRatioMode.KeepAspectRatio, 
                Qt.TransformationMode.SmoothTransformation
            )
            self.image_label.setPixmap(scaled_pixmap)
        else:
            self.image_label.setPixmap(pixmap)
    
    def load_config(self):
        """Carga configuración guardada"""
        if self.config_path.exists():
            try:
                with open(self.config_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    # Cargar líneas con migración de formato antiguo
                    loaded_lines = []
                    for line in data.get('lines', []):
                        # Formato nuevo: tiene 'direction'
                        if 'direction' in line:
                            loaded_lines.append((tuple(line['start']), tuple(line['end']), line['direction']))
                        # Formato antiguo: tiene 'type' (migrar)
                        elif 'type' in line:
                            old_type = line['type']
                            # Migrar de 'entrada'/'salida' o 'linea_X' a direcciones
                            if old_type == 'entrada':
                                loaded_lines.append((tuple(line['start']), tuple(line['end']), 'sur'))
                            elif old_type == 'salida':
                                loaded_lines.append((tuple(line['start']), tuple(line['end']), 'norte'))
                            elif old_type.startswith('linea_'):
                                # Mapear líneas numeradas a direcciones
                                num = old_type.replace('linea_', '')
                                direction_map = {'1': 'sur', '2': 'norte', '3': 'occidente', '4': 'oriente'}
                                direction = direction_map.get(num, 'sur')
                                loaded_lines.append((tuple(line['start']), tuple(line['end']), direction))
                            else:
                                loaded_lines.append((tuple(line['start']), tuple(line['end']), 'sur'))
                    self.lines = loaded_lines
            except Exception as e:
                logger.error(f"Error al cargar configuración de líneas: {e}", exc_info=True)
                self.lines = []
        else:
            self.lines = []
    
    def save_configuration(self):
        """Guarda la configuración"""
        # Crear directorio si no existe
        self.config_folder.mkdir(parents=True, exist_ok=True)
        
        data = {
            'video_path': str(self.video_path),
            'video_name': self.video_path.name,
            'width': self.width,
            'height': self.height,
            'lines': [
                {
                    'start': list(start),
                    'end': list(end),
                    'direction': direction,  # Formato nuevo: dirección en lugar de tipo
                    'line_id': idx
                }
                for idx, (start, end, direction) in enumerate(self.lines)
            ]
        }
        
        try:
            with open(self.config_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2)
            
            direction_counts = {}
            direction_names = {
                'sur': 'Sur',
                'norte': 'Norte',
                'occidente': 'Occidente',
                'oriente': 'Oriente',
                'acceso_alterno': 'Acceso Alterno'
            }
            
            for _, _, direction in self.lines:
                direction_counts[direction] = direction_counts.get(direction, 0) + 1
            
            counts_detail = "\n".join([f"- {direction_names.get(d, d)}: {count}" 
                                      for d, count in sorted(direction_counts.items())])
            
            QMessageBox.information(
                self, "Configuración Guardada",
                f"Se guardaron {len(self.lines)} líneas de gates:\n{counts_detail}"
            )
            
            self.configuration_saved.emit(self.lines)
            
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Error al guardar configuración:\n{e}")
    
    def reject(self):
        """Cancela la configuración"""
        reply = QMessageBox.question(
            self, "Confirmar",
            "¿Deseas cancelar? Los cambios no guardados se perderán.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
        )
        if reply == QMessageBox.StandardButton.Yes:
            self.close()
    
    def get_lines(self) -> List[Tuple[Tuple[int, int], Tuple[int, int], str]]:
        """Retorna la lista de líneas configuradas"""
        return self.lines.copy()


def load_line_config(frame_path: str) -> Optional[List[Tuple[Tuple[int, int], Tuple[int, int], str]]]:
    """Carga la configuración de líneas desde archivo JSON"""
    config_folder = Path("datos_trabajo/config_lineas")
    # Usar el nombre del frame (sin extensión) para el archivo de configuración
    frame_stem = Path(frame_path).stem
    config_path = config_folder / f"{frame_stem}_gates.json"
    
    if not config_path.exists():
        return None
    
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            loaded_lines = []
            for line in data.get('lines', []):
                # Formato nuevo: tiene 'direction'
                if 'direction' in line:
                    loaded_lines.append((tuple(line['start']), tuple(line['end']), line['direction']))
                # Formato antiguo: migrar
                elif 'type' in line:
                    old_type = line['type']
                    if old_type == 'entrada':
                        loaded_lines.append((tuple(line['start']), tuple(line['end']), 'sur'))
                    elif old_type == 'salida':
                        loaded_lines.append((tuple(line['start']), tuple(line['end']), 'norte'))
                    elif old_type.startswith('linea_'):
                        num = old_type.replace('linea_', '')
                        direction_map = {'1': 'sur', '2': 'norte', '3': 'occidente', '4': 'oriente'}
                        direction = direction_map.get(num, 'sur')
                        loaded_lines.append((tuple(line['start']), tuple(line['end']), direction))
                    else:
                        loaded_lines.append((tuple(line['start']), tuple(line['end']), 'sur'))
            return loaded_lines
    except Exception as e:
        logger.error(f"Error al cargar configuración de líneas desde archivo: {e}", exc_info=True)
        return None
