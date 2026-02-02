"""
Visor de Frames con Bounding Boxes
"""

import cv2
import numpy as np
from pathlib import Path
from typing import List, Dict, Optional
from PyQt6.QtWidgets import QWidget, QVBoxLayout, QLabel, QScrollArea
from PyQt6.QtCore import Qt, QSize
from PyQt6.QtGui import QImage, QPixmap, QPainter, QPen, QColor, QFont

from utils.yolo_utils import extract_detections, predict_frame, load_model


class FrameViewer(QWidget):
    """Widget para visualizar frames con bounding boxes"""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.current_frame = None
        self.current_detections = []
        self.model = None
        self.class_colors = self._generate_class_colors()
        
        self.setup_ui()
    
    def setup_ui(self):
        """Configura la interfaz"""
        layout = QVBoxLayout()
        
        # Scroll area para frames grandes
        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        # Permitir scroll solo cuando sea necesario
        
        # Label para mostrar la imagen
        self.image_label = QLabel()
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_label.setMinimumSize(640, 480)
        self.image_label.setScaledContents(False)
        
        self.scroll_area.setWidget(self.image_label)
        layout.addWidget(self.scroll_area)
        
        # Label de información
        self.info_label = QLabel("Cargando frame...")
        self.info_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.info_label)
        
        self.setLayout(layout)
    
    def _generate_class_colors(self) -> Dict[int, QColor]:
        """Genera colores para cada clase"""
        colors = [
            QColor(255, 0, 0),    # Rojo - Auto
            QColor(0, 255, 0),    # Verde - Bus
            QColor(0, 0, 255),    # Azul - Camion
            QColor(255, 255, 0),  # Amarillo - Ciclista
            QColor(255, 0, 255),  # Magenta - Moto
            QColor(0, 255, 255),  # Cyan - Peaton
        ]
        return {i: colors[i % len(colors)] for i in range(6)}
    
    def load_frame(self, frame_path: str, label_path: Optional[str] = None):
        """Carga un frame y opcionalmente sus anotaciones"""
        frame_path = Path(frame_path)
        if not frame_path.exists():
            self.info_label.setText(f"Error: Frame no encontrado: {frame_path}")
            return
        
        # Cargar imagen
        frame = cv2.imread(str(frame_path))
        if frame is None:
            self.info_label.setText(f"Error: No se pudo cargar la imagen")
            return
        
        self.current_frame = frame
        h, w = frame.shape[:2]
        
        # Cargar detecciones si hay label
        self.current_detections = []
        if label_path and Path(label_path).exists():
            self.current_detections = self._load_yolo_labels(label_path, w, h)
        
        # Dibujar frame con bboxes
        self._draw_frame_with_boxes()
        
        # Actualizar info
        self.info_label.setText(
            f"Frame: {frame_path.name} | "
            f"Resolución: {w}x{h} | "
            f"Detecciones: {len(self.current_detections)}"
        )
    
    def _load_yolo_labels(self, label_path: str, img_width: int, img_height: int) -> List[Dict]:
        """Carga anotaciones YOLO desde archivo .txt"""
        detections = []
        label_path = Path(label_path)
        
        if not label_path.exists():
            return detections
        
        try:
            with open(label_path, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        cls_id = int(parts[0])
                        cx, cy, w_norm, h_norm = map(float, parts[1:5])
                        
                        # Convertir a píxeles
                        x_center = cx * img_width
                        y_center = cy * img_height
                        width = w_norm * img_width
                        height = h_norm * img_height
                        
                        # Convertir a formato [x1, y1, x2, y2]
                        x1 = int(x_center - width / 2)
                        y1 = int(y_center - height / 2)
                        x2 = int(x_center + width / 2)
                        y2 = int(y_center + height / 2)
                        
                        detections.append({
                            'class_id': cls_id,
                            'bbox': [x1, y1, x2, y2],
                            'confidence': 1.0  # Labels no tienen confianza
                        })
        except Exception as e:
            print(f"Error al cargar labels: {e}")
        
        return detections
    
    def _draw_frame_with_boxes(self):
        """Dibuja el frame con bounding boxes"""
        if self.current_frame is None:
            return
        
        # Convertir BGR a RGB
        frame_rgb = cv2.cvtColor(self.current_frame.copy(), cv2.COLOR_BGR2RGB)
        h, w = frame_rgb.shape[:2]
        
        # Crear QImage
        q_image = QImage(frame_rgb.data, w, h, QImage.Format.Format_RGB888)
        pixmap = QPixmap.fromImage(q_image)
        
        # Dibujar bboxes
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        
        font = QFont()
        font.setPointSize(12)
        font.setBold(True)
        painter.setFont(font)
        
        class_names = {
            0: 'Auto', 1: 'Bus', 2: 'Camion',
            3: 'Ciclista', 4: 'Moto', 5: 'Peaton'
        }
        
        for det in self.current_detections:
            cls_id = det['class_id']
            x1, y1, x2, y2 = det['bbox']
            conf = det.get('confidence', 1.0)
            
            # Color de la clase
            color = self.class_colors.get(cls_id, QColor(255, 255, 255))
            pen = QPen(color, 3)
            painter.setPen(pen)
            
            # Dibujar rectángulo
            painter.drawRect(x1, y1, x2 - x1, y2 - y1)
            
            # Dibujar etiqueta
            label = f"{class_names.get(cls_id, f'Class{cls_id}')}"
            if conf < 1.0:
                label += f" {conf:.2f}"
            
            # Fondo para texto
            text_rect = painter.fontMetrics().boundingRect(label)
            painter.fillRect(x1, y1 - text_rect.height() - 4, 
                           text_rect.width() + 4, text_rect.height() + 4, 
                           QColor(0, 0, 0, 180))
            
            # Texto
            painter.setPen(QPen(QColor(255, 255, 255), 1))
            painter.drawText(x1 + 2, y1 - 4, label)
        
        painter.end()
        
        # Escalar para mostrar
        scaled_pixmap = pixmap.scaled(
            self.image_label.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation
        )
        
        self.image_label.setPixmap(scaled_pixmap)
    
    def predict_with_model(self, model_path: str, conf_threshold: float = 0.25):
        """Predice detecciones usando un modelo"""
        if self.current_frame is None:
            return
        
        # Cargar modelo
        self.model = load_model(model_path)
        if not self.model:
            self.info_label.setText("Error: No se pudo cargar el modelo")
            return
        
        # Predecir
        from ..utils.config_manager import get_config_manager
        config = get_config_manager()
        device = config.get("training.device", 0)
        
        results = predict_frame(
            self.model, self.current_frame,
            conf=conf_threshold,
            device=device,
            half=True
        )
        
        if results:
            self.current_detections = extract_detections(results)
            self._draw_frame_with_boxes()
            self.info_label.setText(
                f"Detecciones: {len(self.current_detections)} (conf >= {conf_threshold})"
            )

