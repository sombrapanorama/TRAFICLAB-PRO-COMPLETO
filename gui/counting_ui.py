"""
Interfaz de Conteo de Objetos por Gates
Permite configurar líneas de entrada/salida y procesar videos para conteo
"""

import cv2
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional
from collections import defaultdict
import logging
from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QPushButton, 
                             QLabel, QFileDialog, QMessageBox, QGroupBox, QComboBox,
                             QTableWidget, QTableWidgetItem, QProgressBar, QTextEdit, QDialog,
                             QListWidget, QListWidgetItem, QScrollArea)
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QColor

from gui.gates_configurator import GatesConfigurator, load_line_config
from core.gates_counter import GatesCounter
from utils.config_manager import get_config_manager
from core.model_manager import ModelManager
from gui.styles import get_button_style, PANEL_STYLE

logger = logging.getLogger(__name__)


class CountingUI(QWidget):
    """Interfaz completa para conteo de objetos por gates"""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.config = get_config_manager()
        self.model_manager = ModelManager()
        
        self.current_frame_path = None
        self.current_video_path = None  # Para procesar video después de configurar gates
        self.current_lines_config = None
        self.gates_configurator = None
        self.counter_thread = None
        self.available_frames = []  # Lista de frames disponibles
        
        # Resultados
        self.object_counts = {}
        self.line_cross_counts = {}
        self.video_duration = 0.0
        
        self.setup_ui()
    
    def setup_ui(self):
        """Configura la interfaz"""
        layout = QVBoxLayout()
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(12)
        
        # Título
        title = QLabel("Conteo de Objetos por Gates")
        title.setStyleSheet("""
            font-size: 20px;
            font-weight: 700;
            color: #212529;
            padding: 12px;
            background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                stop:0 #4a90e2, stop:1 #357abd);
            border-radius: 8px;
            color: white;
        """)
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(title)
        
        # Panel principal horizontal: 3 paneles
        main_layout = QHBoxLayout()
        main_layout.setSpacing(12)
        
        # Panel izquierdo: Configuración
        left_panel = self._create_config_panel()
        main_layout.addWidget(left_panel, 0)  # Tamaño fijo
        
        # Panel central: Configurador de Gates (integrado)
        center_panel = self._create_gates_panel()
        main_layout.addWidget(center_panel, 2)  # Más espacio para dibujar
        
        # Panel derecho: Resultados
        right_panel = self._create_results_panel()
        main_layout.addWidget(right_panel, 1)  # Se expande
        
        layout.addLayout(main_layout)
        
        # Barra de progreso
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        layout.addWidget(self.progress_bar)
        
        self.setLayout(layout)
        
        # Cargar frames al iniciar
        self.load_frames()
    
    def load_frames(self):
        """Carga frames desde frames_por_revision y datasets_anotaciones"""
        self.frames_list.clear()
        self.available_frames = []
        
        # Cargar desde frames_por_revision
        frames_por_revision = self.config.get_path("frames_por_revision")
        frames_por_revision = frames_por_revision.resolve(strict=False)
        frames_por_revision.mkdir(parents=True, exist_ok=True)
        
        # Cargar desde datasets_anotaciones
        datasets_anotaciones = self.config.get_path("frames_aceptados")
        datasets_anotaciones = datasets_anotaciones.resolve(strict=False)
        datasets_anotaciones.mkdir(parents=True, exist_ok=True)
        
        # Buscar frames en ambas carpetas
        all_frame_files = []
        
        # Frames por revisión
        for ext in ['*.jpg', '*.png']:
            all_frame_files.extend(list(frames_por_revision.glob(ext)))
        
        # Frames aceptados
        for ext in ['*.jpg', '*.png']:
            all_frame_files.extend(list(datasets_anotaciones.glob(ext)))
        
        # Ordenar y agregar a la lista
        all_frame_files = sorted(set(all_frame_files))  # Eliminar duplicados
        
        logger.info(f"Encontrados {len(all_frame_files)} frames disponibles")
        
        for frame_file in all_frame_files:
            label_file = frame_file.with_suffix('.txt')
            frame_data = {
                'frame_path': str(frame_file.absolute()),
                'label_path': str(label_file.absolute()) if label_file.exists() else None,
            }
            self.available_frames.append(frame_data)
            
            # Agregar a la lista
            item = QListWidgetItem(frame_file.name)
            item.setData(Qt.ItemDataRole.UserRole, frame_data)
            self.frames_list.addItem(item)
        
        if len(all_frame_files) == 0:
            no_frames_item = QListWidgetItem("No hay frames disponibles.\nExtrae frames desde la pestaña de Etiquetado\n o selecciona un video de YouTube.")
            no_frames_item.setFlags(Qt.ItemFlag.NoItemFlags)
            no_frames_item.setToolTip("Usa el botón '📺 Video YouTube' para seleccionar un video")
            self.frames_list.addItem(no_frames_item)
    
    def on_frame_selected(self, item: QListWidgetItem):
        """Maneja la selección de un frame"""
        # Verificar que el item sea seleccionable
        if item.flags() & Qt.ItemFlag.ItemIsSelectable == 0:
            return
        
        frame_data = item.data(Qt.ItemDataRole.UserRole)
        if not frame_data or not isinstance(frame_data, dict):
            return
        
        self.current_frame_path = frame_data['frame_path']
        self.frame_info_label.setText(f"Frame: {Path(frame_data['frame_path']).name}")
        self.frame_info_label.setStyleSheet("""
            border: 2px solid #198754;
            border-radius: 6px;
            padding: 8px;
            background-color: #d1e7dd;
            color: #0f5132;
            font-size: 11px;
        """)
        
        # Cargar frame en el configurador
        self._load_frame()
        
        # Intentar cargar configuración de gates automáticamente
        self.load_gates_config()
        
        # Actualizar estado del botón
        self._update_process_button_state()
    
    def select_video_from_youtube(self):
        """Selecciona video desde Google Sheets (YouTube)"""
        try:
            from gui.sheets_video_dialog import SheetsVideoDialog
            from utils.config_manager import get_config_manager
            
            config = get_config_manager()
            
            # Obtener configuración de Google Drive para autenticación
            credentials_file = config.get("drive.credentials_file", "credentials.json")
            auth_type = config.get("drive.auth_type", "service_account")
            token_file = config.get("drive.token_file", "token.json")
            
            # Abrir diálogo de selección
            dialog = SheetsVideoDialog(
                self,
                credentials_file=credentials_file,
                auth_type=auth_type,
                token_file=token_file
            )
            
            if dialog.exec():
                selected_video = dialog.get_selected_video()
                if selected_video:
                    youtube_url = selected_video.get('url', '')
                    nombre = selected_video.get('nombre', 'Sin nombre')
                    
                    if not youtube_url:
                        QMessageBox.warning(
                            self,
                            "URL vacía",
                            "El video seleccionado no tiene URL válida."
                        )
                        return
                    
                    # Validar URL de YouTube
                    try:
                        from core.youtube_streamer import YouTubeStreamer
                        is_valid, message = YouTubeStreamer.validate_url(youtube_url)
                        
                        if not is_valid:
                            QMessageBox.warning(
                                self,
                                "URL inválida",
                                f"{message}\n\nAsegúrate de que:\n- La URL sea de YouTube\n- El video sea público\n- Tengas conexión a internet"
                            )
                            return
                        
                        # Guardar URL como video actual
                        self.current_video_path = youtube_url
                        self.video_path_label.setText(f"YouTube: {nombre}")
                        self.video_path_label.setStyleSheet("""
                            border: 2px solid #198754;
                            border-radius: 6px;
                            padding: 8px;
                            background-color: #d1e7dd;
                            color: #0f5132;
                            font-size: 11px;
                        """)
                        
                        # Extraer un frame del video de YouTube para configurar gates
                        self._extract_frame_from_youtube_video(youtube_url)
                        
                        # Actualizar estado del botón
                        self._update_process_button_state()
                        
                    except ImportError:
                        QMessageBox.warning(
                            self,
                            "YouTube no disponible",
                            "El soporte para YouTube no está disponible.\nInstala las dependencias necesarias."
                        )
                    except Exception as e:
                        QMessageBox.critical(
                            self,
                            "Error",
                            f"Error al procesar video de YouTube:\n{str(e)}"
                        )
                        logger.error(f"Error al procesar video de YouTube: {e}", exc_info=True)
        except Exception as e:
            QMessageBox.critical(
                self,
                "Error",
                f"Error al abrir diálogo de selección:\n{str(e)}"
            )
            logger.error(f"Error al abrir diálogo de selección: {e}", exc_info=True)
    
    def _extract_frame_from_youtube_video(self, youtube_url: str):
        """Extrae un frame del video de YouTube para configurar gates"""
        try:
            from core.youtube_streamer import YouTubeStreamer
            from utils.video_utils import VideoProcessor
            
            # Crear procesador de video que maneja URLs de YouTube
            video_processor = VideoProcessor(youtube_url, auto_convert=False)
            
            if not video_processor.open():
                QMessageBox.warning(
                    self,
                    "Error",
                    "No se pudo abrir el video de YouTube.\nVerifica tu conexión a internet."
                )
                return
            
            # Obtener frame del medio del video
            total_frames = video_processor.total_frames
            if total_frames > 0:
                frame_number = total_frames // 2
                frame = video_processor.get_frame(frame_number)
            else:
                # Si no se puede obtener frame del medio, usar el primero
                frame = video_processor.get_frame(0)
            
            video_processor.close()
            
            if frame is None:
                QMessageBox.warning(
                    self,
                    "Error",
                    "No se pudo extraer un frame del video."
                )
                return
            
            # Guardar frame temporalmente
            import tempfile
            temp_dir = Path(tempfile.gettempdir()) / "trafficlab_gates"
            temp_dir.mkdir(parents=True, exist_ok=True)
            
            # Usar nombre del video para el archivo temporal
            video_id = YouTubeStreamer.extract_video_id(youtube_url) if hasattr(YouTubeStreamer, 'extract_video_id') else "youtube_video"
            temp_frame_path = temp_dir / f"{video_id}_frame.jpg"
            
            import cv2
            cv2.imwrite(str(temp_frame_path), frame)
            
            self.current_frame_path = str(temp_frame_path)
            self.frame_info_label.setText(f"YouTube: Frame extraído")
            self.frame_info_label.setStyleSheet("""
                border: 2px solid #198754;
                border-radius: 6px;
                padding: 8px;
                background-color: #d1e7dd;
                color: #0f5132;
                font-size: 11px;
            """)
            
            # Cargar frame en el configurador
            self._load_frame()
            
        except Exception as e:
            QMessageBox.critical(
                self,
                "Error",
                f"Error al extraer frame del video:\n{str(e)}"
            )
            logger.error(f"Error al extraer frame del video: {e}", exc_info=True)
    
    def _create_config_panel(self) -> QWidget:
        """Crea el panel de configuración"""
        # Crear widget scrollable
        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        scroll_area.setStyleSheet("""
            QScrollArea {
                border: none;
                background-color: transparent;
            }
        """)
        
        panel = QWidget()
        panel.setStyleSheet(PANEL_STYLE)
        panel.setMinimumWidth(350)
        panel.setMaximumWidth(400)
        
        layout = QVBoxLayout()
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)
        
        # Título
        title = QLabel("Configuración")
        title.setStyleSheet("""
            font-weight: 600;
            font-size: 16px;
            color: #212529;
            padding-bottom: 8px;
            border-bottom: 2px solid #e9ecef;
        """)
        layout.addWidget(title)
        
        # Selector de frame
        frame_label = QLabel("Frame de Referencia:")
        frame_label.setStyleSheet("font-weight: 500; font-size: 13px; color: #495057;")
        layout.addWidget(frame_label)
        
        # Lista de frames disponibles (con scroll)
        self.frames_list = QListWidget()
        self.frames_list.setMinimumHeight(150)
        self.frames_list.setMaximumHeight(250)
        self.frames_list.itemClicked.connect(self.on_frame_selected)
        self.frames_list.setSelectionMode(QListWidget.SelectionMode.SingleSelection)
        self.frames_list.setStyleSheet("""
            QListWidget {
                border: 1px solid #dee2e6;
                border-radius: 6px;
                background-color: #ffffff;
            }
            QListWidget::item {
                padding: 8px;
                border-bottom: 1px solid #e9ecef;
            }
            QListWidget::item:selected {
                background-color: #4a90e2;
                color: white;
            }
            QListWidget::item:hover {
                background-color: #e7f3ff;
            }
        """)
        layout.addWidget(self.frames_list)
        
        # Botones para cargar frames
        frames_buttons_layout = QHBoxLayout()
        
        reload_frames_btn = QPushButton("🔄 Recargar")
        reload_frames_btn.clicked.connect(self.load_frames)
        reload_frames_btn.setStyleSheet(get_button_style('outline', 'small'))
        frames_buttons_layout.addWidget(reload_frames_btn)
        
        # Botón para seleccionar video de YouTube
        select_video_btn = QPushButton("📺 Video YouTube")
        select_video_btn.clicked.connect(self.select_video_from_youtube)
        select_video_btn.setStyleSheet(get_button_style('outline', 'small'))
        frames_buttons_layout.addWidget(select_video_btn)
        
        frames_buttons_layout.addStretch()
        layout.addLayout(frames_buttons_layout)
        
        # Información del frame seleccionado
        self.frame_info_label = QLabel("No hay frame seleccionado")
        self.frame_info_label.setWordWrap(True)
        self.frame_info_label.setStyleSheet("""
            border: 2px dashed #dee2e6;
            border-radius: 6px;
            padding: 8px;
            background-color: #f8f9fa;
            color: #6c757d;
            font-size: 11px;
        """)
        layout.addWidget(self.frame_info_label)
        
        layout.addSpacing(10)
        
        # Selector de video para procesar (opcional)
        video_label = QLabel("Video para Procesar (Opcional):")
        video_label.setStyleSheet("font-weight: 500; font-size: 13px; color: #495057;")
        layout.addWidget(video_label)
        
        self.video_path_label = QLabel("No seleccionado")
        self.video_path_label.setWordWrap(True)
        self.video_path_label.setStyleSheet("""
            border: 2px dashed #dee2e6;
            border-radius: 6px;
            padding: 8px;
            background-color: #f8f9fa;
            color: #6c757d;
            font-size: 11px;
        """)
        layout.addWidget(self.video_path_label)
        
        browse_video_btn = QPushButton("📁 Seleccionar Video")
        browse_video_btn.clicked.connect(self.browse_video)
        browse_video_btn.setStyleSheet(get_button_style('outline', 'small'))
        layout.addWidget(browse_video_btn)
        
        layout.addSpacing(10)
        
        # Configuración de gates
        gates_group = QGroupBox("Líneas de Gates")
        gates_layout = QVBoxLayout()
        
        self.gates_status_label = QLabel("No configuradas")
        self.gates_status_label.setWordWrap(True)
        self.gates_status_label.setStyleSheet("""
            padding: 8px;
            background-color: #fff3cd;
            border-radius: 6px;
            color: #856404;
        """)
        gates_layout.addWidget(self.gates_status_label)
        
        info_label = QLabel("Las líneas se configuran en el panel central después de seleccionar un frame.")
        info_label.setWordWrap(True)
        info_label.setStyleSheet("""
            font-size: 11px;
            color: #6c757d;
            padding: 8px;
        """)
        gates_layout.addWidget(info_label)
        
        load_gates_btn = QPushButton("📂 Cargar Configuración")
        load_gates_btn.clicked.connect(self.load_gates_config)
        load_gates_btn.setStyleSheet(get_button_style('outline', 'small'))
        gates_layout.addWidget(load_gates_btn)
        
        gates_group.setLayout(gates_layout)
        layout.addWidget(gates_group)
        
        layout.addSpacing(10)
        
        # Selector de modelo
        model_label = QLabel("Modelo:")
        model_label.setStyleSheet("font-weight: 500; font-size: 13px; color: #495057;")
        layout.addWidget(model_label)
        
        self.model_combo = QComboBox()
        self._update_model_list()
        layout.addWidget(self.model_combo)
        
        layout.addSpacing(10)
        
        # Botón procesar
        self.process_btn = QPushButton("▶️ Iniciar Conteo")
        self.process_btn.clicked.connect(self.start_counting)
        self.process_btn.setStyleSheet(get_button_style('primary', 'large'))
        self.process_btn.setEnabled(False)
        layout.addWidget(self.process_btn)
        
        layout.addStretch()
        
        panel.setLayout(layout)
        scroll_area.setWidget(panel)
        return scroll_area
    
    def _create_gates_panel(self) -> QWidget:
        """Crea el panel central para el configurador de gates"""
        # Crear scroll area para el panel de gates
        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        scroll_area.setStyleSheet("""
            QScrollArea {
                border: none;
                background-color: transparent;
            }
        """)
        
        panel = QWidget()
        panel.setStyleSheet(PANEL_STYLE)
        
        layout = QVBoxLayout()
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)
        
        # Contenedor para el configurador de gates
        self.gates_container = QWidget()
        gates_layout = QVBoxLayout()
        gates_layout.setContentsMargins(0, 0, 0, 0)
        self.gates_container.setLayout(gates_layout)
        
        # Mensaje inicial cuando no hay frame seleccionado
        self.no_video_label = QLabel(
            "Selecciona un frame desde el panel izquierdo o un video de YouTube para comenzar a configurar las líneas de gates."
        )
        self.no_video_label.setWordWrap(True)
        self.no_video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.no_video_label.setStyleSheet("""
            font-size: 14px;
            color: #6c757d;
            padding: 40px;
            background-color: #f8f9fa;
            border: 2px dashed #dee2e6;
            border-radius: 8px;
        """)
        gates_layout.addWidget(self.no_video_label)
        
        layout.addWidget(self.gates_container)
        
        panel.setLayout(layout)
        scroll_area.setWidget(panel)
        return scroll_area
    
    def _create_results_panel(self) -> QWidget:
        """Crea el panel de resultados"""
        panel = QWidget()
        panel.setStyleSheet(PANEL_STYLE)
        
        layout = QVBoxLayout()
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)
        
        # Título
        title = QLabel("Resultados del Conteo")
        title.setStyleSheet("""
            font-weight: 600;
            font-size: 16px;
            color: #212529;
            padding-bottom: 8px;
            border-bottom: 2px solid #e9ecef;
        """)
        layout.addWidget(title)
        
        # Tabla de resultados
        self.results_table = QTableWidget()
        self.results_table.setColumnCount(3)
        self.results_table.setHorizontalHeaderLabels(["Clase", "Cantidad", "Porcentaje"])
        self.results_table.horizontalHeader().setStretchLastSection(True)
        self.results_table.setAlternatingRowColors(True)
        self.results_table.setStyleSheet("""
            QTableWidget {
                border: 1px solid #dee2e6;
                border-radius: 8px;
                gridline-color: #e9ecef;
            }
            QTableWidget::item {
                padding: 8px;
            }
        """)
        layout.addWidget(self.results_table, 1)
        
        # Información adicional
        self.info_text = QTextEdit()
        self.info_text.setReadOnly(True)
        self.info_text.setMaximumHeight(150)
        self.info_text.setPlaceholderText("Los resultados aparecerán aquí después del procesamiento...")
        layout.addWidget(self.info_text)
        
        # Botones de exportación
        export_layout = QHBoxLayout()
        export_layout.addStretch()
        
        export_btn = QPushButton("💾 Exportar Resultados")
        export_btn.clicked.connect(self.export_results)
        export_btn.setStyleSheet(get_button_style('outline', 'medium'))
        export_btn.setEnabled(False)
        self.export_btn = export_btn
        export_layout.addWidget(export_btn)
        
        layout.addLayout(export_layout)
        
        panel.setLayout(layout)
        return panel
    
    def _update_model_list(self):
        """Actualiza la lista de modelos disponibles"""
        self.model_combo.clear()
        models = self.model_manager.scan_models()
        for model_info in models:
            model_path = model_info.get('path', '')
            if model_path:
                model_name = Path(model_path).name
                self.model_combo.addItem(model_name, model_path)
    
    def browse_video(self):
        """Abre diálogo para seleccionar video para procesar"""
        video_path, _ = QFileDialog.getOpenFileName(
            self,
            "Seleccionar Video para Procesar",
            "",
            "Videos (*.mp4 *.avi *.mov *.mkv);;Todos los archivos (*.*)"
        )
        
        if video_path:
            self.current_video_path = video_path
            self.video_path_label.setText(Path(video_path).name)
            self.video_path_label.setStyleSheet("""
                border: 2px solid #198754;
                border-radius: 6px;
                padding: 8px;
                background-color: #d1e7dd;
                color: #0f5132;
                font-size: 11px;
            """)
            
            # Actualizar estado del botón
            self._update_process_button_state()
    
    def _load_frame(self):
        """Carga un frame desde archivo y muestra el configurador integrado"""
        if not self.current_frame_path:
            return
        
        try:
            # Cargar frame desde archivo
            frame = cv2.imread(str(self.current_frame_path))
            if frame is None:
                QMessageBox.critical(self, "Error", f"No se pudo cargar el frame: {self.current_frame_path}")
                return
            
            # Limpiar configurador anterior si existe
            gates_layout = self.gates_container.layout()
            while gates_layout.count():
                child = gates_layout.takeAt(0)
                if child.widget():
                    child.widget().deleteLater()
            
            # Crear nuevo configurador integrado usando el path del frame
            self.gates_configurator = GatesConfigurator(str(self.current_frame_path), frame, self.gates_container)
            self.gates_configurator.configuration_saved.connect(self.on_gates_configured)
            gates_layout.addWidget(self.gates_configurator)
            
            # Mostrar configurador y ocultar mensaje
            self.gates_container.setVisible(True)
            self.no_video_label.setVisible(False)
            
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Error al cargar frame:\n{e}")
            logger.error(f"Error al cargar frame: {e}", exc_info=True)
    
    def configure_gates(self):
        """Recarga el frame para reconfigurar gates"""
        if not self.current_frame_path:
            QMessageBox.warning(self, "Sin frame", "Selecciona un frame primero")
            return
        
        # Recargar frame y mostrar configurador
        self._load_frame()
    
    def on_gates_configured(self, lines: List):
        """Callback cuando se guarda configuración de gates"""
        self.current_lines_config = lines
        self._update_gates_status()
        self._update_process_button_state()
    
    def load_gates_config(self):
        """Carga configuración de gates desde archivo"""
        if not self.current_frame_path:
            return  # No mostrar error si no hay frame, solo retornar silenciosamente
        
        lines = load_line_config(str(self.current_frame_path))
        if lines:
            self.current_lines_config = lines
            self._update_gates_status()
            QMessageBox.information(
                self, "Configuración Cargada",
                f"Se cargaron {len(lines)} líneas de gates"
            )
        else:
            QMessageBox.information(
                self, "Sin configuración",
                "No se encontró configuración de gates para este video.\n"
                "Usa 'Configurar Líneas de Gates' para crear una."
            )
        
        self._update_process_button_state()
    
    def _update_gates_status(self):
        """Actualiza el label de estado de gates"""
        if self.current_lines_config:
            direction_counts = {}
            direction_names = {
                'sur': 'Sur',
                'norte': 'Norte',
                'occidente': 'Occidente',
                'oriente': 'Oriente',
                'acceso_alterno': 'Acceso Alterno'
            }
            
            for _, _, direction in self.current_lines_config:
                direction_counts[direction] = direction_counts.get(direction, 0) + 1
            
            counts_str = ", ".join([f"{direction_names.get(d, d)}: {count}" 
                                   for d, count in sorted(direction_counts.items())])
            self.gates_status_label.setText(
                f"✅ {len(self.current_lines_config)} líneas configuradas\n"
                f"{counts_str if counts_str else 'Sin líneas'}"
            )
            self.gates_status_label.setStyleSheet("""
                padding: 8px;
                background-color: #d1e7dd;
                border-radius: 6px;
                color: #0f5132;
            """)
        else:
            self.gates_status_label.setText("No configuradas")
            self.gates_status_label.setStyleSheet("""
                padding: 8px;
                background-color: #fff3cd;
                border-radius: 6px;
                color: #856404;
            """)
    
    def _update_process_button_state(self):
        """Actualiza el estado del botón de procesar"""
        has_video = self.current_video_path is not None
        has_gates = self.current_lines_config is not None and len(self.current_lines_config) > 0
        has_model = self.model_combo.currentData() is not None
        
        self.process_btn.setEnabled(has_video and has_gates and has_model)
        
        if not has_video:
            self.process_btn.setToolTip("Selecciona un video primero")
        elif not has_gates:
            self.process_btn.setToolTip("Configura las líneas de gates primero")
        elif not has_model:
            self.process_btn.setToolTip("Selecciona un modelo")
        else:
            self.process_btn.setToolTip("Listo para procesar")
    
    def start_counting(self):
        """Inicia el conteo"""
        if not self.current_video_path:
            QMessageBox.warning(self, "Sin video", "Selecciona un video primero")
            return
        
        if not self.current_lines_config:
            QMessageBox.warning(self, "Sin gates", "Configura las líneas de gates primero")
            return
        
        model_path = self.model_combo.currentData()
        if not model_path:
            QMessageBox.warning(self, "Sin modelo", "Selecciona un modelo")
            return
        
        # Validar que el modelo existe
        if not Path(model_path).exists():
            QMessageBox.critical(
                self, "Error", 
                f"El modelo seleccionado no existe:\n{model_path}\n\n"
                "Por favor, selecciona un modelo válido."
            )
            return
        
        # Confirmar
        reply = QMessageBox.question(
            self, "Confirmar",
            f"¿Iniciar conteo del video?\n\n"
            f"Video: {Path(self.current_video_path).name}\n"
            f"Líneas: {len(self.current_lines_config)}\n"
            f"Modelo: {Path(model_path).name}",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
        )
        
        if reply != QMessageBox.StandardButton.Yes:
            return
        
        # Limpiar resultados anteriores
        self.results_table.setRowCount(0)
        self.info_text.clear()
        self.object_counts = {}
        self.line_cross_counts = {}
        
        # Deshabilitar botón
        self.process_btn.setEnabled(False)
        self.export_btn.setEnabled(False)
        
        # Mostrar progreso
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)
        
        # Crear y ejecutar contador
        self.counter_thread = GatesCounter(
            str(self.current_video_path),
            model_path,
            self.current_lines_config,
            confidence_threshold=0.68
        )
        
        self.counter_thread.progress_updated.connect(self.on_progress_updated)
        self.counter_thread.counting_finished.connect(self.on_counting_finished)
        self.counter_thread.error_occurred.connect(self.on_counting_error)
        
        self.counter_thread.start()
    
    def on_progress_updated(self, processed: int, total: int, status: str):
        """Actualiza el progreso"""
        if total > 0:
            percentage = int((processed / total) * 100)
            self.progress_bar.setMaximum(total)
            self.progress_bar.setValue(processed)
            self.info_text.setPlainText(f"Procesando... {processed}/{total} frames ({percentage}%)\n{status}")
    
    def on_counting_finished(self, object_counts: Dict, line_cross_counts: Dict, duration: float, line_entrance_counts: Dict, line_exit_counts: Dict, track_events: list, model_classes: Dict):
        """Callback cuando termina el conteo"""
        self.object_counts = object_counts
        self.line_cross_counts = line_cross_counts
        self.line_entrance_counts = line_entrance_counts
        self.line_exit_counts = line_exit_counts
        self.track_events = track_events
        self.model_classes = model_classes  # Clases del modelo YOLO
        self.video_duration = duration
        
        # Ocultar progreso
        self.progress_bar.setVisible(False)
        
        # Mostrar resultados en tabla
        self._display_results()
        
        # Habilitar botones
        self.process_btn.setEnabled(True)
        self.export_btn.setEnabled(True)
        
        QMessageBox.information(
            self, "Conteo Completado",
            f"Procesamiento completado.\n"
            f"Duración: {duration/60:.2f} minutos\n"
            f"Total objetos contados: {sum(object_counts.values())}"
        )
    
    def on_counting_error(self, error_msg: str):
        """Callback cuando hay error"""
        self.progress_bar.setVisible(False)
        self.process_btn.setEnabled(True)
        QMessageBox.critical(self, "Error", f"Error durante el conteo:\n{error_msg}")
    
    def _display_results(self):
        """Muestra los resultados en la tabla"""
        self.results_table.setRowCount(0)
        
        # Usar clases del modelo YOLO (leídas desde el archivo .best)
        class_dict = dict(self.model_classes) if hasattr(self, 'model_classes') and self.model_classes else {}
        # Fallback a clases genéricas si no hay clases del modelo
        if not class_dict:
            class_dict = {i: f"clase_{i}" for i in range(max(self.object_counts.keys()) + 1) if i in self.object_counts}
        
        total_counted = sum(self.object_counts.values())
        
        # Agregar filas
        for class_id, count in sorted(self.object_counts.items()):
            class_name = class_dict.get(class_id, f"Clase {class_id}")
            percentage = (count / total_counted * 100) if total_counted > 0 else 0
            
            row = self.results_table.rowCount()
            self.results_table.insertRow(row)
            
            self.results_table.setItem(row, 0, QTableWidgetItem(class_name))
            self.results_table.setItem(row, 1, QTableWidgetItem(str(count)))
            self.results_table.setItem(row, 2, QTableWidgetItem(f"{percentage:.1f}%"))
        
        # Información adicional
        info_lines = [
            f"Video: {Path(self.current_video_path).name}",
            f"Duración: {self.video_duration/60:.2f} minutos",
            f"Total objetos: {total_counted}",
            f"Líneas de gates: {len(self.current_lines_config)}",
            "",
            f"Clases del modelo ({len(class_dict)}): {', '.join(class_dict.values())}",
            "",
            "Conteos por tipo de línea:"
        ]
        
        for line_type, counts in self.line_cross_counts.items():
            total_line = sum(counts.values())
            info_lines.append(f"  {line_type.upper()}: {total_line}")
            for class_id, count in counts.items():
                class_name = class_dict.get(class_id, f"Clase {class_id}")
                info_lines.append(f"    - {class_name}: {count}")
        
        self.info_text.setPlainText("\n".join(info_lines))
    
    def export_results(self):
        """Exporta los resultados a un archivo"""
        if not self.object_counts:
            QMessageBox.warning(self, "Sin resultados", "No hay resultados para exportar")
            return
        
        # Por ahora solo mostrar en mensaje, se puede agregar exportación a Excel después
        QMessageBox.information(
            self, "Exportar Resultados",
            "Funcionalidad de exportación a Excel próximamente.\n"
            "Por ahora los resultados están visibles en la tabla."
        )
