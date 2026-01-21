"""
Interfaz de Análisis de Tráfico
Procesamiento de videos con tracking, conteo RILSA y detección de conflictos
"""

import logging
from pathlib import Path
from typing import Optional
from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QLabel, 
                             QPushButton, QFileDialog, QComboBox, QGroupBox,
                             QTableWidget, QTableWidgetItem, QTextEdit,
                             QProgressBar, QMessageBox, QTabWidget, QScrollArea,
                             QListWidget, QListWidgetItem, QSpinBox)
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QFont, QPixmap

from core.zone_manager import ZoneManager
from core.traffic_analysis_worker import TrafficAnalysisWorker
from core.model_manager import ModelManager
from gui.zone_editor import ZoneEditor
from gui.styles import get_button_style, PANEL_STYLE
from utils.config_manager import get_config_manager

logger = logging.getLogger(__name__)


class TrafficAnalysisUI(QWidget):
    """Interfaz principal para análisis de tráfico"""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.config = get_config_manager()
        self.model_manager = ModelManager()
        self.zone_manager = ZoneManager()
        
        self.current_video_path = None
        self.current_model_path = None
        self.analysis_worker = None
        
        self.setup_ui()
        self.load_models()
        
        # Actualizar estado de polígonos periódicamente
        from PyQt6.QtCore import QTimer
        self.polygons_timer = QTimer()
        self.polygons_timer.timeout.connect(self._update_polygons_status)
        self.polygons_timer.start(2000)  # Cada 2 segundos
    
    def setup_ui(self):
        """Configura la interfaz"""
        main_layout = QVBoxLayout()
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)
        
        # Título y subtítulo fijos (no scroll)
        title_container = QWidget()
        title_container.setStyleSheet("background-color: white;")
        title_layout = QVBoxLayout()
        title_layout.setContentsMargins(12, 12, 12, 8)
        title_layout.setSpacing(4)
        
        title = QLabel("📊 Análisis de Tráfico")
        title.setFont(QFont("Arial", 16, QFont.Weight.Bold))
        title_layout.addWidget(title)
        
        subtitle = QLabel("Tracking, conteo RILSA y detección de conflictos viales")
        subtitle.setStyleSheet("color: #6c757d; font-size: 12px;")
        title_layout.addWidget(subtitle)
        
        title_container.setLayout(title_layout)
        main_layout.addWidget(title_container)
        
        # Área con scroll para el contenido principal
        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setStyleSheet("""
            QScrollArea {
                border: none;
                background-color: #f8f9fa;
            }
        """)
        
        # Widget contenedor para el contenido scrolleable
        content_widget = QWidget()
        layout = QVBoxLayout()
        layout.setContentsMargins(12, 8, 12, 12)
        layout.setSpacing(12)
        
        # Configuración
        config_group = QGroupBox("Configuración")
        config_group.setStyleSheet(PANEL_STYLE)
        config_layout = QVBoxLayout()
        
        # Selección de video
        video_layout = QHBoxLayout()
        video_layout.setSpacing(8)
        video_label = QLabel("Video:")
        video_label.setMinimumWidth(80)
        video_label.setMaximumWidth(80)
        video_layout.addWidget(video_label)
        
        self.video_path_label = QLabel("No seleccionado")
        self.video_path_label.setStyleSheet("color: #6c757d; padding: 4px 8px; background-color: #f8f9fa; border-radius: 4px;")
        self.video_path_label.setWordWrap(True)
        self.video_path_label.setMinimumHeight(30)
        video_layout.addWidget(self.video_path_label, 1)  # Permitir que se expanda
        
        self.select_video_button = QPushButton("📁 Seleccionar Video")
        self.select_video_button.setStyleSheet(get_button_style('outline', 'medium'))
        self.select_video_button.clicked.connect(self.select_video)
        self.select_video_button.setFixedWidth(160)
        video_layout.addWidget(self.select_video_button)
        
        config_layout.addLayout(video_layout)
        config_layout.addSpacing(8)
        
        # Selección de modelo
        model_layout = QHBoxLayout()
        model_layout.setSpacing(8)
        model_label = QLabel("Modelo:")
        model_label.setMinimumWidth(80)
        model_label.setMaximumWidth(80)
        model_layout.addWidget(model_label)
        
        self.model_combo = QComboBox()
        self.model_combo.setMinimumWidth(200)
        self.model_combo.currentIndexChanged.connect(self.on_model_selected)
        model_layout.addWidget(self.model_combo, 1)  # Permitir que se expanda
        
        # Botón para buscar modelo manualmente
        self.browse_model_button = QPushButton("📁 Buscar Modelo")
        self.browse_model_button.setStyleSheet(get_button_style('outline', 'small'))
        self.browse_model_button.clicked.connect(self.browse_model)
        self.browse_model_button.setFixedWidth(140)
        model_layout.addWidget(self.browse_model_button)
        
        # Botón para recargar modelos
        self.reload_models_button = QPushButton("🔄")
        self.reload_models_button.setStyleSheet(get_button_style('outline', 'small'))
        self.reload_models_button.setToolTip("Recargar lista de modelos")
        self.reload_models_button.setFixedWidth(40)
        self.reload_models_button.clicked.connect(self.load_models)
        model_layout.addWidget(self.reload_models_button)
        
        config_layout.addLayout(model_layout)
        
        # Información del modelo seleccionado
        self.model_info_label = QLabel("No hay modelo seleccionado")
        self.model_info_label.setStyleSheet("color: #6c757d; font-size: 10px; font-style: italic; padding-left: 88px;")
        config_layout.addWidget(self.model_info_label)
        config_layout.addSpacing(8)
        
        # Configuración de polígonos RILSA
        polygons_group = QGroupBox("Polígonos Direccionales RILSA")
        polygons_group.setStyleSheet(PANEL_STYLE)
        polygons_layout = QVBoxLayout()
        polygons_layout.setSpacing(8)
        
        # Instrucción
        info_label = QLabel(
            "Configura polígonos direccionales (Norte/Sur/Este/Oeste) para conteo Origen-Destino.\n"
            "Cada polígono representa un brazo de la intersección. El sistema detecta cuando un vehículo entra a un polígono (origen) y luego a otro (destino)."
        )
        info_label.setStyleSheet("color: #495057; font-size: 10px; font-style: italic; padding: 4px;")
        info_label.setWordWrap(True)
        polygons_layout.addWidget(info_label)
        
        # Lista de polígonos
        polygons_list_layout = QHBoxLayout()
        polygons_list_layout.setSpacing(8)
        polygons_label = QLabel("Polígonos creados:")
        polygons_label.setMinimumWidth(120)
        polygons_label.setMaximumWidth(120)
        polygons_list_layout.addWidget(polygons_label)
        
        self.polygons_list = QListWidget()
        self.polygons_list.setMinimumHeight(120)
        self.polygons_list.itemChanged.connect(self._on_polygon_enabled_changed)
        polygons_list_layout.addWidget(self.polygons_list, 1)
        
        # Poblar lista
        self._populate_polygons_list()
        
        polygons_list_layout.addStretch()
        polygons_layout.addLayout(polygons_list_layout)
        
        # Estado de configuración
        self.polygons_status_label = QLabel("")
        self.polygons_status_label.setStyleSheet("color: #6c757d; font-size: 10px; padding-left: 128px;")
        polygons_layout.addWidget(self.polygons_status_label)
        self._update_polygons_status()
        
        # Botón para configurar polígonos
        polygons_buttons = QHBoxLayout()
        polygons_buttons.addStretch()
        
        self.edit_zones_button = QPushButton("✏️ Configurar Polígonos")
        self.edit_zones_button.setStyleSheet(get_button_style('primary', 'medium'))
        self.edit_zones_button.clicked.connect(self.open_zone_editor)
        polygons_buttons.addWidget(self.edit_zones_button)
        
        polygons_layout.addLayout(polygons_buttons)
        polygons_group.setLayout(polygons_layout)
        config_layout.addWidget(polygons_group)
        
        config_group.setLayout(config_layout)
        layout.addWidget(config_group)
        
        # Procesamiento
        process_group = QGroupBox("Procesamiento")
        process_group.setStyleSheet(PANEL_STYLE)
        process_layout = QVBoxLayout()
        process_layout.setSpacing(8)

        # Vista previa durante tracking
        preview_group = QGroupBox("Vista previa (debug)")
        preview_group.setStyleSheet(PANEL_STYLE)
        preview_layout = QVBoxLayout()

        self.preview_enabled_checkbox = QPushButton("👁️ Mostrar vista previa durante tracking")
        self.preview_enabled_checkbox.setCheckable(True)
        self.preview_enabled_checkbox.setChecked(False)
        self.preview_enabled_checkbox.setStyleSheet(get_button_style('outline', 'medium'))
        preview_layout.addWidget(self.preview_enabled_checkbox)

        stride_row = QHBoxLayout()
        stride_row.setSpacing(8)
        stride_label = QLabel("Frecuencia (frames):")
        stride_label.setStyleSheet("color: #6c757d; font-size: 11px;")
        stride_row.addWidget(stride_label)
        self.preview_stride_spin = QSpinBox()
        self.preview_stride_spin.setRange(1, 120)
        # Dejarlo en 30 frames como comportamiento estable por defecto
        self.preview_stride_spin.setValue(30)
        self.preview_stride_spin.setToolTip(
            "Cada cuántos frames se actualiza la vista previa y el log.\n"
            "1 = cada frame (más preciso, más lento)."
        )
        self.preview_stride_spin.setFixedWidth(80)
        # Bloquear en 30 (pedido del usuario)
        self.preview_stride_spin.setEnabled(False)
        stride_row.addWidget(self.preview_stride_spin)
        stride_row.addStretch()
        preview_layout.addLayout(stride_row)

        self.preview_label = QLabel("Vista previa desactivada")
        # Fijar tamaño para que no “crezca” con cada frame
        self.preview_label.setFixedSize(800, 450)
        self.preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview_label.setStyleSheet("background-color: #f8f9fa; border: 1px solid #dee2e6; border-radius: 6px;")
        preview_layout.addWidget(self.preview_label)

        self.preview_log = QTextEdit()
        self.preview_log.setReadOnly(True)
        self.preview_log.setMinimumHeight(140)
        self.preview_log.setStyleSheet(
            "background-color: #0b0f14; color: #d1d5db; border: 1px solid #1f2937; "
            "border-radius: 6px; font-family: Consolas, Monaco, monospace; font-size: 10px;"
        )
        self.preview_log.setText("Eventos (entrada/salida) aparecerán aquí...\n")
        preview_layout.addWidget(self.preview_log)

        preview_group.setLayout(preview_layout)
        process_layout.addWidget(preview_group)
        
        # Progreso
        self.progress_bar = QProgressBar()
        self.progress_bar.setMinimum(0)
        self.progress_bar.setMaximum(100)
        self.progress_bar.setValue(0)
        self.progress_bar.setMinimumHeight(25)
        process_layout.addWidget(self.progress_bar)
        
        self.status_label = QLabel("Listo para procesar")
        self.status_label.setStyleSheet("color: #6c757d; font-size: 11px; padding: 4px;")
        process_layout.addWidget(self.status_label)
        
        # Botón de procesamiento
        process_buttons = QHBoxLayout()
        process_buttons.setSpacing(8)
        process_buttons.addStretch()
        
        self.start_button = QPushButton("🚀 Iniciar Análisis")
        self.start_button.setStyleSheet(get_button_style('primary', 'large'))
        self.start_button.clicked.connect(self.start_analysis)
        process_buttons.addWidget(self.start_button)
        
        self.stop_button = QPushButton("⏹️ Detener")
        self.stop_button.setStyleSheet(get_button_style('outline', 'medium'))
        self.stop_button.clicked.connect(self.stop_analysis)
        self.stop_button.setEnabled(False)
        process_buttons.addWidget(self.stop_button)
        
        process_layout.addLayout(process_buttons)
        process_group.setLayout(process_layout)
        layout.addWidget(process_group)
        
        # Resultados
        results_tabs = QTabWidget()
        
        # Tab: Movimientos RILSA
        self.movements_tab = self._create_movements_tab()
        results_tabs.addTab(self.movements_tab, "📈 Movimientos RILSA")
        
        # Tab: Conflictos
        self.conflicts_tab = self._create_conflicts_tab()
        results_tabs.addTab(self.conflicts_tab, "⚠️ Conflictos")
        
        # Tab: Resumen
        self.summary_tab = self._create_summary_tab()
        results_tabs.addTab(self.summary_tab, "📋 Resumen")
        
        layout.addWidget(results_tabs)
        
        # Exportación
        export_layout = QHBoxLayout()
        export_layout.addStretch()
        
        self.export_button = QPushButton("💾 Exportar Reporte Excel")
        self.export_button.setStyleSheet(get_button_style('primary', 'medium'))
        self.export_button.clicked.connect(self.export_report)
        self.export_button.setEnabled(False)
        export_layout.addWidget(self.export_button)
        
        layout.addLayout(export_layout)
        
        # Agregar stretch al final para que el contenido no se pegue abajo
        layout.addStretch()
        
        # Configurar el widget de contenido y el scroll
        content_widget.setLayout(layout)
        scroll_area.setWidget(content_widget)
        
        # Agregar el scroll area al layout principal
        main_layout.addWidget(scroll_area, 1)  # El 1 hace que ocupe todo el espacio disponible
        
        self.setLayout(main_layout)
    
    def _create_movements_tab(self) -> QWidget:
        """Crea tab de movimientos RILSA"""
        widget = QWidget()
        layout = QVBoxLayout()
        
        self.movements_table = QTableWidget()
        self.movements_table.setColumnCount(5)
        self.movements_table.setHorizontalHeaderLabels([
            "Timestamp", "Tipo Vehículo", "Origen", "Destino", "Frame"
        ])
        layout.addWidget(self.movements_table)
        
        widget.setLayout(layout)
        return widget
    
    def _create_conflicts_tab(self) -> QWidget:
        """Crea tab de conflictos"""
        widget = QWidget()
        layout = QVBoxLayout()
        
        self.conflicts_table = QTableWidget()
        self.conflicts_table.setColumnCount(7)
        self.conflicts_table.setHorizontalHeaderLabels([
            "Tipo", "Severidad", "PET", "TTC", "DRAC", "Distancia", "Frame"
        ])
        layout.addWidget(self.conflicts_table)
        
        widget.setLayout(layout)
        return widget
    
    def _create_summary_tab(self) -> QWidget:
        """Crea tab de resumen"""
        widget = QWidget()
        layout = QVBoxLayout()
        
        self.summary_text = QTextEdit()
        self.summary_text.setReadOnly(True)
        self.summary_text.setStyleSheet("""
            background-color: #f8f9fa;
            border: 1px solid #dee2e6;
            border-radius: 4px;
            font-family: 'Consolas', 'Monaco', monospace;
            font-size: 11px;
        """)
        layout.addWidget(self.summary_text)
        
        widget.setLayout(layout)
        return widget
    
    def load_models(self):
        """Carga modelos disponibles"""
        try:
            models = self.model_manager.scan_best_models()
            self.model_combo.clear()
            
            # Agregar opción para seleccionar manualmente
            self.model_combo.addItem("-- Seleccionar modelo --", None)
            
            for model in models:
                model_path = model.get('path', '')
                if not model_path or not Path(model_path).exists():
                    continue
                
                model_name = model.get('name', Path(model_path).name)
                # Agregar información adicional si está disponible
                if model.get('map50'):
                    model_name += f" (mAP50: {model['map50']:.2f})"
                
                self.model_combo.addItem(model_name, model_path)
            
            # Seleccionar el primer modelo si hay alguno
            if self.model_combo.count() > 1:
                self.model_combo.setCurrentIndex(1)  # Saltar el "-- Seleccionar --"
                self.on_model_selected()
            else:
                self.current_model_path = None
                self.model_info_label.setText("No hay modelos disponibles. Usa 'Buscar Modelo' para seleccionar uno manualmente.")
            
        except Exception as e:
            logger.error(f"Error al cargar modelos: {e}")
            QMessageBox.warning(self, "Advertencia", f"Error al cargar modelos:\n{e}")
    
    def on_model_selected(self):
        """Maneja la selección de modelo"""
        model_path = self.model_combo.currentData()
        
        if model_path and Path(model_path).exists():
            self.current_model_path = model_path
            model_name = Path(model_path).name
            self.model_info_label.setText(f"Modelo seleccionado: {model_name}")
            self.model_info_label.setStyleSheet("color: #198754; font-size: 10px;")
        else:
            self.current_model_path = None
            self.model_info_label.setText("No hay modelo seleccionado")
            self.model_info_label.setStyleSheet("color: #6c757d; font-size: 10px; font-style: italic;")
    
    def browse_model(self):
        """Permite buscar un modelo manualmente"""
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Seleccionar Modelo YOLO",
            "",
            "Modelos YOLO (*.pt);;Todos los archivos (*)"
        )
        
        if file_path:
            # Verificar que el archivo existe
            if not Path(file_path).exists():
                QMessageBox.warning(self, "Error", "El archivo seleccionado no existe")
                return
            
            # Agregar al combo si no está ya
            model_name = Path(file_path).name
            found = False
            for i in range(self.model_combo.count()):
                if self.model_combo.itemData(i) == file_path:
                    self.model_combo.setCurrentIndex(i)
                    found = True
                    break
            
            if not found:
                # Agregar al inicio (después del "-- Seleccionar --")
                self.model_combo.insertItem(1, model_name, file_path)
                self.model_combo.setCurrentIndex(1)
            
            self.on_model_selected()
    
    def _populate_polygons_list(self):
        """Llena la lista de polígonos direccionales con checkboxes (enabled)."""
        if not hasattr(self, 'polygons_list'):
            return
        self.polygons_list.blockSignals(True)
        self.polygons_list.clear()
        direction_polys = self.zone_manager.get_direction_polygons_filtered(include_disabled=True)
        for zone_id, zone in direction_polys.items():
            md = zone.metadata or {}
            configured = md.get('configured', len(zone.points) >= 3)
            enabled = md.get('enabled', True)
            direction = (md.get('direction') or '').strip().capitalize()
            status = "✓" if configured else "⚠"
            prefix = "☑" if enabled else "☐"
            item = QListWidgetItem(f"{prefix} {status} {zone.name} [{direction}]")
            item.setData(Qt.ItemDataRole.UserRole, zone_id)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsSelectable | Qt.ItemFlag.ItemIsEnabled)
            item.setCheckState(Qt.CheckState.Checked if enabled else Qt.CheckState.Unchecked)
            self.polygons_list.addItem(item)
        self.polygons_list.blockSignals(False)

    def _on_polygon_enabled_changed(self, item: QListWidgetItem):
        """Actualiza enabled en metadata cuando el usuario marca/desmarca."""
        zone_id = item.data(Qt.ItemDataRole.UserRole)
        if not zone_id:
            return
        enabled = item.checkState() == Qt.CheckState.Checked
        self.zone_manager.set_zone_enabled(zone_id, enabled)
        try:
            self.zone_manager.save_zones()
        except Exception:
            pass
        self._update_polygons_status()

    def _update_polygons_status(self):
        """Actualiza el estado de configuración de polígonos."""
        if not hasattr(self, 'polygons_status_label'):
            return
        
        direction_polys = self.zone_manager.get_direction_polygons_filtered(include_disabled=False)
        enabled_count = len([z for z in direction_polys.values() if (z.metadata or {}).get('enabled', True)])
        configured_count = len([z for z in direction_polys.values() if (z.metadata or {}).get('configured', len(z.points) >= 3)])
        total_count = len(direction_polys)
        
        if total_count == 0:
            self.polygons_status_label.setText("⚠ No hay polígonos configurados. Crea al menos 2 polígonos direccionales para conteo OD.")
            self.polygons_status_label.setStyleSheet("color: #dc3545; font-size: 10px; padding-left: 128px;")
        elif total_count < 2:
            self.polygons_status_label.setText(f"⚠ Solo {total_count} polígono(s) configurado(s). Se necesitan al menos 2 para conteo OD.")
            self.polygons_status_label.setStyleSheet("color: #ffc107; font-size: 10px; padding-left: 128px;")
        elif configured_count < total_count:
            self.polygons_status_label.setText(f"✓ {configured_count}/{total_count} polígonos configurados, {enabled_count} activos")
            self.polygons_status_label.setStyleSheet("color: #6c757d; font-size: 10px; padding-left: 128px;")
        else:
            self.polygons_status_label.setText(f"✓ {configured_count} polígonos configurados, {enabled_count} activos")
            self.polygons_status_label.setStyleSheet("color: #28a745; font-size: 10px; padding-left: 128px;")
    
    def _update_lines_status(self):
        """Actualiza el estado de las líneas (legacy, ahora usa polígonos)."""
        # Método legacy, mantener por compatibilidad pero redirigir a polígonos
        self._update_polygons_status()
    
    def select_video(self):
        """Selecciona un video"""
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Seleccionar Video",
            "",
            "Videos (*.mp4 *.avi *.mov *.mkv);;Todos los archivos (*)"
        )
        
        if file_path:
            self.current_video_path = file_path
            video_name = Path(file_path).name
            # Truncar si es muy largo
            if len(video_name) > 60:
                video_name = video_name[:57] + "..."
            self.video_path_label.setText(video_name)
            self.video_path_label.setStyleSheet("color: #212529;")
    
    def open_zone_editor(self, selected_polygon_id: Optional[str] = None):
        """Abre el editor de polígonos
        
        Args:
            selected_polygon_id: ID del polígono específico a seleccionar en el editor (opcional)
        """
        try:
            logger.info(f"Abriendo editor de polígonos... (polígono seleccionado: {selected_polygon_id})")
            
            # Verificar que hay un video seleccionado
            if not self.current_video_path or not Path(self.current_video_path).exists():
                QMessageBox.warning(
                    self,
                    "Advertencia",
                    "Por favor selecciona un video primero para poder configurar los polígonos."
                )
                return
            
            # Crear editor como ventana independiente (QDialog)
            from PyQt6.QtWidgets import QDialog
            
            editor_dialog = QDialog(self)
            editor_dialog.setWindowTitle("Configurar Polígonos RILSA - Origen-Destino")
            editor_dialog.setMinimumSize(1200, 800)
            
            editor_layout = QVBoxLayout()
            editor_layout.setContentsMargins(0, 0, 0, 0)
            
            # Crear el editor dentro del diálogo
            editor = ZoneEditor(self.zone_manager, editor_dialog)
            editor_layout.addWidget(editor)
            
            editor_dialog.setLayout(editor_layout)
            
            # Si hay un polígono específico seleccionado, seleccionarlo en el combo del editor
            if selected_polygon_id:
                editor.select_polygon_in_combo(selected_polygon_id)
            
            # Cargar frame del video (unos segundos después del inicio para mejor visualización)
            try:
                # Pasar el video_path directamente para que load_frame extraiga el frame
                # con un offset de 3 segundos desde el inicio
                editor.load_frame(
                    frame_path=None,  # No hay frame_path, se extraerá del video
                    video_path=self.current_video_path,
                    seconds_offset=3.0  # Extraer frame a los 3 segundos
                )
                logger.info(f"Frame cargado desde video: {self.current_video_path} (offset: 3s)")
            except Exception as e:
                logger.warning(f"Error al cargar frame del video: {e}")
                QMessageBox.warning(
                    self,
                    "Advertencia",
                    f"No se pudo leer el frame del video.\n"
                    f"El editor se abrirá sin frame.\n\n"
                    f"Error: {str(e)}"
                )
            
            # Mostrar diálogo
            editor_dialog.exec()
            logger.info("Editor de polígonos cerrado")
            
            # Actualizar estado de polígonos después de cerrar el editor
            self._update_polygons_status()
            self._populate_polygons_list()
                
        except Exception as e:
            logger.error(f"Error al abrir editor de polígonos: {e}", exc_info=True)
            QMessageBox.critical(
                self, 
                "Error", 
                f"Error al abrir editor de polígonos:\n{str(e)}\n\n"
                f"Revisa el archivo de log para más detalles."
            )
    
    def start_analysis(self):
        """Inicia el análisis"""
        if not self.current_video_path:
            QMessageBox.warning(self, "Advertencia", "Selecciona un video primero")
            return
        
        # Obtener modelo del combo actual
        model_path = self.model_combo.currentData()
        if not model_path:
            QMessageBox.warning(
                self, 
                "Advertencia", 
                "Selecciona un modelo primero.\n\n"
                "Puedes usar el botón 'Buscar Modelo' para seleccionar un modelo manualmente."
            )
            return
        
        # Verificar que el modelo existe
        if not Path(model_path).exists():
            QMessageBox.critical(
                self,
                "Error",
                f"El modelo seleccionado no existe:\n{model_path}\n\n"
                "Por favor selecciona otro modelo."
            )
            return
        
        self.current_model_path = model_path
        
        try:
            # Reset visual del panel de preview
            if hasattr(self, 'preview_label'):
                self.preview_label.setText("Iniciando vista previa...")
                self.preview_label.setPixmap(QPixmap())
            if hasattr(self, 'preview_log'):
                self.preview_log.clear()
                self.preview_log.setText("Eventos (entrada/salida) aparecerán aquí...\n")

            # Obtener FPS del video
            import cv2
            cap = cv2.VideoCapture(self.current_video_path)
            fps = cap.get(cv2.CAP_PROP_FPS)
            cap.release()
            
            if fps <= 0:
                fps = 30.0  # Default
            
            # Crear worker
            self.analysis_worker = TrafficAnalysisWorker(
                video_path=self.current_video_path,
                model_path=self.current_model_path,
                zone_manager=self.zone_manager,
                fps=fps,
                preview_enabled=bool(self.preview_enabled_checkbox.isChecked()),
                # Forzar 30 frames para estabilidad y evitar errores por configuración
                preview_stride=30,
                preview_with_boxes=True
            )
            
            # Conectar señales
            self.analysis_worker.progress_updated.connect(self.on_progress_updated)
            self.analysis_worker.analysis_finished.connect(self.on_analysis_finished)
            self.analysis_worker.preview_frame_ready.connect(self.on_preview_frame_ready)
            self.analysis_worker.preview_log_line.connect(self.on_preview_log_line)
            self.analysis_worker.error_occurred.connect(self.on_error)
            self.analysis_worker.finished.connect(self.on_analysis_completed)
            
            # Iniciar
            self.analysis_worker.start()
            self.start_button.setEnabled(False)
            self.stop_button.setEnabled(True)
            self.export_button.setEnabled(False)
            
        except Exception as e:
            logger.error(f"Error al iniciar análisis: {e}")
            QMessageBox.critical(self, "Error", f"Error al iniciar análisis:\n{e}")

    def on_preview_frame_ready(self, qimg, frame_number: int, status: str):
        """Recibe frames de vista previa desde el worker y los muestra."""
        try:
            if not self.preview_enabled_checkbox.isChecked():
                return
            pix = QPixmap.fromImage(qimg)
            scaled = pix.scaled(self.preview_label.width(), self.preview_label.height(),
                                Qt.AspectRatioMode.KeepAspectRatio,
                                Qt.TransformationMode.SmoothTransformation)
            self.preview_label.setPixmap(scaled)
        except Exception:
            pass

    def on_preview_log_line(self, text: str):
        """Agrega una línea al log de depuración (entrada/salida)."""
        try:
            if not hasattr(self, 'preview_log'):
                return
            # Limitar tamaño para no consumir memoria
            self.preview_log.append(text)
            if self.preview_log.document().blockCount() > 300:
                cursor = self.preview_log.textCursor()
                cursor.movePosition(cursor.MoveOperation.Start)
                cursor.select(cursor.SelectionType.LineUnderCursor)
                cursor.removeSelectedText()
                cursor.deleteChar()
        except Exception:
            pass
    
    def stop_analysis(self):
        """Detiene el análisis"""
        if self.analysis_worker:
            self.analysis_worker.stop()
            self.status_label.setText("Deteniendo...")
    
    def on_progress_updated(self, current: int, total: int, status: str):
        """Actualiza progreso"""
        self.progress_bar.setValue(current)
        self.status_label.setText(status)
    
    def on_analysis_finished(self, results: dict):
        """Maneja finalización del análisis"""
        try:
            # Mostrar movimientos
            movements = results.get('movements', [])
            self._populate_movements_table(movements)
            
            # Mostrar conflictos
            conflicts = results.get('conflicts', [])
            self._populate_conflicts_table(conflicts)
            
            # Mostrar resumen
            summary = results.get('summary', {})
            self._populate_summary(summary)
            
            # Habilitar exportación
            self.export_button.setEnabled(True)
            
            # Guardar resultados para exportación
            self.last_results = results
            
        except Exception as e:
            logger.error(f"Error al procesar resultados: {e}")
    
    def _populate_movements_table(self, movements: list):
        """Llena tabla de movimientos"""
        self.movements_table.setRowCount(len(movements))
        
        for i, movement in enumerate(movements):
            self.movements_table.setItem(i, 0, QTableWidgetItem(
                str(movement.get('timestamp', ''))
            ))
            self.movements_table.setItem(i, 1, QTableWidgetItem(
                str(movement.get('vehicle_type', ''))
            ))
            self.movements_table.setItem(i, 2, QTableWidgetItem(
                str(movement.get('origin_zone', ''))
            ))
            self.movements_table.setItem(i, 3, QTableWidgetItem(
                str(movement.get('destination_zone', ''))
            ))
            self.movements_table.setItem(i, 4, QTableWidgetItem(
                str(movement.get('frame_number', ''))
            ))
    
    def _populate_conflicts_table(self, conflicts: list):
        """Llena tabla de conflictos"""
        self.conflicts_table.setRowCount(len(conflicts))
        
        for i, conflict in enumerate(conflicts):
            self.conflicts_table.setItem(i, 0, QTableWidgetItem(
                str(conflict.get('conflict_type', ''))
            ))
            self.conflicts_table.setItem(i, 1, QTableWidgetItem(
                str(conflict.get('severity', ''))
            ))
            self.conflicts_table.setItem(i, 2, QTableWidgetItem(
                f"{conflict.get('pet', 0):.2f}" if conflict.get('pet') else "N/A"
            ))
            self.conflicts_table.setItem(i, 3, QTableWidgetItem(
                f"{conflict.get('ttc', 0):.2f}" if conflict.get('ttc') else "N/A"
            ))
            self.conflicts_table.setItem(i, 4, QTableWidgetItem(
                f"{conflict.get('drac', 0):.2f}" if conflict.get('drac') else "N/A"
            ))
            self.conflicts_table.setItem(i, 5, QTableWidgetItem(
                f"{conflict.get('min_distance', 0):.1f}"
            ))
            self.conflicts_table.setItem(i, 6, QTableWidgetItem(
                str(conflict.get('frame_number', ''))
            ))
    
    def _populate_summary(self, summary: dict):
        """Llena resumen"""
        text = "=== RESUMEN DE ANÁLISIS ===\n\n"
        
        # Trayectorias
        traj_info = summary.get('trajectories', {})
        text += f"Trayectorias:\n"
        text += f"  - Total de tracks: {traj_info.get('total_tracks', 0)}\n"
        text += f"  - Total de puntos: {traj_info.get('total_points', 0)}\n\n"
        
        # Movimientos
        mov_info = summary.get('movements', {})
        text += f"Movimientos RILSA:\n"
        text += f"  - Total: {mov_info.get('total', 0)}\n"
        if mov_info.get('by_vehicle_type'):
            text += f"  - Por tipo de vehículo:\n"
            for vtype, count in mov_info['by_vehicle_type'].items():
                text += f"    • {vtype}: {count}\n"
        text += "\n"
        
        # Conflictos
        conf_info = summary.get('conflicts', {})
        text += f"Conflictos:\n"
        text += f"  - Total: {conf_info.get('total', 0)}\n"
        if conf_info.get('by_severity'):
            text += f"  - Por severidad:\n"
            for severity, count in conf_info['by_severity'].items():
                text += f"    • {severity}: {count}\n"
        
        self.summary_text.setText(text)
    
    def on_error(self, error_msg: str):
        """Maneja errores"""
        QMessageBox.critical(self, "Error", f"Error en análisis:\n{error_msg}")
        self.status_label.setText(f"Error: {error_msg}")
    
    def on_analysis_completed(self):
        """Maneja finalización del worker"""
        self.start_button.setEnabled(True)
        self.stop_button.setEnabled(False)
        self.status_label.setText("Análisis completado")
        if hasattr(self, 'preview_label') and not self.preview_enabled_checkbox.isChecked():
            self.preview_label.setText("Vista previa desactivada")
    
    def export_report(self):
        """Exporta reporte a Excel"""
        if not hasattr(self, 'last_results'):
            QMessageBox.warning(self, "Advertencia", "No hay resultados para exportar")
            return
        
        try:
            from utils.report_exporter import ReportExporter
            
            file_path, _ = QFileDialog.getSaveFileName(
                self,
                "Guardar Reporte",
                "",
                "Excel (*.xlsx);;Todos los archivos (*)"
            )
            
            if file_path:
                exporter = ReportExporter()
                exporter.export_analysis_report(
                    movements=self.last_results.get('movements', []),
                    conflicts=self.last_results.get('conflicts', []),
                    summary=self.last_results.get('summary', {}),
                    output_path=file_path
                )
                
                QMessageBox.information(self, "Éxito", f"Reporte guardado en:\n{file_path}")
                
        except ImportError:
            QMessageBox.warning(self, "Advertencia", "Módulo de exportación no disponible")
        except Exception as e:
            logger.error(f"Error al exportar reporte: {e}")
            QMessageBox.critical(self, "Error", f"Error al exportar:\n{e}")
