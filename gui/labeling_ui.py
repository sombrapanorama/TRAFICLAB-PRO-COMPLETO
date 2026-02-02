"""
Interfaz de Etiquetado Principal
Integra extracción, visualización y edición de frames
"""

import sys
import logging
from pathlib import Path
from typing import List, Dict, Optional

logger = logging.getLogger(__name__)
from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QPushButton,
                             QFileDialog, QCheckBox, QComboBox, QLabel, QListWidget,
                             QListWidgetItem, QMessageBox, QSystemTrayIcon, QMenu, QApplication,
                             QProgressBar, QLineEdit, QSizePolicy, QScrollArea, QDialogButtonBox, QDialog)
from PyQt6.QtCore import Qt, pyqtSignal, QThread, QMimeData
from PyQt6.QtGui import QIcon, QDragEnterEvent, QDropEvent, QKeyEvent

from gui.frame_viewer import FrameViewer
from gui.annotation_editor import AnnotationEditor
from core.smart_extractor import FrameMiner
from core.auto_assigner import AutoAssigner
from utils.config_manager import get_config_manager
from core.model_manager import ModelManager
from core.cloud_sync import DriveManager


class LabelingUI(QWidget):
    """Interfaz principal de etiquetado"""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.config = get_config_manager()
        self.model_manager = ModelManager()
        
        self.current_video_path = None
        self.current_video_sheet_info = None  # Guardar info del video desde Google Sheets: {row, tipo, spreadsheet_id}
        # Cargar modelo por defecto al iniciar
        default_model = self.config.get("model_management.default_model", "models/modelo_base.pt")
        default_path = Path(default_model)
        if default_path.exists():
            self.current_model_path = str(default_path.absolute())
        else:
            self.current_model_path = None
        self.frame_miner = None
        self.auto_assigner = None
        self.frames_por_revision = []  # Lista de (frame_path, label_path, status) desde carpeta
        self.frame_status_map = {}  # Mapa de frame_path -> status ('pending', 'accepted', 'rejected')
        
        # Inicializar recolector de datos para IA
        try:
            from core.ai_training_data_collector import AITrainingDataCollector
            self.ai_data_collector = AITrainingDataCollector()
        except Exception as e:
            logger.warning(f"No se pudo inicializar AI Data Collector: {e}")
            self.ai_data_collector = None
        
        self.setup_ui()
        self.setup_tray()
        self.load_frames_from_revision()
    
    def setup_ui(self):
        """Configura la interfaz"""
        main_layout = QHBoxLayout()
        main_layout.setContentsMargins(12, 12, 12, 12)
        main_layout.setSpacing(12)
        
        # === PANEL IZQUIERDO: Configuración ===
        left_panel = self._create_config_panel()
        main_layout.addWidget(left_panel, 0)  # 0 = tamaño fijo basado en mínimo/máximo
        
        # === PANEL CENTRAL: Visor/Editor ===
        center_panel = self._create_viewer_panel()
        main_layout.addWidget(center_panel, 1)  # 1 = se expande para llenar espacio
        
        # === PANEL DERECHO: Lista de Frames ===
        right_panel = self._create_frames_list_panel()
        main_layout.addWidget(right_panel, 0)  # 0 = tamaño fijo basado en mínimo/máximo
        
        self.setLayout(main_layout)
        self.setWindowTitle("TrafficLab Pro - Etiquetado")
        self.setMinimumSize(1000, 600)  # Tamaño mínimo para evitar compresión
        self.resize(1400, 900)
        
        # Habilitar drag & drop
        self.setAcceptDrops(True)
    
    def _create_config_panel(self) -> QWidget:
        """Crea panel de configuración izquierdo"""
        from gui.styles import PANEL_STYLE
        
        # Crear widget contenedor scrollable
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
        panel.setMinimumWidth(280)  # Ancho mínimo para evitar compresión
        panel.setMaximumWidth(350)  # Ancho máximo para mantener proporciones
        
        layout = QVBoxLayout()
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(10)  # Reducir espaciado un poco
        
        # Título con estilo moderno
        title = QLabel("Configuración")
        title.setStyleSheet("""
            font-weight: 600; 
            font-size: 16px; 
            color: #212529;
            padding-bottom: 8px;
            border-bottom: 2px solid #e9ecef;
            margin-bottom: 4px;
        """)
        layout.addWidget(title)
        
        # Selector de video desde Google Sheets
        video_label = QLabel("Video de YouTube:")
        video_label.setStyleSheet("font-weight: 500; font-size: 13px; color: #495057;")
        layout.addWidget(video_label)
        
        self.video_path_label = QLabel("No seleccionado\n(Selecciona un video desde Google Sheets)")
        self.video_path_label.setWordWrap(True)
        self.video_path_label.setStyleSheet("""
            border: 2px dashed #dee2e6; 
            border-radius: 8px;
            padding: 16px; 
            min-height: 80px;
            background-color: #f8f9fa;
            color: #6c757d;
        """)
        self.video_path_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.video_path_label)
        
        from gui.styles import get_button_style
        
        # Botón para seleccionar desde Google Sheets
        sheets_btn = QPushButton("📊 Seleccionar Video desde Google Sheets")
        sheets_btn.clicked.connect(self.select_video_from_youtube)
        sheets_btn.setStyleSheet(get_button_style('primary', 'medium'))
        layout.addWidget(sheets_btn)
        
        # Información del video seleccionado (oculto inicialmente)
        self.video_info_label = QLabel("")
        self.video_info_label.setStyleSheet("""
            font-size: 11px;
            color: #6c757d;
            padding: 8px;
            background-color: #e9ecef;
            border-radius: 6px;
            margin-top: 4px;
        """)
        self.video_info_label.setWordWrap(True)
        self.video_info_label.hide()
        layout.addWidget(self.video_info_label)
        
        # Selector de modelo
        model_label = QLabel("Modelo Base:")
        model_label.setStyleSheet("font-weight: 500; font-size: 12px; color: #495057;")
        layout.addWidget(model_label)
        
        self.model_combo = QComboBox()
        self.model_combo.setEditable(False)
        self.model_combo.setMaximumHeight(36)
        self.model_combo.setStyleSheet("""
            QComboBox {
                background-color: #ffffff;
                border: 1px solid #dee2e6;
                border-radius: 6px;
                padding: 8px 12px;
                font-size: 12px;
            }
            QComboBox:focus {
                border: 2px solid #4a90e2;
            }
        """)
        self._update_model_list()
        layout.addWidget(self.model_combo)
        
        # Mostrar ruta del modelo seleccionado
        self.model_path_label = QLabel("Ruta: No seleccionado")
        self.model_path_label.setWordWrap(True)
        self.model_path_label.setMaximumHeight(45)
        self.model_path_label.setStyleSheet("""
            font-size: 10px; 
            color: #6c757d; 
            padding: 6px; 
            background-color: #f8f9fa; 
            border: 1px solid #e9ecef;
            border-radius: 6px;
        """)
        layout.addWidget(self.model_path_label)
        
        # Botón de modelo
        model_browse_btn = QPushButton("📁 Buscar Modelo")
        model_browse_btn.clicked.connect(self.browse_model)
        model_browse_btn.setStyleSheet(get_button_style('outline', 'small'))
        model_browse_btn.setMaximumHeight(36)
        layout.addWidget(model_browse_btn)
        
        # Conectar cambio de selección
        self.model_combo.currentIndexChanged.connect(self.on_model_selected)
        
        # Modo de extracción
        # Modo automático - información (dinámico)
        self.mode_info = QLabel("Modo: Automático (20-50 frames según duración)")
        self.mode_info.setStyleSheet("font-weight: 500; font-size: 12px; color: #495057; padding: 8px; background-color: #f8f9fa; border-radius: 6px;")
        layout.addWidget(self.mode_info)
        
        # Indicador de dispositivo (GPU/CPU)
        self.device_label = QLabel("Dispositivo: Detectando...")
        self.device_label.setStyleSheet("""
            font-weight: 500; 
            font-size: 11px; 
            color: #495057; 
            padding: 6px 8px; 
            background-color: #e9ecef; 
            border-radius: 4px;
        """)
        layout.addWidget(self.device_label)
        
        # Tiempo estimado
        self.estimated_time_label = QLabel("Tiempo estimado: --")
        self.estimated_time_label.setStyleSheet("""
            font-weight: 500; 
            font-size: 11px; 
            color: #495057; 
            padding: 6px 8px; 
            background-color: #e9ecef; 
            border-radius: 4px;
        """)
        layout.addWidget(self.estimated_time_label)
        
        # Auto-labeling
        self.auto_label_check = QCheckBox("Auto-labeling (generar .txt automáticamente)")
        self.auto_label_check.setChecked(self.config.get("extraction.auto_labeling", True))
        layout.addWidget(self.auto_label_check)
        
        # Filtro de énfasis (clases)
        emphasis_label = QLabel("Énfasis (extraer solo frames con):")
        emphasis_label.setStyleSheet("font-weight: 600; font-size: 12px; color: #495057; margin-top: 8px;")
        layout.addWidget(emphasis_label)
        
        emphasis_container = QWidget()
        emphasis_layout = QVBoxLayout(emphasis_container)
        emphasis_layout.setContentsMargins(8, 4, 8, 4)
        emphasis_layout.setSpacing(4)
        
        # Clases disponibles
        self.emphasis_checks = {}
        emphasis_classes = ['Auto', 'Bus', 'Camion', 'Ciclista', 'Moto', 'Peaton']
        
        # Layout en dos columnas
        emphasis_grid = QHBoxLayout()
        left_col = QVBoxLayout()
        right_col = QVBoxLayout()
        left_col.setSpacing(4)
        right_col.setSpacing(4)
        
        def update_mode_info():
            """Actualiza el label del modo según las clases seleccionadas"""
            selected = [name for name, chk in self.emphasis_checks.items() if chk.isChecked()]
            if selected:
                classes_str = ", ".join(selected)
                self.mode_info.setText(f"Modo: Énfasis ({classes_str})")
            else:
                self.mode_info.setText("Modo: Automático (20-50 frames según duración)")
        
        # Colores diferentes para cada clase
        class_colors = {
            'Auto': '#2563eb',      # Azul
            'Bus': '#dc2626',       # Rojo
            'Camion': '#ea580c',    # Naranja
            'Ciclista': '#ca8a04',  # Amarillo/Dorado
            'Moto': '#7c3aed',      # Púrpura
            'Peaton': '#059669'     # Verde
        }
        
        for i, class_name in enumerate(emphasis_classes):
            check = QCheckBox(class_name)
            color = class_colors.get(class_name, '#495057')
            
            # Crear estilo con color específico para cada clase
            check.setStyleSheet(f"""
                QCheckBox {{
                    font-size: 11px;
                    font-weight: 600;
                    color: {color};
                    padding: 2px;
                }}
                QCheckBox::indicator {{
                    width: 16px;
                    height: 16px;
                }}
                QCheckBox::indicator:unchecked {{
                    border: 2px solid {color};
                    border-radius: 3px;
                    background-color: white;
                }}
                QCheckBox::indicator:checked {{
                    border: 2px solid {color};
                    border-radius: 3px;
                    background-color: {color};
                }}
                QCheckBox:hover {{
                    color: {color};
                }}
            """)
            check.toggled.connect(update_mode_info)
            self.emphasis_checks[class_name] = check
            if i < 3:
                left_col.addWidget(check)
            else:
                right_col.addWidget(check)
        
        emphasis_grid.addLayout(left_col)
        emphasis_grid.addLayout(right_col)
        emphasis_grid.addStretch()
        emphasis_layout.addLayout(emphasis_grid)
        
        layout.addWidget(emphasis_container)
        
        # Barra de progreso
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        self.progress_bar.setMinimum(0)
        self.progress_bar.setMaximum(100)
        self.progress_bar.setMinimumHeight(24)
        self.progress_bar.setMaximumHeight(24)
        self.progress_bar.setStyleSheet("""
            QProgressBar {
                border: 2px solid #dee2e6;
                border-radius: 12px;
                text-align: center;
                font-weight: 600;
                font-size: 11px;
                color: #495057;
                background-color: #f8f9fa;
            }
            QProgressBar::chunk {
                background-color: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:0 #4a90e2, stop:1 #357abd);
                border-radius: 10px;
            }
        """)
        layout.addWidget(self.progress_bar)
        
        self.progress_label = QLabel("")
        self.progress_label.setVisible(False)
        self.progress_label.setWordWrap(True)
        self.progress_label.setMaximumHeight(40)  # Limitar altura
        layout.addWidget(self.progress_label)
        
        # Botones de acción
        from gui.styles import get_button_style
        
        self.start_mining_btn = QPushButton("🚀 Iniciar Extracción")
        self.start_mining_btn.clicked.connect(self.start_mining)
        self.start_mining_btn.setToolTip("Inicia la extracción de frames del video seleccionado")
        self.start_mining_btn.setStyleSheet(get_button_style('primary', 'small'))
        self.start_mining_btn.setMaximumHeight(36)
        layout.addWidget(self.start_mining_btn)
        
        self.stop_mining_btn = QPushButton("⏹ Detener")
        self.stop_mining_btn.setEnabled(False)
        self.stop_mining_btn.clicked.connect(self.stop_mining)
        self.stop_mining_btn.setToolTip("Detiene la extracción de frames en curso")
        self.stop_mining_btn.setStyleSheet(get_button_style('danger', 'small'))
        self.stop_mining_btn.setMaximumHeight(36)
        layout.addWidget(self.stop_mining_btn)
        
        # Separador visual
        separator2 = QLabel("─" * 30)
        separator2.setStyleSheet("color: #dee2e6; font-size: 10px; padding: 8px 0px;")
        separator2.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(separator2)
        
        # Botón de auto-asignación manual
        self.auto_assign_btn = QPushButton("🏷️ Auto-Asignar Labels")
        self.auto_assign_btn.clicked.connect(self.start_auto_assigner)
        self.auto_assign_btn.setToolTip("Genera labels automáticamente para frames sin etiquetas")
        self.auto_assign_btn.setStyleSheet(get_button_style('secondary', 'small'))
        self.auto_assign_btn.setMaximumHeight(36)
        layout.addWidget(self.auto_assign_btn)
        
        # Botón para detener auto-asignación (oculto inicialmente)
        self.stop_auto_assign_btn = QPushButton("⏹ Detener Auto-Asignación")
        self.stop_auto_assign_btn.setEnabled(False)
        self.stop_auto_assign_btn.clicked.connect(self.stop_auto_assigner)
        self.stop_auto_assign_btn.setToolTip("Detiene la auto-asignación en curso")
        self.stop_auto_assign_btn.setStyleSheet(get_button_style('danger', 'small'))
        self.stop_auto_assign_btn.setMaximumHeight(36)
        self.stop_auto_assign_btn.setVisible(False)
        layout.addWidget(self.stop_auto_assign_btn)
        
        # No agregar stretch para permitir scroll
        
        panel.setLayout(layout)
        scroll_area.setWidget(panel)
        
        # Crear widget contenedor para el scroll area
        container = QWidget()
        container_layout = QVBoxLayout()
        container_layout.setContentsMargins(0, 0, 0, 0)
        container_layout.addWidget(scroll_area)
        container.setLayout(container_layout)
        container.setMinimumWidth(280)
        container.setMaximumWidth(350)
        
        return container
    
    def _create_viewer_panel(self) -> QWidget:
        """Crea panel central con visor/editor"""
        panel = QWidget()
        panel.setMinimumWidth(600)  # Ancho mínimo para el visor
        layout = QVBoxLayout()
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)
        
        # Título con estilo moderno
        title = QLabel("Frame Actual")
        title.setStyleSheet("""
            font-weight: 600; 
            font-size: 16px; 
            color: #212529;
            padding-bottom: 8px;
        """)
        layout.addWidget(title)
        
        # Selector de modo (Ver/Editar)
        mode_layout = QHBoxLayout()
        self.view_mode_btn = QPushButton("Ver")
        self.view_mode_btn.setCheckable(True)
        self.view_mode_btn.setChecked(True)
        self.view_mode_btn.clicked.connect(lambda: self._switch_view_mode(True))
        mode_layout.addWidget(self.view_mode_btn)
        
        self.edit_mode_btn = QPushButton("Editar")
        self.edit_mode_btn.setCheckable(True)
        self.edit_mode_btn.clicked.connect(lambda: self._switch_view_mode(False))
        mode_layout.addWidget(self.edit_mode_btn)
        
        layout.addLayout(mode_layout)
        
        # Visor/Editor (stacked) con tamaño mínimo
        self.viewer = FrameViewer()
        self.viewer.setMinimumSize(640, 480)  # Tamaño mínimo para el visor
        
        self.editor = AnnotationEditor()
        self.editor.setMinimumSize(640, 480)  # Tamaño mínimo para el editor
        self.editor.annotation_changed.connect(self.on_annotation_changed)
        self.editor.next_frame_requested.connect(self.navigate_next_frame)
        
        # Agregar visor/editor con stretch para que se expandan correctamente
        layout.addWidget(self.viewer, 1)  # 1 = se expande para llenar espacio
        layout.addWidget(self.editor, 1)  # 1 = se expande para llenar espacio
        self.editor.hide()
        
        # Botones de acción con tamaño reducido
        action_layout = QHBoxLayout()
        
        from gui.styles import get_button_style
        
        self.accept_btn = QPushButton("✅ Aceptar")
        self.accept_btn.clicked.connect(self.accept_frame)
        self.accept_btn.setToolTip("Acepta el frame y lo mueve a datasets_anotaciones (Ctrl+A)")
        self.accept_btn.setStyleSheet(get_button_style('success', 'small'))
        self.accept_btn.setMaximumHeight(36)
        action_layout.addWidget(self.accept_btn)
        
        self.reject_btn = QPushButton("❌ Rechazar")
        self.reject_btn.clicked.connect(self.reject_frame)
        self.reject_btn.setToolTip("Rechaza el frame y lo mueve a Frames Eliminados (Ctrl+R)")
        self.reject_btn.setStyleSheet(get_button_style('danger', 'small'))
        self.reject_btn.setMaximumHeight(36)
        action_layout.addWidget(self.reject_btn)
        
        self.edit_btn = QPushButton("✏️ Editar")
        self.edit_btn.clicked.connect(self.edit_frame)
        self.edit_btn.setToolTip("Abre el editor de anotaciones para editar bounding boxes (Ctrl+E)")
        self.edit_btn.setStyleSheet(get_button_style('outline', 'small'))
        self.edit_btn.setMaximumHeight(36)
        action_layout.addWidget(self.edit_btn)
        
        layout.addLayout(action_layout)
        
        panel.setLayout(layout)
        return panel
    
    def _create_frames_list_panel(self) -> QWidget:
        """Crea panel derecho con lista de frames"""
        from gui.styles import PANEL_STYLE
        
        # Crear widget contenedor scrollable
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
        
        layout = QVBoxLayout()
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(8)  # Reducir espaciado
        
        # Título con estilo moderno
        title = QLabel("Frames Extraídos")
        title.setStyleSheet("""
            font-weight: 600; 
            font-size: 14px; 
            color: #212529;
            padding-bottom: 6px;
            border-bottom: 2px solid #e9ecef;
            margin-bottom: 4px;
        """)
        layout.addWidget(title)
        
        # Filtros
        filter_layout = QHBoxLayout()
        filter_label = QLabel("Filtro:")
        filter_label.setStyleSheet("font-size: 11px; color: #495057;")
        filter_layout.addWidget(filter_label)
        self.filter_combo = QComboBox()
        self.filter_combo.addItems(["Todos", "Pendientes", "Aceptados", "Rechazados"])
        self.filter_combo.currentTextChanged.connect(self._filter_frames)
        self.filter_combo.setMaximumHeight(32)
        self.filter_combo.setStyleSheet("font-size: 11px; padding: 6px;")
        filter_layout.addWidget(self.filter_combo)
        layout.addLayout(filter_layout)
        
        # Búsqueda
        search_layout = QHBoxLayout()
        search_label = QLabel("Buscar:")
        search_label.setStyleSheet("font-size: 11px; color: #495057;")
        search_layout.addWidget(search_label)
        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText("Buscar... (Ctrl+F)")
        self.search_edit.textChanged.connect(self._on_search_text_changed)
        self.search_edit.setMaximumHeight(32)
        self.search_edit.setStyleSheet("font-size: 11px; padding: 6px;")
        search_layout.addWidget(self.search_edit)
        layout.addLayout(search_layout)
        
        # Ordenar
        sort_layout = QHBoxLayout()
        sort_label = QLabel("Ordenar:")
        sort_label.setStyleSheet("font-size: 11px; color: #495057;")
        sort_layout.addWidget(sort_label)
        self.sort_combo = QComboBox()
        self.sort_combo.addItems([
            "Fecha (reciente)",
            "Fecha (antiguo)",
            "Nombre (A-Z)",
            "Nombre (Z-A)",
            "Estado"
        ])
        self.sort_combo.setCurrentText("Fecha (reciente)")
        self.sort_combo.currentTextChanged.connect(self._on_sort_changed)
        self.sort_combo.setMaximumHeight(32)
        self.sort_combo.setStyleSheet("font-size: 11px; padding: 6px;")
        sort_layout.addWidget(self.sort_combo)
        layout.addLayout(sort_layout)
        
        # Lista de frames con altura limitada
        self.frames_list = QListWidget()
        self.frames_list.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        self.frames_list.itemClicked.connect(self.on_frame_selected)
        self.frames_list.setStyleSheet("font-size: 11px;")
        layout.addWidget(self.frames_list)
        
        # Botones de eliminación con tamaño reducido
        from gui.styles import get_button_style
        
        delete_layout = QHBoxLayout()
        
        delete_selected_btn = QPushButton("🗑️ Eliminar Seleccionados")
        delete_selected_btn.clicked.connect(self.delete_selected_frames)
        delete_selected_btn.setStyleSheet(get_button_style('danger', 'small'))
        delete_selected_btn.setMaximumHeight(32)
        delete_layout.addWidget(delete_selected_btn)
        
        delete_all_btn = QPushButton("🗑️ Eliminar Todos")
        delete_all_btn.clicked.connect(self.delete_all_frames)
        delete_all_btn.setStyleSheet(get_button_style('danger', 'small'))
        delete_all_btn.setMaximumHeight(32)
        delete_layout.addWidget(delete_all_btn)
        
        layout.addLayout(delete_layout)
        
        # Botón para recargar frames
        reload_btn = QPushButton("🔄 Recargar")
        reload_btn.clicked.connect(self.load_frames_from_revision)
        reload_btn.setStyleSheet(get_button_style('outline', 'small'))
        reload_btn.setMaximumHeight(32)
        layout.addWidget(reload_btn)
        
        # Estadísticas con fuente más pequeña
        self.stats_label = QLabel("Total: 0 | Pendientes: 0")
        self.stats_label.setStyleSheet("font-size: 10px; color: #6c757d; padding: 4px;")
        layout.addWidget(self.stats_label)
        
        panel.setLayout(layout)
        scroll_area.setWidget(panel)
        
        # Crear widget contenedor para el scroll area
        container = QWidget()
        container_layout = QVBoxLayout()
        container_layout.setContentsMargins(0, 0, 0, 0)
        container_layout.addWidget(scroll_area)
        container.setLayout(container_layout)
        container.setMinimumWidth(280)
        container.setMaximumWidth(350)
        
        return container
    
    def _switch_view_mode(self, view_mode: bool):
        """Cambia entre modo ver y editar"""
        if view_mode:
            self.viewer.show()
            self.editor.hide()
            self.view_mode_btn.setChecked(True)
            self.edit_mode_btn.setChecked(False)
        else:
            self.viewer.hide()
            self.editor.show()
            self.view_mode_btn.setChecked(False)
            self.edit_mode_btn.setChecked(True)
    
    def setup_tray(self):
        """Configura sistema tray"""
        if not QSystemTrayIcon.isSystemTrayAvailable():
            return
        
        self.tray_icon = QSystemTrayIcon(self)
        self.tray_icon.setIcon(QIcon.fromTheme("application-x-executable"))
        
        tray_menu = QMenu()
        show_action = tray_menu.addAction("Mostrar")
        show_action.triggered.connect(self.show)
        
        quit_action = tray_menu.addAction("Salir")
        quit_action.triggered.connect(QApplication.quit)
        
        self.tray_icon.setContextMenu(tray_menu)
        self.tray_icon.activated.connect(self._tray_activated)
        self.tray_icon.show()
    
    def _tray_activated(self, reason):
        """Maneja activación del tray icon"""
        if reason == QSystemTrayIcon.ActivationReason.DoubleClick:
            self.show()
            self.raise_()
            self.activateWindow()
    
    # Funciones de selección local eliminadas - ahora solo se usa Google Sheets
    def select_video_from_drive(self):
        """Selecciona video desde Google Drive"""
        # Obtener DriveManager desde el parent (MainWindow)
        parent = self.parent()
        while parent and not hasattr(parent, 'trainer_manager'):
            parent = parent.parent()
        
        if not parent or not parent.trainer_manager or not parent.trainer_manager.drive_manager:
            QMessageBox.warning(
                self,
                "Google Drive no configurado",
                "Google Drive no está configurado. Por favor configúralo primero desde la pestaña 'Modelos'."
            )
            return
        
        drive_manager = parent.trainer_manager.drive_manager
        if not drive_manager.authenticated:
            QMessageBox.warning(
                self,
                "Google Drive no autenticado",
                "Google Drive no está autenticado. Por favor configúralo primero."
            )
            return
        
        # Listar videos disponibles
        videos = drive_manager.list_videos()
        if not videos:
            QMessageBox.information(
                self,
                "Sin videos",
                "No hay videos disponibles en Drive."
            )
            return
        
        # Diálogo para seleccionar video
        dialog = QDialog(self)
        dialog.setWindowTitle("Seleccionar Video desde Drive")
        dialog.setMinimumWidth(500)
        
        layout = QVBoxLayout()
        
        list_widget = QListWidget()
        for video in videos:
            status_icon = "✅" if video['status'] == 'procesado' else "⏳"
            size_mb = video['size'] / (1024*1024)
            item_text = f"{status_icon} {video['name']} ({size_mb:.2f} MB)"
            list_widget.addItem(item_text)
            # Guardar ID y nombre en datos del item
            list_widget.item(list_widget.count() - 1).setData(Qt.ItemDataRole.UserRole, video['id'])
            list_widget.item(list_widget.count() - 1).setData(Qt.ItemDataRole.UserRole + 1, video['name'])
        
        layout.addWidget(list_widget)
        
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        
        dialog.setLayout(layout)
        
        if dialog.exec():
            selected = list_widget.currentRow()
            if selected >= 0:
                file_id = list_widget.item(selected).data(Qt.ItemDataRole.UserRole)
                video_name = list_widget.item(selected).data(Qt.ItemDataRole.UserRole + 1)
                
                # Descargar video temporalmente
                import tempfile
                temp_dir = tempfile.mkdtemp()
                temp_video_path = Path(temp_dir) / video_name
                
                # Crear diálogo de progreso personalizado
                progress_dialog = QDialog(self)
                progress_dialog.setWindowTitle("Descargando Video")
                progress_dialog.setMinimumWidth(400)
                progress_dialog.setModal(True)
                
                layout = QVBoxLayout()
                
                # Título
                title_label = QLabel(f"Descargando: {video_name}")
                title_label.setStyleSheet("font-weight: 600; font-size: 12px; padding: 8px;")
                layout.addWidget(title_label)
                
                # Barra de progreso
                progress_bar = QProgressBar()
                progress_bar.setRange(0, 100)
                progress_bar.setValue(0)
                progress_bar.setTextVisible(True)
                layout.addWidget(progress_bar)
                
                # Información de progreso
                info_label = QLabel("Iniciando descarga...")
                info_label.setStyleSheet("color: #666; font-size: 10px; padding: 4px;")
                layout.addWidget(info_label)
                
                # Tiempo estimado
                time_label = QLabel("Tiempo estimado: calculando...")
                time_label.setStyleSheet("color: #666; font-size: 10px; padding: 4px;")
                layout.addWidget(time_label)
                
                # Botón cancelar
                cancel_btn = QPushButton("Cancelar")
                cancel_btn.clicked.connect(progress_dialog.reject)
                layout.addWidget(cancel_btn)
                
                progress_dialog.setLayout(layout)
                
                # Hilo para descarga con progreso
                class DownloadThread(QThread):
                    progress_updated = pyqtSignal(int, str, str)  # porcentaje, info, tiempo
                    finished = pyqtSignal(bool, str)  # éxito, mensaje
                    
                    def __init__(self, drive_manager, file_id, output_path, video_name):
                        super().__init__()
                        self.drive_manager = drive_manager
                        self.file_id = file_id
                        self.output_path = output_path
                        self.video_name = video_name
                        self.cancelled = False
                        self.start_time = None
                        import time
                        self.time_module = time
                    
                    def run(self):
                        try:
                            from googleapiclient.http import MediaIoBaseDownload
                            import io
                            
                            self.start_time = self.time_module.time()
                            
                            request = self.drive_manager.service.files().get_media(fileId=self.file_id)
                            
                            output_path = Path(self.output_path)
                            output_path.parent.mkdir(parents=True, exist_ok=True)
                            
                            fh = io.FileIO(str(output_path), 'wb')
                            downloader = MediaIoBaseDownload(fh, request)
                            done = False
                            
                            while done is False and not self.cancelled:
                                status, done = downloader.next_chunk()
                                if status:
                                    progress = int(status.progress() * 100)
                                    
                                    # Calcular tiempo estimado
                                    elapsed = self.time_module.time() - self.start_time
                                    if progress > 0 and elapsed > 0:
                                        total_estimated = elapsed / (progress / 100.0)
                                        remaining = total_estimated - elapsed
                                        
                                        if remaining > 60:
                                            time_str = f"{int(remaining // 60)}m {int(remaining % 60)}s"
                                        else:
                                            time_str = f"{int(remaining)}s"
                                        
                                        speed = progress / elapsed if elapsed > 0 else 0
                                        info = f"{progress}% - {speed:.1f}%/s"
                                    else:
                                        time_str = "calculando..."
                                        info = f"{progress}%"
                                    
                                    self.progress_updated.emit(progress, info, time_str)
                            
                            fh.close()
                            
                            if self.cancelled:
                                # Eliminar archivo parcial si se canceló
                                if output_path.exists():
                                    output_path.unlink()
                                self.finished.emit(False, "Descarga cancelada")
                            else:
                                self.finished.emit(True, "Descarga completada")
                                
                        except Exception as e:
                            logger.error(f"Error en descarga: {e}", exc_info=True)
                            self.finished.emit(False, f"Error: {str(e)}")
                    
                    def cancel(self):
                        self.cancelled = True
                
                # Crear y conectar hilo
                download_thread = DownloadThread(drive_manager, file_id, str(temp_video_path), video_name)
                
                def update_progress(percent, info, time_str):
                    progress_bar.setValue(percent)
                    info_label.setText(info)
                    time_label.setText(f"Tiempo restante: {time_str}")
                    QApplication.processEvents()
                
                def on_finished(success, message):
                    progress_dialog.accept()  # Cerrar diálogo automáticamente
                    
                    if success:
                        self.current_video_path = str(temp_video_path)
                        self.video_path_label.setText(video_name)
                        QMessageBox.information(
                            self,
                            "Éxito",
                            f"Video descargado y listo para procesar:\n{video_name}"
                        )
                    else:
                        QMessageBox.warning(
                            self,
                            "Error",
                            f"Error al descargar el video:\n{message}"
                        )
                
                download_thread.progress_updated.connect(update_progress)
                download_thread.finished.connect(on_finished)
                
                # Conectar cancelar
                def on_cancel():
                    download_thread.cancel()
                    download_thread.wait(2000)  # Esperar máximo 2 segundos
                
                cancel_btn.clicked.connect(on_cancel)
                
                # Iniciar descarga y mostrar diálogo
                download_thread.start()
                progress_dialog.exec()
    
    def select_video_from_youtube(self):
        """Selecciona video desde Google Sheets"""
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
                    municipio = selected_video.get('municipio', 'N/A')
                    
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
                        
                        # Obtener información del video
                        video_info = YouTubeStreamer.get_video_info(youtube_url)
                        if video_info:
                            video_title = video_info.get('title', nombre)
                            duration_min = video_info.get('duration', 0) / 60
                            
                            # Establecer URL como video actual
                            self.current_video_path = youtube_url
                            
                            # Guardar información del video desde Google Sheets
                            # El spreadsheet_id viene en selected_video o usamos el default del diálogo
                            spreadsheet_id = selected_video.get('spreadsheet_id')
                            if not spreadsheet_id:
                                spreadsheet_id = SheetsVideoDialog.DEFAULT_SPREADSHEET_ID
                            
                            self.current_video_sheet_info = {
                                'row': selected_video.get('row'),
                                'tipo': selected_video.get('tipo', 'TIPICO'),
                                'spreadsheet_id': spreadsheet_id,
                                'nombre': nombre,
                                'municipio': municipio
                            }
                            
                            # Actualizar estado en la hoja a "EN CURSO" inmediatamente
                            try:
                                from core.sheets_reader import SheetsReader
                                
                                # Obtener credenciales
                                credentials_file = config.get("google_drive.credentials_file") or config.get("drive.credentials_file", "credentials.json")
                                auth_type = config.get("google_drive.auth_type") or config.get("drive.auth_type", "oauth")
                                token_file = config.get("google_drive.token_file") or config.get("drive.token_file", "token.json")
                                
                                sheets_reader = SheetsReader(
                                    credentials_file=credentials_file,
                                    auth_type=auth_type,
                                    token_file=token_file
                                )
                                
                                if sheets_reader.authenticated:
                                    user_name = config.get_current_user_name()
                                    success = sheets_reader.update_video_status(
                                        self.current_video_sheet_info['spreadsheet_id'],
                                        self.current_video_sheet_info['row'],
                                        "EN CURSO",
                                        user_name,
                                        self.current_video_sheet_info['tipo']
                                    )
                                    
                                    if success:
                                        logger.info(f"✅ Estado actualizado a 'EN CURSO' en Google Sheets: Fila {self.current_video_sheet_info['row']}")
                                        # Refrescar tabla de Drive si está disponible
                                        try:
                                            parent = self.parent()
                                            while parent and not hasattr(parent, 'drive_tab'):
                                                parent = parent.parent()
                                            
                                            if parent and hasattr(parent, 'drive_tab'):
                                                parent.drive_tab.refresh_videos()
                                                logger.info("✅ Tabla de videos en Drive actualizada")
                                        except Exception as e:
                                            logger.warning(f"No se pudo refrescar Drive: {e}")
                                    else:
                                        logger.warning("⚠️ No se pudo actualizar estado a 'EN CURSO' en Google Sheets")
                            except Exception as e:
                                logger.error(f"Error al actualizar estado a 'EN CURSO': {e}", exc_info=True)
                                # No bloquear la selección del video si falla la actualización
                            
                            # Actualizar etiqueta con nombre y municipio
                            self.video_path_label.setText(f"📹 {nombre}\n📍 {municipio}")
                            self.video_path_label.setStyleSheet("""
                                border: 2px solid #4CAF50; 
                                padding: 12px; 
                                min-height: 80px;
                                background-color: #f0f9ff;
                                color: #212529;
                                font-weight: 500;
                            """)
                            
                            # Mostrar información adicional
                            self.video_info_label.setText(
                                f"🔗 URL: {youtube_url[:60]}...\n"
                                f"⏱️ Duración: {duration_min:.1f} minutos\n"
                                f"📊 Fila: {selected_video.get('row', 'N/A')}\n"
                                f"🔄 Estado: EN CURSO"
                            )
                            self.video_info_label.show()
                            
                            logger.info(f"Video seleccionado desde Google Sheets: {nombre} ({municipio}) - Estado actualizado a EN CURSO")
                        else:
                            QMessageBox.warning(
                                self,
                                "Error",
                                "No se pudo obtener información del video de YouTube."
                            )
                    except Exception as e:
                        logger.error(f"Error al validar video: {e}", exc_info=True)
                        QMessageBox.critical(
                            self,
                            "Error",
                            f"Error al validar el video:\n{str(e)}"
                        )
        except ImportError as e:
            QMessageBox.warning(
                self,
                "No disponible",
                f"El diálogo de Google Sheets no está disponible:\n{str(e)}"
            )
        except Exception as e:
            logger.error(f"Error al seleccionar video desde Sheets: {e}", exc_info=True)
            QMessageBox.critical(
                self,
                "Error",
                f"Error al abrir el diálogo de Google Sheets:\n{str(e)}"
            )
    
    def browse_model(self):
        """Busca modelo manualmente desde cualquier ubicación"""
        # Empezar en carpeta models si existe
        models_folder = Path("models")
        start_dir = str(models_folder.absolute()) if models_folder.exists() else ""
        
        model_path, _ = QFileDialog.getOpenFileName(
            self,
            "Seleccionar Modelo YOLO",
            start_dir,
            "Modelos YOLO (*.pt);;Todos los archivos (*.*)"
        )
        
        if model_path:
            self.current_model_path = model_path
            self._update_model_list()
            # Seleccionar en combo
            index = self.model_combo.findData(model_path)
            if index >= 0:
                self.model_combo.setCurrentIndex(index)
            else:
                # Añadir a la lista si no está
                name = Path(model_path).name
                self.model_combo.addItem(f"📁 {name}", model_path)
                self.model_combo.setCurrentIndex(self.model_combo.count() - 1)
            self.on_model_selected()
    
    def on_model_selected(self):
        """Maneja cambio de selección de modelo"""
        model_path = self.model_combo.currentData()
        if model_path:
            self.current_model_path = model_path
            # Actualizar label con ruta
            path_obj = Path(model_path)
            if path_obj.exists():
                try:
                    rel_path = path_obj.relative_to(Path.cwd())
                    self.model_path_label.setText(f"Ruta: {rel_path}")
                except:
                    self.model_path_label.setText(f"Ruta: {path_obj}")
            else:
                self.model_path_label.setText(f"Ruta: {path_obj} (No existe)")
        else:
            self.model_path_label.setText("Ruta: No seleccionado")
    
    def _update_model_list(self):
        """Actualiza lista de modelos en combo"""
        self.model_combo.clear()
        
        # Forzar escaneo de la carpeta models primero
        models_dir = Path("models")
        models_from_folder = []
        if models_dir.exists():
            # Escanear directamente la carpeta models
            for model_file in models_dir.glob("*.pt"):
                model_info = self.model_manager.analyze_model(model_file)
                if model_info:
                    models_from_folder.append(model_info)
        
        # También escanear otros directorios
        other_models = self.model_manager.get_allowed_models()
        
        # Combinar modelos, evitando duplicados
        all_models = {}
        for model in models_from_folder:
            abs_path = str(Path(model['path']).absolute())
            all_models[abs_path] = model
        
        for model in other_models:
            abs_path = str(Path(model['path']).absolute())
            if abs_path not in all_models:
                all_models[abs_path] = model
        
        allowed_models = list(all_models.values())
        
        # Si no hay modelos, intentar cargar modelo por defecto
        if not allowed_models:
            default_model = self.config.get("model_management.default_model", "models/modelo_base.pt")
            default_path = Path(default_model)
            if default_path.exists():
                model_info = self.model_manager.analyze_model(default_path)
                if model_info:
                    allowed_models = [model_info]
        
        # Ordenar modelos: base primero, luego por fecha
        def sort_key(model):
            path = Path(model['path'])
            name = path.name.lower()
            # Base primero
            if 'base' in name:
                return (0, model.get('modified_date', ''))
            # Luego por fecha
            return (1, model.get('modified_date', ''))
        
        allowed_models.sort(key=sort_key, reverse=True)
        
        # Añadir modelos a la lista con nombres mejorados
        model_counter = 1  # Contador para modelos no-base (empieza en 1)
        for model in allowed_models:
            model_path = Path(model['path'])
            name = model_path.name
            name_lower = name.lower()
            
            # Identificar si es base
            if 'base' in name_lower or model_path.name == 'modelo_base.pt':
                display_name = f"🎯 {name} (Base)"
            elif model['is_favorite']:
                display_name = f"⭐ {name} (#{model_counter})"
                model_counter += 1
            else:
                # Numerar modelos consecutivos (empezando desde 1, saltando base)
                display_name = f"{name} (#{model_counter})"
                model_counter += 1
            
            # Mostrar ruta relativa si es posible
            try:
                rel_path = model_path.relative_to(Path.cwd())
                if len(str(rel_path)) < 50 and 'models' not in str(rel_path.parent):
                    display_name = f"{display_name} ({rel_path.parent})"
            except:
                pass
            
            self.model_combo.addItem(display_name, model['path'])
        
        # Seleccionar modelo por defecto si existe
        default_model = self.config.get("model_management.default_model", "models/modelo_base.pt")
        default_path = Path(default_model)
        if default_path.exists():
            index = self.model_combo.findData(str(default_path.absolute()))
            if index >= 0:
                self.model_combo.setCurrentIndex(index)
                self.current_model_path = str(default_path.absolute())
            else:
                # Si no está en la lista, añadirlo al inicio
                self.model_combo.insertItem(0, f"🎯 {default_path.name} (Base - Por defecto)", str(default_path.absolute()))
                self.model_combo.setCurrentIndex(0)
                self.current_model_path = str(default_path.absolute())
        elif self.current_model_path:
            # Si hay modelo actual, seleccionarlo
            index = self.model_combo.findData(self.current_model_path)
            if index >= 0:
                self.model_combo.setCurrentIndex(index)
    
    def _update_user_list(self):
        """Actualiza la lista de usuarios en el combo"""
        # Verificar si el widget user_combo existe (solo existe en MainWindow, no en LabelingUI)
        if not hasattr(self, 'user_combo'):
            return
        
        self.user_combo.clear()
        
        try:
            import json
            from utils.config_manager import get_base_path
            
            project_root = get_base_path()
            config_file = project_root / "collaborative_config.json"
            
            # Si no existe, buscar en la raíz (compatibilidad)
            if not config_file.exists():
                root_config = project_root.parent / "collaborative_config.json"
                if root_config.exists():
                    config_file = root_config
            
            if config_file.exists():
                with open(config_file, 'r', encoding='utf-8') as f:
                    config_data = json.load(f)
                
                team_members = config_data.get('team_members', {})
                current_user_id = config_data.get('current_user', 'persona1')
                
                # Mapeo de nombres por defecto
                default_names = {
                    'persona1': 'Diego',
                    'persona2': 'Ashley',
                    'persona3': 'David'
                }
                
                # Agregar usuarios al combo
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
                
                # Seleccionar usuario actual
                index = self.user_combo.findData(current_user_id)
                if index >= 0:
                    self.user_combo.setCurrentIndex(index)
                else:
                    # Si no se encuentra, seleccionar el primero
                    if self.user_combo.count() > 0:
                        self.user_combo.setCurrentIndex(0)
            else:
                # Si no existe el archivo, agregar usuarios por defecto
                self.user_combo.addItem("Diego", "persona1")
                self.user_combo.addItem("Ashley", "persona2")
                self.user_combo.addItem("David", "persona3")
                self.user_combo.setCurrentIndex(0)
        except Exception as e:
            logger.error(f"Error al cargar lista de usuarios: {e}")
            # Fallback a usuarios por defecto solo si el widget existe
            if hasattr(self, 'user_combo'):
                self.user_combo.addItem("Diego", "persona1")
                self.user_combo.addItem("Ashley", "persona2")
                self.user_combo.addItem("David", "persona3")
                self.user_combo.setCurrentIndex(0)
    
    def on_user_changed(self):
        """Maneja cambio de selección de usuario"""
        # Verificar si el widget user_combo existe (solo existe en MainWindow, no en LabelingUI)
        if not hasattr(self, 'user_combo'):
            return
        
        try:
            selected_user_id = self.user_combo.currentData()
            if not selected_user_id:
                return
            
            import json
            from utils.config_manager import get_base_path
            
            project_root = get_base_path()
            config_file = project_root / "collaborative_config.json"
            
            # Si no existe, buscar en la raíz (compatibilidad)
            if not config_file.exists():
                root_config = project_root.parent / "collaborative_config.json"
                if root_config.exists():
                    config_file = root_config
            
            if config_file.exists():
                with open(config_file, 'r', encoding='utf-8') as f:
                    config_data = json.load(f)
                
                # Actualizar usuario actual
                config_data['current_user'] = selected_user_id
                
                # Guardar configuración
                with open(config_file, 'w', encoding='utf-8') as f:
                    json.dump(config_data, f, indent=2, ensure_ascii=False)
                
                logger.info(f"Usuario cambiado a: {selected_user_id}")
                
                user_name = self.user_combo.currentText() if hasattr(self, 'user_combo') else selected_user_id
                QMessageBox.information(
                    self,
                    "Usuario Actualizado",
                    f"Usuario cambiado exitosamente.\n\n"
                    f"Trabajador actual: {user_name}\n\n"
                    f"Los próximos trabajos se asociarán a este usuario."
                )
            else:
                logger.warning("No se encontró archivo de configuración para guardar el cambio de usuario")
        except Exception as e:
            logger.error(f"Error al cambiar usuario: {e}", exc_info=True)
            QMessageBox.warning(
                self,
                "Error",
                f"No se pudo cambiar el usuario:\n{str(e)}"
            )
    
    def add_new_worker(self):
        """Abre diálogo para agregar nuevo trabajador"""
        try:
            from gui.add_worker_dialog import AddWorkerDialog
            
            dialog = AddWorkerDialog(self)
            if dialog.exec():
                # Recargar lista de usuarios
                self._update_user_list()
                
                # Seleccionar el nuevo trabajador si se agregó
                new_worker_id = dialog.get_new_worker_id()
                if new_worker_id:
                    index = self.user_combo.findData(new_worker_id)
                    if index >= 0:
                        self.user_combo.setCurrentIndex(index)
                        # Cambiar al nuevo usuario automáticamente
                        self.on_user_changed()
        except Exception as e:
            logger.error(f"Error al abrir diálogo de agregar trabajador: {e}", exc_info=True)
            QMessageBox.critical(
                self,
                "Error",
                f"No se pudo abrir el diálogo para agregar trabajador:\n{str(e)}"
            )
    
    def start_mining(self):
        """Inicia extracción de frames"""
        if not self.current_video_path:
            QMessageBox.warning(self, "Advertencia", "Selecciona un video primero")
            return
        
        model_path = self.model_combo.currentData()
        if not model_path:
            QMessageBox.warning(self, "Advertencia", "Selecciona un modelo primero")
            return
        
        # Calcular duración del video y número de frames objetivo
        from utils.video_utils import VideoProcessor
        
        video_processor = VideoProcessor(str(self.current_video_path))
        if not video_processor.open():
            QMessageBox.warning(self, "Error", "No se pudo abrir el video para calcular duración")
            return
        
        duration_seconds = video_processor.duration
        video_processor.close()
        
        # Calcular frames objetivo basado en duración
        # Videos de 30 minutos (1800s) a 1 hora 20 minutos (4800s) → 50 a 200 frames
        min_duration = 1800  # 30 minutos
        max_duration = 4800   # 1 hora 20 minutos
        min_frames = 50
        max_frames = 200
        
        if duration_seconds <= min_duration:
            target_frames = min_frames
        elif duration_seconds >= max_duration:
            target_frames = max_frames
        else:
            # Interpolación lineal
            ratio = (duration_seconds - min_duration) / (max_duration - min_duration)
            target_frames = int(min_frames + ratio * (max_frames - min_frames))
        
        logger.info(f"Video duración: {duration_seconds:.1f}s ({duration_seconds/60:.1f} min), frames objetivo: {target_frames}")
        
        # Usar "Frames por validar" para frames extraídos
        output_dir = self.config.get_path("frames_por_asignar")
        output_dir = output_dir.resolve(strict=False)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Guardando frames en: {output_dir}")
        
        confidence_range = tuple(self.config.get("extraction.confidence_range", [0.25, 0.50]))
        # Auto-labeling desactivado - se hará en auto-asignador
        auto_labeling = False
        
        # Verificar si hay clases de énfasis seleccionadas
        selected_emphasis = [class_name for class_name, check in self.emphasis_checks.items() if check.isChecked()]
        
        # Determinar modo y parámetros
        if selected_emphasis:
            # Modo EMPHASIS: extraer solo frames con las clases seleccionadas
            mode = "EMPHASIS"
            emphasis_classes = selected_emphasis
            logger.info(f"Modo EMPHASIS activado con clases: {emphasis_classes}")
        else:
            # Modo AUTOMATIC: extracción normal
            mode = "AUTOMATIC"
            emphasis_classes = None
            logger.info("Modo AUTOMATIC activado (sin filtro de énfasis)")
        
        # Crear FrameMiner
        self.frame_miner = FrameMiner(
            str(self.current_video_path),
            model_path,
            str(output_dir),
            mode=mode,
            emphasis_classes=emphasis_classes,
            target_frames=target_frames if mode == "AUTOMATIC" else None,
            confidence_range=confidence_range,
            auto_labeling=auto_labeling
        )
        
        # Conectar señales
        self.frame_miner.frame_extracted.connect(self.on_frame_extracted)
        self.frame_miner.progress_updated.connect(self.on_progress_updated)
        self.frame_miner.finished_mining.connect(self.on_mining_finished)
        self.frame_miner.error_occurred.connect(self.on_mining_error)
        self.frame_miner.device_info.connect(self.on_device_info)
        self.frame_miner.estimated_time.connect(self.on_estimated_time)
        
        # Iniciar
        self.frame_miner.start()
        self.start_mining_btn.setEnabled(False)
        self.stop_mining_btn.setEnabled(True)
    
    def stop_mining(self):
        """Detiene la extracción"""
        if self.frame_miner:
            self.frame_miner.stop()
            self.frame_miner.wait()
        
        self.start_mining_btn.setEnabled(True)
        self.stop_mining_btn.setEnabled(False)
    
    def on_frame_extracted(self, frame_path: str, label_path: str, metadata: Dict):
        """Maneja frame extraído (solo para mostrar progreso, no se añade a lista)"""
        # Los frames se añadirán a la lista cuando el auto-asignador los procese
        pass
    
    def on_progress_updated(self, processed: int, total: int, status: str):
        """Actualiza progreso"""
        if total > 0:
            percentage = (processed / total) * 100
            self.progress_bar.setVisible(True)
            self.progress_bar.setMaximum(total)
            self.progress_bar.setValue(processed)
            self.progress_label.setVisible(True)
            self.progress_label.setText(
                f"Procesando: {processed}/{total} frames ({percentage:.1f}%) - {status}"
            )
        else:
            self.progress_bar.setVisible(False)
            self.progress_label.setVisible(False)
    
    def on_mining_finished(self, total_extracted: int, total_processed: int):
        """Maneja finalización de extracción - inicia auto-asignador"""
        self.start_mining_btn.setEnabled(True)
        self.stop_mining_btn.setEnabled(False)
        
        QMessageBox.information(
            self,
            "Extracción Completada",
            f"Se extrajeron {total_extracted} frames.\nIniciando auto-asignación de labels..."
        )
        
        # Actualizar estado en Drive si está configurado
        self._update_video_status_in_drive(total_extracted)
        
        # Iniciar auto-asignador automáticamente
        self.start_auto_assigner()
        
        if hasattr(self, 'tray_icon'):
            self.tray_icon.showMessage(
                "TrafficLab Pro",
                f"Extracción completada: {total_extracted} frames. Auto-asignación iniciada.",
                QSystemTrayIcon.MessageIcon.Information,
                3000
            )
    
    def _update_video_status_in_drive(self, frames_extracted: int):
        """Actualiza el estado del video en Drive y Google Sheets después de extraer frames"""
        if not self.current_video_path:
            return
        
        # Actualizar hoja de Google Sheets si el video viene de ahí
        if self.current_video_sheet_info:
            try:
                from core.sheets_reader import SheetsReader
                from utils.config_manager import get_config_manager
                
                config = get_config_manager()
                # Intentar obtener credenciales de google_drive primero, luego drive
                credentials_file = config.get("google_drive.credentials_file") or config.get("drive.credentials_file", "credentials.json")
                auth_type = config.get("google_drive.auth_type") or config.get("drive.auth_type", "oauth")
                token_file = config.get("google_drive.token_file") or config.get("drive.token_file", "token.json")
                
                sheets_reader = SheetsReader(
                    credentials_file=credentials_file,
                    auth_type=auth_type,
                    token_file=token_file
                )
                
                if sheets_reader.authenticated:
                    user_name = config.get_current_user_name()
                    success = sheets_reader.update_video_status(
                        self.current_video_sheet_info['spreadsheet_id'],
                        self.current_video_sheet_info['row'],
                        "LISTO",
                        user_name,
                        self.current_video_sheet_info['tipo']
                    )
                    
                    if success:
                        logger.info(f"✅ Estado actualizado en Google Sheets: Fila {self.current_video_sheet_info['row']}")
                        # Notificar a la ventana principal para refrescar Drive si está abierto
                        try:
                            parent = self.parent()
                            while parent and not hasattr(parent, 'drive_tab'):
                                parent = parent.parent()
                            
                            if parent and hasattr(parent, 'drive_tab'):
                                # Refrescar videos en Drive
                                parent.drive_tab.refresh_videos()
                                logger.info("✅ Tabla de videos en Drive actualizada")
                        except Exception as e:
                            logger.warning(f"No se pudo refrescar Drive: {e}")
                    else:
                        logger.warning("⚠️ No se pudo actualizar estado en Google Sheets")
            except Exception as e:
                logger.error(f"Error al actualizar hoja de Google Sheets: {e}", exc_info=True)
        
        # Actualizar Drive (método antiguo, mantener por compatibilidad)
        try:
            # Obtener DriveManager desde el parent
            parent = self.parent()
            while parent and not hasattr(parent, 'trainer_manager'):
                parent = parent.parent()
            
            if parent and parent.trainer_manager and parent.trainer_manager.drive_manager:
                drive_manager = parent.trainer_manager.drive_manager
                if drive_manager.authenticated:
                    video_name = Path(self.current_video_path).name if Path(self.current_video_path).exists() else self.current_video_sheet_info.get('nombre', 'Video') if self.current_video_sheet_info else 'Video'
                    
                    # Actualizar estado del video en Drive
                    config = get_config_manager()
                    user_name = config.get_current_user_name()
                    drive_manager.update_video_status(
                        video_name,
                        "listo",
                        user_name,
                        frames_extracted
                    )
        except Exception as e:
            logger.warning(f"Error al actualizar estado en Drive: {e}")
    
    def start_auto_assigner(self):
        """Inicia el auto-asignador en segundo plano"""
        if not self.current_model_path:
            model_path = self.model_combo.currentData()
            if not model_path:
                QMessageBox.warning(self, "Advertencia", "Selecciona un modelo para auto-asignación")
                return
            self.current_model_path = model_path
        
        frames_por_asignar = self.config.get_path("frames_por_asignar")
        frames_por_revision = self.config.get_path("frames_por_revision")
        conf_threshold = self.config.get("extraction.confidence_range", [0.25, 0.50])[0]
        
        # Crear auto-asignador
        self.auto_assigner = AutoAssigner(
            self.current_model_path,
            str(frames_por_asignar),
            str(frames_por_revision),
            conf_threshold=conf_threshold
        )
        
        # Verificar si ya hay un auto-asignador corriendo
        if self.auto_assigner and self.auto_assigner.isRunning():
            QMessageBox.warning(self, "Advertencia", "La auto-asignación ya está en curso")
            return
        
        # Conectar señales
        self.auto_assigner.frame_assigned.connect(self.on_frame_assigned)
        self.auto_assigner.progress_updated.connect(self.on_assigner_progress)
        self.auto_assigner.finished_assigning.connect(self.on_assigner_finished)
        self.auto_assigner.error_occurred.connect(self.on_assigner_error)
        
        # Actualizar UI
        if hasattr(self, 'auto_assign_btn'):
            self.auto_assign_btn.setEnabled(False)
        if hasattr(self, 'stop_auto_assign_btn'):
            self.stop_auto_assign_btn.setEnabled(True)
            self.stop_auto_assign_btn.setVisible(True)
        
        # Iniciar
        self.auto_assigner.start()
        logger.info("Auto-asignador iniciado")
    
    def on_frame_assigned(self, frame_path: str, label_path: str):
        """Maneja frame asignado - añadir a lista"""
        # Recargar lista de frames
        self.load_frames_from_revision()
    
    def on_assigner_progress(self, processed: int, total: int, status: str):
        """Actualiza progreso del auto-asignador"""
        if total > 0:
            percentage = (processed / total) * 100
            self.progress_bar.setVisible(True)
            self.progress_bar.setMaximum(total)
            self.progress_bar.setValue(processed)
            self.progress_label.setVisible(True)
            self.progress_label.setText(
                f"Auto-asignando labels: {processed}/{total} frames ({percentage:.1f}%) - {status}"
            )
        else:
            self.progress_bar.setVisible(False)
            self.progress_label.setVisible(False)
    
    def on_assigner_finished(self, total_assigned: int):
        """Maneja finalización del auto-asignador"""
        # Actualizar UI
        if hasattr(self, 'auto_assign_btn'):
            self.auto_assign_btn.setEnabled(True)
        if hasattr(self, 'stop_auto_assign_btn'):
            self.stop_auto_assign_btn.setEnabled(False)
            self.stop_auto_assign_btn.setVisible(False)
        
        QMessageBox.information(
            self,
            "Auto-Asignación Completada",
            f"Se procesaron {total_assigned} frames.\nYa están disponibles en 'Frames por Revisión'"
        )
        
        # Recargar lista
        self.load_frames_from_revision()
        
        if hasattr(self, 'tray_icon'):
            self.tray_icon.showMessage(
                "TrafficLab Pro",
                f"Auto-asignación completada: {total_assigned} frames",
                QSystemTrayIcon.MessageIcon.Information,
                3000
            )
    
    def on_assigner_error(self, error_msg: str):
        """Maneja error en auto-asignador"""
        # Actualizar UI en caso de error
        if hasattr(self, 'auto_assign_btn'):
            self.auto_assign_btn.setEnabled(True)
        if hasattr(self, 'stop_auto_assign_btn'):
            self.stop_auto_assign_btn.setEnabled(False)
            self.stop_auto_assign_btn.setVisible(False)
        
        QMessageBox.critical(self, "Error", f"Error en auto-asignación:\n{error_msg}")
    
    def stop_auto_assigner(self):
        """Detiene la auto-asignación en curso"""
        if self.auto_assigner and self.auto_assigner.isRunning():
            self.auto_assigner.stop()
            self.auto_assigner.wait(3000)  # Esperar hasta 3 segundos
            logger.info("Auto-asignador detenido")
        
        # Actualizar UI
        if hasattr(self, 'auto_assign_btn'):
            self.auto_assign_btn.setEnabled(True)
        if hasattr(self, 'stop_auto_assign_btn'):
            self.stop_auto_assign_btn.setEnabled(False)
            self.stop_auto_assign_btn.setVisible(False)
    
    def on_mining_error(self, error_msg: str):
        """Maneja error en extracción"""
        QMessageBox.critical(self, "Error", f"Error en extracción:\n{error_msg}")
        self.stop_mining()
    
    def on_device_info(self, device_type: str, device_name: str):
        """Actualiza información del dispositivo"""
        if device_type == "GPU":
            self.device_label.setText(f"🖥️ Dispositivo: {device_name} (GPU)")
            self.device_label.setStyleSheet("""
                font-weight: 500; 
                font-size: 11px; 
                color: #155724; 
                padding: 6px 8px; 
                background-color: #d4edda; 
                border-radius: 4px;
            """)
        else:
            self.device_label.setText("💻 Dispositivo: CPU")
            self.device_label.setStyleSheet("""
                font-weight: 500; 
                font-size: 11px; 
                color: #856404; 
                padding: 6px 8px; 
                background-color: #fff3cd; 
                border-radius: 4px;
            """)
    
    def on_estimated_time(self, time_str: str):
        """Actualiza tiempo estimado"""
        self.estimated_time_label.setText(f"⏱️ Tiempo estimado: {time_str}")
    
    def on_frame_selected(self, item: QListWidgetItem):
        """Maneja selección de frame en lista"""
        frame_data = item.data(Qt.ItemDataRole.UserRole)
        if not frame_data or not isinstance(frame_data, dict):
            return
        
        # Cargar en visor
        self.viewer.load_frame(
            frame_data['frame_path'],
            frame_data['label_path'] if frame_data.get('label_path') else None
        )
        
        # Cargar en editor también
        self.editor.load_frame(
            frame_data['frame_path'],
            frame_data['label_path'] if frame_data.get('label_path') else None
        )
    
    def accept_frame(self):
        """Acepta el frame actual - mueve a datasets_anotaciones/"""
        current_item = self.frames_list.currentItem()
        if not current_item:
            QMessageBox.warning(self, "Advertencia", "Selecciona un frame primero")
            return
        
        frame_data = current_item.data(Qt.ItemDataRole.UserRole)
        if not frame_data or not isinstance(frame_data, dict):
            return
        
        frame_path = Path(frame_data['frame_path'])
        label_path = Path(frame_data['label_path']) if frame_data.get('label_path') else None
        
        try:
            # Capturar decisión para IA (antes de mover el frame)
            if self.ai_data_collector:
                try:
                    # Obtener detecciones del viewer o editor
                    detections = []
                    if hasattr(self, 'viewer') and self.viewer.current_detections:
                        detections = self.viewer.current_detections
                    elif hasattr(self, 'editor') and hasattr(self.editor, 'current_detections'):
                        detections = self.editor.current_detections
                    
                    # Cargar frame para extraer características
                    import cv2
                    frame_image = None
                    if frame_path.exists():
                        frame_image = cv2.imread(str(frame_path))
                    
                    # Metadata del video (si está disponible)
                    video_metadata = None
                    if self.current_video_path:
                        video_metadata = {"video_path": str(self.current_video_path)}
                    
                    # Registrar decisión
                    self.ai_data_collector.record_frame_decision(
                        frame_path=str(frame_path),
                        detections=detections,
                        accepted=True,
                        video_metadata=video_metadata,
                        frame_image=frame_image
                    )
                except Exception as e:
                    logger.warning(f"Error al capturar decisión para IA: {e}")
            
            import shutil
            # Mover a datasets_anotaciones/
            dest_dir = self.config.get_path("frames_aceptados")
            dest_dir.mkdir(parents=True, exist_ok=True)
            
            dest_frame = dest_dir / frame_path.name
            if frame_path.exists():
                shutil.move(str(frame_path), str(dest_frame))
            
            if label_path and label_path.exists():
                dest_label = dest_dir / label_path.name
                shutil.move(str(label_path), str(dest_label))
            
            # Remover de lista actual
            self.frames_list.takeItem(self.frames_list.row(current_item))
            
            # Re-aplicar filtro para actualizar la lista
            self._filter_frames(self.filter_combo.currentText())
            self._update_stats()
            QMessageBox.information(self, "Éxito", f"Frame movido a {dest_dir.name}")
            
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Error al guardar frame:\n{e}")
            logger.error(f"Error al aceptar frame: {e}")
    
    def reject_frame(self):
        """Rechaza el frame actual - mueve a Frames Eliminados/"""
        current_item = self.frames_list.currentItem()
        if not current_item:
            QMessageBox.warning(self, "Advertencia", "Selecciona un frame primero")
            return
        
        reply = QMessageBox.question(
            self,
            "Confirmar",
            "¿Estás seguro de que quieres descartar este frame?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
        )
        
        if reply != QMessageBox.StandardButton.Yes:
            return
        
        frame_data = current_item.data(Qt.ItemDataRole.UserRole)
        if not frame_data or not isinstance(frame_data, dict):
            return
        
        frame_path = Path(frame_data['frame_path'])
        label_path = Path(frame_data['label_path']) if frame_data.get('label_path') else None
        
        try:
            # Capturar decisión para IA (antes de mover el frame)
            if self.ai_data_collector:
                try:
                    # Obtener detecciones del viewer o editor
                    detections = []
                    if hasattr(self, 'viewer') and self.viewer.current_detections:
                        detections = self.viewer.current_detections
                    elif hasattr(self, 'editor') and hasattr(self.editor, 'current_detections'):
                        detections = self.editor.current_detections
                    
                    # Cargar frame para extraer características
                    import cv2
                    frame_image = None
                    if frame_path.exists():
                        frame_image = cv2.imread(str(frame_path))
                    
                    # Metadata del video (si está disponible)
                    video_metadata = None
                    if self.current_video_path:
                        video_metadata = {"video_path": str(self.current_video_path)}
                    
                    # Registrar decisión
                    self.ai_data_collector.record_frame_decision(
                        frame_path=str(frame_path),
                        detections=detections,
                        accepted=False,
                        video_metadata=video_metadata,
                        frame_image=frame_image
                    )
                except Exception as e:
                    logger.warning(f"Error al capturar decisión para IA: {e}")
            
            import shutil
            # Mover a Frames Eliminados/
            dest_dir = self.config.get_path("frames_rechazados")
            dest_dir.mkdir(parents=True, exist_ok=True)
            
            dest_frame = dest_dir / frame_path.name
            if frame_path.exists():
                shutil.move(str(frame_path), str(dest_frame))
            
            if label_path and label_path.exists():
                dest_label = dest_dir / label_path.name
                shutil.move(str(label_path), str(dest_label))
            
            # Remover de lista actual
            self.frames_list.takeItem(self.frames_list.row(current_item))
            
            # Re-aplicar filtro para actualizar la lista
            self._filter_frames(self.filter_combo.currentText())
            self._update_stats()
            
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Error al eliminar frame:\n{e}")
            logger.error(f"Error al rechazar frame: {e}")
    
    def edit_frame(self):
        """Cambia a modo edición"""
        self._switch_view_mode(False)
    
    def on_annotation_changed(self, detections: List[Dict]):
        """Maneja cambios en anotaciones y guarda el label actualizado"""
        import cv2
        from utils.yolo_utils import save_yolo_label
        
        current_item = self.frames_list.currentItem()
        if not current_item:
            return
        
        frame_data = current_item.data(Qt.ItemDataRole.UserRole)
        if not frame_data or not isinstance(frame_data, dict):
            return
        
        try:
            # Guardar el label actualizado
            frame_path = Path(frame_data['frame_path'])
            label_path = Path(frame_data['label_path']) if frame_data.get('label_path') else None
            
            if not label_path:
                # Crear label si no existe
                label_path = frame_path.with_suffix('.txt')
                frame_data['label_path'] = str(label_path)
            
            img = cv2.imread(str(frame_path))
            if img is not None:
                save_yolo_label(detections, label_path, img.shape[1], img.shape[0])
                current_item.setForeground(Qt.GlobalColor.blue)
                self._update_stats()
                logger.info(f"Anotaciones editadas y guardadas para: {frame_path.name}")
            else:
                logger.warning(f"No se pudo cargar la imagen para guardar anotaciones: {frame_path}")
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Error al guardar anotaciones editadas: {e}")
            logger.error(f"Error al guardar anotaciones editadas: {e}")
    
    
    def load_frames_from_revision(self):
        """Carga frames SOLO desde Frames por validar/ (todos son pendientes)"""
        frames_por_validar = self.config.get_path("frames_por_revision")
        
        # Normalizar ruta
        frames_por_validar = frames_por_validar.resolve(strict=False)
        
        # Crear carpeta si no existe
        frames_por_validar.mkdir(parents=True, exist_ok=True)
        
        # Limpiar lista actual
        self.frames_list.clear()
        self.frames_por_revision = []
        self.frame_status_map = {}
        
        logger.info(f"Cargando frames de: {frames_por_validar}")
        logger.info(f"Ruta absoluta: {frames_por_validar.absolute()}")
        logger.info(f"Existe: {frames_por_validar.exists()}")
        logger.info(f"Es directorio: {frames_por_validar.is_dir()}")
        
        # SOLO cargar frames de "Frames por validar" (todos pendientes)
        all_frames = []
        
        # Buscar frames con glob
        jpg_files = list(frames_por_validar.glob("*.jpg"))
        png_files = list(frames_por_validar.glob("*.png"))
        all_frame_files = sorted(jpg_files) + sorted(png_files)
        
        logger.info(f"Encontrados {len(all_frame_files)} frames en {frames_por_validar}")
        
        for frame_file in all_frame_files:
            label_file = frame_file.with_suffix('.txt')
            frame_data = {
                'frame_path': str(frame_file.absolute()),
                'label_path': str(label_file.absolute()) if label_file.exists() else None,
                'status': 'pending'  # Todos son pendientes
            }
            all_frames.append(frame_data)
            self.frame_status_map[str(frame_file.absolute())] = 'pending'
        
        # Guardar en frames_por_revision
        self.frames_por_revision = all_frames
        
        logger.info(f"Total frames cargados: {len(self.frames_por_revision)}")
        
        # Aplicar filtro actual (solo mostrará pendientes si está en "Pendientes" o "Todos")
        self._filter_frames(self.filter_combo.currentText())
        self._update_stats()
    
    def _filter_frames(self, filter_text: str):
        """Filtra frames leyendo directamente de las carpetas físicas"""
        self.frames_list.clear()
        
        # Obtener rutas de carpetas y normalizarlas
        frames_por_validar = self.config.get_path("frames_por_revision").resolve(strict=False)
        frames_validos = self.config.get_path("frames_aceptados").resolve(strict=False)
        frames_eliminados = self.config.get_path("frames_rechazados").resolve(strict=False)
        
        frames_to_show = []
        
        # Leer frames según el filtro seleccionado
        if filter_text == "Todos":
            # Mostrar todos: pendientes + aceptados + rechazados
            # Pendientes
            for frame_file in sorted(frames_por_validar.glob("*.jpg")) + sorted(frames_por_validar.glob("*.png")):
                label_file = frame_file.with_suffix('.txt')
                frames_to_show.append({
                    'frame_path': str(frame_file.absolute()),
                    'label_path': str(label_file.absolute()) if label_file.exists() else None,
                    'status': 'pending'
                })
            # Aceptados
            for frame_file in sorted(frames_validos.glob("*.jpg")) + sorted(frames_validos.glob("*.png")):
                label_file = frame_file.with_suffix('.txt')
                frames_to_show.append({
                    'frame_path': str(frame_file.absolute()),
                    'label_path': str(label_file.absolute()) if label_file.exists() else None,
                    'status': 'accepted'
                })
            # Rechazados
            for frame_file in sorted(frames_eliminados.glob("*.jpg")) + sorted(frames_eliminados.glob("*.png")):
                label_file = frame_file.with_suffix('.txt')
                frames_to_show.append({
                    'frame_path': str(frame_file.absolute()),
                    'label_path': str(label_file.absolute()) if label_file.exists() else None,
                    'status': 'rejected'
                })
        elif filter_text == "Pendientes":
            # SOLO pendientes (Frames por validar)
            for frame_file in sorted(frames_por_validar.glob("*.jpg")) + sorted(frames_por_validar.glob("*.png")):
                label_file = frame_file.with_suffix('.txt')
                frames_to_show.append({
                    'frame_path': str(frame_file.absolute()),
                    'label_path': str(label_file.absolute()) if label_file.exists() else None,
                    'status': 'pending'
                })
        elif filter_text == "Aceptados":
            # SOLO aceptados (datasets_anotaciones)
            for frame_file in sorted(frames_validos.glob("*.jpg")) + sorted(frames_validos.glob("*.png")):
                label_file = frame_file.with_suffix('.txt')
                frames_to_show.append({
                    'frame_path': str(frame_file.absolute()),
                    'label_path': str(label_file.absolute()) if label_file.exists() else None,
                    'status': 'accepted'
                })
        elif filter_text == "Rechazados":
            # SOLO rechazados (Frames Eliminados)
            for frame_file in sorted(frames_eliminados.glob("*.jpg")) + sorted(frames_eliminados.glob("*.png")):
                label_file = frame_file.with_suffix('.txt')
                frames_to_show.append({
                    'frame_path': str(frame_file.absolute()),
                    'label_path': str(label_file.absolute()) if label_file.exists() else None,
                    'status': 'rejected'
                })
        
        # Aplicar ordenamiento si está configurado
        if hasattr(self, 'sort_combo') and frames_to_show:
            sort_option = self.sort_combo.currentText()
            # Aplicar ordenamiento
            frames_to_show.sort(key=lambda f: self._get_sort_key(f, sort_option))
        
        # Añadir frames filtrados a la lista
        for frame_data in frames_to_show:
            frame_path = Path(frame_data['frame_path'])
            status = frame_data.get('status', 'pending')
            
            # Crear item con indicador de estado
            status_icon = {
                'pending': '⏳',
                'accepted': '✅',
                'rejected': '❌'
            }.get(status, '⏳')
            
            item = QListWidgetItem(f"{status_icon} {frame_path.name}")
            
            # Color según estado
            if status == 'accepted':
                item.setForeground(Qt.GlobalColor.green)
            elif status == 'rejected':
                item.setForeground(Qt.GlobalColor.red)
            
            # Guardar datos del frame directamente en el item
            item.setData(Qt.ItemDataRole.UserRole, frame_data)
            self.frames_list.addItem(item)
        
        logger.info(f"Filtro '{filter_text}': Mostrando {len(frames_to_show)} frames")
    
    def _update_stats(self):
        """Actualiza estadísticas basándose en las carpetas físicas"""
        frames_por_validar = self.config.get_path("frames_por_revision")
        frames_validos = self.config.get_path("frames_aceptados")
        frames_eliminados = self.config.get_path("frames_rechazados")
        
        pending = len(list(frames_por_validar.glob("*.jpg")) + list(frames_por_validar.glob("*.png")))
        accepted = len(list(frames_validos.glob("*.jpg")) + list(frames_validos.glob("*.png")))
        rejected = len(list(frames_eliminados.glob("*.jpg")) + list(frames_eliminados.glob("*.png")))
        total = pending + accepted + rejected
        
        self.stats_label.setText(
            f"Total: {total} | Pendientes: {pending} | Aceptados: {accepted} | Rechazados: {rejected}"
        )
    
    def keyPressEvent(self, event: QKeyEvent):
        """Maneja atajos de teclado globales"""
        # Espacio: Siguiente frame
        if event.key() == Qt.Key.Key_Space:
            self.navigate_next_frame()
            return
        
        # Flechas: Navegar entre frames
        if event.key() == Qt.Key.Key_Right:
            self.navigate_next_frame()
            return
        elif event.key() == Qt.Key.Key_Left:
            self.navigate_previous_frame()
            return
        
        # Ctrl+A: Aceptar frame
        if event.modifiers() == Qt.KeyboardModifier.ControlModifier and event.key() == Qt.Key.Key_A:
            self.accept_frame()
            return
        
        # Ctrl+R: Rechazar frame
        if event.modifiers() == Qt.KeyboardModifier.ControlModifier and event.key() == Qt.Key.Key_R:
            self.reject_frame()
            return
        
        # Ctrl+E: Editar frame
        if event.modifiers() == Qt.KeyboardModifier.ControlModifier and event.key() == Qt.Key.Key_E:
            self.edit_frame()
            return
        
        # Ctrl+F: Buscar (enfocar campo de búsqueda)
        if event.modifiers() == Qt.KeyboardModifier.ControlModifier and event.key() == Qt.Key.Key_F:
            self.search_edit.setFocus()
            return
        
        super().keyPressEvent(event)
    
    def navigate_next_frame(self):
        """Navega al siguiente frame en la lista"""
        current_row = self.frames_list.currentRow()
        if current_row < self.frames_list.count() - 1:
            self.frames_list.setCurrentRow(current_row + 1)
            item = self.frames_list.currentItem()
            if item:
                self.on_frame_selected(item)
    
    def navigate_previous_frame(self):
        """Navega al frame anterior en la lista"""
        current_row = self.frames_list.currentRow()
        if current_row > 0:
            self.frames_list.setCurrentRow(current_row - 1)
            item = self.frames_list.currentItem()
            if item:
                self.on_frame_selected(item)
    
    def _on_search_text_changed(self, text: str):
        """Filtra frames según el texto de búsqueda"""
        search_text = text.lower().strip()
        
        if not search_text:
            # Si no hay texto, mostrar todos según el filtro actual
            self._filter_frames(self.filter_combo.currentText())
            return
        
        # Filtrar items visibles
        for i in range(self.frames_list.count()):
            item = self.frames_list.item(i)
            if item:
                frame_data = item.data(Qt.ItemDataRole.UserRole)
                if frame_data and isinstance(frame_data, dict):
                    frame_path = Path(frame_data['frame_path'])
                    frame_name = frame_path.name.lower()
                    item.setHidden(search_text not in frame_name)
    
    def _get_sort_key(self, frame_data: dict, sort_option: str):
        """Obtiene la clave de ordenamiento para un frame"""
        frame_path = Path(frame_data['frame_path'])
        status = frame_data.get('status', 'pending')
        
        if sort_option == "Fecha (reciente)":
            try:
                mtime = frame_path.stat().st_mtime
                return (-mtime, frame_path.name.lower())  # Negativo para orden descendente
            except:
                return (0, frame_path.name.lower())
        elif sort_option == "Fecha (antiguo)":
            try:
                mtime = frame_path.stat().st_mtime
                return (mtime, frame_path.name.lower())
            except:
                return (0, frame_path.name.lower())
        elif sort_option == "Nombre (A-Z)":
            return (frame_path.name.lower(), "")
        elif sort_option == "Nombre (Z-A)":
            return (frame_path.name.lower()[::-1], "")  # Invertir para orden descendente
        elif sort_option == "Estado":
            status_order = {'pending': 0, 'accepted': 1, 'rejected': 2}
            return (status_order.get(status, 3), frame_path.name.lower())
        else:
            return (frame_path.name.lower(), "")
    
    def _on_sort_changed(self, sort_option: str):
        """Maneja cambio en el ordenamiento"""
        self._filter_frames(self.filter_combo.currentText())
    
    def _create_rigorosity_control_removed(self) -> QWidget:
        """Crea el control deslizante de rigurosidad para modo PROBLEMATIC"""
        from PyQt6.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QLabel, QSlider
        from PyQt6.QtCore import Qt
        
        widget = QWidget()
        widget.setStyleSheet("""
            QWidget {
                background-color: #f8f9fa;
                border-radius: 8px;
            }
        """)
        layout = QVBoxLayout()
        layout.setContentsMargins(15, 12, 15, 12)
        layout.setSpacing(10)
        
        # Título con estilo moderno
        title = QLabel("Rigurosidad de Extracción")
        title.setStyleSheet("""
            font-weight: 600; 
            font-size: 12px; 
            color: #2c3e50;
            padding-bottom: 5px;
        """)
        layout.addWidget(title)
        
        # Widget personalizado para el slider visual
        slider_container = QWidget()
        slider_container.setStyleSheet("""
            QWidget {
                background-color: #ffffff;
                border: 1px solid #e0e0e0;
                border-radius: 6px;
                padding: 10px;
            }
        """)
        slider_layout = QVBoxLayout()
        slider_layout.setContentsMargins(8, 8, 8, 8)
        slider_layout.setSpacing(8)
        
        # Labels de extremos con estilo moderno
        labels_layout = QHBoxLayout()
        labels_layout.setContentsMargins(0, 0, 0, 0)
        labels_layout.setSpacing(0)
        
        flex_label = QLabel("Flex")
        flex_label.setStyleSheet("""
            font-size: 10px; 
            color: #7f8c8d;
            font-weight: 500;
        """)
        labels_layout.addWidget(flex_label)
        labels_layout.addStretch()
        
        rigor_label = QLabel("Riguroso")
        rigor_label.setStyleSheet("""
            font-size: 10px; 
            color: #7f8c8d;
            font-weight: 500;
        """)
        labels_layout.addWidget(rigor_label)
        slider_layout.addLayout(labels_layout)
        
        # Slider con 5 posiciones (0-4) - diseño moderno y neutro
        self.rigorosity_slider = QSlider(Qt.Orientation.Horizontal)
        self.rigorosity_slider.setMinimum(0)
        self.rigorosity_slider.setMaximum(4)
        self.rigorosity_slider.setValue(2)  # Valor por defecto: medio
        self.rigorosity_slider.setTickPosition(QSlider.TickPosition.TicksBelow)
        self.rigorosity_slider.setTickInterval(1)
        self.rigorosity_slider.setStyleSheet("""
            QSlider::groove:horizontal {
                border: none;
                height: 3px;
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:0 #95a5a6, stop:0.5 #7f8c8d, stop:1 #5d6d7e);
                border-radius: 2px;
                margin: 0px;
            }
            QSlider::handle:horizontal {
                background: #ffffff;
                border: 2px solid #34495e;
                width: 18px;
                height: 18px;
                margin: -8px 0;
                border-radius: 9px;
            }
            QSlider::handle:horizontal:hover {
                background: #ecf0f1;
                border: 2px solid #2c3e50;
                width: 20px;
                height: 20px;
                border-radius: 10px;
            }
            QSlider::handle:horizontal:pressed {
                background: #d5dbdb;
                border: 2px solid #1a252f;
            }
            QSlider::sub-page:horizontal {
                background: #95a5a6;
                border-radius: 2px;
            }
            QSlider::add-page:horizontal {
                background: #5d6d7e;
                border-radius: 2px;
            }
            QSlider::tick:horizontal {
                background: #bdc3c7;
                width: 2px;
                height: 8px;
                margin-top: 3px;
                border-radius: 1px;
            }
        """)
        slider_layout.addWidget(self.rigorosity_slider)
        
        # Label de valor actual con estilo moderno
        self.rigorosity_label = QLabel("Nivel: Medio (3/5)")
        self.rigorosity_label.setStyleSheet("""
            font-size: 11px; 
            color: #34495e; 
            font-weight: 500;
            padding-top: 3px;
        """)
        self.rigorosity_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        slider_layout.addWidget(self.rigorosity_label)
        
        # Conectar señal de cambio
        self.rigorosity_slider.valueChanged.connect(self._on_rigorosity_changed)
        
        slider_container.setLayout(slider_layout)
        layout.addWidget(slider_container)
        
        widget.setLayout(layout)
        return widget
    
    def _on_rigorosity_changed(self, value: int):
        """Actualiza el label cuando cambia la rigurosidad"""
        levels = ["Muy Flexible", "Flexible", "Medio", "Riguroso", "Muy Riguroso"]
        self.rigorosity_label.setText(f"Nivel: {levels[value]} ({value + 1}/5)")
    
    
    def _apply_sorting(self, sort_option: str):
        """Aplica ordenamiento a la lista de frames"""
        # Re-aplicar filtro para reordenar
        current_filter = self.filter_combo.currentText()
        self._filter_frames(current_filter)
    
    def delete_selected_frames(self):
        """Elimina los frames seleccionados"""
        selected_items = self.frames_list.selectedItems()
        
        if not selected_items:
            QMessageBox.warning(self, "Advertencia", "Selecciona al menos un frame para eliminar")
            return
        
        # Confirmar eliminación
        reply = QMessageBox.question(
            self,
            "Confirmar Eliminación",
            f"¿Estás seguro de que quieres eliminar {len(selected_items)} frame(s)?\n\n"
            "Esta acción no se puede deshacer.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
        )
        
        if reply != QMessageBox.StandardButton.Yes:
            return
        
        deleted_count = 0
        errors = []
        
        for item in selected_items:
            frame_data = item.data(Qt.ItemDataRole.UserRole)
            if not frame_data or not isinstance(frame_data, dict):
                continue
            
            frame_path = Path(frame_data['frame_path'])
            label_path = Path(frame_data['label_path']) if frame_data.get('label_path') else None
            
            try:
                # Eliminar frame
                if frame_path.exists():
                    frame_path.unlink()
                    logger.info(f"Frame eliminado: {frame_path}")
                
                # Eliminar label si existe
                if label_path and label_path.exists():
                    label_path.unlink()
                    logger.info(f"Label eliminado: {label_path}")
                
                deleted_count += 1
                
            except Exception as e:
                error_msg = f"Error al eliminar {frame_path.name}: {str(e)}"
                errors.append(error_msg)
                logger.error(error_msg)
        
        # Remover items de la lista
        for item in selected_items:
            row = self.frames_list.row(item)
            self.frames_list.takeItem(row)
        
        # Actualizar estadísticas
        self._update_stats()
        
        # Mostrar resultado
        if errors:
            QMessageBox.warning(
                self,
                "Eliminación Parcial",
                f"Se eliminaron {deleted_count} frame(s).\n\n"
                f"Errores ({len(errors)}):\n" + "\n".join(errors[:5])
            )
        else:
            QMessageBox.information(
                self,
                "Éxito",
                f"Se eliminaron {deleted_count} frame(s) exitosamente"
            )
        
        # Recargar lista para reflejar cambios
        self._filter_frames(self.filter_combo.currentText())
    
    def delete_all_frames(self):
        """Elimina todos los frames visibles según el filtro actual"""
        total_items = self.frames_list.count()
        
        if total_items == 0:
            QMessageBox.information(self, "Info", "No hay frames para eliminar")
            return
        
        # Confirmar eliminación
        reply = QMessageBox.question(
            self,
            "Confirmar Eliminación",
            f"¿Estás seguro de que quieres eliminar TODOS los frames visibles ({total_items})?\n\n"
            "Esta acción no se puede deshacer.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
        )
        
        if reply != QMessageBox.StandardButton.Yes:
            return
        
        deleted_count = 0
        errors = []
        
        # Obtener todos los items
        all_items = []
        for i in range(self.frames_list.count()):
            all_items.append(self.frames_list.item(i))
        
        for item in all_items:
            frame_data = item.data(Qt.ItemDataRole.UserRole)
            if not frame_data or not isinstance(frame_data, dict):
                continue
            
            frame_path = Path(frame_data['frame_path'])
            label_path = Path(frame_data['label_path']) if frame_data.get('label_path') else None
            
            try:
                # Eliminar frame
                if frame_path.exists():
                    frame_path.unlink()
                    logger.info(f"Frame eliminado: {frame_path}")
                
                # Eliminar label si existe
                if label_path and label_path.exists():
                    label_path.unlink()
                    logger.info(f"Label eliminado: {label_path}")
                
                deleted_count += 1
                
            except Exception as e:
                error_msg = f"Error al eliminar {frame_path.name}: {str(e)}"
                errors.append(error_msg)
                logger.error(error_msg)
        
        # Limpiar lista
        self.frames_list.clear()
        
        # Actualizar estadísticas
        self._update_stats()
        
        # Mostrar resultado
        if errors:
            QMessageBox.warning(
                self,
                "Eliminación Parcial",
                f"Se eliminaron {deleted_count} frame(s).\n\n"
                f"Errores ({len(errors)}):\n" + "\n".join(errors[:5])
            )
        else:
            QMessageBox.information(
                self,
                "Éxito",
                f"Se eliminaron {deleted_count} frame(s) exitosamente"
            )
        
        # Recargar lista para reflejar cambios
        self._filter_frames(self.filter_combo.currentText())


