"""
Interfaz de Gestión de Google Drive
- Gestión de videos
- Gestión de datasets
- Gestión de modelos
"""

import logging
from pathlib import Path
from typing import Optional, List, Dict
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QTabWidget, QTableWidget,
    QTableWidgetItem, QPushButton, QLabel, QFileDialog, QMessageBox,
    QProgressBar, QComboBox, QHeaderView, QAbstractItemView
)
from PyQt6.QtCore import Qt, pyqtSignal, QThread
from PyQt6.QtGui import QColor

from core.cloud_sync import DriveManager
from core.sheets_reader import SheetsReader
from gui.styles import get_button_style
from utils.config_manager import get_config_manager

logger = logging.getLogger(__name__)


class DriveOperationThread(QThread):
    """Hilo para operaciones de Drive en segundo plano"""
    progress = pyqtSignal(int, str)  # (porcentaje, mensaje)
    finished = pyqtSignal(bool, str)  # (éxito, mensaje)
    
    def __init__(self, operation_type: str, drive_manager: DriveManager, **kwargs):
        super().__init__()
        self.operation_type = operation_type
        self.drive_manager = drive_manager
        self.kwargs = kwargs
    
    def run(self):
        """Ejecuta la operación"""
        try:
            if self.operation_type == "upload_video":
                file_id = self.drive_manager.upload_video(
                    self.kwargs['video_path'],
                    self.kwargs.get('folder_name', 'Videos')
                )
                if file_id:
                    self.finished.emit(True, f"Video subido exitosamente")
                else:
                    self.finished.emit(False, "Error al subir video")
            
            elif self.operation_type == "download_video":
                success = self.drive_manager.download_video(
                    self.kwargs['file_id'],
                    self.kwargs['output_path']
                )
                if success:
                    self.finished.emit(True, f"Video descargado exitosamente")
                else:
                    self.finished.emit(False, "Error al descargar video")
            
            elif self.operation_type == "upload_dataset":
                file_id = self.drive_manager.upload_dataset(
                    self.kwargs['dataset_path'],
                    self.kwargs['version'],
                    self.kwargs.get('folder_name', 'Datasets')
                )
                if file_id:
                    self.finished.emit(True, f"Dataset subido exitosamente")
                else:
                    self.finished.emit(False, "Error al subir dataset")
            
            elif self.operation_type == "download_dataset":
                success = self.drive_manager.download_dataset(
                    self.kwargs['dataset_id'],
                    self.kwargs['output_path']
                )
                if success:
                    self.finished.emit(True, f"Dataset descargado exitosamente")
                else:
                    self.finished.emit(False, "Error al descargar dataset")
            
            elif self.operation_type == "update_status":
                video_name = self.kwargs['video_name']
                status = self.kwargs['status']
                processed_by = self.kwargs.get('processed_by', 'usuario')
                frames_extracted = self.kwargs.get('frames_extracted', 0)
                
                logger.info(f"Actualizando estado: video='{video_name}', status='{status}', processed_by='{processed_by}'")
                
                success = self.drive_manager.update_video_status(
                    video_name,
                    status,
                    processed_by,
                    frames_extracted
                )
                
                if success:
                    logger.info(f"Estado actualizado exitosamente para '{video_name}'")
                    self.finished.emit(True, f"Estado de '{video_name}' actualizado a '{status}'")
                else:
                    error_msg = f"No se pudo actualizar el estado de '{video_name}'. Verifica la conexión y configuración de Drive."
                    logger.error(error_msg)
                    self.finished.emit(False, error_msg)
            
            elif self.operation_type == "sync_status":
                success = self.drive_manager.sync_videos_status()
                if success:
                    self.finished.emit(True, "Estado sincronizado")
                else:
                    self.finished.emit(False, "Error al sincronizar estado")
        
        except Exception as e:
            logger.error(f"Error en operación de Drive: {e}", exc_info=True)
            self.finished.emit(False, f"Error: {str(e)}")


class DriveManagerUI(QWidget):
    """Interfaz principal para gestión de Google Drive"""
    
    def __init__(self, drive_manager: Optional[DriveManager] = None, parent=None):
        super().__init__(parent)
        self.drive_manager = drive_manager
        self.operation_thread = None
        
        # Inicializar SheetsReader para videos
        self.sheets_reader = None
        self.spreadsheet_id = "1o3qv_V63fWigpmxn5ZnyDoA4flO7D27FZqehwsyp2_o"
        try:
            config = get_config_manager()
            credentials_file = config.get("google_drive.credentials_file", "credentials.json")
            auth_type = config.get("google_drive.auth_type", "oauth")
            token_file = config.get("google_drive.token_file", "token.json")
            self.sheets_reader = SheetsReader(
                credentials_file=credentials_file,
                auth_type=auth_type,
                token_file=token_file
            )
        except Exception as e:
            logger.warning(f"No se pudo inicializar SheetsReader: {e}")
        
        self.setup_ui()
        self.refresh_all()
    
    def setup_ui(self):
        """Configura la interfaz"""
        layout = QVBoxLayout()
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(12)
        
        # Barra superior con acciones globales
        toolbar = QHBoxLayout()
        
        self.status_label = QLabel("Estado: No configurado")
        self.status_label.setStyleSheet("font-weight: 600; color: gray;")
        toolbar.addWidget(self.status_label)
        
        toolbar.addStretch()
        
        open_drive_btn = QPushButton("🌐 Abrir en Drive")
        open_drive_btn.clicked.connect(self.open_folder_in_browser)
        open_drive_btn.setStyleSheet(get_button_style('outline', 'medium'))
        toolbar.addWidget(open_drive_btn)
        
        sync_btn = QPushButton("🔄 Sincronizar Estado")
        sync_btn.clicked.connect(self.sync_status)
        sync_btn.setStyleSheet(get_button_style('outline', 'medium'))
        toolbar.addWidget(sync_btn)
        
        refresh_btn = QPushButton("🔄 Actualizar")
        refresh_btn.clicked.connect(self.refresh_all)
        refresh_btn.setStyleSheet(get_button_style('primary', 'medium'))
        toolbar.addWidget(refresh_btn)
        
        layout.addLayout(toolbar)
        
        # Pestañas
        self.tabs = QTabWidget()
        
        # Pestaña Videos
        self.videos_tab = self._create_videos_tab()
        self.tabs.addTab(self.videos_tab, "🎬 Videos")
        
        # Pestaña Datasets
        self.datasets_tab = self._create_datasets_tab()
        self.tabs.addTab(self.datasets_tab, "📦 Datasets")
        
        # Pestaña Modelos
        self.models_tab = self._create_models_tab()
        self.tabs.addTab(self.models_tab, "🤖 Modelos")
        
        layout.addWidget(self.tabs)
        
        self.setLayout(layout)
        self.update_status()
    
    def _create_videos_tab(self) -> QWidget:
        """Crea la pestaña de videos desde Google Sheets"""
        widget = QWidget()
        layout = QVBoxLayout()
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)
        
        # Barra de herramientas
        toolbar = QHBoxLayout()
        
        extract_frames_btn = QPushButton("🎬 Extraer Frames")
        extract_frames_btn.clicked.connect(self.extract_frames_from_selected_video)
        extract_frames_btn.setStyleSheet(get_button_style('primary', 'medium'))
        toolbar.addWidget(extract_frames_btn)
        
        toolbar.addStretch()
        
        # Filtro por estado
        filter_label = QLabel("Filtro:")
        toolbar.addWidget(filter_label)
        
        self.video_filter_combo = QComboBox()
        self.video_filter_combo.addItems(["Todos", "Pendientes", "En Curso", "Listos"])
        self.video_filter_combo.currentTextChanged.connect(self.filter_videos)
        toolbar.addWidget(self.video_filter_combo)
        
        refresh_btn = QPushButton("🔄 Actualizar")
        refresh_btn.clicked.connect(self.refresh_videos)
        refresh_btn.setStyleSheet(get_button_style('outline', 'medium'))
        toolbar.addWidget(refresh_btn)
        
        layout.addLayout(toolbar)
        
        # Tabla de videos
        self.videos_table = QTableWidget()
        self.videos_table.setColumnCount(6)
        self.videos_table.setHorizontalHeaderLabels([
            "Nombre", "Municipio", "Tipo", "Estado", "Procesado por", "URL"
        ])
        # Hacer la columna de estado editable para el combo box
        self.videos_table.setItemDelegateForColumn(2, None)
        self.videos_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.videos_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.videos_table.horizontalHeader().setStretchLastSection(True)
        self.videos_table.setAlternatingRowColors(True)
        self.videos_table.setStyleSheet("""
            QTableWidget {
                border: 1px solid #dee2e6;
                border-radius: 6px;
                gridline-color: #e9ecef;
            }
            QTableWidget::item {
                padding: 4px;
            }
            QHeaderView::section {
                background-color: #f8f9fa;
                padding: 8px;
                border: none;
                border-bottom: 2px solid #dee2e6;
                font-weight: 600;
            }
        """)
        layout.addWidget(self.videos_table)
        
        widget.setLayout(layout)
        return widget
    
    def _create_datasets_tab(self) -> QWidget:
        """Crea la pestaña de datasets"""
        widget = QWidget()
        layout = QVBoxLayout()
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)
        
        # Barra de herramientas
        toolbar = QHBoxLayout()
        
        upload_dataset_btn = QPushButton("📤 Subir Dataset")
        upload_dataset_btn.clicked.connect(self.upload_dataset)
        upload_dataset_btn.setStyleSheet(get_button_style('primary', 'medium'))
        toolbar.addWidget(upload_dataset_btn)
        
        download_dataset_btn = QPushButton("📥 Descargar Dataset")
        download_dataset_btn.clicked.connect(self.download_selected_dataset)
        download_dataset_btn.setStyleSheet(get_button_style('secondary', 'medium'))
        toolbar.addWidget(download_dataset_btn)
        
        toolbar.addStretch()
        
        layout.addLayout(toolbar)
        
        # Tabla de datasets
        self.datasets_table = QTableWidget()
        self.datasets_table.setColumnCount(4)
        self.datasets_table.setHorizontalHeaderLabels([
            "Nombre", "Versión", "Tamaño", "Fecha"
        ])
        self.datasets_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.datasets_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.datasets_table.horizontalHeader().setStretchLastSection(True)
        self.datasets_table.setAlternatingRowColors(True)
        self.datasets_table.setStyleSheet("""
            QTableWidget {
                border: 1px solid #dee2e6;
                border-radius: 6px;
                gridline-color: #e9ecef;
            }
            QTableWidget::item {
                padding: 4px;
            }
            QHeaderView::section {
                background-color: #f8f9fa;
                padding: 8px;
                border: none;
                border-bottom: 2px solid #dee2e6;
                font-weight: 600;
            }
        """)
        layout.addWidget(self.datasets_table)
        
        widget.setLayout(layout)
        return widget
    
    def _create_models_tab(self) -> QWidget:
        """Crea la pestaña de modelos"""
        widget = QWidget()
        layout = QVBoxLayout()
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)
        
        info_label = QLabel(
            "Los modelos se gestionan desde la pestaña 'Modelos' principal.\n"
            "Esta pestaña muestra los modelos disponibles en Drive."
        )
        info_label.setWordWrap(True)
        info_label.setStyleSheet("padding: 12px; background-color: #f8f9fa; border-radius: 6px;")
        layout.addWidget(info_label)
        
        # Tabla de modelos
        self.models_table = QTableWidget()
        self.models_table.setColumnCount(4)
        self.models_table.setHorizontalHeaderLabels([
            "Nombre", "mAP50", "Usuario", "Fecha"
        ])
        self.models_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.models_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.models_table.horizontalHeader().setStretchLastSection(True)
        self.models_table.setAlternatingRowColors(True)
        self.models_table.setStyleSheet("""
            QTableWidget {
                border: 1px solid #dee2e6;
                border-radius: 6px;
                gridline-color: #e9ecef;
            }
            QTableWidget::item {
                padding: 4px;
            }
            QHeaderView::section {
                background-color: #f8f9fa;
                padding: 8px;
                border: none;
                border-bottom: 2px solid #dee2e6;
                font-weight: 600;
            }
        """)
        layout.addWidget(self.models_table)
        
        widget.setLayout(layout)
        return widget
    
    def update_status(self):
        """Actualiza el estado de conexión"""
        if not self.drive_manager:
            self.status_label.setText("Estado: ❌ No configurado")
            self.status_label.setStyleSheet("font-weight: 600; color: gray;")
            return
        
        # Asegurar que el drive_manager esté autenticado
        if not hasattr(self.drive_manager, 'authenticated'):
            self.status_label.setText("Estado: ⚠️ Verificando...")
            self.status_label.setStyleSheet("font-weight: 600; color: orange;")
            return
        
        status = self.drive_manager.get_connection_status()
        if status['authenticated']:
            self.status_label.setText("Estado: ✅ Conectado")
            self.status_label.setStyleSheet("font-weight: 600; color: green;")
        elif status['has_credentials']:
            self.status_label.setText("Estado: ⚠️ No autenticado")
            self.status_label.setStyleSheet("font-weight: 600; color: orange;")
        else:
            self.status_label.setText("Estado: ❌ No configurado")
            self.status_label.setStyleSheet("font-weight: 600; color: red;")
    
    def set_drive_manager(self, drive_manager):
        """Establece el drive_manager y actualiza la UI"""
        self.drive_manager = drive_manager
        self.update_status()
        if drive_manager and drive_manager.authenticated:
            self.refresh_all()
    
    def refresh_all(self):
        """Actualiza todas las pestañas"""
        if not self.drive_manager or not self.drive_manager.authenticated:
            return
        
        self.refresh_videos()
        self.refresh_datasets()
        self.refresh_models()
        self.update_status()
    
    def refresh_videos(self):
        """Actualiza la lista de videos desde Google Sheets"""
        if not self.sheets_reader or not self.sheets_reader.authenticated:
            QMessageBox.warning(
                self,
                "No autenticado",
                "No estás autenticado con Google Sheets.\n\n"
                "Por favor configura Google Sheets desde la pestaña 'Modelos'."
            )
            return
        
        try:
            videos = self.sheets_reader.read_videos_from_sheet(self.spreadsheet_id)
            self.videos_table.setRowCount(len(videos))
            
            for row, video in enumerate(videos):
                # Nombre
                self.videos_table.setItem(row, 0, QTableWidgetItem(video.get('nombre', 'N/A')))
                
                # Municipio
                self.videos_table.setItem(row, 1, QTableWidgetItem(video.get('municipio', 'N/A')))
                
                # Tipo (TIPICO/ATIPICO)
                tipo_item = QTableWidgetItem(video.get('tipo', 'N/A'))
                if video.get('tipo') == 'TIPICO':
                    tipo_item.setBackground(QColor(230, 240, 255))  # Azul claro
                else:
                    tipo_item.setBackground(QColor(255, 240, 230))  # Naranja claro
                self.videos_table.setItem(row, 2, tipo_item)
                
                # Estado (leer desde la hoja)
                estado = video.get('estado', 'PENDIENTE')
                estado_item = QTableWidgetItem(estado)
                # Colorear según estado
                if estado == "LISTO":
                    estado_item.setBackground(QColor(200, 255, 200))  # Verde claro
                elif estado == "EN CURSO":
                    estado_item.setBackground(QColor(255, 255, 200))  # Amarillo claro
                else:  # PENDIENTE
                    estado_item.setBackground(QColor(255, 230, 230))  # Rojo claro
                self.videos_table.setItem(row, 3, estado_item)
                
                # Procesado por (leer desde la hoja)
                hecho_por = video.get('hecho_por', '')
                self.videos_table.setItem(row, 4, QTableWidgetItem(hecho_por))
                
                # URL (guardar en datos del item)
                url_item = QTableWidgetItem(video.get('url', ''))
                url_item.setData(Qt.ItemDataRole.UserRole, video)  # Guardar todo el diccionario
                self.videos_table.setItem(row, 5, url_item)
            
            self.videos_table.resizeColumnsToContents()
        except Exception as e:
            logger.error(f"Error al refrescar videos: {e}", exc_info=True)
            QMessageBox.warning(self, "Error", f"Error al cargar videos desde Google Sheets:\n{str(e)}")
    
    def refresh_datasets(self):
        """Actualiza la lista de datasets"""
        if not self.drive_manager or not self.drive_manager.authenticated:
            return
        
        try:
            datasets = self.drive_manager.list_datasets()
            self.datasets_table.setRowCount(len(datasets))
            
            for row, dataset in enumerate(datasets):
                self.datasets_table.setItem(row, 0, QTableWidgetItem(dataset['name']))
                self.datasets_table.setItem(row, 1, QTableWidgetItem(dataset['version']))
                
                # Tamaño
                size_mb = dataset['size'] / (1024 * 1024)
                size_str = f"{size_mb:.2f} MB" if size_mb > 1 else f"{dataset['size'] / 1024:.2f} KB"
                self.datasets_table.setItem(row, 2, QTableWidgetItem(size_str))
                
                # Fecha
                date_str = dataset.get('modified', '')[:10] if dataset.get('modified') else ''
                self.datasets_table.setItem(row, 3, QTableWidgetItem(date_str))
                
                # Guardar ID
                self.datasets_table.item(row, 0).setData(Qt.ItemDataRole.UserRole, dataset['id'])
            
            self.datasets_table.resizeColumnsToContents()
        except Exception as e:
            logger.error(f"Error al refrescar datasets: {e}", exc_info=True)
    
    def refresh_models(self):
        """Actualiza la lista de modelos desde la carpeta colaborativa"""
        try:
            # Obtener modelos desde CollaborativeTrainingManager
            from core.collaborative_manager import CollaborativeTrainingManager
            collab_manager = CollaborativeTrainingManager()
            
            models = collab_manager.get_submitted_models(sync_from_drive=True)
            
            self.models_table.setRowCount(len(models))
            
            for row, model in enumerate(models):
                # Nombre
                model_name = model.get('model_name', Path(model['model_path']).stem)
                self.models_table.setItem(row, 0, QTableWidgetItem(model_name))
                
                # mAP50
                map50 = model.get('map50')
                map50_str = f"{map50:.3f}" if map50 is not None else "N/A"
                self.models_table.setItem(row, 1, QTableWidgetItem(map50_str))
                
                # Usuario
                user_name = model.get('user_name', 'Desconocido')
                self.models_table.setItem(row, 2, QTableWidgetItem(user_name))
                
                # Fecha
                submitted_at = model.get('submitted_at', '')
                if submitted_at:
                    try:
                        from datetime import datetime
                        dt = datetime.fromisoformat(submitted_at.replace('Z', '+00:00'))
                        date_str = dt.strftime("%Y-%m-%d %H:%M")
                    except:
                        date_str = submitted_at[:16] if len(submitted_at) > 16 else submitted_at
                else:
                    date_str = "N/A"
                self.models_table.setItem(row, 3, QTableWidgetItem(date_str))
                
                # Guardar ruta del modelo en datos del item
                self.models_table.item(row, 0).setData(Qt.ItemDataRole.UserRole, model.get('model_path'))
            
            self.models_table.resizeColumnsToContents()
        except Exception as e:
            logger.error(f"Error al refrescar modelos: {e}", exc_info=True)
            QMessageBox.warning(self, "Error", f"Error al cargar modelos:\n{str(e)}")
    
    def extract_frames_from_selected_video(self):
        """Extrae frames del video seleccionado y actualiza la hoja de cálculo"""
        selected = self.videos_table.currentRow()
        if selected < 0:
            QMessageBox.warning(self, "Advertencia", "Selecciona un video primero")
            return
        
        # Obtener información del video desde la tabla
        url_item = self.videos_table.item(selected, 5)
        if not url_item:
            QMessageBox.warning(self, "Error", "No se pudo obtener información del video")
            return
        
        video_data = url_item.data(Qt.ItemDataRole.UserRole)
        if not video_data:
            QMessageBox.warning(self, "Error", "No se pudo obtener datos del video")
            return
        
        video_url = video_data.get('url', '')
        video_row = video_data.get('row')
        video_tipo = video_data.get('tipo', 'TIPICO')
        
        if not video_url:
            QMessageBox.warning(self, "Error", "El video no tiene URL válida")
            return
        
        # Obtener nombre del usuario
        config = get_config_manager()
        user_name = config.get_current_user_name()
        
        # Preguntar confirmación
        reply = QMessageBox.question(
            self,
            "Extraer Frames",
            f"¿Extraer frames del video?\n\n"
            f"Nombre: {video_data.get('nombre', 'N/A')}\n"
            f"Municipio: {video_data.get('municipio', 'N/A')}\n"
            f"Tipo: {video_tipo}\n\n"
            f"Esto abrirá la ventana de extracción de frames.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
        )
        
        if reply != QMessageBox.StandardButton.Yes:
            return
        
        # Emitir señal para que la ventana principal abra la extracción de frames
        # Esto requiere que la ventana principal tenga acceso a esta función
        # Por ahora, mostraremos un mensaje y actualizaremos la hoja después
        QMessageBox.information(
            self,
            "Extracción de Frames",
            f"Por favor, ve a la pestaña 'Extracción de Frames' y selecciona el video desde Google Sheets.\n\n"
            f"El estado se actualizará automáticamente cuando se completen los frames."
        )
        
        # Nota: La actualización de la hoja se hará desde la ventana principal
        # cuando se complete la extracción de frames
    
    def update_video_status_in_sheet(self, video_row: int, video_tipo: str, estado: str = "LISTO"):
        """Actualiza el estado de un video en la hoja de cálculo"""
        if not self.sheets_reader or not self.sheets_reader.authenticated:
            logger.warning("No se puede actualizar hoja: SheetsReader no autenticado")
            return False
        
        config = get_config_manager()
        user_name = config.get_current_user_name()
        
        try:
            success = self.sheets_reader.update_video_status(
                self.spreadsheet_id,
                video_row,
                estado,
                user_name,
                video_tipo
            )
            
            if success:
                logger.info(f"Estado actualizado en hoja: Fila {video_row}, {estado} por {user_name}")
                # Refrescar tabla
                self.refresh_videos()
            
            return success
        except Exception as e:
            logger.error(f"Error al actualizar estado en hoja: {e}", exc_info=True)
            return False
    
    def upload_video(self):
        """Función obsoleta - los videos ahora vienen de Google Sheets"""
        QMessageBox.information(
            self,
            "Información",
            "Los videos ahora se obtienen desde Google Sheets.\n\n"
            "Usa el botón '🔄 Actualizar' para cargar los videos desde la hoja de cálculo."
        )
    
    def download_selected_video(self):
        """Descarga el video seleccionado"""
        try:
            if not self.drive_manager or not self.drive_manager.authenticated:
                QMessageBox.warning(self, "Error", "Google Drive no está autenticado")
                return
            
            selected = self.videos_table.currentRow()
            if selected < 0:
                QMessageBox.warning(self, "Advertencia", "Selecciona un video primero")
                return
            
            item = self.videos_table.item(selected, 0)
            if not item:
                QMessageBox.warning(self, "Error", "No se pudo obtener información del video")
                return
            
            file_id = item.data(Qt.ItemDataRole.UserRole)
            video_name = item.text()
            
            if not file_id:
                QMessageBox.warning(self, "Error", "No se pudo obtener el ID del video")
                return
            
            output_path, _ = QFileDialog.getSaveFileName(
                self,
                "Guardar Video",
                video_name,
                "Video Files (*.mp4 *.MP4);;All Files (*.*)"
            )
            
            if not output_path:
                return
            
            self.operation_thread = DriveOperationThread(
                "download_video",
                self.drive_manager,
                file_id=file_id,
                output_path=output_path
            )
            self.operation_thread.finished.connect(
                lambda success, msg: self._on_operation_finished(success, msg)
            )
            self.operation_thread.start()
        except Exception as e:
            logger.error(f"Error al descargar video: {e}", exc_info=True)
            QMessageBox.critical(self, "Error", f"Error inesperado al descargar video:\n{str(e)}")
    
    def mark_video_processed(self):
        """Marca el video seleccionado como listo"""
        if not self.drive_manager or not self.drive_manager.authenticated:
            return
        
        selected = self.videos_table.currentRow()
        if selected < 0:
            QMessageBox.warning(self, "Advertencia", "Selecciona un video primero")
            return
        
        video_name = self.videos_table.item(selected, 0).text()
        
        # Obtener nombre del usuario actual
        from utils.config_manager import get_config_manager
        config = get_config_manager()
        user_name = config.get_current_user_name()
        
        self.operation_thread = DriveOperationThread(
            "update_status",
            self.drive_manager,
            video_name=video_name,
            status="listo",
            processed_by=user_name,
            frames_extracted=0
        )
        self.operation_thread.finished.connect(
            lambda success, msg: self._on_operation_finished(success, msg, self.refresh_videos)
        )
        self.operation_thread.start()
    
    def delete_selected_video(self):
        """Elimina el video seleccionado"""
        try:
            if not self.drive_manager or not self.drive_manager.authenticated:
                QMessageBox.warning(self, "Error", "Google Drive no está autenticado")
                return
            
            selected = self.videos_table.currentRow()
            if selected < 0:
                QMessageBox.warning(self, "Advertencia", "Selecciona un video primero")
                return
            
            item = self.videos_table.item(selected, 0)
            if not item:
                QMessageBox.warning(self, "Error", "No se pudo obtener información del video")
                return
            
            reply = QMessageBox.question(
                self,
                "Confirmar",
                "¿Estás seguro de que deseas eliminar este video de Drive?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
            )
            
            if reply == QMessageBox.StandardButton.Yes:
                file_id = item.data(Qt.ItemDataRole.UserRole)
                if not file_id:
                    QMessageBox.warning(self, "Error", "No se pudo obtener el ID del video")
                    return
                
                if self.drive_manager.delete_video(file_id):
                    QMessageBox.information(self, "Éxito", "Video eliminado exitosamente")
                    self.refresh_videos()
                else:
                    QMessageBox.warning(self, "Error", "Error al eliminar video")
        except Exception as e:
            logger.error(f"Error al eliminar video: {e}", exc_info=True)
            QMessageBox.critical(self, "Error", f"Error inesperado al eliminar video:\n{str(e)}")
    
    def filter_videos(self, filter_text: str):
        """Filtra videos por estado"""
        for row in range(self.videos_table.rowCount()):
            if filter_text == "Todos":
                self.videos_table.setRowHidden(row, False)
            elif filter_text == "Pendientes":
                status_combo = self.videos_table.cellWidget(row, 2)
                if status_combo:
                    status = status_combo.currentText()
                    self.videos_table.setRowHidden(row, status != "PENDIENTE")
            elif filter_text == "En Curso":
                status_combo = self.videos_table.cellWidget(row, 2)
                if status_combo:
                    status = status_combo.currentText()
                    self.videos_table.setRowHidden(row, status != "EN CURSO")
            elif filter_text == "Listos":
                status_combo = self.videos_table.cellWidget(row, 2)
                if status_combo:
                    status = status_combo.currentText()
                    self.videos_table.setRowHidden(row, status != "LISTO")
    
    def _on_status_changed(self, video_name: str, new_status: str):
        """Maneja el cambio de estado de un video"""
        if not self.drive_manager:
            logger.warning("DriveManager no está disponible")
            QMessageBox.warning(self, "Error", "Google Drive no está configurado")
            return
        
        if not self.drive_manager.authenticated:
            logger.warning("DriveManager no está autenticado")
            QMessageBox.warning(self, "Error", "Google Drive no está autenticado. Por favor, configura las credenciales.")
            return
        
        # Mapear estado de UI a estado interno
        status_map = {
            "PENDIENTE": "pendiente",
            "EN CURSO": "en_curso",
            "LISTO": "listo"
        }
        
        internal_status = status_map.get(new_status, "pendiente")
        
        logger.info(f"Cambiando estado de '{video_name}' a '{internal_status}'")
        
        # Detener hilo anterior si existe y está corriendo
        if self.operation_thread and self.operation_thread.isRunning():
            logger.warning("Hay una operación en curso, esperando...")
            self.operation_thread.wait(1000)  # Esperar máximo 1 segundo
        
        # Obtener nombre del usuario actual (solo si se marca como listo)
        from utils.config_manager import get_config_manager
        config = get_config_manager()
        user_name = config.get_current_user_name() if internal_status == "listo" else ""
        
        # Actualizar en Drive
        try:
            self.operation_thread = DriveOperationThread(
                "update_status",
                self.drive_manager,
                video_name=video_name,
                status=internal_status,
                processed_by=user_name,
                frames_extracted=0
            )
            
            # Conectar señales con mejor manejo de errores
            def on_finished(success: bool, msg: str):
                if success:
                    logger.info(f"Estado actualizado exitosamente: {msg}")
                    # Refrescar solo si fue exitoso
                    self.refresh_videos()
                else:
                    logger.error(f"Error al actualizar estado: {msg}")
                    QMessageBox.warning(
                        self, 
                        "Error al actualizar estado", 
                        f"No se pudo actualizar el estado del video:\n{msg}\n\n"
                        f"Verifica tu conexión a internet y que Google Drive esté configurado correctamente."
                    )
                    # Revertir el cambio en la UI si falló
                    self.refresh_videos()
            
            self.operation_thread.finished.connect(on_finished)
            self.operation_thread.start()
            
        except Exception as e:
            logger.error(f"Error al iniciar actualización de estado: {e}", exc_info=True)
            QMessageBox.critical(
                self,
                "Error",
                f"Error inesperado al cambiar el estado:\n{str(e)}"
            )
            # Revertir cambio
            self.refresh_videos()
    
    def _update_status_style(self, combo: QComboBox, status: str):
        """Actualiza el estilo del combo box según el estado con colores suaves y modernos"""
        if status == "LISTO":
            # Verde suave y moderno
            combo.setStyleSheet("""
                QComboBox {
                    background-color: #d1fae5;
                    color: #065f46;
                    border: 1px solid #6ee7b7;
                    border-radius: 6px;
                    padding: 4px 8px;
                    font-weight: 600;
                    font-size: 11px;
                }
                QComboBox:hover {
                    background-color: #a7f3d0;
                    border-color: #34d399;
                }
                QComboBox::drop-down {
                    border: none;
                    width: 20px;
                }
                QComboBox::down-arrow {
                    image: none;
                    border-left: 4px solid transparent;
                    border-right: 4px solid transparent;
                    border-top: 5px solid #065f46;
                    margin-right: 5px;
                }
                QComboBox QAbstractItemView {
                    background-color: #ffffff;
                    border: 1px solid #6ee7b7;
                    border-radius: 4px;
                    selection-background-color: #d1fae5;
                    selection-color: #065f46;
                }
            """)
        elif status == "EN CURSO":
            # Amarillo suave y moderno
            combo.setStyleSheet("""
                QComboBox {
                    background-color: #fef3c7;
                    color: #92400e;
                    border: 1px solid #fcd34d;
                    border-radius: 6px;
                    padding: 4px 8px;
                    font-weight: 600;
                    font-size: 11px;
                }
                QComboBox:hover {
                    background-color: #fde68a;
                    border-color: #fbbf24;
                }
                QComboBox::drop-down {
                    border: none;
                    width: 20px;
                }
                QComboBox::down-arrow {
                    image: none;
                    border-left: 4px solid transparent;
                    border-right: 4px solid transparent;
                    border-top: 5px solid #92400e;
                    margin-right: 5px;
                }
                QComboBox QAbstractItemView {
                    background-color: #ffffff;
                    border: 1px solid #fcd34d;
                    border-radius: 4px;
                    selection-background-color: #fef3c7;
                    selection-color: #92400e;
                }
            """)
        else:  # PENDIENTE
            # Rojo suave y moderno
            combo.setStyleSheet("""
                QComboBox {
                    background-color: #fee2e2;
                    color: #991b1b;
                    border: 1px solid #fca5a5;
                    border-radius: 6px;
                    padding: 4px 8px;
                    font-weight: 600;
                    font-size: 11px;
                }
                QComboBox:hover {
                    background-color: #fecaca;
                    border-color: #f87171;
                }
                QComboBox::drop-down {
                    border: none;
                    width: 20px;
                }
                QComboBox::down-arrow {
                    image: none;
                    border-left: 4px solid transparent;
                    border-right: 4px solid transparent;
                    border-top: 5px solid #991b1b;
                    margin-right: 5px;
                }
                QComboBox QAbstractItemView {
                    background-color: #ffffff;
                    border: 1px solid #fca5a5;
                    border-radius: 4px;
                    selection-background-color: #fee2e2;
                    selection-color: #991b1b;
                }
            """)
    
    def upload_dataset(self):
        """Sube un dataset a Drive"""
        if not self.drive_manager or not self.drive_manager.authenticated:
            QMessageBox.warning(self, "Error", "Google Drive no está configurado")
            return
        
        dataset_path = QFileDialog.getExistingDirectory(
            self,
            "Seleccionar Carpeta del Dataset"
        )
        
        if not dataset_path:
            return
        
        # Pedir versión
        from PyQt6.QtWidgets import QInputDialog
        version, ok = QInputDialog.getText(
            self,
            "Versión del Dataset",
            "Ingresa la versión (ej: v1, v2):"
        )
        
        if not ok or not version:
            return
        
        self.operation_thread = DriveOperationThread(
            "upload_dataset",
            self.drive_manager,
            dataset_path=dataset_path,
            version=version
        )
        self.operation_thread.finished.connect(
            lambda success, msg: self._on_operation_finished(success, msg, self.refresh_datasets)
        )
        self.operation_thread.start()
    
    def download_selected_dataset(self):
        """Descarga el dataset seleccionado a la carpeta de datasets local"""
        if not self.drive_manager or not self.drive_manager.authenticated:
            QMessageBox.warning(self, "Error", "Google Drive no está autenticado")
            return
        
        selected = self.datasets_table.currentRow()
        if selected < 0:
            QMessageBox.warning(self, "Advertencia", "Selecciona un dataset primero")
            return
        
        dataset_id = self.datasets_table.item(selected, 0).data(Qt.ItemDataRole.UserRole)
        dataset_name = self.datasets_table.item(selected, 0).text()
        
        if not dataset_id:
            QMessageBox.warning(self, "Error", "No se pudo obtener el ID del dataset")
            return
        
        # Usar la carpeta de datasets configurada en el proyecto
        from utils.config_manager import get_base_path
        project_root = get_base_path()
        
        # Carpeta de datasets en el proyecto
        datasets_folder = project_root / "roboflow_dataset"
        datasets_folder.mkdir(exist_ok=True, parents=True)
        
        # Crear subcarpeta para este dataset
        dataset_folder_name = dataset_name.replace('.zip', '')
        output_path = datasets_folder / dataset_folder_name
        
        # Si ya existe, preguntar si sobrescribir
        if output_path.exists():
            reply = QMessageBox.question(
                self,
                "Carpeta existente",
                f"La carpeta '{dataset_folder_name}' ya existe.\n\n"
                f"¿Deseas sobrescribirla?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
            )
            if reply != QMessageBox.StandardButton.Yes:
                return
            # Eliminar carpeta existente
            import shutil
            shutil.rmtree(output_path, ignore_errors=True)
        
        self.operation_thread = DriveOperationThread(
            "download_dataset",
            self.drive_manager,
            dataset_id=dataset_id,
            output_path=str(output_path)
        )
        self.operation_thread.finished.connect(
            lambda success, msg: self._on_operation_finished(success, msg)
        )
        self.operation_thread.start()
    
    def sync_status(self):
        """Sincroniza el estado de videos"""
        if not self.drive_manager or not self.drive_manager.authenticated:
            return
        
        self.operation_thread = DriveOperationThread(
            "sync_status",
            self.drive_manager
        )
        self.operation_thread.finished.connect(
            lambda success, msg: self._on_operation_finished(success, msg, self.refresh_videos)
        )
        self.operation_thread.start()
    
    def open_folder_in_browser(self):
        """Abre la carpeta compartida en el navegador"""
        if not self.drive_manager:
            QMessageBox.warning(self, "Error", "Google Drive no está configurado")
            return
        
        if self.drive_manager.open_folder_in_browser():
            QMessageBox.information(self, "Éxito", "Carpeta abierta en el navegador")
        else:
            QMessageBox.warning(self, "Error", "No se pudo abrir la carpeta")
    
    def _on_operation_finished(self, success: bool, message: str, callback=None):
        """Maneja el fin de una operación"""
        if success:
            QMessageBox.information(self, "Éxito", message)
            if callback:
                callback()
        else:
            QMessageBox.warning(self, "Error", message)
