"""
Diálogo para seleccionar videos desde Google Sheets
"""

from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, 
    QTableWidget, QTableWidgetItem, QDialogButtonBox, QMessageBox,
    QHeaderView, QLineEdit, QComboBox
)
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor
from typing import Optional, Dict, List
import logging

logger = logging.getLogger(__name__)

try:
    from core.sheets_reader import SheetsReader
    SHEETS_AVAILABLE = True
except ImportError:
    SHEETS_AVAILABLE = False
    logger.warning("SheetsReader no disponible")


class SheetsVideoDialog(QDialog):
    """Diálogo para seleccionar videos desde Google Sheets"""
    
    # ID de la hoja de cálculo por defecto
    DEFAULT_SPREADSHEET_ID = "1o3qv_V63fWigpmxn5ZnyDoA4flO7D27FZqehwsyp2_o"
    DEFAULT_SPREADSHEET_URL = "https://docs.google.com/spreadsheets/d/1o3qv_V63fWigpmxn5ZnyDoA4flO7D27FZqehwsyp2_o/edit?gid=0#gid=0"
    
    def __init__(self, parent=None, credentials_file: str = "credentials.json", 
                 auth_type: str = "service_account", token_file: str = "token.json"):
        super().__init__(parent)
        self.setWindowTitle("Seleccionar Video desde Google Sheets")
        self.setMinimumWidth(800)
        self.setMinimumHeight(500)
        
        self.selected_video = None
        self.sheets_reader = None
        self.videos = []
        self.filtered_videos = []  # Videos filtrados según estado
        
        # Intentar inicializar SheetsReader
        if SHEETS_AVAILABLE:
            try:
                self.sheets_reader = SheetsReader(
                    credentials_file=credentials_file,
                    auth_type=auth_type,
                    token_file=token_file
                )
            except Exception as e:
                logger.error(f"Error al inicializar SheetsReader: {e}")
                self.sheets_reader = None
        
        self.setup_ui()
        self.load_videos()
    
    def setup_ui(self):
        """Configura la interfaz del diálogo"""
        layout = QVBoxLayout()
        
        # Título
        title = QLabel("Videos de YouTube disponibles")
        title.setStyleSheet("font-size: 16px; font-weight: bold; padding: 8px;")
        layout.addWidget(title)
        
        # Información de la hoja
        info_label = QLabel(f"Hoja: {self.DEFAULT_SPREADSHEET_URL}")
        info_label.setStyleSheet("font-size: 11px; color: #6c757d; padding: 4px;")
        info_label.setWordWrap(True)
        layout.addWidget(info_label)
        
        # Mostrar email de Service Account si está disponible
        if self.sheets_reader and self.sheets_reader.auth_type == "service_account":
            service_email = self.sheets_reader.get_service_account_email()
            if service_email:
                email_label = QLabel(f"📧 Service Account: {service_email}\n(Comparte la hoja con este email)")
                email_label.setStyleSheet("""
                    font-size: 10px; 
                    color: #856404; 
                    background-color: #fff3cd; 
                    padding: 6px; 
                    border-radius: 4px;
                    border: 1px solid #ffc107;
                """)
                email_label.setWordWrap(True)
                layout.addWidget(email_label)
        
        # Barra de herramientas con filtro y recargar
        toolbar = QHBoxLayout()
        
        # Filtro por estado
        filter_label = QLabel("Filtrar por estado:")
        filter_label.setStyleSheet("font-size: 12px; padding: 4px;")
        toolbar.addWidget(filter_label)
        
        self.filter_combo = QComboBox()
        self.filter_combo.addItems(["Todos", "PENDIENTE", "EN CURSO", "LISTO"])
        self.filter_combo.setCurrentText("Todos")
        self.filter_combo.currentTextChanged.connect(self.filter_videos)
        self.filter_combo.setStyleSheet("""
            QComboBox {
                padding: 4px 8px;
                border: 1px solid #dee2e6;
                border-radius: 4px;
                font-size: 12px;
                min-width: 120px;
            }
        """)
        toolbar.addWidget(self.filter_combo)
        
        toolbar.addStretch()
        
        # Botón para recargar
        reload_btn = QPushButton("🔄 Recargar")
        reload_btn.clicked.connect(self.load_videos)
        reload_btn.setStyleSheet("""
            QPushButton {
                background-color: #4a90e2;
                color: white;
                border: none;
                border-radius: 6px;
                padding: 6px 12px;
                font-size: 12px;
            }
            QPushButton:hover {
                background-color: #357abd;
            }
        """)
        toolbar.addWidget(reload_btn)
        
        layout.addLayout(toolbar)
        
        # Tabla de videos
        self.table = QTableWidget()
        self.table.setColumnCount(6)
        self.table.setHorizontalHeaderLabels(["Fila", "Tipo", "Nombre del Video", "Municipio", "Estado", "URL"])
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        self.table.setStyleSheet("""
            QTableWidget {
                border: 1px solid #dee2e6;
                border-radius: 6px;
                gridline-color: #e9ecef;
            }
            QTableWidget::item {
                padding: 4px;
            }
            QTableWidget::item:selected {
                background-color: #4a90e2;
                color: white;
            }
        """)
        
        # Ajustar ancho de columnas
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(5, QHeaderView.ResizeMode.Stretch)
        
        layout.addWidget(self.table)
        
        # Información del video seleccionado
        self.info_label = QLabel("Selecciona un video de la tabla")
        self.info_label.setStyleSheet("""
            font-size: 12px;
            padding: 8px;
            background-color: #f8f9fa;
            border-radius: 6px;
            border: 1px solid #dee2e6;
        """)
        self.info_label.setWordWrap(True)
        layout.addWidget(self.info_label)
        
        # Conectar señal de selección
        self.table.itemSelectionChanged.connect(self.on_selection_changed)
        self.table.doubleClicked.connect(self.accept)
        
        # Botones
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.on_accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        
        self.setLayout(layout)
    
    def load_videos(self):
        """Carga videos desde Google Sheets"""
        if not SHEETS_AVAILABLE:
            QMessageBox.warning(
                self,
                "No disponible",
                "Google Sheets API no está disponible. Instala las dependencias necesarias."
            )
            return
        
        if not self.sheets_reader:
            QMessageBox.warning(
                self,
                "Error de autenticación",
                "No se pudo inicializar el lector de Google Sheets. Verifica las credenciales."
            )
            return
        
        if not self.sheets_reader.authenticated:
            QMessageBox.warning(
                self,
                "No autenticado",
                "No estás autenticado con Google Sheets. Verifica las credenciales."
            )
            return
        
        try:
            # Leer videos de la hoja
            self.videos = self.sheets_reader.read_videos_from_sheet(
                self.DEFAULT_SPREADSHEET_ID
            )
            
            if not self.videos:
                QMessageBox.information(
                    self,
                    "Sin videos",
                    "No se encontraron videos en la hoja de cálculo.\n\n"
                    "Verifica que:\n"
                    "1. La hoja tenga datos\n"
                    "2. Haya columnas 'MUNICIPIO', 'NOMBRE' y 'ENLACE' en ambas secciones (DIA TIPICO y DIA ATIPICO)\n"
                    "3. Las filas tengan URLs de YouTube válidas en la columna ENLACE\n"
                    "4. Los encabezados estén en la fila 5"
                )
                self.table.setRowCount(0)
                self.filtered_videos = []
                return
            
            # Aplicar filtro inicial
            self.filter_videos()
            
        except Exception as e:
            error_message = str(e)
            logger.error(f"Error al cargar videos: {e}", exc_info=True)
            QMessageBox.critical(
                self,
                "Error al cargar videos",
                error_message
            )
            self.table.setRowCount(0)
            self.filtered_videos = []
            self.info_label.setText(f"❌ Error: {error_message[:100]}...")
    
    def filter_videos(self):
        """Filtra videos según el estado seleccionado"""
        filter_text = self.filter_combo.currentText()
        
        if filter_text == "Todos":
            self.filtered_videos = self.videos.copy()
        else:
            self.filtered_videos = [
                v for v in self.videos 
                if v.get('estado', 'PENDIENTE').upper() == filter_text.upper()
            ]
        
        # Llenar tabla con videos filtrados
        self.table.setRowCount(len(self.filtered_videos))
        
        for row_idx, video in enumerate(self.filtered_videos):
            # Fila
            self.table.setItem(row_idx, 0, QTableWidgetItem(str(video['row'])))
            
            # Tipo (TIPICO/ATIPICO)
            tipo = video.get('tipo', 'N/A')
            tipo_item = QTableWidgetItem(tipo)
            # Colorear según tipo
            if tipo == 'TIPICO':
                tipo_item.setBackground(QColor(200, 255, 200))  # Verde claro
            elif tipo == 'ATIPICO':
                tipo_item.setBackground(QColor(255, 255, 200))  # Amarillo claro
            self.table.setItem(row_idx, 1, tipo_item)
            
            # Nombre
            nombre_item = QTableWidgetItem(video.get('nombre', 'Sin nombre'))
            self.table.setItem(row_idx, 2, nombre_item)
            
            # Municipio
            municipio_item = QTableWidgetItem(video.get('municipio', 'N/A'))
            self.table.setItem(row_idx, 3, municipio_item)
            
            # Estado
            estado = video.get('estado', 'PENDIENTE')
            estado_item = QTableWidgetItem(estado)
            # Colorear según estado
            if estado == "LISTO":
                estado_item.setBackground(QColor(200, 255, 200))  # Verde claro
            elif estado == "EN CURSO":
                estado_item.setBackground(QColor(255, 255, 200))  # Amarillo claro
            else:  # PENDIENTE
                estado_item.setBackground(QColor(255, 230, 230))  # Rojo claro
            self.table.setItem(row_idx, 4, estado_item)
            
            # URL (truncada para mostrar)
            url = video.get('url', '')
            url_display = url[:50] + "..." if len(url) > 50 else url
            url_item = QTableWidgetItem(url_display)
            url_item.setToolTip(url)  # URL completa en tooltip
            self.table.setItem(row_idx, 5, url_item)
        
        # Actualizar información
        total = len(self.videos)
        filtered = len(self.filtered_videos)
        if filter_text == "Todos":
            self.info_label.setText(f"✅ {total} videos cargados desde la hoja de cálculo")
        else:
            self.info_label.setText(f"✅ {filtered} de {total} videos ({filter_text})")
    
    def on_selection_changed(self):
        """Se llama cuando cambia la selección en la tabla"""
        selected_rows = self.table.selectionModel().selectedRows()
        if not selected_rows:
            self.info_label.setText("Selecciona un video de la tabla")
            return
        
        row_idx = selected_rows[0].row()
        if row_idx < len(self.filtered_videos):
            video = self.filtered_videos[row_idx]
            nombre = video.get('nombre', 'Sin nombre')
            municipio = video.get('municipio', 'N/A')
            url = video.get('url', '')
            tipo = video.get('tipo', 'N/A')
            estado = video.get('estado', 'PENDIENTE')
            hecho_por = video.get('hecho_por', '')
            horario = video.get('horario', '')
            punto = video.get('punto', '')
            
            info_text = (
                f"📹 <b>{nombre}</b><br>"
                f"📍 Municipio: {municipio}<br>"
                f"🏷️ Tipo: {tipo}<br>"
                f"📊 Estado: <b>{estado}</b><br>"
            )
            if hecho_por:
                info_text += f"👤 Hecho por: {hecho_por}<br>"
            if horario:
                info_text += f"⏰ Horario: {horario}<br>"
            if punto:
                info_text += f"📍 Punto: {punto}<br>"
            info_text += f"🔗 URL: {url[:60]}..."
            self.info_label.setText(info_text)
    
    def on_accept(self):
        """Se llama cuando se acepta el diálogo"""
        selected_rows = self.table.selectionModel().selectedRows()
        if not selected_rows:
            QMessageBox.warning(
                self,
                "Sin selección",
                "Por favor selecciona un video de la tabla."
            )
            return
        
        row_idx = selected_rows[0].row()
        if row_idx < len(self.filtered_videos):
            self.selected_video = self.filtered_videos[row_idx]
            self.accept()
        else:
            QMessageBox.warning(
                self,
                "Error",
                "Error al obtener el video seleccionado."
            )
    
    def get_selected_video(self) -> Optional[Dict]:
        """Obtiene el video seleccionado"""
        return self.selected_video
