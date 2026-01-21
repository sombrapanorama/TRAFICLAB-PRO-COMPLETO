"""
Diálogo de configuración de Google Drive
Permite configurar credenciales y folder_id desde la interfaz
"""

from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, 
    QPushButton, QLineEdit, QFileDialog, QMessageBox, QComboBox
)
from PyQt6.QtCore import Qt
from pathlib import Path
from core.cloud_sync import DriveManager
from utils.config_manager import get_config_manager


class DriveConfigDialog(QDialog):
    """Diálogo para configurar Google Drive"""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.config = get_config_manager()
        self.drive_manager = None
        self.auth_type = "service_account"  # o "oauth"
        self.setup_ui()
        self.load_current_config()
    
    def setup_ui(self):
        """Configura la interfaz del diálogo"""
        self.setWindowTitle("Configurar Google Drive")
        self.setMinimumWidth(500)
        
        layout = QVBoxLayout()
        
        # Título
        title = QLabel("Configuración de Google Drive")
        title.setStyleSheet("font-size: 16px; font-weight: bold;")
        layout.addWidget(title)
        
        # Tipo de autenticación
        auth_layout = QHBoxLayout()
        auth_label = QLabel("Tipo de autenticación:")
        auth_layout.addWidget(auth_label)
        
        self.auth_type_combo = QComboBox()
        self.auth_type_combo.addItem("Service Account", "service_account")
        self.auth_type_combo.addItem("OAuth 2.0 (Recomendado)", "oauth")
        self.auth_type_combo.currentIndexChanged.connect(self.on_auth_type_changed)
        auth_layout.addWidget(self.auth_type_combo)
        
        layout.addLayout(auth_layout)
        
        # Credentials file
        creds_layout = QHBoxLayout()
        creds_label = QLabel("Archivo de credenciales:")
        creds_layout.addWidget(creds_label)
        
        self.creds_path_edit = QLineEdit()
        self.creds_path_edit.setPlaceholderText("Selecciona credentials.json")
        creds_layout.addWidget(self.creds_path_edit)
        
        browse_creds_btn = QPushButton("📂 Buscar")
        browse_creds_btn.clicked.connect(self.browse_credentials)
        creds_layout.addWidget(browse_creds_btn)
        
        layout.addLayout(creds_layout)
        
        # Folder ID
        folder_layout = QHBoxLayout()
        folder_label = QLabel("Folder ID:")
        folder_layout.addWidget(folder_label)
        
        self.folder_id_edit = QLineEdit()
        self.folder_id_edit.setPlaceholderText("ID de la carpeta en Google Drive")
        folder_layout.addWidget(self.folder_id_edit)
        
        layout.addLayout(folder_layout)
        
        # Botón de autenticación OAuth (solo visible para OAuth)
        self.oauth_auth_btn = QPushButton("🔐 Autenticar con OAuth")
        self.oauth_auth_btn.clicked.connect(self.authenticate_oauth)
        self.oauth_auth_btn.setVisible(False)
        layout.addWidget(self.oauth_auth_btn)
        
        # Estado de conexión
        self.status_label = QLabel("Estado: No configurado")
        self.status_label.setStyleSheet("color: gray;")
        layout.addWidget(self.status_label)
        
        # Botones
        buttons_layout = QHBoxLayout()
        
        test_btn = QPushButton("🔍 Probar Conexión")
        test_btn.clicked.connect(self.test_connection)
        buttons_layout.addWidget(test_btn)
        
        buttons_layout.addStretch()
        
        save_btn = QPushButton("💾 Guardar")
        save_btn.clicked.connect(self.save_config)
        buttons_layout.addWidget(save_btn)
        
        cancel_btn = QPushButton("Cancelar")
        cancel_btn.clicked.connect(self.reject)
        buttons_layout.addWidget(cancel_btn)
        
        layout.addLayout(buttons_layout)
        
        self.setLayout(layout)
    
    def load_current_config(self):
        """Carga la configuración actual"""
        creds_file = self.config.get("google_drive.credentials_file", "credentials.json")
        folder_id = self.config.get("google_drive.folder_id", "")
        self.auth_type = self.config.get("google_drive.auth_type", "service_account")
        
        # Normalizar para mostrar
        if creds_file and not Path(creds_file).is_absolute():
            if not creds_file.startswith("trafficlab_pro"):
                creds_file = f"trafficlab_pro/{Path(creds_file).name}"
        
        self.creds_path_edit.setText(creds_file)
        self.folder_id_edit.setText(folder_id)
        
        # Configurar combo de tipo de autenticación
        auth_index = self.auth_type_combo.findData(self.auth_type)
        if auth_index >= 0:
            self.auth_type_combo.setCurrentIndex(auth_index)
        self.on_auth_type_changed(auth_index if auth_index >= 0 else 0)
        
        # Actualizar estado
        self.update_status()
    
    def on_auth_type_changed(self, index):
        """Maneja el cambio de tipo de autenticación"""
        self.auth_type = self.auth_type_combo.currentData()
        self.oauth_auth_btn.setVisible(self.auth_type == "oauth")
        
        # Actualizar placeholder
        if self.auth_type == "oauth":
            self.creds_path_edit.setPlaceholderText("Selecciona client_secret.json (OAuth)")
        else:
            self.creds_path_edit.setPlaceholderText("Selecciona credentials.json (Service Account)")
    
    def authenticate_oauth(self):
        """Abre el diálogo de autenticación OAuth"""
        from gui.oauth_auth_dialog import OAuthAuthDialog
        
        creds_file = self.creds_path_edit.text().strip()
        if not creds_file:
            QMessageBox.warning(self, "Advertencia", "Por favor selecciona el archivo client_secret.json primero")
            return
        
        # Crear DriveManager temporal para OAuth
        project_root = Path(__file__).parent.parent  # trafficlab_pro/
        creds_path = Path(creds_file)
        if not creds_path.is_absolute():
            path_str = str(creds_path).replace("\\", "/")
            if path_str.startswith("trafficlab_pro/"):
                path_str = path_str[len("trafficlab_pro/"):]
            if path_str:
                creds_file = str(project_root / path_str)
            else:
                creds_file = str(project_root / creds_path.name)
        
        try:
            oauth_manager = DriveManager(
                credentials_file=creds_file,
                folder_id="",
                auth_type="oauth",
                token_file="token.json"
            )
            
            dialog = OAuthAuthDialog(oauth_manager, self)
            if dialog.exec():
                QMessageBox.information(self, "Éxito", "Autenticación OAuth completada")
                self.update_status()
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Error al autenticar:\n{str(e)}")
    
    def browse_credentials(self):
        """Abre diálogo para seleccionar archivo de credenciales"""
        # Obtener ruta de trafficlab_pro/
        project_root = Path(__file__).parent.parent  # trafficlab_pro/
        default_path = project_root
        
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Seleccionar archivo de credenciales",
            str(default_path),  # Empezar en carpeta del proyecto
            "JSON Files (*.json);;All Files (*.*)"
        )
        
        if file_path:
            file_path_obj = Path(file_path)
            
            # Si el archivo está dentro de trafficlab_pro/, usar ruta relativa
            try:
                relative_path = file_path_obj.relative_to(project_root)
                self.creds_path_edit.setText(str(relative_path).replace("\\", "/"))
            except ValueError:
                # Si está fuera del proyecto, usar ruta absoluta
                self.creds_path_edit.setText(file_path)
    
    def test_connection(self):
        """Prueba la conexión con Google Drive"""
        creds_file = self.creds_path_edit.text().strip()
        folder_id = self.folder_id_edit.text().strip()
        
        if not creds_file:
            QMessageBox.warning(self, "Advertencia", "Por favor selecciona un archivo de credenciales")
            return
        
        if not folder_id:
            QMessageBox.warning(self, "Advertencia", "Por favor ingresa el Folder ID")
            return
        
        # Normalizar ruta antes de probar
        creds_path = Path(creds_file)
        project_root = Path(__file__).parent.parent  # trafficlab_pro/
        if not creds_path.is_absolute():
            # Si la ruta ya contiene "trafficlab_pro/", removerlo primero
            path_str = str(creds_path)
            if path_str.startswith("trafficlab_pro/") or path_str.startswith("trafficlab_pro\\"):
                path_str = path_str.replace("trafficlab_pro/", "").replace("trafficlab_pro\\", "")
            
            # project_root es trafficlab_pro/, agregar el path
            if path_str:
                creds_file = str(project_root / path_str)
            else:
                creds_file = str(project_root / creds_path.name)
        
        # Obtener auth_type y token_file
        auth_type = self.auth_type
        token_file = self.config.get("google_drive.token_file", "token.json")
        
        # Normalizar token_file
        token_path = Path(token_file)
        if not token_path.is_absolute():
            path_str = str(token_path).replace("\\", "/")
            if path_str.startswith("trafficlab_pro/"):
                path_str = path_str[len("trafficlab_pro/"):]
            if path_str:
                token_file = str(project_root / path_str)
            else:
                token_file = str(project_root / token_path.name)
        
        # Crear DriveManager temporal para probar
        try:
            test_manager = DriveManager(
                credentials_file=creds_file,
                folder_id=folder_id,
                auth_type=auth_type,
                token_file=token_file
            )
            success, message = test_manager.test_connection()
            
            if success:
                QMessageBox.information(self, "Éxito", f"Conexión exitosa!\n{message}")
                self.status_label.setText("Estado: ✅ Conectado")
                self.status_label.setStyleSheet("color: green;")
            else:
                QMessageBox.warning(self, "Error", f"No se pudo conectar:\n{message}")
                self.status_label.setText(f"Estado: ❌ Error - {message}")
                self.status_label.setStyleSheet("color: red;")
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Error al probar conexión:\n{str(e)}")
            self.status_label.setText(f"Estado: ❌ Error - {str(e)}")
            self.status_label.setStyleSheet("color: red;")
    
    def update_status(self):
        """Actualiza el label de estado según la configuración actual"""
        creds_file = self.creds_path_edit.text().strip()
        folder_id = self.folder_id_edit.text().strip()
        
        if not creds_file or not folder_id:
            self.status_label.setText("Estado: No configurado")
            self.status_label.setStyleSheet("color: gray;")
            return
        
        # Normalizar ruta antes de verificar
        creds_path = Path(creds_file)
        project_root = Path(__file__).parent.parent  # trafficlab_pro/
        if not creds_path.is_absolute():
            # Si la ruta ya contiene "trafficlab_pro/", removerlo primero
            path_str = str(creds_path)
            if path_str.startswith("trafficlab_pro/") or path_str.startswith("trafficlab_pro\\"):
                path_str = path_str.replace("trafficlab_pro/", "").replace("trafficlab_pro\\", "")
            
            # project_root es trafficlab_pro/, agregar el path
            if path_str:
                creds_file = str(project_root / path_str)
            else:
                creds_file = str(project_root / creds_path.name)
        
        # Obtener auth_type y token_file
        auth_type = self.auth_type
        token_file = self.config.get("google_drive.token_file", "token.json")
        
        # Normalizar token_file
        token_path = Path(token_file)
        if not token_path.is_absolute():
            path_str = str(token_path).replace("\\", "/")
            if path_str.startswith("trafficlab_pro/"):
                path_str = path_str[len("trafficlab_pro/"):]
            if path_str:
                token_file = str(project_root / path_str)
            else:
                token_file = str(project_root / token_path.name)
        
        # Intentar verificar estado
        try:
            test_manager = DriveManager(
                credentials_file=creds_file,
                folder_id=folder_id,
                auth_type=auth_type,
                token_file=token_file
            )
            if test_manager.authenticated:
                self.status_label.setText("Estado: ✅ Conectado")
                self.status_label.setStyleSheet("color: green;")
            else:
                self.status_label.setText("Estado: ⚠️ No autenticado")
                self.status_label.setStyleSheet("color: orange;")
        except:
            self.status_label.setText("Estado: ⚠️ Verificar configuración")
            self.status_label.setStyleSheet("color: orange;")
    
    def save_config(self):
        """Guarda la configuración"""
        creds_file = self.creds_path_edit.text().strip()
        folder_id = self.folder_id_edit.text().strip()
        
        if not creds_file:
            QMessageBox.warning(self, "Advertencia", "Por favor selecciona un archivo de credenciales")
            return
        
        if not folder_id:
            QMessageBox.warning(self, "Advertencia", "Por favor ingresa el Folder ID")
            return
        
        # Normalizar ruta de credenciales
        creds_path = Path(creds_file)
        if creds_path.is_absolute():
            # Si es absoluta, convertir a relativa si está dentro del proyecto
            project_root = Path(__file__).parent.parent  # trafficlab_pro/
            try:
                relative_path = creds_path.relative_to(project_root)
                creds_file = str(relative_path).replace("\\", "/")
            except ValueError:
                # Si está fuera del proyecto, mantener absoluta
                pass
        else:
            # Asegurar que empiece con trafficlab_pro/
            if not creds_file.startswith("trafficlab_pro"):
                creds_file = f"trafficlab_pro/{Path(creds_file).name}"
        
        # Guardar en configuración
        self.config.set("google_drive.credentials_file", creds_file)
        self.config.set("google_drive.folder_id", folder_id)
        self.config.set("google_drive.auth_type", self.auth_type)
        self.config.set("google_drive.token_file", "token.json")  # Para OAuth (relativo a trafficlab_pro/)
        
        QMessageBox.information(self, "Éxito", "Configuración guardada exitosamente")
        self.accept()
