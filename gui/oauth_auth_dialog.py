"""
Diálogo de autenticación OAuth 2.0 para Google Drive
"""

from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, 
    QPushButton, QMessageBox, QProgressBar
)
from PyQt6.QtCore import Qt, QThread, pyqtSignal
import webbrowser
import http.server
import socketserver
from urllib.parse import urlparse, parse_qs


class OAuthCallbackHandler(http.server.SimpleHTTPRequestHandler):
    """Maneja el callback de OAuth"""
    
    def __init__(self, *args, callback_queue=None, **kwargs):
        self.callback_queue = callback_queue
        super().__init__(*args, **kwargs)
    
    def do_GET(self):
        """Maneja la solicitud GET del callback"""
        parsed_path = urlparse(self.path)
        query_params = parse_qs(parsed_path.query)
        
        if 'code' in query_params:
            code = query_params['code'][0]
            # Enviar código al diálogo
            if self.callback_queue:
                self.callback_queue.put(code)
            
            # Responder al navegador
            self.send_response(200)
            self.send_header('Content-type', 'text/html; charset=utf-8')
            self.end_headers()
            html_content = """
            <html>
            <head>
                <title>Autorizaci&oacute;n Exitosa</title>
                <meta charset="utf-8">
            </head>
            <body style="font-family: Arial, sans-serif; text-align: center; padding: 50px;">
                <h1 style="color: green;">✅ Autorizaci&oacute;n exitosa</h1>
                <p>Puedes cerrar esta ventana y volver a la aplicaci&oacute;n.</p>
            </body>
            </html>
            """
            self.wfile.write(html_content.encode('utf-8'))
        else:
            self.send_response(400)
            self.send_header('Content-type', 'text/html; charset=utf-8')
            self.end_headers()
            self.wfile.write("<html><body>Error en la autorizaci&oacute;n</body></html>".encode('utf-8'))
    
    def log_message(self, format, *args):
        """Suprime los mensajes de log"""
        pass


class OAuthServerThread(QThread):
    """Hilo que ejecuta el servidor HTTP para recibir el callback"""
    
    code_received = pyqtSignal(str)
    
    def __init__(self, port=8080):
        super().__init__()
        self.port = port
        self.server = None
        self.callback_queue = None
        self.should_stop = False
    
    def run(self):
        """Ejecuta el servidor"""
        import queue
        self.callback_queue = queue.Queue()
        
        def handler_factory(callback_queue):
            def create_handler(*args, **kwargs):
                return OAuthCallbackHandler(*args, callback_queue=callback_queue, **kwargs)
            return create_handler
        
        try:
            with socketserver.TCPServer(("", self.port), handler_factory(self.callback_queue)) as httpd:
                self.server = httpd
                # Esperar un solo request
                httpd.timeout = 300  # 5 minutos máximo
                httpd.handle_request()
                
                # Obtener código si existe
                try:
                    code = self.callback_queue.get(timeout=1)
                    self.code_received.emit(code)
                except:
                    pass
        except Exception as e:
            print(f"Error en servidor OAuth: {e}")
    
    def stop(self):
        """Detiene el servidor"""
        self.should_stop = True
        if self.server:
            self.server.shutdown()


class OAuthAuthDialog(QDialog):
    """Diálogo para autenticación OAuth 2.0"""
    
    def __init__(self, drive_manager, parent=None):
        super().__init__(parent)
        self.drive_manager = drive_manager
        self.authorization_code = None
        self.server_thread = None
        self.setup_ui()
    
    def setup_ui(self):
        """Configura la interfaz"""
        self.setWindowTitle("Autenticación OAuth 2.0 - Google Drive")
        self.setMinimumWidth(600)
        self.setMinimumHeight(400)
        
        layout = QVBoxLayout()
        layout.setSpacing(15)
        
        # Título
        title = QLabel("Autenticación con Google Drive")
        title.setStyleSheet("font-size: 18px; font-weight: bold;")
        layout.addWidget(title)
        
        # Instrucciones
        instructions = QLabel(
            "1. Haz clic en 'Abrir Navegador' para autorizar la aplicación\n"
            "2. Inicia sesión con tu cuenta de Google\n"
            "3. Otorga los permisos necesarios\n"
            "4. Serás redirigido automáticamente"
        )
        instructions.setWordWrap(True)
        layout.addWidget(instructions)
        
        # Barra de progreso
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 0)  # Indeterminado
        self.progress_bar.setVisible(False)
        layout.addWidget(self.progress_bar)
        
        # Estado
        self.status_label = QLabel("Listo para autorizar")
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)
        
        # Botones
        buttons_layout = QHBoxLayout()
        
        self.open_browser_btn = QPushButton("🌐 Abrir Navegador")
        self.open_browser_btn.clicked.connect(self.start_oauth_flow)
        buttons_layout.addWidget(self.open_browser_btn)
        
        buttons_layout.addStretch()
        
        self.cancel_btn = QPushButton("Cancelar")
        self.cancel_btn.clicked.connect(self.reject)
        buttons_layout.addWidget(self.cancel_btn)
        
        layout.addLayout(buttons_layout)
        
        self.setLayout(layout)
    
    def start_oauth_flow(self):
        """Inicia el flujo OAuth"""
        self.open_browser_btn.setEnabled(False)
        self.progress_bar.setVisible(True)
        self.status_label.setText("Generando URL de autorización...")
        
        # Obtener URL de autorización
        auth_url = self.drive_manager.get_oauth_authorization_url()
        
        if not auth_url:
            QMessageBox.warning(
                self, 
                "Error", 
                "No se pudo generar la URL de autorización.\n"
                "Verifica que el archivo de credenciales OAuth esté configurado correctamente."
            )
            self.open_browser_btn.setEnabled(True)
            self.progress_bar.setVisible(False)
            return
        
        # Iniciar servidor para recibir callback
        self.status_label.setText("Iniciando servidor local...")
        self.server_thread = OAuthServerThread(port=8080)
        self.server_thread.code_received.connect(self.on_code_received)
        self.server_thread.start()
        
        # Abrir navegador
        self.status_label.setText("Abriendo navegador... Por favor, autoriza la aplicación.")
        webbrowser.open(auth_url)
    
    def on_code_received(self, code: str):
        """Maneja el código de autorización recibido"""
        self.status_label.setText("Procesando autorización...")
        self.authorization_code = code
        
        # Procesar autorización
        if self.drive_manager.handle_oauth_callback(code):
            self.status_label.setText("✅ Autorización exitosa!")
            QMessageBox.information(
                self,
                "Éxito",
                "Autenticación OAuth completada exitosamente.\n"
                "Ya puedes usar Google Drive desde la aplicación."
            )
            self.accept()
        else:
            self.status_label.setText("❌ Error en la autorización")
            QMessageBox.warning(
                self,
                "Error",
                "No se pudo completar la autorización.\n"
                "Por favor, intenta nuevamente."
            )
            self.open_browser_btn.setEnabled(True)
            self.progress_bar.setVisible(False)
    
    def reject(self):
        """Cancela el diálogo"""
        if self.server_thread:
            self.server_thread.stop()
        super().reject()
