"""
Sincronización con Google Drive
- Autenticación con Service Account o OAuth 2.0
- Subida/Bajada de modelos
- Verificación de versiones
"""

import os
import json
import re
import sys
import logging
from pathlib import Path
from typing import Dict, Optional, List
from datetime import datetime

logger = logging.getLogger(__name__)

# Función para obtener ruta base portable
def get_base_path():
    """Obtiene la ruta base del proyecto, compatible con PyInstaller"""
    if getattr(sys, 'frozen', False):
        # Ejecutando desde .exe
        # IMPORTANTE: Siempre usar el directorio del ejecutable para archivos persistentes
        # No usar _MEIPASS porque es temporal y se borra al cerrar la app
        # sys.executable apunta al .exe, así que .parent es el directorio del ejecutable
        exe_dir = Path(sys.executable).parent.resolve()
        return exe_dir
    else:
        # Ejecutando desde código fuente
        return Path(__file__).parent.parent.resolve()

try:
    from google.oauth2 import service_account
    from google.oauth2.credentials import Credentials as OAuthCredentials
    from google_auth_oauthlib.flow import InstalledAppFlow
    from google.auth.transport.requests import Request
    from googleapiclient.discovery import build
    from googleapiclient.http import MediaFileUpload
    from googleapiclient.errors import HttpError
    DRIVE_AVAILABLE = True
except ImportError:
    DRIVE_AVAILABLE = False
    print("⚠️  Google Drive API no disponible. Instala: pip install google-api-python-client google-auth google-auth-oauthlib")


class DriveManager:
    """Gestor de sincronización con Google Drive"""
    
    # Scopes necesarios para OAuth
    SCOPES = ['https://www.googleapis.com/auth/drive']
    
    def __init__(self, credentials_file: str = "credentials.json", folder_id: str = "", 
                 auth_type: str = "service_account", token_file: str = "token.json"):
        # Obtener ruta base del proyecto (trafficlab_pro/)
        # __file__ está en trafficlab_pro/core/cloud_sync.py
        # parent.parent = trafficlab_pro/
        project_root = get_base_path()
        
        # Si la ruta es relativa, hacerla relativa al proyecto
        creds_path = Path(credentials_file)
        if not creds_path.is_absolute():
            # Normalizar: remover "trafficlab_pro/" del inicio si está presente
            path_str = str(creds_path).replace("\\", "/")
            if path_str.startswith("trafficlab_pro/"):
                path_str = path_str[len("trafficlab_pro/"):]
            
            # project_root ya es trafficlab_pro/, solo agregar el path restante
            if path_str:
                self.credentials_file = project_root / path_str
            else:
                # Si solo es el nombre del archivo
                self.credentials_file = project_root / creds_path.name
        else:
            self.credentials_file = creds_path
        
        # Normalizar ruta de token (para OAuth)
        # IMPORTANTE: En .exe, debe guardarse en el directorio del ejecutable
        token_path = Path(token_file)
        if not token_path.is_absolute():
            path_str = str(token_path).replace("\\", "/")
            if path_str.startswith("trafficlab_pro/"):
                path_str = path_str[len("trafficlab_pro/"):]
            
            # Siempre usar project_root (directorio del ejecutable en .exe)
            if path_str:
                self.token_file = project_root / path_str
            else:
                self.token_file = project_root / token_path.name
        else:
            self.token_file = token_path
        
        # Asegurar que el token_file siempre esté en el directorio del ejecutable cuando se ejecuta desde .exe
        if getattr(sys, 'frozen', False):
            # Forzar que el token esté en el directorio del ejecutable
            exe_dir = Path(sys.executable).parent.resolve()
            if self.token_file.parent != exe_dir:
                self.token_file = exe_dir / self.token_file.name
                print(f"🔧 [DriveManager] Token ajustado a: {self.token_file}")
        
        self.folder_id = folder_id
        self.auth_type = auth_type  # "service_account" o "oauth"
        self.service = None
        self.authenticated = False
        
        if DRIVE_AVAILABLE:
            self._authenticate()
    
    def _authenticate(self):
        """Autentica con Google Drive usando Service Account o OAuth 2.0"""
        if self.auth_type == "oauth":
            return self._authenticate_oauth()
        else:
            return self._authenticate_service_account()
    
    def _authenticate_service_account(self):
        """Autentica con Service Account"""
        if not self.credentials_file.exists():
            print(f"❌ Archivo de credenciales no encontrado: {self.credentials_file}")
            print("💡 Crea un Service Account en Google Cloud Console y descarga el JSON")
            self.authenticated = False
            return False
        
        try:
            credentials = service_account.Credentials.from_service_account_file(
                str(self.credentials_file),
                scopes=self.SCOPES
            )
            self.service = build('drive', 'v3', credentials=credentials)
            self.authenticated = True
            print("✅ Autenticado con Google Drive (Service Account)")
            return True
        except Exception as e:
            print(f"❌ Error al autenticar: {e}")
            self.authenticated = False
            return False
    
    def _authenticate_oauth(self):
        """Autentica con OAuth 2.0"""
        creds = None
        
        # Debug: mostrar ruta del token
        print(f"🔍 Buscando token en: {self.token_file}")
        print(f"🔍 Token existe: {self.token_file.exists()}")
        
        # Cargar token existente si existe
        if self.token_file.exists():
            try:
                creds = OAuthCredentials.from_authorized_user_file(
                    str(self.token_file), self.SCOPES
                )
                print(f"✅ Token cargado desde: {self.token_file}")
            except Exception as e:
                print(f"⚠️  Error al cargar token: {e}")
        
        # Si no hay credenciales válidas, solicitar autorización
        if not creds or not creds.valid:
            if creds and creds.expired and creds.refresh_token:
                # Renovar token expirado
                try:
                    creds.refresh(Request())
                    # Guardar token renovado
                    self.token_file.parent.mkdir(parents=True, exist_ok=True)
                    with open(self.token_file, 'w') as token:
                        token.write(creds.to_json())
                    print(f"✅ Token renovado y guardado en: {self.token_file}")
                except Exception as e:
                    print(f"⚠️  Error al renovar token: {e}")
                    creds = None
            
            if not creds:
                # Necesita autorización inicial - no autenticar automáticamente
                # El usuario debe usar el diálogo OAuth
                print(f"⚠️  No hay token OAuth válido en: {self.token_file}")
                print("💡 Usa el diálogo de autenticación para obtener un token.")
                self.authenticated = False
                return False
        
        try:
            self.service = build('drive', 'v3', credentials=creds)
            self.authenticated = True
            print("✅ Autenticado con Google Drive (OAuth 2.0)")
            return True
        except Exception as e:
            print(f"❌ Error al autenticar: {e}")
            self.authenticated = False
            return False
    
    def get_oauth_authorization_url(self) -> Optional[str]:
        """
        Obtiene la URL de autorización OAuth (para usar en navegador externo)
        Retorna None si no está configurado OAuth
        """
        if self.auth_type != "oauth" or not self.credentials_file.exists():
            return None
        
        try:
            flow = InstalledAppFlow.from_client_secrets_file(
                str(self.credentials_file), self.SCOPES
            )
            flow.redirect_uri = 'http://localhost:8080/'
            authorization_url, _ = flow.authorization_url(
                access_type='offline',
                include_granted_scopes='true',
                prompt='consent'
            )
            return authorization_url
        except Exception as e:
            print(f"❌ Error al generar URL de autorización: {e}")
            return None
    
    def handle_oauth_callback(self, authorization_code: str) -> bool:
        """
        Maneja el código de autorización OAuth y completa el flujo
        """
        if self.auth_type != "oauth" or not self.credentials_file.exists():
            return False
        
        try:
            flow = InstalledAppFlow.from_client_secrets_file(
                str(self.credentials_file), self.SCOPES
            )
            flow.redirect_uri = 'http://localhost:8080/'
            
            # Intercambiar código por token
            flow.fetch_token(code=authorization_code)
            creds = flow.credentials
            
            # Guardar credenciales para uso futuro
            # IMPORTANTE: Asegurar que el directorio existe
            self.token_file.parent.mkdir(parents=True, exist_ok=True)
            
            # Guardar token
            with open(self.token_file, 'w') as token:
                token.write(creds.to_json())
            
            print(f"✅ Token guardado en: {self.token_file}")
            
            # Crear servicio
            self.service = build('drive', 'v3', credentials=creds)
            self.authenticated = True
            print("✅ Autenticado con Google Drive (OAuth 2.0)")
            return True
        except Exception as e:
            print(f"❌ Error al procesar autorización: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def test_connection(self) -> tuple[bool, str]:
        """
        Prueba la conexión con Google Drive
        
        Returns:
            Tupla (success: bool, message: str)
        """
        if not DRIVE_AVAILABLE:
            return False, "Google Drive API no está disponible. Instala: pip install google-api-python-client google-auth"
        
        if not self.credentials_file.exists():
            return False, f"Archivo de credenciales no encontrado: {self.credentials_file}"
        
        try:
            # Intentar autenticar
            auth_result = self._authenticate()
            if not auth_result:
                return False, "No se pudo autenticar con las credenciales proporcionadas"
            
            if not self.authenticated:
                return False, "Autenticación falló"
            
            # Si hay folder_id, verificar acceso
            if self.folder_id:
                try:
                    # Verificar si es un Shared Drive
                    is_shared = self._is_shared_drive(self.folder_id)
                    drive_type = "Unidad Compartida (Shared Drive)" if is_shared else "Carpeta compartida"
                    
                    # Intentar listar archivos en la carpeta para verificar acceso
                    results = self.service.files().list(
                        q=f"'{self.folder_id}' in parents",
                        fields="files(id, name)",
                        pageSize=1,
                        supportsAllDrives=True,
                        includeItemsFromAllDrives=True
                    ).execute()
                    
                    if not is_shared:
                        return True, f"Conexión exitosa. Acceso verificado a la carpeta.\n⚠️ NOTA: Las Service Accounts requieren un Shared Drive para subir archivos.\n   Si encuentras errores al subir, crea una 'Unidad Compartida' en Google Drive."
                    return True, f"Conexión exitosa. Acceso verificado a la {drive_type}."
                except HttpError as e:
                    if e.resp.status == 404:
                        return False, f"Folder ID no encontrado o sin acceso: {self.folder_id}"
                    elif e.resp.status == 403:
                        return False, f"Sin permisos para acceder a la carpeta: {self.folder_id}"
                    else:
                        return False, f"Error al acceder a la carpeta: {str(e)}"
                except Exception as e:
                    return False, f"Error al verificar acceso: {str(e)}"
            else:
                return True, "Autenticación exitosa (sin folder_id configurado)"
                
        except Exception as e:
            return False, f"Error al probar conexión: {str(e)}"
    
    def get_connection_status(self) -> Dict[str, any]:
        """
        Obtiene el estado actual de la conexión
        
        Returns:
            Diccionario con estado de la conexión
        """
        return {
            'authenticated': self.authenticated,
            'has_credentials': self.credentials_file.exists() if self.credentials_file else False,
            'has_folder_id': bool(self.folder_id),
            'drive_available': DRIVE_AVAILABLE
        }
    
    def check_best_model(self, folder_id: Optional[str] = None) -> Optional[str]:
        """
        Busca el mejor modelo en Drive y lo descarga si es mejor que el local
        
        Returns:
            Ruta del modelo descargado o None
        """
        if not self.authenticated:
            print("⚠️  No autenticado con Google Drive")
            return None
        
        folder_id = folder_id or self.folder_id
        if not folder_id:
            print("⚠️  No se especificó folder_id")
            return None
        
        try:
            # Listar archivos en la carpeta
            results = self.service.files().list(
                q=f"'{folder_id}' in parents and mimeType='application/octet-stream'",
                fields="files(id, name, modifiedTime)",
                supportsAllDrives=True,
                includeItemsFromAllDrives=True
            ).execute()
            
            files = results.get('files', [])
            if not files:
                print("📭 No se encontraron modelos en Drive")
                return None
            
            # Buscar el mejor modelo (mayor mAP50 en el nombre)
            best_file = None
            best_map50 = -1.0
            
            for file in files:
                # Extraer mAP50 del nombre: yolo11l_v5_mAP0.89_juan.pt
                match = re.search(r'mAP([\d.]+)', file['name'])
                if match:
                    map50 = float(match.group(1))
                    if map50 > best_map50:
                        best_map50 = map50
                        best_file = file
            
            if not best_file:
                print("⚠️  No se encontró modelo con formato válido")
                return None
            
            print(f"📥 Mejor modelo encontrado en Drive: {best_file['name']} (mAP50: {best_map50:.3f})")
            
            # Comparar con modelo local si existe
            local_models = self._find_local_models()
            if local_models:
                best_local = max(local_models, key=lambda x: x.get('map50', 0))
                if best_local.get('map50', 0) >= best_map50:
                    print(f"✅ Modelo local es mejor o igual (mAP50: {best_local.get('map50', 0):.3f})")
                    return None
            
            # Descargar modelo
            return self._download_file(best_file['id'], best_file['name'])
            
        except HttpError as e:
            print(f"❌ Error de API: {e}")
            return None
        except Exception as e:
            print(f"❌ Error al buscar modelo: {e}")
            return None
    
    def _find_local_models(self) -> List[Dict]:
        """Encuentra modelos locales y extrae sus métricas"""
        from .model_manager import ModelManager
        manager = ModelManager()
        models = manager.scan_models()
        return [{'path': m['path'], 'map50': m.get('map50')} for m in models if m.get('map50')]
    
    def _download_file(self, file_id: str, filename: str) -> Optional[str]:
        """Descarga un archivo de Drive"""
        try:
            from googleapiclient.http import MediaIoBaseDownload
            import io
            
            request = self.service.files().get_media(fileId=file_id)
            
            # Guardar en carpeta modelos_compartidos
            output_dir = Path("modelos_compartidos")
            output_dir.mkdir(exist_ok=True)
            output_path = output_dir / filename
            
            fh = io.FileIO(str(output_path), 'wb')
            downloader = MediaIoBaseDownload(fh, request)
            done = False
            
            while done is False:
                status, done = downloader.next_chunk()
                if status:
                    print(f"   Descargando: {int(status.progress() * 100)}%")
            
            fh.close()
            print(f"✅ Modelo descargado: {output_path}")
            return str(output_path)
            
        except Exception as e:
            print(f"❌ Error al descargar: {e}")
            return None
    
    def upload_results(self, model_path: str, metrics_dict: Dict, user_name: str = "usuario") -> bool:
        """
        Sube un modelo a Drive con metadata en el nombre
        
        Args:
            model_path: Ruta al archivo .pt
            metrics_dict: Diccionario con métricas (map50, map50_95, etc.)
            user_name: Nombre del usuario que entrenó el modelo
        
        Returns:
            True si se subió exitosamente
        """
        if not self.authenticated:
            print("⚠️  No autenticado con Google Drive")
            return False
        
        folder_id = self.folder_id
        if not folder_id:
            print("⚠️  No se especificó folder_id")
            return False
        
        model_path = Path(model_path)
        if not model_path.exists():
            print(f"❌ Modelo no encontrado: {model_path}")
            return False
        
        try:
            # Obtener versión (número de modelos en Drive + 1)
            version = self._get_next_version(folder_id)
            
            # Extraer mAP50
            map50 = metrics_dict.get('map50', 0.0)
            
            # Crear nombre: yolo11l_v{version}_mAP{score}_{usuario}.pt
            model_name = model_path.stem
            if 'yolo' in model_name.lower():
                base_name = model_name.split('_')[0] if '_' in model_name else 'yolo11l'
            else:
                base_name = 'yolo11l'
            
            new_filename = f"{base_name}_v{version}_mAP{map50:.3f}_{user_name}.pt"
            
            # Metadata del archivo
            file_metadata = {
                'name': new_filename,
                'parents': [folder_id]
            }
            
            # Subir archivo
            media = MediaFileUpload(
                str(model_path),
                mimetype='application/octet-stream',
                resumable=True
            )
            
            print(f"📤 Subiendo modelo: {new_filename}")
            file = self.service.files().create(
                body=file_metadata,
                media_body=media,
                fields='id',
                supportsAllDrives=True
            ).execute()
            
            print(f"✅ Modelo subido exitosamente: {file.get('id')}")
            
            # Crear archivo de metadata JSON
            metadata_file = {
                'model_id': file.get('id'),
                'filename': new_filename,
                'original_path': str(model_path),
                'version': version,
                'metrics': metrics_dict,
                'user': user_name,
                'uploaded_at': datetime.now().isoformat()
            }
            
            # Subir metadata como JSON (guardar temporalmente)
            metadata_filename = new_filename.replace('.pt', '_metadata.json')
            import tempfile
            with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as tmp_file:
                json.dump(metadata_file, tmp_file, indent=2, ensure_ascii=False)
                tmp_path = tmp_file.name
            
            try:
                metadata_media = MediaFileUpload(
                    tmp_path,
                    mimetype='application/json',
                    resumable=True
                )
                metadata_file_obj = {
                    'name': metadata_filename,
                    'parents': [folder_id]
                }
                
                self.service.files().create(
                    body=metadata_file_obj,
                    media_body=metadata_media,
                    fields='id',
                    supportsAllDrives=True
                ).execute()
            finally:
                # Limpiar archivo temporal
                import os
                if os.path.exists(tmp_path):
                    os.unlink(tmp_path)
            
            return True
            
        except HttpError as e:
            print(f"❌ Error de API: {e}")
            return False
        except Exception as e:
            print(f"❌ Error al subir modelo: {e}")
            return False
    
    def _get_next_version(self, folder_id: str) -> int:
        """Obtiene el siguiente número de versión"""
        try:
            results = self.service.files().list(
                q=f"'{folder_id}' in parents",
                fields="files(name)",
                supportsAllDrives=True,
                includeItemsFromAllDrives=True
            ).execute()
            
            files = results.get('files', [])
            versions = []
            
            for file in files:
                match = re.search(r'_v(\d+)_', file['name'])
                if match:
                    versions.append(int(match.group(1)))
            
            return max(versions) + 1 if versions else 1
            
        except Exception:
            return 1
    
    def sync_models(self) -> Dict[str, int]:
        """
        Sincroniza modelos entre local y Drive
        
        Returns:
            Diccionario con estadísticas de sincronización
        """
        stats = {'downloaded': 0, 'uploaded': 0, 'errors': 0}
        
        if not self.authenticated:
            print("⚠️  No autenticado con Google Drive")
            return stats
        
        # Intentar descargar mejor modelo
        try:
            downloaded = self.check_best_model()
            if downloaded:
                stats['downloaded'] = 1
        except Exception as e:
            print(f"❌ Error en sincronización: {e}")
            stats['errors'] += 1
        
        return stats
    
    # ==================== GESTIÓN DE CARPETAS ====================
    
    def get_folder_id_by_name(self, folder_name: str, parent_id: Optional[str] = None) -> Optional[str]:
        """
        Busca una carpeta por nombre dentro de una carpeta padre
        
        Args:
            folder_name: Nombre de la carpeta a buscar
            parent_id: ID de la carpeta padre (None = usar folder_id raíz)
        
        Returns:
            ID de la carpeta encontrada o None
        """
        if not self.authenticated:
            return None
        
        parent_id = parent_id or self.folder_id
        if not parent_id:
            return None
        
        try:
            # Buscar carpeta por nombre
            query = f"'{parent_id}' in parents and name='{folder_name}' and mimeType='application/vnd.google-apps.folder' and trashed=false"
            results = self.service.files().list(
                q=query,
                fields="files(id, name)",
                pageSize=1,
                supportsAllDrives=True,
                includeItemsFromAllDrives=True
            ).execute()
            
            files = results.get('files', [])
            if files:
                return files[0]['id']
            return None
        except Exception as e:
            print(f"❌ Error al buscar carpeta: {e}")
            return None
    
    def create_folder_if_not_exists(self, folder_name: str, parent_id: Optional[str] = None) -> Optional[str]:
        """
        Crea una carpeta si no existe
        
        Args:
            folder_name: Nombre de la carpeta
            parent_id: ID de la carpeta padre (None = usar folder_id raíz)
        
        Returns:
            ID de la carpeta (existente o creada)
        """
        if not self.authenticated:
            return None
        
        parent_id = parent_id or self.folder_id
        if not parent_id:
            return None
        
        # Verificar si ya existe
        existing_id = self.get_folder_id_by_name(folder_name, parent_id)
        if existing_id:
            return existing_id
        
        # Crear carpeta
        try:
            file_metadata = {
                'name': folder_name,
                'mimeType': 'application/vnd.google-apps.folder',
                'parents': [parent_id]
            }
            file = self.service.files().create(
                body=file_metadata,
                fields='id',
                supportsAllDrives=True
            ).execute()
            print(f"✅ Carpeta creada: {folder_name} (ID: {file.get('id')})")
            return file.get('id')
        except Exception as e:
            print(f"❌ Error al crear carpeta: {e}")
            return None
    
    # ==================== GESTIÓN DE VIDEOS ====================
    
    def _is_shared_drive(self, folder_id: str) -> bool:
        """
        Verifica si una carpeta está en un Shared Drive
        
        Args:
            folder_id: ID de la carpeta a verificar
        
        Returns:
            True si está en un Shared Drive, False en caso contrario
        """
        try:
            file_info = self.service.files().get(
                fileId=folder_id,
                fields='driveId,capabilities',
                supportsAllDrives=True
            ).execute()
            # Si tiene driveId, está en un Shared Drive
            return 'driveId' in file_info and file_info['driveId'] is not None
        except:
            return False
    
    def upload_video(self, video_path: str, folder_name: str = "Videos") -> Optional[str]:
        """
        Sube un video a Drive
        
        Args:
            video_path: Ruta local del video
            folder_name: Nombre de la carpeta en Drive (por defecto "Videos")
        
        Returns:
            ID del archivo subido o None
        """
        if not self.authenticated:
            print("⚠️  No autenticado con Google Drive")
            return None
        
        if not self.folder_id:
            print("⚠️  No se especificó folder_id")
            return None
        
        video_path = Path(video_path)
        if not video_path.exists():
            print(f"❌ Video no encontrado: {video_path}")
            return None
        
        try:
            # Verificar si la carpeta raíz está en un Shared Drive
            is_shared = self._is_shared_drive(self.folder_id)
            
            # Obtener o crear carpeta de videos
            videos_folder_id = self.create_folder_if_not_exists(folder_name, self.folder_id)
            if not videos_folder_id:
                print(f"❌ No se pudo crear/obtener carpeta: {folder_name}")
                return None
            
            # Verificar si el video ya existe
            query = f"'{videos_folder_id}' in parents and name='{video_path.name}' and mimeType!='application/vnd.google-apps.folder' and trashed=false"
            results = self.service.files().list(
                q=query,
                fields="files(id, name)",
                pageSize=1,
                supportsAllDrives=True,
                includeItemsFromAllDrives=True
            ).execute()
            files = results.get('files', [])
            if files:
                print(f"⚠️  Video ya existe en Drive: {video_path.name}")
                return files[0]['id']
            
            # Subir video
            file_metadata = {
                'name': video_path.name,
                'parents': [videos_folder_id]
            }
            
            # Detectar mime type
            suffix_lower = video_path.suffix.lower()
            mime_type = 'video/mp4'
            if suffix_lower == '.avi':
                mime_type = 'video/x-msvideo'
            elif suffix_lower == '.mov':
                mime_type = 'video/quicktime'
            # .MP4 (mayúsculas) también es video/mp4
            
            media = MediaFileUpload(
                str(video_path),
                mimetype=mime_type,
                resumable=True
            )
            
            print(f"📤 Subiendo video: {video_path.name}")
            file = self.service.files().create(
                body=file_metadata,
                media_body=media,
                fields='id',
                supportsAllDrives=True
            ).execute()
            
            print(f"✅ Video subido exitosamente: {file.get('id')}")
            return file.get('id')
            
        except HttpError as e:
            error_details = str(e)
            if "storageQuotaExceeded" in error_details or "403" in error_details:
                print(f"❌ Error: Las Service Accounts no tienen cuota de almacenamiento propia.")
                print(f"")
                print(f"💡 SOLUCIÓN REQUERIDA:")
                print(f"   1. Crea una 'Unidad Compartida' (Shared Drive) en Google Drive")
                print(f"   2. Comparte la unidad con el email de la Service Account (permisos de Editor)")
                print(f"   3. Usa el ID de la Unidad Compartida como 'folder_id' en la configuración")
                print(f"")
                print(f"   📖 Pasos detallados:")
                print(f"      - Abre Google Drive → 'Unidades compartidas' → 'Nueva unidad compartida'")
                print(f"      - Nombre: 'TrafficLab Pro'")
                print(f"      - Compartir con: [email de tu Service Account] (Editor)")
                print(f"      - Obtén el ID de la URL: https://drive.google.com/drive/folders/XXXXX")
                print(f"      - Usa ese ID en la configuración de Drive")
            else:
                print(f"❌ Error de API al subir video: {e}")
            return None
        except Exception as e:
            print(f"❌ Error al subir video: {e}")
            return None
    
    def list_videos(self, folder_name: str = "Videos") -> List[Dict]:
        """
        Lista videos en Drive
        
        Args:
            folder_name: Nombre de la carpeta en Drive
        
        Returns:
            Lista de diccionarios con información de videos
        """
        if not self.authenticated:
            return []
        
        if not self.folder_id:
            return []
        
        try:
            # Obtener carpeta de videos
            videos_folder_id = self.get_folder_id_by_name(folder_name, self.folder_id)
            if not videos_folder_id:
                return []
            
            # Listar archivos de video
            video_mime_types = [
                'video/mp4',
                'video/x-msvideo',
                'video/quicktime',
                'video/x-matroska'
            ]
            
            query_parts = [f"'{videos_folder_id}' in parents", "trashed=false"]
            query_parts.append("mimeType!='application/vnd.google-apps.folder'")
            query_parts.append("(" + " or ".join([f"mimeType='{m}'" for m in video_mime_types]) + ")")
            
            query = " and ".join(query_parts)
            
            results = self.service.files().list(
                q=query,
                fields="files(id, name, size, modifiedTime, mimeType)",
                orderBy="modifiedTime desc",
                supportsAllDrives=True,
                includeItemsFromAllDrives=True
            ).execute()
            
            files = results.get('files', [])
            videos = []
            
            for file in files:
                # Obtener estado del video
                status_info = self._get_video_status(file['name'])
                
                videos.append({
                    'id': file['id'],
                    'name': file['name'],
                    'size': int(file.get('size', 0)),
                    'modified': file.get('modifiedTime', ''),
                    'status': status_info.get('status', 'pendiente'),
                    'processed_by': status_info.get('processed_by', ''),
                    'processed_at': status_info.get('processed_at', ''),
                    'frames_extracted': status_info.get('frames_extracted', 0)
                })
            
            return videos
            
        except Exception as e:
            print(f"❌ Error al listar videos: {e}")
            return []
    
    def download_video(self, file_id: str, output_path: str) -> bool:
        """
        Descarga un video desde Drive
        
        Args:
            file_id: ID del archivo en Drive
            output_path: Ruta donde guardar el video
        
        Returns:
            True si se descargó exitosamente
        """
        if not self.authenticated:
            return False
        
        try:
            from googleapiclient.http import MediaIoBaseDownload
            import io
            
            request = self.service.files().get_media(fileId=file_id)
            
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            fh = io.FileIO(str(output_path), 'wb')
            downloader = MediaIoBaseDownload(fh, request)
            done = False
            
            while done is False:
                status, done = downloader.next_chunk()
                if status:
                    print(f"   Descargando: {int(status.progress() * 100)}%")
            
            fh.close()
            print(f"✅ Video descargado: {output_path}")
            return True
            
        except Exception as e:
            print(f"❌ Error al descargar video: {e}")
            return False
    
    def delete_video(self, file_id: str) -> bool:
        """
        Elimina un video de Drive
        
        Args:
            file_id: ID del archivo a eliminar
        
        Returns:
            True si se eliminó exitosamente
        """
        if not self.authenticated:
            return False
        
        try:
            self.service.files().delete(fileId=file_id, supportsAllDrives=True).execute()
            print(f"✅ Video eliminado de Drive")
            return True
        except Exception as e:
            print(f"❌ Error al eliminar video: {e}")
            return False
    
    # ==================== GESTIÓN DE DATASETS ====================
    
    def upload_dataset(self, dataset_path: str, version: str, folder_name: str = "Datasets") -> Optional[str]:
        """
        Sube un dataset completo a Drive como archivo ZIP
        
        Args:
            dataset_path: Ruta local de la carpeta del dataset
            version: Versión del dataset (ej: "v1", "v2")
            folder_name: Nombre de la carpeta en Drive
        
        Returns:
            ID del archivo ZIP subido o None
        """
        if not self.authenticated:
            return None
        
        if not self.folder_id:
            return None
        
        dataset_path = Path(dataset_path)
        if not dataset_path.exists():
            print(f"❌ Dataset no encontrado: {dataset_path}")
            return None
        
        try:
            import shutil
            import tempfile
            
            # Crear ZIP temporal
            zip_name = f"dataset_{version}.zip"
            temp_dir = tempfile.mkdtemp()
            zip_path = Path(temp_dir) / zip_name
            
            print(f"📦 Creando ZIP del dataset: {dataset_path}")
            shutil.make_archive(
                str(zip_path.with_suffix('')),
                'zip',
                str(dataset_path)
            )
            
            # Obtener o crear carpeta de datasets
            datasets_folder_id = self.create_folder_if_not_exists(folder_name, self.folder_id)
            if not datasets_folder_id:
                return None
            
            # Subir ZIP
            file_metadata = {
                'name': zip_name,
                'parents': [datasets_folder_id]
            }
            
            media = MediaFileUpload(
                str(zip_path),
                mimetype='application/zip',
                resumable=True
            )
            
            print(f"📤 Subiendo dataset: {zip_name}")
            file = self.service.files().create(
                body=file_metadata,
                media_body=media,
                fields='id',
                supportsAllDrives=True
            ).execute()
            
            # Limpiar archivo temporal
            shutil.rmtree(temp_dir, ignore_errors=True)
            
            print(f"✅ Dataset subido exitosamente: {file.get('id')}")
            return file.get('id')
            
        except HttpError as e:
            error_details = str(e)
            if "storageQuotaExceeded" in error_details or "403" in error_details:
                print(f"❌ Error: Las Service Accounts no tienen cuota de almacenamiento propia.")
                print(f"")
                print(f"💡 SOLUCIÓN REQUERIDA:")
                print(f"   1. Crea una 'Unidad Compartida' (Shared Drive) en Google Drive")
                print(f"   2. Comparte la unidad con el email de la Service Account (permisos de Editor)")
                print(f"   3. Usa el ID de la Unidad Compartida como 'folder_id' en la configuración")
                print(f"")
                print(f"   📖 Pasos detallados:")
                print(f"      - Abre Google Drive → 'Unidades compartidas' → 'Nueva unidad compartida'")
                print(f"      - Nombre: 'TrafficLab Pro'")
                print(f"      - Compartir con: [email de tu Service Account] (Editor)")
                print(f"      - Obtén el ID de la URL: https://drive.google.com/drive/folders/XXXXX")
                print(f"      - Usa ese ID en la configuración de Drive")
            else:
                print(f"❌ Error de API al subir dataset: {e}")
            return None
        except Exception as e:
            print(f"❌ Error al subir dataset: {e}")
            return None
    
    def list_datasets(self, folder_name: str = "Datasets") -> List[Dict]:
        """
        Lista datasets disponibles en Drive
        
        Args:
            folder_name: Nombre de la carpeta en Drive
        
        Returns:
            Lista de diccionarios con información de datasets
        """
        if not self.authenticated:
            return []
        
        if not self.folder_id:
            return []
        
        try:
            datasets_folder_id = self.get_folder_id_by_name(folder_name, self.folder_id)
            if not datasets_folder_id:
                return []
            
            query = f"'{datasets_folder_id}' in parents and mimeType='application/zip' and trashed=false"
            results = self.service.files().list(
                q=query,
                fields="files(id, name, size, modifiedTime)",
                orderBy="modifiedTime desc",
                supportsAllDrives=True,
                includeItemsFromAllDrives=True
            ).execute()
            
            files = results.get('files', [])
            datasets = []
            
            for file in files:
                # Extraer versión del nombre
                version_match = re.search(r'v(\d+)', file['name'])
                version = version_match.group(1) if version_match else "unknown"
                
                datasets.append({
                    'id': file['id'],
                    'name': file['name'],
                    'version': version,
                    'size': int(file.get('size', 0)),
                    'modified': file.get('modifiedTime', '')
                })
            
            return datasets
            
        except Exception as e:
            print(f"❌ Error al listar datasets: {e}")
            return []
    
    def download_dataset(self, dataset_id: str, output_path: str) -> bool:
        """
        Descarga y extrae un dataset desde Drive
        
        Args:
            dataset_id: ID del archivo ZIP en Drive
            output_path: Ruta donde extraer el dataset
        
        Returns:
            True si se descargó y extrajo exitosamente
        """
        if not self.authenticated:
            return False
        
        try:
            import shutil
            import tempfile
            import zipfile
            
            # Descargar a archivo temporal
            temp_dir = tempfile.mkdtemp()
            zip_path = Path(temp_dir) / "dataset.zip"
            
            if not self._download_file_to_path(dataset_id, str(zip_path)):
                return False
            
            # Extraer ZIP
            output_path = Path(output_path)
            output_path.mkdir(parents=True, exist_ok=True)
            
            print(f"📦 Extrayendo dataset...")
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall(output_path)
            
            # Limpiar
            shutil.rmtree(temp_dir, ignore_errors=True)
            
            print(f"✅ Dataset extraído: {output_path}")
            return True
            
        except Exception as e:
            print(f"❌ Error al descargar dataset: {e}")
            return False
    
    def _download_file_to_path(self, file_id: str, output_path: str) -> bool:
        """Helper para descargar archivo a ruta específica con manejo de errores"""
        import time
        max_retries = 3
        retry_delay = 1
        
        for attempt in range(max_retries):
            try:
                from googleapiclient.http import MediaIoBaseDownload
                import io
                import ssl
                
                # Configurar SSL context si es necesario
                try:
                    request = self.service.files().get_media(fileId=file_id)
                except Exception as ssl_error:
                    if 'SSL' in str(ssl_error) or 'ssl' in str(ssl_error).lower():
                        logger.warning(f"Error SSL en intento {attempt + 1}, reintentando...")
                        if attempt < max_retries - 1:
                            time.sleep(retry_delay * (attempt + 1))
                            continue
                    raise
                
                output_path = Path(output_path)
                output_path.parent.mkdir(parents=True, exist_ok=True)
                
                # Intentar abrir archivo con manejo de bloqueo
                try:
                    fh = io.FileIO(str(output_path), 'wb')
                except (OSError, PermissionError) as e:
                    if attempt < max_retries - 1:
                        logger.warning(f"Archivo bloqueado en intento {attempt + 1}, esperando...")
                        time.sleep(retry_delay * (attempt + 1))
                        continue
                    raise
                
                downloader = MediaIoBaseDownload(fh, request)
                done = False
                
                while done is False:
                    status, done = downloader.next_chunk()
                
                fh.close()
                return True
                
            except ssl.SSLError as e:
                logger.error(f"Error SSL al descargar archivo (intento {attempt + 1}/{max_retries}): {e}")
                if attempt < max_retries - 1:
                    time.sleep(retry_delay * (attempt + 1))
                    continue
                print(f"❌ Error SSL al descargar archivo después de {max_retries} intentos: {e}")
                return False
            except (OSError, PermissionError) as e:
                logger.error(f"Error de acceso al archivo (intento {attempt + 1}/{max_retries}): {e}")
                if attempt < max_retries - 1:
                    time.sleep(retry_delay * (attempt + 1))
                    continue
                print(f"❌ Error al acceder al archivo después de {max_retries} intentos: {e}")
                return False
            except Exception as e:
                logger.error(f"Error inesperado al descargar archivo (intento {attempt + 1}/{max_retries}): {e}")
                if attempt < max_retries - 1:
                    time.sleep(retry_delay * (attempt + 1))
                    continue
                print(f"❌ Error al descargar archivo después de {max_retries} intentos: {e}")
                return False
        
        return False
    
    # ==================== TRACKING DE VIDEOS PROCESADOS ====================
    
    def get_videos_status(self) -> Dict[str, Dict]:
        """
        Lee el archivo videos_status.json desde Drive con manejo robusto de errores SSL
        
        Returns:
            Diccionario con estado de videos
        """
        if not self.authenticated or not self.folder_id:
            return {"videos": {}, "last_sync": ""}
        
        import time
        import ssl
        import tempfile
        max_retries = 3
        retry_delay = 2
        
        for attempt in range(max_retries):
            try:
                # Buscar archivo videos_status.json con manejo de SSL
                query = f"'{self.folder_id}' in parents and name='videos_status.json' and trashed=false"
                
                try:
                    results = self.service.files().list(
                        q=query,
                        fields="files(id)",
                        pageSize=1,
                        supportsAllDrives=True,
                        includeItemsFromAllDrives=True
                    ).execute()
                except ssl.SSLError as ssl_err:
                    logger.warning(f"Error SSL al buscar videos_status.json (intento {attempt + 1}/{max_retries}): {ssl_err}")
                    if attempt < max_retries - 1:
                        time.sleep(retry_delay * (attempt + 1))
                        continue
                    logger.error(f"Error SSL persistente después de {max_retries} intentos")
                    return {"videos": {}, "last_sync": ""}
                except Exception as api_err:
                    # Si es un error de API pero no SSL, puede ser problema de autenticación
                    if "SSL" in str(api_err) or "ssl" in str(api_err).lower():
                        logger.warning(f"Error relacionado con SSL (intento {attempt + 1}/{max_retries}): {api_err}")
                        if attempt < max_retries - 1:
                            time.sleep(retry_delay * (attempt + 1))
                            continue
                    logger.error(f"Error al buscar videos_status.json: {api_err}")
                    return {"videos": {}, "last_sync": ""}
                
                files = results.get('files', [])
                if not files:
                    # Crear archivo inicial
                    return {"videos": {}, "last_sync": datetime.now().isoformat()}
                
                # Descargar y leer JSON
                temp_file = tempfile.NamedTemporaryFile(mode='w+', suffix='.json', delete=False)
                temp_path = temp_file.name
                temp_file.close()
                
                if self._download_file_to_path(files[0]['id'], temp_path):
                    # Intentar leer con diferentes encodings si falla UTF-8
                    status = None
                    encodings = ['utf-8', 'utf-8-sig', 'latin-1', 'cp1252']
                    for encoding in encodings:
                        try:
                            with open(temp_path, 'r', encoding=encoding, errors='replace') as f:
                                status = json.load(f)
                            break
                        except (UnicodeDecodeError, json.JSONDecodeError):
                            continue
                    
                    if status is None:
                        logger.warning(f"No se pudo leer videos_status.json con ningún encoding, creando nuevo")
                        status = {"videos": {}, "last_sync": datetime.now().isoformat()}
                    
                    # Limpiar archivo temporal con manejo de errores
                    try:
                        os.unlink(temp_path)
                    except (OSError, PermissionError) as e:
                        logger.warning(f"No se pudo eliminar archivo temporal {temp_path}: {e}")
                        # Intentar después de un breve delay
                        time.sleep(0.1)
                        try:
                            os.unlink(temp_path)
                        except:
                            pass
                    
                    return status
                
                # Si la descarga falló, retry
                if attempt < max_retries - 1:
                    logger.warning(f"Error al descargar videos_status.json (intento {attempt + 1}/{max_retries}), reintentando...")
                    time.sleep(retry_delay * (attempt + 1))
                    continue
                
                return {"videos": {}, "last_sync": ""}
                
            except ssl.SSLError as ssl_err:
                logger.error(f"Error SSL al leer videos_status.json (intento {attempt + 1}/{max_retries}): {ssl_err}")
                if attempt < max_retries - 1:
                    time.sleep(retry_delay * (attempt + 1))
                    continue
                logger.error(f"Error SSL persistente después de {max_retries} intentos")
                return {"videos": {}, "last_sync": ""}
            except Exception as e:
                # Verificar si el error está relacionado con SSL
                error_str = str(e).lower()
                if "ssl" in error_str or "wrong_version_number" in error_str or isinstance(e, ssl.SSLError):
                    logger.error(f"Error SSL al leer videos_status.json (intento {attempt + 1}/{max_retries}): {e}")
                    if attempt < max_retries - 1:
                        time.sleep(retry_delay * (attempt + 1))
                        continue
                    logger.error(f"Error SSL persistente después de {max_retries} intentos")
                else:
                    logger.error(f"Error inesperado al leer videos_status.json: {e}")
                return {"videos": {}, "last_sync": ""}
        
        # Si llegamos aquí, todos los intentos fallaron
        logger.error(f"Error al leer videos_status.json después de {max_retries} intentos")
        return {"videos": {}, "last_sync": ""}
    
    def update_video_status(self, video_name: str, status: str, processed_by: str = "usuario", frames_extracted: int = 0) -> bool:
        """
        Actualiza el estado de un video en videos_status.json
        
        Args:
            video_name: Nombre del video
            status: Estado ("pendiente", "en_curso", "listo")
            processed_by: Usuario que procesó el video
            frames_extracted: Número de frames extraídos
        
        Returns:
            True si se actualizó exitosamente
        """
        if not self.authenticated or not self.folder_id:
            return False
        
        try:
            # Obtener estado actual
            current_status = self.get_videos_status()
            
            # Actualizar estado del video
            if 'videos' not in current_status:
                current_status['videos'] = {}
            
            current_status['videos'][video_name] = {
                'status': status,
                'processed_by': processed_by,
                'processed_at': datetime.now().isoformat(),
                'frames_extracted': frames_extracted
            }
            current_status['last_sync'] = datetime.now().isoformat()
            
            # Subir archivo actualizado
            return self._upload_status_file(current_status)
            
        except Exception as e:
            print(f"❌ Error al actualizar estado de video: {e}")
            return False
    
    def _upload_status_file(self, status_data: Dict) -> bool:
        """Sube o actualiza el archivo videos_status.json con manejo robusto de errores"""
        import tempfile
        import time
        import ssl
        max_retries = 3
        retry_delay = 1
        temp_path = None
        
        for attempt in range(max_retries):
            try:
                # Crear archivo temporal con encoding UTF-8 explícito
                temp_file = tempfile.NamedTemporaryFile(
                    mode='w', 
                    suffix='.json', 
                    delete=False,
                    encoding='utf-8'
                )
                temp_path = temp_file.name
                json.dump(status_data, temp_file, indent=2, ensure_ascii=False)
                temp_file.flush()  # Asegurar que se escriba
                temp_file.close()
                
                # Buscar archivo existente
                query = f"'{self.folder_id}' in parents and name='videos_status.json' and trashed=false"
                results = self.service.files().list(
                    q=query,
                    fields="files(id)",
                    pageSize=1,
                    supportsAllDrives=True,
                    includeItemsFromAllDrives=True
                ).execute()
                
                files = results.get('files', [])
                
                if files:
                    # Actualizar archivo existente
                    file_metadata = {'name': 'videos_status.json'}
                    media = MediaFileUpload(temp_path, mimetype='application/json', resumable=True)
                    self.service.files().update(
                        fileId=files[0]['id'],
                        body=file_metadata,
                        media_body=media,
                        supportsAllDrives=True
                    ).execute()
                else:
                    # Crear nuevo archivo
                    file_metadata = {
                        'name': 'videos_status.json',
                        'parents': [self.folder_id]
                    }
                    media = MediaFileUpload(temp_path, mimetype='application/json', resumable=True)
                    self.service.files().create(
                        body=file_metadata,
                        media_body=media,
                        fields='id',
                        supportsAllDrives=True
                    ).execute()
                
                # Limpiar archivo temporal con manejo de errores
                if temp_path and os.path.exists(temp_path):
                    try:
                        os.unlink(temp_path)
                    except (OSError, PermissionError) as e:
                        logger.warning(f"No se pudo eliminar archivo temporal {temp_path}: {e}")
                        # Intentar después de un breve delay
                        time.sleep(0.2)
                        try:
                            os.unlink(temp_path)
                        except:
                            pass
                
                return True
                
            except ssl.SSLError as e:
                logger.error(f"Error SSL al subir videos_status.json (intento {attempt + 1}/{max_retries}): {e}")
                if temp_path and os.path.exists(temp_path):
                    try:
                        os.unlink(temp_path)
                    except:
                        pass
                if attempt < max_retries - 1:
                    time.sleep(retry_delay * (attempt + 1))
                    continue
                print(f"❌ Error SSL al subir videos_status.json después de {max_retries} intentos: {e}")
                return False
            except (OSError, PermissionError) as e:
                logger.error(f"Error de acceso al archivo al subir (intento {attempt + 1}/{max_retries}): {e}")
                if temp_path and os.path.exists(temp_path):
                    try:
                        time.sleep(0.2)  # Esperar antes de intentar eliminar
                        os.unlink(temp_path)
                    except:
                        pass
                if attempt < max_retries - 1:
                    time.sleep(retry_delay * (attempt + 1))
                    continue
                print(f"❌ Error al acceder al archivo después de {max_retries} intentos: {e}")
                return False
            except Exception as e:
                logger.error(f"Error inesperado al subir videos_status.json (intento {attempt + 1}/{max_retries}): {e}")
                if temp_path and os.path.exists(temp_path):
                    try:
                        os.unlink(temp_path)
                    except:
                        pass
                if attempt < max_retries - 1:
                    time.sleep(retry_delay * (attempt + 1))
                    continue
                print(f"❌ Error al subir videos_status.json después de {max_retries} intentos: {e}")
                return False
        
        return False
    
    def sync_videos_status(self) -> bool:
        """
        Sincroniza el estado de videos con Drive (merge inteligente)
        
        Returns:
            True si se sincronizó exitosamente
        """
        if not self.authenticated or not self.folder_id:
            return False
        
        try:
            # Obtener estado desde Drive
            drive_status = self.get_videos_status()
            
            # Por ahora, simplemente actualizar con el estado de Drive
            # En el futuro se puede hacer merge más inteligente
            self._local_status_cache = drive_status
            return True
            
        except Exception as e:
            print(f"❌ Error al sincronizar estado: {e}")
            return False
    
    def _get_video_status(self, video_name: str) -> Dict:
        """Obtiene el estado de un video específico"""
        if not hasattr(self, '_local_status_cache'):
            self._local_status_cache = self.get_videos_status()
        
        videos = self._local_status_cache.get('videos', {})
        video_status = videos.get(video_name, {
            'status': 'pendiente',
            'processed_by': '',
            'processed_at': '',
            'frames_extracted': 0
        })
        
        # Mapear estados antiguos a nuevos
        old_status = video_status.get('status', 'pendiente').lower()
        if old_status in ['procesado', 'completado', 'listo']:
            video_status['status'] = 'listo'
        elif old_status in ['en_curso', 'procesando', 'en proceso']:
            video_status['status'] = 'en_curso'
        else:
            video_status['status'] = 'pendiente'
        
        return video_status
    
    # ==================== UTILIDADES ====================
    
    def get_folder_url(self) -> Optional[str]:
        """
        Obtiene la URL de la carpeta compartida en Drive
        
        Returns:
            URL de la carpeta o None
        """
        if not self.folder_id:
            return None
        return f"https://drive.google.com/drive/folders/{self.folder_id}"
    
    def open_folder_in_browser(self) -> bool:
        """
        Abre la carpeta compartida en el navegador
        
        Returns:
            True si se abrió exitosamente
        """
        url = self.get_folder_url()
        if not url:
            return False
        
        try:
            import webbrowser
            webbrowser.open(url)
            return True
        except Exception as e:
            print(f"❌ Error al abrir navegador: {e}")
            return False

