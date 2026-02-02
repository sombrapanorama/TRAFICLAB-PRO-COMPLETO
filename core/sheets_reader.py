"""
Lector de Google Sheets
Lee videos de YouTube desde una hoja de cálculo de Google Sheets
"""

import logging
from typing import List, Dict, Optional
from pathlib import Path
import sys

logger = logging.getLogger(__name__)

try:
    from google.oauth2 import service_account
    from google.oauth2.credentials import Credentials as OAuthCredentials
    from google_auth_oauthlib.flow import InstalledAppFlow
    from google.auth.transport.requests import Request
    from googleapiclient.discovery import build
    from googleapiclient.errors import HttpError
    SHEETS_AVAILABLE = True
except ImportError:
    SHEETS_AVAILABLE = False
    logger.warning("Google Sheets API no disponible. Instala: pip install google-api-python-client google-auth google-auth-oauthlib")


def get_base_path():
    """Obtiene la ruta base del proyecto, compatible con PyInstaller"""
    if getattr(sys, 'frozen', False):
        exe_dir = Path(sys.executable).parent.resolve()
        return exe_dir
    else:
        return Path(__file__).parent.parent.resolve()


class SheetsReader:
    """Lector de Google Sheets para obtener videos de YouTube"""
    
    # Scopes necesarios para Sheets (readonly para leer, full para escribir)
    SCOPES_READONLY = [
        'https://www.googleapis.com/auth/spreadsheets.readonly',
        'https://www.googleapis.com/auth/drive.readonly'
    ]
    SCOPES = [
        'https://www.googleapis.com/auth/spreadsheets',
        'https://www.googleapis.com/auth/drive'
    ]
    
    def __init__(self, credentials_file: str = "credentials.json", 
                 auth_type: str = "service_account", token_file: str = "token.json"):
        """Inicializa el lector de Sheets"""
        project_root = get_base_path()
        
        # Normalizar ruta de credenciales
        creds_path = Path(credentials_file)
        if not creds_path.is_absolute():
            path_str = str(creds_path).replace("\\", "/")
            if path_str.startswith("trafficlab_pro/"):
                path_str = path_str[len("trafficlab_pro/"):]
            if path_str:
                self.credentials_file = project_root / path_str
            else:
                self.credentials_file = project_root / creds_path.name
        else:
            self.credentials_file = creds_path
        
        # Normalizar ruta de token (para OAuth)
        token_path = Path(token_file)
        if not token_path.is_absolute():
            path_str = str(token_path).replace("\\", "/")
            if path_str.startswith("trafficlab_pro/"):
                path_str = path_str[len("trafficlab_pro/"):]
            if path_str:
                self.token_file = project_root / path_str
            else:
                self.token_file = project_root / token_path.name
        else:
            self.token_file = token_path
        
        self.auth_type = auth_type
        self.service = None
        self.authenticated = False
        
        if SHEETS_AVAILABLE:
            self._authenticate()
        else:
            logger.error("Google Sheets API no está disponible")
    
    def _authenticate(self):
        """Autentica con Google Sheets API"""
        if self.auth_type == "service_account":
            return self._authenticate_service_account()
        else:
            return self._authenticate_oauth()
    
    def _authenticate_service_account(self):
        """Autentica con Service Account"""
        if not self.credentials_file.exists():
            logger.error(f"Archivo de credenciales no encontrado: {self.credentials_file}")
            self.authenticated = False
            return False
        
        try:
            credentials = service_account.Credentials.from_service_account_file(
                str(self.credentials_file),
                scopes=self.SCOPES  # Usar scopes completos para permitir escritura
            )
            self.service = build('sheets', 'v4', credentials=credentials)
            self.authenticated = True
            logger.info("✅ Autenticado con Google Sheets (Service Account)")
            return True
        except Exception as e:
            logger.error(f"Error al autenticar con Service Account: {e}")
            self.authenticated = False
            return False
    
    def _authenticate_oauth(self):
        """Autentica con OAuth 2.0"""
        creds = None
        
        # Cargar token existente
        if self.token_file.exists():
            try:
                creds = OAuthCredentials.from_authorized_user_file(
                    str(self.token_file), self.SCOPES
                )
            except Exception as e:
                logger.warning(f"Error al cargar token: {e}")
        
        # Si no hay credenciales válidas, hacer login
        if not creds or not creds.valid:
            if creds and creds.expired and creds.refresh_token:
                try:
                    creds.refresh(Request())
                except Exception as e:
                    logger.warning(f"Error al refrescar token: {e}")
                    creds = None
            
            if not creds:
                if not self.credentials_file.exists():
                    logger.error(f"Archivo de credenciales OAuth no encontrado: {self.credentials_file}")
                    self.authenticated = False
                    return False
                
                try:
                    flow = InstalledAppFlow.from_client_secrets_file(
                        str(self.credentials_file), self.SCOPES  # Usar scopes completos para permitir escritura
                    )
                    creds = flow.run_local_server(port=0)
                except Exception as e:
                    logger.error(f"Error en flujo OAuth: {e}")
                    self.authenticated = False
                    return False
            
            # Guardar token para próxima vez
            try:
                with open(self.token_file, 'w') as token:
                    token.write(creds.to_json())
            except Exception as e:
                logger.warning(f"Error al guardar token: {e}")
        
        try:
            self.service = build('sheets', 'v4', credentials=creds)
            self.authenticated = True
            logger.info("✅ Autenticado con Google Sheets (OAuth)")
            return True
        except Exception as e:
            logger.error(f"Error al construir servicio Sheets: {e}")
            self.authenticated = False
            return False
    
    def read_videos_from_sheet(self, spreadsheet_id: str, range_name: str = "A:Z") -> List[Dict]:
        """
        Lee videos de YouTube desde una hoja de cálculo
        Maneja dos secciones: DIA TIPICO y DIA ATIPICO
        Los encabezados están en la fila 5 (índice 4) y los datos empiezan en la fila 6 (índice 5)
        
        Args:
            spreadsheet_id: ID de la hoja de cálculo (de la URL)
            range_name: Rango de celdas a leer (por defecto todas las columnas)
        
        Returns:
            Lista de diccionarios con información de videos:
            {
                'row': int,  # Número de fila
                'url': str,  # URL de YouTube
                'nombre': str,  # Nombre del video
                'municipio': str,  # Municipio
                'tipo': str,  # 'TIPICO' o 'ATIPICO'
                'punto': str,  # Punto
                'horario': str,  # Horario
                ...  # Otras columnas
            }
        """
        if not self.authenticated or not self.service:
            logger.error("No autenticado con Google Sheets")
            raise Exception("No estás autenticado con Google Sheets. Verifica las credenciales.")
        
        try:
            # Leer datos de la hoja (desde la fila 1 hasta Z para capturar todo)
            result = self.service.spreadsheets().values().get(
                spreadsheetId=spreadsheet_id,
                range=range_name
            ).execute()
            
            values = result.get('values', [])
            
            if not values or len(values) < 5:
                logger.warning("No se encontraron suficientes datos en la hoja")
                return []
            
            # Los encabezados están en la fila 5 (índice 4)
            # Los datos empiezan en la fila 6 (índice 5)
            headers_row = values[4] if len(values) > 4 else []
            headers = [h.strip().upper() if h else '' for h in headers_row]
            
            logger.debug(f"Encabezados encontrados: {headers}")
            
            # Buscar índices de columnas para DIA TIPICO (columnas B-G, índices 1-6)
            # Y DIA ATIPICO (columnas H-M, índices 7-12)
            
            # DIA TIPICO
            tipico_municipio_col = None
            tipico_punto_col = None
            tipico_nombre_col = None
            tipico_enlace_col = None
            tipico_estado_col = None
            tipico_hecho_por_col = None
            
            # DIA ATIPICO (sección L-S)
            atipico2_municipio_col = None
            atipico2_punto_col = None
            atipico2_nombre_col = None
            atipico2_enlace_col = None
            atipico2_estado_col = None
            atipico2_hecho_por_col = None
            
            # Buscar columnas en la sección DIA TIPICO (columnas B-G, índices 1-6)
            # Y también ESTADO (columna H, índice 7) y HECHO POR (columna I, índice 8)
            for i in range(1, min(10, len(headers))):
                header = headers[i] if i < len(headers) else ''
                header_upper = header.upper()
                if 'MUNICIPIO' in header_upper:
                    tipico_municipio_col = i
                    logger.debug(f"DIA TIPICO - MUNICIPIO encontrado en columna {i}")
                elif 'PUNTO' in header_upper:
                    tipico_punto_col = i
                    logger.debug(f"DIA TIPICO - PUNTO encontrado en columna {i}")
                elif 'NOMBRE' in header_upper:
                    tipico_nombre_col = i
                    logger.debug(f"DIA TIPICO - NOMBRE encontrado en columna {i}")
                elif 'ENLACE' in header_upper:
                    tipico_enlace_col = i
                    logger.debug(f"DIA TIPICO - ENLACE encontrado en columna {i}")
                elif 'ESTADO' in header_upper and i >= 6:  # Columna H (índice 7) o posterior
                    tipico_estado_col = i
                    logger.debug(f"DIA TIPICO - ESTADO encontrado en columna {i} (índice {i})")
                elif 'HECHO' in header_upper and 'POR' in header_upper and i >= 7:  # Columna I (índice 8) o posterior
                    tipico_hecho_por_col = i
                    logger.debug(f"DIA TIPICO - HECHO POR encontrado en columna {i} (índice {i})")
            
            # Buscar columnas en la sección DIA ATIPICO (columnas L-S, índices 11-18)
            # Y también ESTADO (columna R, índice 17) y HECHO POR (columna S, índice 18)
            # Nota: No se lee la primera sección H-M porque ahí no está la información de DIA ATIPICO
            for i in range(11, min(19, len(headers))):
                header = headers[i] if i < len(headers) else ''
                header_upper = header.upper()
                if 'MUNICIPIO' in header_upper:
                    atipico2_municipio_col = i
                    logger.debug(f"DIA ATIPICO (L-S) - MUNICIPIO encontrado en columna {i}")
                elif 'PUNTO' in header_upper:
                    atipico2_punto_col = i
                    logger.debug(f"DIA ATIPICO (L-S) - PUNTO encontrado en columna {i}")
                elif 'NOMBRE' in header_upper:
                    atipico2_nombre_col = i
                    logger.debug(f"DIA ATIPICO (L-S) - NOMBRE encontrado en columna {i}")
                elif 'ENLACE' in header_upper:
                    atipico2_enlace_col = i
                    logger.debug(f"DIA ATIPICO (L-S) - ENLACE encontrado en columna {i}")
                elif 'ESTADO' in header_upper and i >= 16:  # Columna R (índice 17) o posterior
                    atipico2_estado_col = i
                    logger.debug(f"DIA ATIPICO (L-S) - ESTADO encontrado en columna {i} (índice {i})")
                elif 'HECHO' in header_upper and 'POR' in header_upper and i >= 17:  # Columna S (índice 18) o posterior
                    atipico2_hecho_por_col = i
                    logger.debug(f"DIA ATIPICO (L-S) - HECHO POR encontrado en columna {i} (índice {i})")
            
            videos = []
            
            # Procesar filas desde la fila 6 (índice 5)
            for row_idx, row in enumerate(values[5:], start=6):
                if not row:  # Fila vacía
                    continue
                
                # Procesar DIA TIPICO
                if tipico_enlace_col is not None and tipico_enlace_col < len(row):
                    url = row[tipico_enlace_col].strip() if row[tipico_enlace_col] else ""
                    # Validar que sea URL de YouTube
                    if url and ('youtu.be' in url.lower() or 'youtube.com' in url.lower()):
                        municipio = row[tipico_municipio_col].strip() if tipico_municipio_col is not None and tipico_municipio_col < len(row) and row[tipico_municipio_col] else ""
                        punto = row[tipico_punto_col].strip() if tipico_punto_col is not None and tipico_punto_col < len(row) and row[tipico_punto_col] else ""
                        nombre = row[tipico_nombre_col].strip() if tipico_nombre_col is not None and tipico_nombre_col < len(row) and row[tipico_nombre_col] else ""
                        horario = row[0].strip() if len(row) > 0 and row[0] else ""  # Columna A tiene el horario
                        
                        # Leer estado y hecho por desde la hoja
                        estado = ""
                        hecho_por = ""
                        if tipico_estado_col is not None and tipico_estado_col < len(row):
                            estado = row[tipico_estado_col].strip() if row[tipico_estado_col] else ""
                        if tipico_hecho_por_col is not None and tipico_hecho_por_col < len(row):
                            hecho_por = row[tipico_hecho_por_col].strip() if row[tipico_hecho_por_col] else ""
                        
                        # Normalizar estado: convertir a mayúsculas y mapear valores comunes
                        if estado:
                            estado_upper = estado.upper()
                            if 'LISTO' in estado_upper or 'COMPLETADO' in estado_upper or 'PROCESADO' in estado_upper:
                                estado = "LISTO"
                            elif 'EN CURSO' in estado_upper or 'PROCESANDO' in estado_upper:
                                estado = "EN CURSO"
                            elif 'PENDIENTE' in estado_upper:
                                estado = "PENDIENTE"
                            else:
                                estado = estado_upper  # Mantener el valor original si no coincide
                        else:
                            estado = "PENDIENTE"  # Por defecto si está vacío
                        
                        video_info = {
                            'row': row_idx,
                            'url': url,
                            'nombre': nombre or punto or f"Video {row_idx}",
                            'municipio': municipio or "N/A",
                            'punto': punto or "",
                            'tipo': 'TIPICO',
                            'horario': horario,
                            'estado': estado,
                            'hecho_por': hecho_por,
                            'spreadsheet_id': spreadsheet_id  # Guardar ID para actualización
                        }
                        videos.append(video_info)
                        logger.debug(f"Video TIPICO agregado: Fila {row_idx}, {nombre}, {municipio}")
                
                # Procesar DIA ATIPICO (sección L-S, índices 11-18)
                if atipico2_enlace_col is not None and atipico2_enlace_col < len(row):
                    url = row[atipico2_enlace_col].strip() if row[atipico2_enlace_col] else ""
                    # Validar que sea URL de YouTube
                    if url and ('youtu.be' in url.lower() or 'youtube.com' in url.lower()):
                        municipio = row[atipico2_municipio_col].strip() if atipico2_municipio_col is not None and atipico2_municipio_col < len(row) and row[atipico2_municipio_col] else ""
                        punto = row[atipico2_punto_col].strip() if atipico2_punto_col is not None and atipico2_punto_col < len(row) and row[atipico2_punto_col] else ""
                        nombre = row[atipico2_nombre_col].strip() if atipico2_nombre_col is not None and atipico2_nombre_col < len(row) and row[atipico2_nombre_col] else ""
                        horario = row[11].strip() if len(row) > 11 and row[11] else ""  # Columna L tiene el horario
                        
                        # Leer estado y hecho por desde la hoja
                        estado = ""
                        hecho_por = ""
                        if atipico2_estado_col is not None and atipico2_estado_col < len(row):
                            estado = row[atipico2_estado_col].strip() if row[atipico2_estado_col] else ""
                        if atipico2_hecho_por_col is not None and atipico2_hecho_por_col < len(row):
                            hecho_por = row[atipico2_hecho_por_col].strip() if row[atipico2_hecho_por_col] else ""
                        
                        # Normalizar estado: convertir a mayúsculas y mapear valores comunes
                        if estado:
                            estado_upper = estado.upper()
                            if 'LISTO' in estado_upper or 'COMPLETADO' in estado_upper or 'PROCESADO' in estado_upper:
                                estado = "LISTO"
                            elif 'EN CURSO' in estado_upper or 'PROCESANDO' in estado_upper:
                                estado = "EN CURSO"
                            elif 'PENDIENTE' in estado_upper:
                                estado = "PENDIENTE"
                            else:
                                estado = estado_upper  # Mantener el valor original si no coincide
                        else:
                            estado = "PENDIENTE"  # Por defecto si está vacío
                        
                        video_info = {
                            'row': row_idx,
                            'url': url,
                            'nombre': nombre or punto or f"Video {row_idx}",
                            'municipio': municipio or "N/A",
                            'punto': punto or "",
                            'tipo': 'ATIPICO',
                            'horario': horario,
                            'estado': estado,
                            'hecho_por': hecho_por,
                            'spreadsheet_id': spreadsheet_id  # Guardar ID para actualización
                        }
                        videos.append(video_info)
                        logger.debug(f"Video ATIPICO (L-S) agregado: Fila {row_idx}, {nombre}, {municipio}")
            
            logger.info(f"Se encontraron {len(videos)} videos en la hoja ({len([v for v in videos if v['tipo'] == 'TIPICO'])} TIPICO, {len([v for v in videos if v['tipo'] == 'ATIPICO'])} ATIPICO)")
            return videos
            
        except HttpError as e:
            error_details = e.error_details if hasattr(e, 'error_details') else []
            status_code = e.resp.status if hasattr(e, 'resp') else None
            
            if status_code == 403:
                # Error de permisos
                error_msg = (
                    "❌ No tienes permisos para acceder a esta hoja de cálculo.\n\n"
                    "📋 Para solucionarlo:\n\n"
                    "Si usas Service Account:\n"
                    "1. Abre la hoja de cálculo en Google Sheets\n"
                    "2. Click en 'Compartir' (botón azul arriba a la derecha)\n"
                    "3. Pega el email de tu Service Account (lo encuentras en el archivo JSON de credenciales, campo 'client_email')\n"
                    "4. Dale permiso de 'Editor' o 'Lector'\n"
                    "5. Click en 'Enviar'\n\n"
                    "Si usas OAuth:\n"
                    "1. Asegúrate de estar autenticado con la cuenta correcta\n"
                    "2. Verifica que la hoja esté compartida con tu cuenta de Google\n"
                )
                logger.error(f"Error 403 - Permisos insuficientes: {e}")
                raise Exception(error_msg)
            elif status_code == 404:
                error_msg = (
                    "❌ No se encontró la hoja de cálculo.\n\n"
                    "Verifica que:\n"
                    "1. El ID de la hoja sea correcto\n"
                    "2. La hoja no haya sido eliminada\n"
                    "3. Tengas acceso a la hoja\n"
                )
                logger.error(f"Error 404 - Hoja no encontrada: {e}")
                raise Exception(error_msg)
            else:
                error_msg = f"Error al acceder a la hoja de cálculo: {str(e)}"
                logger.error(f"Error HTTP {status_code}: {e}")
                raise Exception(error_msg)
        except Exception as e:
            logger.error(f"Error inesperado al leer hoja: {e}", exc_info=True)
            raise Exception(f"Error inesperado: {str(e)}")
    
    def extract_spreadsheet_id(self, url: str) -> Optional[str]:
        """
        Extrae el ID de la hoja de cálculo de una URL de Google Sheets
        
        Args:
            url: URL de Google Sheets
        
        Returns:
            ID de la hoja o None si no se puede extraer
        """
        import re
        
        # Patrones comunes de URLs de Google Sheets
        patterns = [
            r'/spreadsheets/d/([a-zA-Z0-9-_]+)',
            r'id=([a-zA-Z0-9-_]+)',
            r'key=([a-zA-Z0-9-_]+)',
        ]
        
        for pattern in patterns:
            match = re.search(pattern, url)
            if match:
                return match.group(1)
        
        return None
    
    def get_service_account_email(self) -> Optional[str]:
        """
        Obtiene el email de la Service Account desde las credenciales
        Útil para saber qué email usar al compartir la hoja
        """
        if self.auth_type != "service_account":
            return None
        
        if not self.credentials_file.exists():
            return None
        
        try:
            import json
            with open(self.credentials_file, 'r') as f:
                creds_data = json.load(f)
                return creds_data.get('client_email', None)
        except Exception as e:
            logger.error(f"Error al leer email de Service Account: {e}")
            return None
    
    def update_video_status(self, spreadsheet_id: str, row: int, estado: str, hecho_por: str, tipo: str = "TIPICO") -> bool:
        """
        Actualiza el estado y "hecho por" de un video en la hoja de cálculo
        
        Args:
            spreadsheet_id: ID de la hoja de cálculo
            row: Número de fila (1-indexed, como aparece en Sheets)
            estado: Estado a actualizar ("LISTO", "EN CURSO", "PENDIENTE")
            hecho_por: Nombre del usuario que procesó el video
            tipo: "TIPICO" o "ATIPICO" para determinar qué columna actualizar
        
        Returns:
            True si se actualizó exitosamente
        """
        if not self.authenticated or not self.service:
            logger.error("No autenticado con Google Sheets")
            return False
        
        try:
            # Determinar columnas según el tipo
            # DIA TIPICO: ESTADO en columna H (índice 7), HECHO POR en columna I (índice 8)
            # DIA ATIPICO: ESTADO en columna R (índice 17), HECHO POR en columna S (índice 18)
            
            if tipo == "TIPICO":
                estado_col = "H"  # Columna H
                hecho_por_col = "I"  # Columna I
            else:  # ATIPICO
                estado_col = "R"  # Columna R
                hecho_por_col = "S"  # Columna S
            
            # Normalizar estado a mayúsculas
            estado = estado.upper() if estado else "PENDIENTE"
            
            # Actualizar estado y hecho por en una sola operación batch
            batch_data = [
                {
                    'range': f"{estado_col}{row}",
                    'values': [[estado]]
                },
                {
                    'range': f"{hecho_por_col}{row}",
                    'values': [[hecho_por]]
                }
            ]
            
            body = {
                'valueInputOption': 'RAW',
                'data': batch_data
            }
            
            self.service.spreadsheets().values().batchUpdate(
                spreadsheetId=spreadsheet_id,
                body=body
            ).execute()
            
            logger.info(f"✅ Estado actualizado en fila {row} ({tipo}): {estado} por {hecho_por}")
            return True
            
        except HttpError as e:
            error_details = e.error_details if hasattr(e, 'error_details') else []
            status_code = e.resp.status if hasattr(e, 'resp') else None
            
            if status_code == 403:
                logger.error(f"Error 403 - Permisos insuficientes para escribir en la hoja: {e}")
            elif status_code == 404:
                logger.error(f"Error 404 - Hoja no encontrada: {e}")
            else:
                logger.error(f"Error HTTP {status_code} al actualizar hoja: {e}")
            return False
        except Exception as e:
            logger.error(f"Error inesperado al actualizar hoja: {e}", exc_info=True)
            return False
