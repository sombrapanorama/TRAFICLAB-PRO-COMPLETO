"""
Gestor de configuración para TrafficLab Pro
"""

import json
import os
import sys
from pathlib import Path
from typing import Dict, Any, Optional

# Detectar si estamos ejecutando desde un .exe (PyInstaller)
def get_base_path():
    """Obtiene la ruta base del proyecto, compatible con PyInstaller"""
    if getattr(sys, 'frozen', False):
        # Ejecutando desde .exe
        # Para .exe, los archivos de datos están en el directorio del ejecutable
        # o en sys._MEIPASS durante la ejecución
        if hasattr(sys, '_MEIPASS'):
            # Durante la ejecución, los recursos están en _MEIPASS
            # Pero los archivos de configuración deben estar junto al .exe
            exe_dir = Path(sys.executable).parent
            return exe_dir
        else:
            return Path(sys.executable).parent
    else:
        # Ejecutando desde código fuente
        return Path(__file__).parent.parent

# Cargar variables de entorno desde .env
try:
    from dotenv import load_dotenv
    # Cargar .env desde trafficlab_pro/ (donde está este archivo)
    project_root = get_base_path()
    env_path = project_root / '.env'
    if env_path.exists():
        load_dotenv(dotenv_path=env_path)
except ImportError:
    # Si python-dotenv no está instalado, continuar sin él
    pass


class ConfigManager:
    """Gestiona la configuración de la aplicación"""
    
    def __init__(self, config_file: str = "trafficlab_config.json"):
        self.config_file = Path(config_file)
        self.default_config = self._get_default_config()
        self.config = self.load_config()
    
    def _get_default_config(self) -> Dict[str, Any]:
        """Retorna la configuración por defecto"""
        # Obtener directorio base del proyecto (trafficlab_pro/)
        project_root = get_base_path()
        
        # Leer credenciales desde variables de entorno (con fallback a defaults)
        # Las variables de entorno tienen prioridad sobre los valores hardcodeados
        credentials_file = os.getenv(
            'GOOGLE_DRIVE_CREDENTIALS_FILE',
            'credentials.json'  # Relativo a trafficlab_pro/
        )
        token_file = os.getenv(
            'GOOGLE_DRIVE_TOKEN_FILE',
            'token.json'  # Relativo a trafficlab_pro/
        )
        auth_type = os.getenv(
            'GOOGLE_DRIVE_AUTH_TYPE',
            'oauth'
        )
        folder_id = os.getenv('GOOGLE_DRIVE_FOLDER_ID', '')
        auto_sync = os.getenv('GOOGLE_DRIVE_AUTO_SYNC', 'true').lower() == 'true'
        sync_interval = int(os.getenv('GOOGLE_DRIVE_SYNC_INTERVAL_MINUTES', '30'))
        
        return {
            "google_drive": {
                "credentials_file": credentials_file,
                "token_file": token_file,
                "auth_type": auth_type,
                "folder_id": folder_id,
                "auto_sync": auto_sync,
                "sync_interval_minutes": sync_interval
            },
            "extraction": {
                "default_mode": "PROBLEMATIC",
                "confidence_range": [0.25, 0.50],
                "emphasis_classes": [],
                "frame_skip": 11,
                "output_resolution": [1920, 1080],  # Resolución para extracción y etiquetado (ancho x alto)
                "auto_labeling": True,
                "save_annotated": True
            },
            "training": {
                "device": 0,
                "imgsz": 640,  # OPTIMIZACIÓN: Reducido de 1280 a 640 para reducir carga CPU
                "batch_size": 32,  # OPTIMIZACIÓN: Aumentado para mejor utilización GPU (reduce carga RAM)
                "epochs": 50,
                "patience": 20,
                "auto_upload_threshold": 0.01,
                "learning_rate": 0.001,
                "workers": 2  # Reducido de 4 a 2 para limitar uso de RAM (más trabajo para GPU)
            },
            "collaborative": {
                "team_members": ["persona1", "persona2", "persona3"],
                "sync_method": "drive",
                "combination_method": "weighted_average",
                "sync_folder": "modelos_compartidos"
            },
            "model_management": {
                "max_age_days": 90,
                "min_map50": 0.7,
                "auto_scan_directories": [
                    "models",
                    "runs/detect",
                    "modelo_equipo"
                ],
                "default_model": str(project_root / "models" / "modelo_base.pt")
            },
            "classes": {
                "custom_classes": ["Auto", "Bus", "Camion", "Ciclista", "Moto", "Peaton"]
            },
            "paths": {
                # Guardar solo nombres de carpetas (relativos al proyecto)
                # Se resolverán siempre desde project_root en get_path()
                "videos_folder": "Videos sin procesar",
                "frames_por_asignar": "Frames por validar",
                "frames_por_revision": "Frames por validar",
                "frames_aceptados": "datasets_anotaciones",
                "frames_rechazados": "Frames Eliminados",
                "dataset_folder": "roboflow_dataset",
                "annotations_folder": "datasets_anotaciones"
            },
            "dataset_distribution": {
                "train_percent": 70,
                "val_percent": 20,
                "test_percent": 10
            }
        }
    
    def load_config(self) -> Dict[str, Any]:
        """Carga la configuración desde archivo o crea una nueva"""
        import logging
        logger = logging.getLogger(__name__)
        
        if self.config_file.exists():
            try:
                with open(self.config_file, 'r', encoding='utf-8') as f:
                    loaded = json.load(f)
                    # Merge con defaults para nuevas claves
                    config = self.default_config.copy()
                    self._deep_update(config, loaded)
                    
                    # Log para depuración
                    if "paths" in config:
                        logger.debug(f"Rutas cargadas del JSON: {config['paths']}")
                    
                    # Migrar rutas antiguas a nuevas si es necesario
                    self._migrate_paths(config)
                    
                    # Log después de migración
                    if "paths" in config:
                        logger.debug(f"Rutas después de migración: {config['paths']}")
                    
                    return config
            except Exception as e:
                logger.error(f"Error al cargar configuración: {e}")
                return self.default_config.copy()
        else:
            # Crear archivo con defaults
            self.save_config(self.default_config)
            return self.default_config.copy()
    
    def _migrate_paths(self, config: Dict[str, Any]):
        """Migra rutas antiguas a nuevas y las convierte a relativas al proyecto"""
        project_root = get_base_path()
        paths = config.get("paths", {})
        needs_save = False
        
        # Mapeo de rutas antiguas a nuevas (solo nombres de carpeta, relativos)
        path_migrations = {
            "frames_por_asignar": "Frames por validar",
            "frames_por_revision": "Frames por validar",
            "datasets_anotaciones": "datasets_anotaciones",
            "dataset entrenamiento": "roboflow_dataset"
        }
        
        # Mapeo de claves a nombres de carpeta por defecto
        default_folders = {
            "frames_por_asignar": "Frames por validar",
            "frames_por_revision": "Frames por validar",
            "frames_aceptados": "datasets_anotaciones",
            "frames_rechazados": "Frames Eliminados",
            "dataset_folder": "roboflow_dataset",
            "annotations_folder": "datasets_anotaciones",
            "videos_folder": "Videos sin procesar"
        }
        
        # Migrar "dataset_folder" si apunta a "dataset entrenamiento" hacia "roboflow_dataset"
        if "dataset_folder" in paths:
            path_str = paths["dataset_folder"]
            if "dataset entrenamiento" in path_str:
                paths["dataset_folder"] = "roboflow_dataset"  # Guardar como relativo
                needs_save = True
        
        # Convertir TODAS las rutas a relativas al proyecto base
        for key, default_folder in default_folders.items():
            if key in paths:
                path_str = paths[key]
                path = Path(path_str)
                
                # Extraer solo el nombre de la carpeta final
                # Si es absoluta, extraer el nombre final
                # Si es relativa, usar directamente si es solo el nombre de carpeta
                if path.is_absolute():
                    # Intentar extraer el nombre de carpeta relativo al proyecto
                    try:
                        # Verificar si la ruta está dentro del proyecto
                        relative_path = path.relative_to(project_root)
                        # Si es solo una carpeta, usar solo el nombre
                        if len(relative_path.parts) == 1:
                            paths[key] = relative_path.parts[0]
                        else:
                            # Si tiene múltiples partes, usar el nombre de carpeta final
                            paths[key] = default_folder
                        needs_save = True
                    except ValueError:
                        # La ruta no está dentro del proyecto, usar el default
                        paths[key] = default_folder
                        needs_save = True
                else:
                    # Si es relativa, verificar que sea solo el nombre de carpeta
                    if path.parts[0] != default_folder and len(path.parts) == 1:
                        # Si es diferente al default, actualizar
                        paths[key] = default_folder
                        needs_save = True
                    elif len(path.parts) > 1:
                        # Si tiene múltiples partes, usar solo el nombre final
                        paths[key] = default_folder
                        needs_save = True
        
        # Migrar rutas que apunten a "Frames validos" hacia "datasets_anotaciones"
        for key in ["frames_aceptados", "annotations_folder"]:
            if key in paths:
                path_str = paths[key]
                if "Frames validos" in path_str:
                    paths[key] = "datasets_anotaciones"
                    needs_save = True
        
        # Añadir nuevas rutas si no existen
        for key, default_folder in default_folders.items():
            if key not in paths:
                paths[key] = default_folder
                needs_save = True
        
        # Añadir dataset_distribution si no existe
        if "dataset_distribution" not in config:
            config["dataset_distribution"] = {
                "train_percent": 70,
                "val_percent": 20,
                "test_percent": 10
            }
            needs_save = True
        
        if needs_save:
            self.save_config(config)
    
    def _deep_update(self, base: Dict, update: Dict):
        """Actualiza recursivamente un diccionario"""
        for key, value in update.items():
            if key in base and isinstance(base[key], dict) and isinstance(value, dict):
                self._deep_update(base[key], value)
            else:
                base[key] = value
    
    def save_config(self, config: Optional[Dict[str, Any]] = None):
        """Guarda la configuración en archivo"""
        if config is None:
            config = self.config
        
        try:
            with open(self.config_file, 'w', encoding='utf-8') as f:
                json.dump(config, f, indent=2, ensure_ascii=False)
            self.config = config
        except Exception as e:
            print(f"Error al guardar configuración: {e}")
    
    def get(self, key_path: str, default: Any = None) -> Any:
        """Obtiene un valor usando notación de punto (ej: 'google_drive.folder_id')"""
        keys = key_path.split('.')
        value = self.config
        
        for key in keys:
            if isinstance(value, dict) and key in value:
                value = value[key]
            else:
                return default
        
        return value
    
    def set(self, key_path: str, value: Any):
        """Establece un valor usando notación de punto"""
        keys = key_path.split('.')
        config = self.config
        
        for key in keys[:-1]:
            if key not in config:
                config[key] = {}
            config = config[key]
        
        config[keys[-1]] = value
        self.save_config()
    
    def get_path(self, path_key: str) -> Path:
        """
        Obtiene una ruta como objeto Path, SIEMPRE relativa al proyecto base.
        Las rutas se resuelven desde la carpeta donde está el proyecto/ejecutable.
        """
        import logging
        logger = logging.getLogger(__name__)
        
        # Si el path_key ya incluye "paths.", quitarlo
        if path_key.startswith("paths."):
            path_key = path_key[6:]  # Quitar "paths."
            logger.warning(f"get_path recibió 'paths.{path_key}', se corrigió a '{path_key}'")
        
        path_str = self.get(f"paths.{path_key}", "")
        project_root = get_base_path()
        
        # Log para depuración
        logger.debug(f"get_path('{path_key}'): path_str obtenido = '{path_str}'")
        logger.debug(f"get_path('{path_key}'): project_root = {project_root}")
        
        if path_str:
            path = Path(path_str)
            logger.debug(f"get_path('{path_key}'): Path creado = {path}")
            logger.debug(f"get_path('{path_key}'): Es absoluto? {path.is_absolute()}")
            
            # SIEMPRE resolver desde project_root, incluso si la ruta es absoluta
            # Esto asegura que las rutas siempre estén ancladas al proyecto
            if path.is_absolute():
                # Si es absoluta, intentar extraer el nombre de carpeta relativo
                try:
                    # Verificar si está dentro del proyecto
                    relative_path = path.relative_to(project_root)
                    # Si está dentro, usar la ruta relativa
                    resolved = (project_root / relative_path).resolve(strict=False)
                    logger.debug(f"get_path('{path_key}'): Ruta absoluta convertida a relativa = {resolved}")
                except ValueError:
                    # No está dentro del proyecto, extraer solo el nombre de carpeta final
                    folder_name = path.name
                    resolved = (project_root / folder_name).resolve(strict=False)
                    logger.warning(f"get_path('{path_key}'): Ruta absoluta fuera del proyecto, usando carpeta final: {resolved}")
            else:
                # Si es relativa, hacerlo relativo al proyecto
                # Si tiene múltiples partes, usar solo la primera (nombre de carpeta)
                if len(path.parts) > 1:
                    # Si tiene múltiples partes, usar solo el nombre de carpeta final
                    folder_name = path.parts[-1]
                    resolved = (project_root / folder_name).resolve(strict=False)
                    logger.debug(f"get_path('{path_key}'): Ruta relativa con múltiples partes, usando carpeta final: {resolved}")
                else:
                    # Si es solo un nombre de carpeta, usar directamente
                    resolved = (project_root / path).resolve(strict=False)
                    logger.debug(f"get_path('{path_key}'): Ruta relativa resuelta = {resolved}")
            
            return resolved
        
        # Default: carpeta del proyecto (SOLO si no se encontró la clave)
        logger.warning(f"get_path('{path_key}'): No se encontró la ruta en config, usando project_root por defecto")
        return project_root.resolve(strict=False)
    
    def get_current_user_name(self) -> str:
        """Obtiene el nombre del usuario actual desde collaborative_config.json"""
        try:
            import json
            from pathlib import Path
            
            # Buscar collaborative_config.json en trafficlab_pro/ primero
            project_root = get_base_path()  # trafficlab_pro/
            config_file = project_root / "collaborative_config.json"
            
            # Si no existe, buscar en la raíz (compatibilidad)
            if not config_file.exists():
                root_config = project_root.parent / "collaborative_config.json"
                if root_config.exists():
                    config_file = root_config
            
            if config_file.exists():
                with open(config_file, 'r', encoding='utf-8') as f:
                    config = json.load(f)
                    current_user_id = config.get('current_user', '')
                    team_members = config.get('team_members', {})
                    
                    if current_user_id and current_user_id in team_members:
                        user_name = team_members[current_user_id].get('name', current_user_id)
                        # Retornar el nombre directamente sin validación restrictiva
                        # Esto permite nombres personalizados de trabajadores
                        return user_name if user_name else "Invitado"
            
            return "Invitado"
        except Exception as e:
            logger.warning(f"No se pudo obtener nombre de usuario: {e}")
            return "Invitado"


# Instancia global
_config_manager = None

def get_config_manager() -> ConfigManager:
    """Obtiene la instancia global del gestor de configuración"""
    global _config_manager
    if _config_manager is None:
        _config_manager = ConfigManager()
    return _config_manager


