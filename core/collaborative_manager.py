"""
Gestor de Trabajo Colaborativo
- Envío de modelos a Google Drive
- Descarga de modelos desde Google Drive
- Combinación de modelos (weighted_average, sequential, ensemble)
- Tracking de versiones
"""

import json
import os
import shutil
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional
import logging

try:
    from ultralytics import YOLO
    import torch
except ImportError:
    YOLO = None
    torch = None

from utils.config_manager import get_config_manager
from core.cloud_sync import DriveManager, DRIVE_AVAILABLE

logger = logging.getLogger(__name__)

# ID de la carpeta compartida de modelos en Google Drive
SHARED_MODELS_FOLDER_ID = "1DcZJU4p6zkx0zfLCi81JJoPDUnbWPRrE"


class CollaborativeTrainingManager:
    """Gestor para entrenamiento colaborativo con Google Drive"""
    
    def __init__(self, sync_folder: str = "Modelos", config_file: str = "collaborative_config.json", 
                 drive_folder_id: str = SHARED_MODELS_FOLDER_ID):
        self.config_manager = get_config_manager()
        
        # Obtener ruta base del proyecto (compatible con PyInstaller)
        from utils.config_manager import get_base_path
        project_root = get_base_path()
        
        # Carpeta local para caché: "Modelos" en la raíz del proyecto
        if not Path(sync_folder).is_absolute():
            self.sync_folder = project_root / sync_folder
        else:
            self.sync_folder = Path(sync_folder)
        self.sync_folder.mkdir(exist_ok=True, parents=True)
        logger.info(f"Carpeta local de modelos (caché): {self.sync_folder}")
        
        # ID de la carpeta compartida en Google Drive
        self.drive_folder_id = drive_folder_id
        logger.info(f"Carpeta compartida en Drive: {self.drive_folder_id}")
        
        # Inicializar DriveManager
        self.drive_manager = None
        if DRIVE_AVAILABLE:
            try:
                credentials_file = self.config_manager.get("google_drive.credentials_file", "credentials.json")
                auth_type = self.config_manager.get("google_drive.auth_type", "oauth")
                token_file = self.config_manager.get("google_drive.token_file", "token.json")
                
                self.drive_manager = DriveManager(
                    credentials_file=credentials_file,
                    folder_id=self.drive_folder_id,
                    auth_type=auth_type,
                    token_file=token_file
                )
                
                if self.drive_manager.authenticated:
                    logger.info("✅ DriveManager inicializado y autenticado para modelos compartidos")
                else:
                    logger.warning("⚠️ DriveManager no autenticado. Los modelos se guardarán solo localmente.")
            except Exception as e:
                logger.error(f"Error al inicializar DriveManager: {e}")
                self.drive_manager = None
        else:
            logger.warning("⚠️ Google Drive API no disponible. Los modelos se guardarán solo localmente.")
        
        # Si config_file es relativo, buscar en trafficlab_pro/ primero
        if not Path(config_file).is_absolute():
            self.config_file = project_root / config_file
            # Si no existe, buscar en la raíz (compatibilidad)
            if not self.config_file.exists():
                root_config = project_root.parent / config_file
                if root_config.exists():
                    self.config_file = root_config
        else:
            self.config_file = Path(config_file)
        
        self.config = self.load_config()
    
    def load_config(self) -> Dict:
        """Carga configuración colaborativa"""
        default_config = {
            'team_members': {
                'persona1': {'name': 'Persona 1', 'pc_id': 'PC1'},
                'persona2': {'name': 'Persona 2', 'pc_id': 'PC2'},
                'persona3': {'name': 'Persona 3', 'pc_id': 'PC3'}
            },
            'current_user': 'persona1',
            'sync_method': self.config_manager.get("collaborative.sync_method", "drive"),
            'sync_folder_path': str(self.sync_folder.absolute()),  # Mantener absoluta para compatibilidad
            'model_combination_method': self.config_manager.get("collaborative.combination_method", "weighted_average"),
            'combination_weights': None,
            'version_history': []
        }
        
        if self.config_file.exists():
            try:
                with open(self.config_file, 'r', encoding='utf-8') as f:
                    loaded = json.load(f)
                    default_config.update(loaded)
            except Exception as e:
                logger.error(f"Error al cargar configuración: {e}")
        
        return default_config
    
    def save_config(self):
        """Guarda configuración"""
        try:
            with open(self.config_file, 'w', encoding='utf-8') as f:
                json.dump(self.config, f, indent=2, ensure_ascii=False)
        except Exception as e:
            logger.error(f"Error al guardar configuración: {e}")
    
    def submit_model(self, model_path: str, user_id: str, custom_name: str = None, metadata: Dict = None) -> str:
        """
        Envía un modelo al sistema compartido (Google Drive + carpeta local)
        
        Args:
            model_path: Ruta al archivo .pt del modelo
            user_id: ID del usuario que envía
            custom_name: Nombre personalizado para el modelo (opcional)
            metadata: Metadata adicional (opcional)
        
        Returns:
            Ruta del modelo copiado localmente
        """
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(f"Modelo no encontrado: {model_path}")
        
        # Crear nombre del archivo
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        user_name = self.config['team_members'].get(user_id, {}).get('name', user_id)
        
        if custom_name:
            # Usar nombre personalizado (sin espacios, sin extensión)
            safe_name = custom_name.strip().replace(' ', '_').replace('/', '_').replace('\\', '_')
            # Remover extensión si la tiene
            if safe_name.endswith('.pt'):
                safe_name = safe_name[:-3]
            model_filename = f"{safe_name}_{timestamp}.pt"
        else:
            # Usar nombre original del archivo
            original_name = model_path.stem  # Sin extensión
            model_filename = f"{original_name}_{timestamp}.pt"
        
        # Copiar modelo a la carpeta local (caché)
        dest_path = self.sync_folder / model_filename
        
        # Si el archivo ya existe, agregar un número
        counter = 1
        while dest_path.exists():
            base_name = model_filename.rsplit('.', 1)[0]
            model_filename = f"{base_name}_{counter}.pt"
            dest_path = self.sync_folder / model_filename
            counter += 1
        
        # Copiar modelo localmente
        shutil.copy2(model_path, dest_path)
        logger.info(f"Modelo copiado localmente a: {dest_path}")
        
        # Obtener métricas del modelo
        model_info = self.analyze_model(dest_path)
        
        # Crear metadata
        submission = {
            'model_path': str(dest_path),
            'model_name': custom_name or model_path.stem,
            'original_path': str(model_path),
            'user_id': user_id,
            'user_name': user_name,
            'timestamp': timestamp,
            'submitted_at': datetime.now().isoformat(),
            'metrics': model_info.get('metrics', {}),
            'map50': model_info.get('map50'),
            'size_mb': model_info.get('size_mb'),
            'metadata': metadata or {},
            'drive_file_id': None  # Se llenará después de subir
        }
        
        # Subir a Google Drive si está disponible
        drive_file_id = None
        if self.drive_manager and self.drive_manager.authenticated:
            try:
                drive_file_id = self._upload_model_to_drive(dest_path, model_filename, submission)
                if drive_file_id:
                    submission['drive_file_id'] = drive_file_id
                    logger.info(f"✅ Modelo subido a Google Drive: {drive_file_id}")
                else:
                    logger.warning("⚠️ No se pudo subir el modelo a Drive, pero se guardó localmente")
            except Exception as e:
                logger.error(f"Error al subir modelo a Drive: {e}", exc_info=True)
                logger.warning("⚠️ Modelo guardado solo localmente debido a error en Drive")
        else:
            logger.warning("⚠️ DriveManager no disponible. Modelo guardado solo localmente.")
        
        # Guardar metadata localmente
        metadata_file = dest_path.with_suffix('.json')
        with open(metadata_file, 'w', encoding='utf-8') as f:
            json.dump(submission, f, indent=2, ensure_ascii=False)
        
        # Subir metadata a Drive también
        if drive_file_id and self.drive_manager and self.drive_manager.authenticated:
            try:
                metadata_filename = model_filename.replace('.pt', '.json')
                self._upload_file_to_drive(metadata_file, metadata_filename)
            except Exception as e:
                logger.warning(f"No se pudo subir metadata a Drive: {e}")
        
        # Añadir al historial
        self.config['version_history'].append(submission)
        self.save_config()
        
        logger.info(f"Modelo enviado: {model_filename} por {user_name}")
        return str(dest_path)
    
    def _upload_model_to_drive(self, model_path: Path, filename: str, metadata: Dict) -> Optional[str]:
        """Sube un modelo a Google Drive"""
        if not self.drive_manager or not self.drive_manager.authenticated:
            return None
        
        try:
            from googleapiclient.http import MediaFileUpload
            
            file_metadata = {
                'name': filename,
                'parents': [self.drive_folder_id]
            }
            
            media = MediaFileUpload(
                str(model_path),
                mimetype='application/octet-stream',
                resumable=True
            )
            
            logger.info(f"📤 Subiendo modelo a Drive: {filename}")
            file = self.drive_manager.service.files().create(
                body=file_metadata,
                media_body=media,
                fields='id',
                supportsAllDrives=True
            ).execute()
            
            file_id = file.get('id')
            logger.info(f"✅ Modelo subido a Drive con ID: {file_id}")
            return file_id
            
        except Exception as e:
            logger.error(f"Error al subir modelo a Drive: {e}", exc_info=True)
            return None
    
    def _upload_file_to_drive(self, file_path: Path, filename: str) -> Optional[str]:
        """Sube un archivo genérico a Google Drive"""
        if not self.drive_manager or not self.drive_manager.authenticated:
            return None
        
        try:
            from googleapiclient.http import MediaFileUpload
            
            file_metadata = {
                'name': filename,
                'parents': [self.drive_folder_id]
            }
            
            # Determinar mimetype
            if filename.endswith('.json'):
                mimetype = 'application/json'
            else:
                mimetype = 'application/octet-stream'
            
            media = MediaFileUpload(
                str(file_path),
                mimetype=mimetype,
                resumable=True
            )
            
            file = self.drive_manager.service.files().create(
                body=file_metadata,
                media_body=media,
                fields='id',
                supportsAllDrives=True
            ).execute()
            
            return file.get('id')
            
        except Exception as e:
            logger.error(f"Error al subir archivo a Drive: {e}", exc_info=True)
            return None
    
    def analyze_model(self, model_path: Path) -> Dict:
        """Analiza un modelo y extrae métricas"""
        info = {
            'path': str(model_path),
            'size_mb': model_path.stat().st_size / (1024 * 1024),
            'map50': None,
            'metrics': {}
        }
        
        if YOLO:
            try:
                model = YOLO(str(model_path))
                if hasattr(model, 'metrics'):
                    metrics = model.metrics
                    if hasattr(metrics, 'box'):
                        # Función auxiliar para convertir métricas a float (maneja arrays de NumPy)
                        def safe_float(value):
                            if value is None:
                                return None
                            try:
                                import numpy as np
                                if isinstance(value, np.ndarray):
                                    return float(value.mean())
                                return float(value)
                            except (ValueError, TypeError, AttributeError):
                                return None
                        
                        info['map50'] = safe_float(metrics.box.map50) if hasattr(metrics.box, 'map50') else None
                        info['metrics'] = {
                            'map50': safe_float(metrics.box.map50) if hasattr(metrics.box, 'map50') else None,
                            'map50_95': safe_float(metrics.box.map) if hasattr(metrics.box, 'map') else None,
                            'precision': safe_float(metrics.box.p) if hasattr(metrics.box, 'p') else None,
                            'recall': safe_float(metrics.box.r) if hasattr(metrics.box, 'r') else None
                        }
            except Exception as e:
                logger.warning(f"No se pudieron obtener métricas: {e}")
        
        return info
    
    def get_submitted_models(self, user_id: Optional[str] = None, sync_from_drive: bool = True) -> List[Dict]:
        """
        Obtiene lista de todos los modelos (desde Drive y carpeta local)
        
        Args:
            user_id: Si se especifica, filtra por usuario. Si es None, devuelve todos.
            sync_from_drive: Si True, sincroniza modelos desde Drive a carpeta local
        
        Returns:
            Lista de diccionarios con información de modelos, ordenados por fecha (más reciente primero)
        """
        models = []
        
        # Sincronizar desde Drive si está disponible
        if sync_from_drive and self.drive_manager and self.drive_manager.authenticated:
            try:
                self._sync_models_from_drive()
            except Exception as e:
                logger.error(f"Error al sincronizar desde Drive: {e}", exc_info=True)
        
        # Buscar todos los modelos .pt en la carpeta local
        for model_file in self.sync_folder.glob("*.pt"):
            metadata_file = model_file.with_suffix('.json')
            
            # Si tiene metadata, usarla
            if metadata_file.exists():
                try:
                    with open(metadata_file, 'r', encoding='utf-8') as f:
                        model_data = json.load(f)
                    
                    # Agregar ruta del archivo si no está
                    if 'model_path' not in model_data:
                        model_data['model_path'] = str(model_file)
                    
                    if user_id is None or model_data.get('user_id') == user_id:
                        models.append(model_data)
                except Exception as e:
                    logger.error(f"Error al leer metadata de {model_file}: {e}")
            else:
                # Si no tiene metadata, crear una básica
                model_data = {
                    'model_path': str(model_file),
                    'model_name': model_file.stem,
                    'user_id': 'unknown',
                    'user_name': 'Desconocido',
                    'timestamp': datetime.fromtimestamp(model_file.stat().st_mtime).strftime("%Y%m%d_%H%M%S"),
                    'submitted_at': datetime.fromtimestamp(model_file.stat().st_mtime).isoformat(),
                    'map50': None,
                    'size_mb': model_file.stat().st_size / (1024 * 1024),
                    'metrics': {}
                }
                
                # Intentar analizar el modelo para obtener métricas
                try:
                    model_info = self.analyze_model(model_file)
                    model_data['map50'] = model_info.get('map50')
                    model_data['metrics'] = model_info.get('metrics', {})
                except Exception as e:
                    logger.warning(f"No se pudieron obtener métricas de {model_file}: {e}")
                
                if user_id is None or model_data.get('user_id') == user_id:
                    models.append(model_data)
        
        # Ordenar por fecha (más reciente primero)
        return sorted(models, key=lambda x: x.get('submitted_at', ''), reverse=True)
    
    def _sync_models_from_drive(self):
        """Sincroniza modelos desde Google Drive a la carpeta local"""
        if not self.drive_manager or not self.drive_manager.authenticated:
            return
        
        try:
            from googleapiclient.http import MediaIoBaseDownload
            import io
            
            logger.info("🔄 Sincronizando modelos desde Google Drive...")
            
            # Listar todos los archivos .pt en la carpeta de Drive
            results = self.drive_manager.service.files().list(
                q=f"'{self.drive_folder_id}' in parents and mimeType='application/octet-stream' and name contains '.pt'",
                fields='files(id, name, modifiedTime, size)',
                supportsAllDrives=True,
                includeItemsFromAllDrives=True,
                orderBy='modifiedTime desc'
            ).execute()
            
            files = results.get('files', [])
            logger.info(f"Encontrados {len(files)} modelos en Drive")
            
            downloaded_count = 0
            for file_info in files:
                file_id = file_info['id']
                filename = file_info['name']
                local_path = self.sync_folder / filename
                
                # Si el archivo local no existe o es más antiguo, descargarlo
                should_download = False
                if not local_path.exists():
                    should_download = True
                else:
                    # Comparar fechas de modificación
                    try:
                        drive_time = datetime.fromisoformat(file_info['modifiedTime'].replace('Z', '+00:00'))
                        local_time = datetime.fromtimestamp(local_path.stat().st_mtime)
                        if drive_time > local_time:
                            should_download = True
                    except:
                        should_download = True
                
                if should_download:
                    try:
                        # Descargar modelo
                        request = self.drive_manager.service.files().get_media(fileId=file_id)
                        fh = io.FileIO(str(local_path), 'wb')
                        downloader = MediaIoBaseDownload(fh, request)
                        done = False
                        
                        while done is False:
                            status, done = downloader.next_chunk()
                        
                        fh.close()
                        
                        # Buscar metadata correspondiente
                        metadata_filename = filename.replace('.pt', '.json')
                        metadata_file_id = None
                        
                        # Buscar archivo JSON con el mismo nombre base
                        metadata_results = self.drive_manager.service.files().list(
                            q=f"'{self.drive_folder_id}' in parents and name='{metadata_filename}'",
                            fields='files(id)',
                            supportsAllDrives=True,
                            includeItemsFromAllDrives=True
                        ).execute()
                        
                        metadata_files = metadata_results.get('files', [])
                        if metadata_files:
                            metadata_file_id = metadata_files[0]['id']
                            
                            # Descargar metadata
                            metadata_request = self.drive_manager.service.files().get_media(fileId=metadata_file_id)
                            metadata_path = local_path.with_suffix('.json')
                            metadata_fh = io.FileIO(str(metadata_path), 'wb')
                            metadata_downloader = MediaIoBaseDownload(metadata_fh, metadata_request)
                            done = False
                            
                            while done is False:
                                status, done = metadata_downloader.next_chunk()
                            
                            metadata_fh.close()
                        
                        downloaded_count += 1
                        logger.debug(f"Descargado: {filename}")
                    except Exception as e:
                        logger.error(f"Error al descargar {filename}: {e}")
            
            if downloaded_count > 0:
                logger.info(f"✅ Sincronizados {downloaded_count} modelos desde Drive")
            else:
                logger.info("✅ Todos los modelos ya están sincronizados")
                
        except Exception as e:
            logger.error(f"Error al sincronizar desde Drive: {e}", exc_info=True)
    
    def combine_models_weighted_average(self, model_paths: List[str], 
                                       weights: Optional[List[float]] = None) -> str:
        """Combina múltiples modelos usando promedio ponderado de pesos"""
        if len(model_paths) < 2:
            raise ValueError("Se necesitan al menos 2 modelos para combinar")
        
        if not YOLO:
            raise ImportError("Ultralytics YOLO no está instalado")
        
        logger.info(f"Combinando {len(model_paths)} modelos...")
        
        # Cargar modelos
        models = []
        for path in model_paths:
            try:
                model = YOLO(path)
                models.append(model)
                logger.info(f"   Cargado: {Path(path).name}")
            except Exception as e:
                logger.error(f"   Error al cargar {path}: {e}")
                raise
        
        # Obtener pesos si no se proporcionan (basado en mAP50)
        if weights is None:
            map50_scores = []
            for path in model_paths:
                info = self.analyze_model(Path(path))
                map50 = info.get('map50', 0.5)
                map50_scores.append(max(map50, 0.1))
            
            # Normalizar pesos
            total = sum(map50_scores)
            weights = [s / total for s in map50_scores]
            logger.info(f"   Pesos calculados (basados en mAP50): {[f'{w:.3f}' for w in weights]}")
        else:
            # Normalizar pesos proporcionados
            total = sum(weights)
            weights = [w / total for w in weights]
        
        # Obtener el modelo base
        base_model = models[0]
        combined_state_dict = base_model.model.state_dict().copy()
        
        # Combinar pesos
        for key in combined_state_dict.keys():
            if 'num_batches_tracked' in key:
                continue
            
            # Inicializar con primer modelo * su peso
            combined_state_dict[key] = combined_state_dict[key] * weights[0]
            
            # Sumar los demás modelos
            for i, model in enumerate(models[1:], 1):
                if key in model.model.state_dict():
                    combined_state_dict[key] += model.model.state_dict()[key] * weights[i]
        
        # Crear modelo combinado
        combined_model = YOLO(model_paths[0])
        combined_model.model.load_state_dict(combined_state_dict)
        
        # Guardar modelo combinado
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_name = f"modelo_maestro_combinado_{timestamp}.pt"
        output_path = self.sync_folder / "maestro" / output_name
        combined_model.save(str(output_path))
        
        # Validar modelo combinado
        logger.info("Validando modelo combinado...")
        try:
            metrics = combined_model.val()
            # Función auxiliar para convertir métricas a float (maneja arrays de NumPy)
            def safe_float(value):
                if value is None:
                    return None
                try:
                    import numpy as np
                    if isinstance(value, np.ndarray):
                        return float(value.mean())
                    return float(value)
                except (ValueError, TypeError, AttributeError):
                    return None
            
            map50 = safe_float(metrics.box.map50) if hasattr(metrics.box, 'map50') else None
            if map50 is not None:
                logger.info(f"   mAP50 del modelo combinado: {map50:.4f}")
        except Exception as e:
            logger.warning(f"   No se pudo validar: {e}")
        
        # Guardar metadata
        metadata = {
            'output_path': str(output_path),
            'source_models': model_paths,
            'weights': weights,
            'combination_method': 'weighted_average',
            'timestamp': timestamp,
            'created_at': datetime.now().isoformat()
        }
        
        metadata_file = output_path.with_suffix('.json')
        with open(metadata_file, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Modelo maestro guardado: {output_name}")
        return str(output_path)
    
    def combine_models_sequential(self, model_paths: List[str]) -> str:
        """Combina modelos usando fine-tuning secuencial"""
        if len(model_paths) < 2:
            raise ValueError("Se necesitan al menos 2 modelos")
        
        if not YOLO:
            raise ImportError("Ultralytics YOLO no está instalado")
        
        logger.info(f"Combinando {len(model_paths)} modelos secuencialmente...")
        
        # Empezar con el primer modelo
        current_model = YOLO(model_paths[0])
        logger.info(f"   Modelo base: {Path(model_paths[0]).name}")
        
        # Fine-tune con cada modelo adicional
        for i, path in enumerate(model_paths[1:], 1):
            logger.info(f"   Fine-tuning con modelo {i+1}/{len(model_paths)}: {Path(path).name}")
            
            next_model = YOLO(path)
            
            # Promedio simple de pesos (50% actual, 50% nuevo)
            current_state = current_model.model.state_dict()
            next_state = next_model.model.state_dict()
            
            for key in current_state.keys():
                if 'num_batches_tracked' not in key and key in next_state:
                    current_state[key] = (current_state[key] * 0.5 + next_state[key] * 0.5)
            
            current_model.model.load_state_dict(current_state)
        
        # Guardar modelo combinado
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_name = f"modelo_maestro_secuencial_{timestamp}.pt"
        output_path = self.sync_folder / "maestro" / output_name
        current_model.save(str(output_path))
        
        logger.info(f"Modelo maestro guardado: {output_name}")
        return str(output_path)
    
    def create_ensemble_config(self, model_paths: List[str], 
                              output_config: str = "ensemble_config.yaml") -> str:
        """Crea configuración para ensemble de modelos"""
        import yaml
        
        ensemble_data = {
            'ensemble_models': [str(Path(p).absolute()) for p in model_paths],
            'voting_method': 'weighted_average',
            'weights': None,
            'created_at': datetime.now().isoformat()
        }
        
        # Calcular pesos basados en mAP50
        map50_scores = []
        for path in model_paths:
            info = self.analyze_model(Path(path))
            map50 = info.get('map50', 0.5)
            map50_scores.append(max(map50, 0.1))
        
        total = sum(map50_scores)
        ensemble_data['weights'] = [s / total for s in map50_scores]
        
        # Guardar configuración
        with open(output_config, 'w', encoding='utf-8') as f:
            yaml.dump(ensemble_data, f, default_flow_style=False, allow_unicode=True)
        
        logger.info(f"Configuración de ensemble guardada: {output_config}")
        return output_config

