"""
Orquestador de Entrenamiento
- Distribución de dataset (80/20)
- Entrenamiento local con YOLO11
- Comparación de métricas
- Auto-upload a Drive
"""

import os
import csv
import shutil
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from datetime import datetime
import logging
import subprocess
import threading

try:
    from ultralytics import YOLO
    import torch
except ImportError:
    YOLO = None
    torch = None

from utils.config_manager import get_config_manager, get_base_path
from core.cloud_sync import DriveManager
from core.model_manager import ModelManager
from core.training_feedback_manager import TrainingFeedbackManager
from core.unified_database_manager import UnifiedDatabaseManager
from core.ai_brain import AIBrain

logger = logging.getLogger(__name__)


class TrainerManager:
    """Orquestador de entrenamiento"""
    
    def __init__(self):
        self.config = get_config_manager()
        self.model_manager = ModelManager()
        self.drive_manager = None
        self.feedback_manager = TrainingFeedbackManager()
        
        # Unified Database y AI Brain (opcionales)
        try:
            self.unified_db = UnifiedDatabaseManager(enabled=True)
            self.ai_brain = AIBrain(enabled=True)
        except Exception as e:
            logger.warning(f"No se pudo inicializar unified_db/ai_brain: {e}")
            self.unified_db = None
            self.ai_brain = None
        
        # Inicializar DriveManager si está configurado (manejar errores silenciosamente)
        credentials_file = self.config.get("google_drive.credentials_file", "credentials.json")
        folder_id = self.config.get("google_drive.folder_id", "")
        auth_type = self.config.get("google_drive.auth_type", "oauth")
        token_file = self.config.get("google_drive.token_file", "token.json")
        
        # Normalizar ruta de credenciales
        if credentials_file:
            creds_path = Path(credentials_file)
            project_root = get_base_path()  # Compatible con PyInstaller
            
            if not creds_path.is_absolute():
                # Normalizar: remover "trafficlab_pro/" del inicio si está presente
                path_str = str(creds_path).replace("\\", "/")
                if path_str.startswith("trafficlab_pro/"):
                    path_str = path_str[len("trafficlab_pro/"):]
                
                # project_root ya es trafficlab_pro/, solo agregar el path restante
                if path_str:
                    credentials_file = str(project_root / path_str)
                else:
                    credentials_file = str(project_root / creds_path.name)
        
        # Normalizar ruta de token
        token_path = Path(token_file)
        project_root = get_base_path()  # Compatible con PyInstaller
        if not token_path.is_absolute():
            path_str = str(token_path).replace("\\", "/")
            if path_str.startswith("trafficlab_pro/"):
                path_str = path_str[len("trafficlab_pro/"):]
            if path_str:
                token_file = str(project_root / path_str)
            else:
                token_file = str(project_root / token_path.name)
        
        if folder_id:
            try:
                self.drive_manager = DriveManager(
                    credentials_file=credentials_file,
                    folder_id=folder_id,
                    auth_type=auth_type,
                    token_file=token_file
                )
            except Exception as e:
                logger.warning(f"No se pudo inicializar DriveManager: {e}")
                self.drive_manager = None
    
    def distribute_dataset(self, frames_dir: Path, labels_dir: Path, 
                          output_dataset_dir: Path, 
                          train_percent: float = 70,
                          val_percent: float = 20,
                          test_percent: float = 10,
                          create_backup: bool = True) -> Dict[str, int]:
        """
        Distribuye frames y labels en train/val/test según porcentajes
        
        Args:
            frames_dir: Directorio con frames (.jpg)
            labels_dir: Directorio con labels (.txt)
            output_dataset_dir: Directorio de salida para dataset
            train_percent: Porcentaje para entrenamiento (default: 70)
            val_percent: Porcentaje para validación (default: 20)
            test_percent: Porcentaje para test (default: 10)
            create_backup: Si True, crea respaldo del dataset anterior antes de distribuir
        
        Returns:
            Estadísticas de distribución
        """
        # Validar porcentajes
        total_percent = train_percent + val_percent + test_percent
        if abs(total_percent - 100.0) > 0.01:
            raise ValueError(f"Los porcentajes deben sumar 100%, actual: {total_percent}%")
        
        frames_dir = Path(frames_dir)
        labels_dir = Path(labels_dir)
        output_dataset_dir = Path(output_dataset_dir)
        
        # Crear backup si existe dataset anterior
        if create_backup and output_dataset_dir.exists():
            try:
                from core.dataset_backup_manager import DatasetBackupManager
                project_root = get_base_path()  # Compatible con PyInstaller
                backup_manager = DatasetBackupManager(project_root)
                
                # Obtener métricas del último modelo si existen
                last_metrics = backup_manager.get_last_model_metrics()
                
                # Crear backup
                backup_id = backup_manager.create_backup(output_dataset_dir, last_metrics)
                logger.info(f"Respaldo creado antes de nueva distribución: {backup_id}")
                
                # Limpiar dataset anterior para nueva distribución
                shutil.rmtree(output_dataset_dir)
            except Exception as e:
                logger.warning(f"Error al crear backup: {e}. Continuando sin backup.")
        
        # Crear estructura YOLO
        train_images = output_dataset_dir / "train" / "images"
        train_labels = output_dataset_dir / "train" / "labels"
        val_images = output_dataset_dir / "val" / "images"
        val_labels = output_dataset_dir / "val" / "labels"
        test_images = output_dataset_dir / "test" / "images"
        test_labels = output_dataset_dir / "test" / "labels"
        
        for dir_path in [train_images, train_labels, val_images, val_labels, test_images, test_labels]:
            dir_path.mkdir(parents=True, exist_ok=True)
        
        # Obtener todos los frames
        frame_files = list(frames_dir.glob("*.jpg")) + list(frames_dir.glob("*.png"))
        random.shuffle(frame_files)
        
        total_frames = len(frame_files)
        if total_frames == 0:
            logger.warning("No hay frames para distribuir")
            return {'train': 0, 'val': 0, 'test': 0}
        
        # Calcular índices de división
        train_count = int(total_frames * train_percent / 100)
        val_count = int(total_frames * val_percent / 100)
        test_count = total_frames - train_count - val_count  # El resto va a test
        
        # Asegurar que val tenga al menos 1 imagen si hay suficientes imágenes
        # YOLO requiere al menos 1 imagen en val para entrenar
        if total_frames >= 3:  # Si hay al menos 3 imágenes, asegurar val
            if val_count == 0:
                # Tomar 1 de train para val
                val_count = 1
                train_count = max(1, train_count - 1)  # Asegurar que train tenga al menos 1
                test_count = total_frames - train_count - val_count
            elif val_count == 0 and train_count > 1:
                # Si aún es 0 pero train tiene más de 1, tomar de train
                val_count = 1
                train_count -= 1
                test_count = total_frames - train_count - val_count
        
        # Recalcular si los conteos no suman correctamente
        if train_count + val_count + test_count != total_frames:
            # Ajustar test para que sume correctamente
            test_count = total_frames - train_count - val_count
        
        # Asegurar que train tenga al menos 1 imagen
        if train_count == 0 and total_frames > 0:
            train_count = 1
            if val_count > 0:
                val_count -= 1
            test_count = total_frames - train_count - val_count
        
        # Dividir
        train_frames = frame_files[:train_count]
        val_frames = frame_files[train_count:train_count + val_count]
        test_frames = frame_files[train_count + val_count:]
        
        stats = {'train': 0, 'val': 0, 'test': 0}
        
        # Copiar frames y labels de train
        for frame_file in train_frames:
            label_file = labels_dir / frame_file.with_suffix('.txt').name
            shutil.copy2(frame_file, train_images / frame_file.name)
            if label_file.exists():
                shutil.copy2(label_file, train_labels / label_file.name)
            stats['train'] += 1
        
        # Copiar frames y labels de val
        for frame_file in val_frames:
            label_file = labels_dir / frame_file.with_suffix('.txt').name
            shutil.copy2(frame_file, val_images / frame_file.name)
            if label_file.exists():
                shutil.copy2(label_file, val_labels / label_file.name)
            stats['val'] += 1
        
        # Copiar frames y labels de test
        for frame_file in test_frames:
            label_file = labels_dir / frame_file.with_suffix('.txt').name
            shutil.copy2(frame_file, test_images / frame_file.name)
            if label_file.exists():
                shutil.copy2(label_file, test_labels / label_file.name)
            stats['test'] += 1
        
        logger.info(f"Dataset distribuido: {stats['train']} train ({train_percent}%), "
                   f"{stats['val']} val ({val_percent}%), {stats['test']} test ({test_percent}%)")
        return stats
    
    def create_data_yaml(self, dataset_dir: Path, classes: List[str], 
                        output_path: Path) -> Path:
        """
        Crea archivo data.yaml para YOLO con train/val/test
        
        Args:
            dataset_dir: Directorio del dataset
            classes: Lista de nombres de clases
            output_path: Ruta de salida para data.yaml
        
        Returns:
            Ruta al archivo creado
        """
        output_path = Path(output_path)
        dataset_dir = Path(dataset_dir).resolve()  # Convertir a absoluto
        
        # Verificar que el directorio del dataset existe
        if not dataset_dir.exists():
            raise FileNotFoundError(f"El directorio del dataset no existe: {dataset_dir}")
        
        # Rutas absolutas para train/val/test
        train_path = (dataset_dir / "train" / "images").resolve()
        val_path = (dataset_dir / "val" / "images").resolve()
        test_path = (dataset_dir / "test" / "images").resolve()
        
        # Verificar que las carpetas existan
        missing_paths = []
        if not train_path.exists():
            missing_paths.append(f"train/images: {train_path}")
        if not val_path.exists():
            missing_paths.append(f"val/images: {val_path}")
        if not test_path.exists():
            missing_paths.append(f"test/images: {test_path}")
        
        if missing_paths:
            error_msg = f"Las siguientes carpetas del dataset no existen:\n" + "\n".join(missing_paths)
            error_msg += f"\n\nDataset directory: {dataset_dir}"
            error_msg += f"\n\nAsegúrate de que el dataset esté correctamente distribuido antes de entrenar."
            raise FileNotFoundError(error_msg)
        
        # Verificar que haya imágenes en cada carpeta
        train_images = list(train_path.glob("*.jpg")) + list(train_path.glob("*.png"))
        val_images = list(val_path.glob("*.jpg")) + list(val_path.glob("*.png"))
        test_images = list(test_path.glob("*.jpg")) + list(test_path.glob("*.png"))
        
        if len(train_images) == 0:
            raise ValueError(f"No se encontraron imágenes en {train_path}")
        
        # YOLO requiere al menos 1 imagen en val para entrenar
        if len(val_images) == 0:
            error_msg = (
                f"No se encontraron imágenes en {val_path}.\n\n"
                f"YOLO requiere al menos 1 imagen en la carpeta de validación para entrenar.\n\n"
                f"Por favor, redistribuye el dataset usando el botón 'Distribuir Dataset'.\n"
                f"Se recomienda tener al menos 3 imágenes para una distribución adecuada."
            )
            raise ValueError(error_msg)
        
        # Convertir a rutas absolutas como strings (YOLO acepta rutas absolutas)
        train_path_str = str(train_path).replace("\\", "/")
        val_path_str = str(val_path).replace("\\", "/")
        test_path_str = str(test_path).replace("\\", "/")
        
        yaml_content = f"""# Dataset generado por TrafficLab Pro
# Fecha: {datetime.now().isoformat()}

train: {train_path_str}
val: {val_path_str}
test: {test_path_str}

# Número de clases
nc: {len(classes)}

# Nombres de las clases
names:
"""
        for i, cls_name in enumerate(classes):
            yaml_content += f"  {i}: '{cls_name}'\n"
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(yaml_content)
        
        logger.info(f"data.yaml creado: {output_path}")
        logger.info(f"  Train: {train_path_str} ({len(train_images)} imágenes)")
        logger.info(f"  Val: {val_path_str} ({len(val_images)} imágenes)")
        logger.info(f"  Test: {test_path_str} ({len(test_images)} imágenes)")
        return output_path
    
    def evaluate_training_result(self, metrics: Dict) -> str:
        """
        Evalúa resultado de entrenamiento (wrapper para feedback manager)
        
        Args:
            metrics: Métricas del modelo entrenado
        
        Returns:
            'positivo', 'negativo', o 'neutral'
        """
        if not self.feedback_manager.enabled:
            return 'neutral'
        
        return self.feedback_manager.evaluate_training_result(metrics)
    
    def train_model(self, model_path: str, data_yaml: str, 
                   experiment_name: str = None, 
                   progress_callback=None,
                   checkpoint_path: Optional[str] = None,
                   learning_rate: Optional[float] = None) -> Dict:
        """
        Entrena un modelo localmente
        
        Args:
            model_path: Ruta al modelo base
            data_yaml: Ruta al data.yaml
            experiment_name: Nombre del experimento
            progress_callback: Función callback para progreso
        
        Returns:
            Diccionario con resultados del entrenamiento
        """
        if not YOLO:
            raise ImportError("Ultralytics YOLO no está instalado")
        
        # Verificar GPU disponible y FORZAR uso
        # Ultralytics acepta solo el índice del dispositivo (0) o 'cpu'
        device = 'cpu'  # Por defecto CPU
        device_int = None  # Para verificación de memoria
        if torch and torch.cuda.is_available():
            device_int = self.config.get("training.device", 0)
            # Validar que el device existe
            if device_int >= torch.cuda.device_count():
                logger.warning(f"Device {device_int} no disponible, usando 0")
                device_int = 0
            device = device_int  # Pasar solo el índice (0, 1, etc.) - Ultralytics lo gestiona
            logger.info(f"[GPU] Usando GPU {device_int}: {torch.cuda.get_device_name(device_int)}")
            logger.info(f"[GPU] Dispositivo configurado como índice: {device}")
        else:
            logger.warning("GPU no disponible, usando CPU")
        
        # Configuración de entrenamiento
        # OPTIMIZACIÓN: Reducir imgsz de 1280 a 640 reduce carga CPU en ~75%
        imgsz = self.config.get("training.imgsz", 640)
        # OPTIMIZACIÓN: Aumentar batch_size para mejor utilización de GPU y reducir carga en RAM
        # Batch más grande = más trabajo para GPU, menos carga en RAM del sistema
        default_batch_size = 32  # Aumentado para mejor uso de GPU
        if torch and torch.cuda.is_available() and device != 'cpu':
            gpu_memory_gb = torch.cuda.get_device_properties(device_int).total_memory / 1024**3
            if gpu_memory_gb >= 12:
                default_batch_size = 64  # GPU con >=12GB puede manejar batch muy grande
            elif gpu_memory_gb >= 8:
                default_batch_size = 32  # GPU con >=8GB usa batch grande
            elif gpu_memory_gb >= 4:
                default_batch_size = 16  # GPU con >=4GB usa batch medio
            else:
                default_batch_size = 8   # GPU con <4GB usa batch pequeño
        batch_size = self.config.get("training.batch_size", default_batch_size)
        epochs = self.config.get("training.epochs", 50)
        patience = self.config.get("training.patience", 20)
        
        # Usar learning rate personalizado si se proporciona, sino usar el de la configuración
        if learning_rate is not None:
            lr = learning_rate
            logger.info(f"Usando learning rate personalizado: {lr}")
        else:
            lr = self.config.get("training.learning_rate", 0.001)
        
        # Detectar Windows y ajustar workers para evitar errores de multiprocessing
        import platform
        is_windows = platform.system() == "Windows"
        
        # OPTIMIZACIÓN: Reducir workers para limitar uso de RAM
        # Menos workers = menos RAM usada, más trabajo para GPU con batch más grande
        if is_windows:
            # Reducir workers para limitar RAM (2 es un buen balance)
            workers = self.config.get("training.workers", 2)
            logger.info(f"Windows detectado: usando workers={workers} para limitar uso de RAM")
            logger.info("NOTA: Si aparece error 'BrokenPipe', cambia workers a 0 en la configuración")
        else:
            workers = self.config.get("training.workers", 2)  # Reducido de 4 a 2 para limitar RAM
        
        # Determinar si estamos continuando desde un checkpoint
        is_resume = checkpoint_path is not None
        
        if is_resume:
            # Para resume, necesitamos encontrar el directorio del checkpoint anterior
            checkpoint_path_obj = Path(checkpoint_path)
            logger.info(f"Continuando entrenamiento desde checkpoint: {checkpoint_path_obj.name}")
            
            # Buscar el directorio del experimento anterior (normalmente en runs/detect/experiment_name)
            # El checkpoint está en runs/detect/experiment_name/weights/best.pt o last.pt
            checkpoint_dir = checkpoint_path_obj.parent.parent  # Subir desde weights/ al experimento
            
            # Si el checkpoint está en un directorio de experimento válido, usar resume
            if (checkpoint_dir / "args.yaml").exists() or (checkpoint_dir / "results.csv").exists():
                # Es un experimento anterior, usar resume
                model_path = checkpoint_path
                experiment_name = checkpoint_dir.name  # Usar el mismo nombre del experimento
                logger.info(f"Resumiendo experimento: {experiment_name}")
            else:
                # Es solo un modelo, no un experimento completo, usar como modelo base
                model_path = checkpoint_path
                if experiment_name is None:
                    experiment_name = f"trafficlab_continue_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
                logger.info(f"Usando checkpoint como modelo base para nuevo experimento: {experiment_name}")
                is_resume = False  # No es resume real, es fine-tuning
        else:
            if experiment_name is None:
                experiment_name = f"trafficlab_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        # Obtener directorio del proyecto (trafficlab_pro)
        # IMPORTANTE: Usar get_base_path() para compatibilidad con PyInstaller
        # Esto asegura que los resultados se guarden en el directorio del .exe, no en sys._MEIPASS
        # get_base_path() retorna Path(sys.executable).parent cuando está compilado
        # Por lo tanto, runs_dir será siempre relativo a donde esté el .exe
        project_root = get_base_path()
        runs_dir = project_root / "runs"
        runs_dir.mkdir(parents=True, exist_ok=True)
        
        # Logging detallado para verificar la ubicación
        logger.info(f"Directorio base (donde está el .exe): {project_root.absolute()}")
        logger.info(f"Runs directory (absoluto): {runs_dir.absolute()}")
        logger.info(f"Runs directory (relativo al .exe): runs/")
        
        # Logging informativo sobre GPU antes de iniciar
        if device != 'cpu' and torch.cuda.is_available():
            gpu_memory_gb = torch.cuda.get_device_properties(device_int).total_memory / 1024**3
            logger.info(f"[GPU] GPU disponible: {torch.cuda.get_device_name(device_int)}")
            logger.info(f"[GPU] Memoria GPU total: {gpu_memory_gb:.2f} GB")
            logger.info(f"[GPU] Dispositivo configurado como índice: {device}")
            logger.info(f"[GPU] Batch size optimizado: {batch_size} (para maximizar uso de GPU)")
        
        logger.info(f"Iniciando entrenamiento: {experiment_name}")
        logger.info(f"  Modelo base: {Path(model_path).name}")
        logger.info(f"  Modo: {'RESUME' if is_resume else 'NUEVO ENTRENAMIENTO'}")
        logger.info(f"  Device: {device}, Imgsz: {imgsz}, Batch: {batch_size}, Epochs: {epochs}, Workers: {workers}")
        logger.info(f"  Cache: disk (libera RAM para otras tareas)")
        logger.info(f"  Runs directory: {runs_dir}")
        
        try:
            # Configurar multiprocessing para Windows si es necesario
            if is_windows:
                import multiprocessing
                
                # IMPORTANTE: Verificar si estamos en un proceso hijo antes de configurar
                # Si estamos en un proceso hijo, no configurar nada y usar workers=0
                is_child_process = False
                if hasattr(multiprocessing, 'current_process'):
                    try:
                        current_process = multiprocessing.current_process()
                        if current_process.name != 'MainProcess':
                            is_child_process = True
                            logger.warning("Proceso hijo de multiprocessing detectado: usando workers=0")
                            workers = 0  # Forzar workers=0 en procesos hijos
                    except Exception:
                        pass
                
                # Solo configurar el método de inicio si estamos en el proceso principal
                if not is_child_process:
                    # Configurar método de inicio para multiprocessing (solo si no está configurado)
                    try:
                        current_method = multiprocessing.get_start_method(allow_none=True)
                        if current_method != 'spawn':
                            multiprocessing.set_start_method('spawn', force=False)
                            logger.debug("Método de multiprocessing configurado a 'spawn'")
                    except RuntimeError:
                        # Ya está configurado, continuar
                        pass
            
            # Cargar modelo - Ultralytics gestiona el dispositivo automáticamente
            model = YOLO(model_path)
            logger.info("Modelo cargado. Ultralytics gestionará el dispositivo automáticamente.")
            
            # Preparar parámetros de entrenamiento
            train_params = {
                'data': data_yaml,
                'epochs': epochs,
                'imgsz': imgsz,
                'batch': batch_size,
                'name': experiment_name,
                'project': str(runs_dir),  # Guardar en trafficlab_pro/runs
                'patience': patience,
                'save': True,
                'save_period': 10,
                'val': True,
                'plots': True,
                'verbose': True,  # Mostrar progreso detallado (esto muestra las épocas)
                'device': device,  # Pasar solo el índice (0) o 'cpu' - Ultralytics gestiona automáticamente
                'lr0': lr,
                'warmup_epochs': 3,
                'workers': workers,  # Reducido a 2 para limitar RAM (más trabajo para GPU)
                'cache': 'disk',  # OPTIMIZACIÓN: Cache en disco en lugar de RAM (libera RAM para otras tareas)
                # 'cache': False,  # Alternativa: sin cache (usa menos recursos pero más lento)
            }
            
            # Si es resume, agregar el parámetro resume
            if is_resume:
                train_params['resume'] = True
                logger.info("Usando resume=True para continuar desde checkpoint")
            
            # Verificar GPU antes de entrenar
            if device != 'cpu' and torch.cuda.is_available() and device_int is not None:
                memory_before = torch.cuda.memory_allocated(device_int) / 1024**2  # MB
                logger.info(f"[GPU] Memoria GPU antes de entrenar: {memory_before:.2f} MB")
            
            # Entrenar con workers ajustados para evitar errores de multiprocessing en Windows
            # project=runs_dir hace que YOLO guarde en trafficlab_pro/runs/detect/experiment_name
            # Ultralytics gestiona automáticamente el dispositivo sin interferencia manual
            logger.info("Iniciando entrenamiento... Las epocas se mostraran en la consola y en los logs.")
            logger.info("=" * 60)
            results = model.train(**train_params)
            logger.info("=" * 60)
            
            # Verificar GPU después de entrenar
            if device != 'cpu' and torch.cuda.is_available() and device_int is not None:
                memory_after = torch.cuda.memory_allocated(device_int) / 1024**2  # MB
                logger.info(f"[GPU] Memoria GPU después de entrenar: {memory_after:.2f} MB")
            
            logger.info("Entrenamiento completado. Obteniendo metricas finales...")
            
            # Obtener métricas finales
            metrics = model.val()
            
            # Función auxiliar para convertir métricas a float (maneja arrays de NumPy)
            def safe_float(value):
                """Convierte métrica a float, manejando arrays de NumPy"""
                if value is None:
                    return None
                try:
                    import numpy as np
                    if isinstance(value, np.ndarray):
                        # Si es un array, tomar el promedio (métrica general)
                        return float(value.mean())
                    return float(value)
                except (ValueError, TypeError, AttributeError):
                    return None
            
            result_dict = {
                'experiment_name': experiment_name,
                'model_path': str(Path(model.trainer.save_dir) / 'weights' / 'best.pt'),
                'metrics': {
                    'map50': safe_float(metrics.box.map50) if hasattr(metrics.box, 'map50') else None,
                    'map50_95': safe_float(metrics.box.map) if hasattr(metrics.box, 'map') else None,
                    'precision': safe_float(metrics.box.p) if hasattr(metrics.box, 'p') else None,
                    'recall': safe_float(metrics.box.r) if hasattr(metrics.box, 'r') else None
                },
                'save_dir': str(model.trainer.save_dir)
            }
            
            logger.info(f"Entrenamiento completado: mAP50={result_dict['metrics']['map50']:.4f}")
            
            # Vincular modelo con dataset y registrar en unified_db y ai_brain
            if self.unified_db and self.unified_db.enabled:
                try:
                    # Obtener ruta del dataset usado desde data_yaml
                    data_yaml_path = Path(data_yaml)
                    dataset_path = str(data_yaml_path.parent)  # Directorio padre de data.yaml contiene train/val/test
                    
                    # Extraer versión del modelo del nombre del experimento o generar una
                    model_version = f"yolo_{experiment_name}" if experiment_name else f"yolo_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
                    
                    # Vincular modelo con dataset
                    self.unified_db.link_model_to_dataset(
                        model_version=model_version,
                        model_path=result_dict['model_path'],
                        dataset_path=dataset_path,
                        metrics=result_dict['metrics']
                    )
                    logger.info(f"Modelo {model_version} vinculado con dataset en unified_db")
                except Exception as e:
                    logger.warning(f"Error al vincular modelo con dataset: {e}")
            
            # Registrar evento en ai_brain
            if self.ai_brain and self.ai_brain.enabled:
                try:
                    model_version = f"yolo_{experiment_name}" if experiment_name else f"yolo_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
                    
                    self.ai_brain.record_learning(
                        event_type="model_trained",
                        data={
                            "model_version": model_version,
                            "model_path": result_dict['model_path'],
                            "experiment_name": experiment_name,
                            "metrics": result_dict['metrics']
                        }
                    )
                    
                    # Rastrear rendimiento
                    self.ai_brain.track_performance(
                        model_version=model_version,
                        metrics=result_dict['metrics']
                    )
                    logger.info(f"Evento de entrenamiento registrado en ai_brain")
                except Exception as e:
                    logger.warning(f"Error al registrar en ai_brain: {e}")
            
            # Evaluar resultado y procesar feedback
            if self.feedback_manager.enabled:
                try:
                    result = self.feedback_manager.evaluate_training_result(
                        result_dict['metrics'],
                        experiment_name
                    )
                    
                    if result == 'positivo' and self.feedback_manager.auto_positive:
                        # Procesar automáticamente resultado positivo
                        feedback_result = self.feedback_manager.process_positive_result(
                            result_dict['metrics'],
                            result_dict['model_path'],
                            experiment_name
                        )
                        result_dict['feedback'] = feedback_result
                        logger.info(f"Feedback positivo procesado: {feedback_result['message']}")
                    
                    elif result == 'negativo':
                        # Resultado negativo: requiere confirmación
                        feedback_result = self.feedback_manager.process_negative_result(
                            result_dict['metrics'],
                            result_dict['model_path'],
                            experiment_name,
                            user_confirmed=False  # Se confirmará desde UI
                        )
                        result_dict['feedback'] = feedback_result
                        result_dict['feedback_result'] = result
                        logger.warning(f"Feedback negativo detectado: requiere confirmación del usuario")
                    
                    else:
                        result_dict['feedback_result'] = result
                
                except Exception as e:
                    logger.error(f"Error en feedback loop: {e}", exc_info=True)
                    # No fallar el entrenamiento por error en feedback
                    result_dict['feedback_error'] = str(e)
            
            return result_dict
            
        except Exception as e:
            import traceback
            error_details = traceback.format_exc()
            logger.error(f"Error en entrenamiento: {e}")
            logger.error(f"Detalles del error:\n{error_details}")
            
            # Si es un error de pickle/multiprocessing, sugerir solución
            if "pickle" in str(e).lower() or "multiprocessing" in str(e).lower():
                logger.error(
                    "ERROR DE MULTIPROCESSING: Este error es comun en Windows.\n"
                    "El sistema ya deberia estar usando workers=0, pero si persiste,\n"
                    "verifica que no haya otros procesos bloqueando los recursos."
                )
            
            raise
    
    def compare_and_upload(self, new_model_path: str, new_metrics: Dict, 
                          user_name: str = "usuario") -> bool:
        """
        Compara métricas y sube a Drive si mejora
        
        Args:
            new_model_path: Ruta al nuevo modelo
            new_metrics: Métricas del nuevo modelo
            user_name: Nombre del usuario
        
        Returns:
            True si se subió, False si no mejoró
        """
        if not self.drive_manager:
            logger.warning("DriveManager no configurado, no se puede subir")
            return False
        
        # Obtener mejor modelo local
        local_models = self.model_manager.scan_models()
        if not local_models:
            logger.info("No hay modelos locales para comparar, subiendo nuevo modelo")
            return self.drive_manager.upload_results(new_model_path, new_metrics, user_name)
        
        # Encontrar mejor modelo local
        best_local = None
        best_map50 = -1.0
        
        for model in local_models:
            map50 = model.get('map50')
            if map50 and map50 > best_map50:
                best_map50 = map50
                best_local = model
        
        new_map50 = new_metrics.get('map50', 0.0)
        threshold = self.config.get("training.auto_upload_threshold", 0.01)
        
        # Verificar si mejora
        if new_map50 >= best_map50 + threshold:
            logger.info(f"Nuevo modelo mejora: {new_map50:.4f} vs {best_map50:.4f} (+{new_map50 - best_map50:.4f})")
            return self.drive_manager.upload_results(new_model_path, new_metrics, user_name)
        else:
            logger.info(f"Nuevo modelo no mejora: {new_map50:.4f} vs {best_map50:.4f}")
            return False
    
    def read_training_results(self, results_dir: Path) -> Dict:
        """Lee resultados del entrenamiento desde results.csv"""
        results_csv = results_dir / "results.csv"
        
        if not results_csv.exists():
            return {}
        
        try:
            with open(results_csv, 'r') as f:
                reader = csv.DictReader(f)
                rows = list(reader)
                
                if not rows:
                    return {}
                
                # Obtener última fila (última época)
                last_row = rows[-1]
                
                return {
                    'map50': float(last_row.get('metrics/mAP50(B)', 0)),
                    'map50_95': float(last_row.get('metrics/mAP50-95(B)', 0)),
                    'precision': float(last_row.get('metrics/precision(B)', 0)),
                    'recall': float(last_row.get('metrics/recall(B)', 0)),
                    'epoch': int(last_row.get('epoch', 0))
                }
        except Exception as e:
            logger.error(f"Error al leer results.csv: {e}")
            return {}

