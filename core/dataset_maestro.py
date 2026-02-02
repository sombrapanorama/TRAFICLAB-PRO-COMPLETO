"""
Gestor del Dataset Maestro
===========================

Fuente única de verdad para datos de entrenamiento YOLO.
Normaliza, filtra y controla todos los datos de entrenamiento desde múltiples fuentes.

Funcionalidades:
- Agregar fuentes de datos (internas y externas)
- Normalizar formatos a YOLO
- Filtrar por calidad
- Controlar licencias y metadatos
- Generar Dataset Maestro unificado
- Versionado y tracking de cambios
"""

import json
import shutil
import hashlib
from itertools import chain
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Set
from datetime import datetime
import logging

from utils.config_manager import get_config_manager, get_base_path
from core.dataset_backup_manager import DatasetBackupManager
from core.dataset_validator import DatasetValidator

logger = logging.getLogger(__name__)


class DatasetMaestro:
    """
    Gestor centralizado del Dataset Maestro
    
    El Dataset Maestro es la fuente única de verdad para entrenar YOLO.
    Unifica datos de múltiples fuentes (videos propios, COCO, BDD100K, etc.)
    y los normaliza a formato YOLO estándar.
    """
    
    def __init__(self, project_root: Optional[Path] = None):
        """
        Inicializa el Dataset Maestro
        
        Args:
            project_root: Ruta raíz del proyecto (opcional, se detecta automáticamente)
        """
        self.config = get_config_manager()
        
        if project_root is None:
            project_root = get_base_path()
        self.project_root = Path(project_root)
        
        # Ruta del Dataset Maestro desde configuración
        maestro_path = self.config.get("dataset_maestro.path", "data/dataset_maestro")
        if not Path(maestro_path).is_absolute():
            self.maestro_dir = self.project_root / maestro_path
        else:
            self.maestro_dir = Path(maestro_path)
        
        # Crear estructura de directorios
        self.current_dir = self.maestro_dir / "current"
        self.versions_dir = self.maestro_dir / "versions"
        self.metadata_file = self.maestro_dir / "metadata.json"
        
        for dir_path in [self.maestro_dir, self.current_dir, self.versions_dir]:
            dir_path.mkdir(parents=True, exist_ok=True)
        
        # Inicializar backup manager para versionado
        self.backup_manager = DatasetBackupManager(self.project_root)
        
        # Cargar metadatos
        self.metadata = self._load_metadata()
        
        # Hash de imágenes para detectar duplicados
        self.image_hashes: Set[str] = set()
        self._load_image_hashes()
        
        # Inicializar validador
        strict_mode = self.config.get("dataset_maestro.validation.strict_mode", False)
        min_resolution = self.config.get("dataset_maestro.validation.min_resolution", [640, 480])
        self.validator = DatasetValidator(
            strict_mode=strict_mode,
            min_resolution=tuple(min_resolution) if isinstance(min_resolution, list) else min_resolution
        )
        # Sincronizar hashes con validador
        self.validator.image_hashes = self.image_hashes
        
        logger.info(f"Dataset Maestro inicializado en: {self.maestro_dir}")
    
    def _load_metadata(self) -> Dict:
        """Carga metadatos del Dataset Maestro"""
        if self.metadata_file.exists():
            try:
                with open(self.metadata_file, 'r', encoding='utf-8') as f:
                    metadata = json.load(f)
                    # Asegurar estructura
                    if "sources" not in metadata:
                        metadata["sources"] = []
                    if "statistics" not in metadata:
                        metadata["statistics"] = {}
                    if "version" not in metadata:
                        metadata["version"] = "1.0.0"
                    return metadata
            except Exception as e:
                logger.error(f"Error al cargar metadata: {e}")
        
        return {
            "version": "1.0.0",
            "created": datetime.now().isoformat(),
            "last_updated": datetime.now().isoformat(),
            "sources": [],
            "statistics": {
                "total_images": 0,
                "total_labels": 0,
                "by_class": {},
                "by_source": {}
            }
        }
    
    def _save_metadata(self):
        """Guarda metadatos del Dataset Maestro"""
        self.metadata["last_updated"] = datetime.now().isoformat()
        try:
            with open(self.metadata_file, 'w', encoding='utf-8') as f:
                json.dump(self.metadata, f, indent=2, ensure_ascii=False)
        except Exception as e:
            logger.error(f"Error al guardar metadata: {e}")
    
    def _load_image_hashes(self):
        """Carga hashes de imágenes existentes para detectar duplicados"""
        if self.current_dir.exists():
            images_dir = self.current_dir / "images"
            if images_dir.exists():
                for img_file in chain(images_dir.glob("*.jpg"), images_dir.glob("*.png")):
                    try:
                        img_hash = self._calculate_image_hash(img_file)
                        self.image_hashes.add(img_hash)
                    except Exception as e:
                        logger.debug(f"Error al calcular hash de {img_file}: {e}")
    
    def _calculate_image_hash(self, image_path: Path) -> str:
        """Calcula hash MD5 de una imagen para detectar duplicados"""
        hash_md5 = hashlib.md5()
        with open(image_path, 'rb') as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hash_md5.update(chunk)
        return hash_md5.hexdigest()
    
    def add_source(self, source_path: Path, source_type: str, 
                   source_name: Optional[str] = None,
                   metadata: Optional[Dict] = None) -> Dict:
        """
        Agrega una fuente de datos al Dataset Maestro
        
        Args:
            source_path: Ruta a la fuente (carpeta con imágenes/labels o dataset YOLO)
            source_type: Tipo de fuente ('internal', 'coco', 'bdd100k', 'opendd', 'sdd')
            source_name: Nombre descriptivo de la fuente (opcional)
            metadata: Metadatos adicionales (licencia, fecha, etc.)
        
        Returns:
            Diccionario con estadísticas de la operación
        """
        source_path = Path(source_path)
        if not source_path.exists():
            raise ValueError(f"La fuente no existe: {source_path}")
        
        source_name = source_name or f"{source_type}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        logger.info(f"Agregando fuente '{source_name}' de tipo '{source_type}' desde {source_path}")
        
        # Validar antes de agregar (si está habilitado)
        validation_enabled = self.config.get("dataset_maestro.validation.enabled", True)
        if validation_enabled:
            validation_result = self._validate_source(source_path, source_type)
            if not validation_result["valid"]:
                if self.validator.strict_mode:
                    raise ValueError(f"Validación falló para fuente '{source_name}': {validation_result['errors']}")
                else:
                    logger.warning(f"Validación con advertencias para '{source_name}': {validation_result['warnings']}")
        
        # Detectar estructura de la fuente
        structure = self._detect_structure(source_path)
        
        # Normalizar y agregar
        stats = self._normalize_and_add(source_path, structure, source_type, source_name, metadata)
        
        # Actualizar metadatos
        source_info = {
            "name": source_name,
            "type": source_type,
            "path": str(source_path),
            "added": datetime.now().isoformat(),
            "structure": structure,
            "statistics": stats,
            "metadata": metadata or {}
        }
        
        self.metadata["sources"].append(source_info)
        self._update_statistics(stats, source_name)
        self._save_metadata()
        
        logger.info(f"Fuente '{source_name}' agregada: {stats['images_added']} imágenes, {stats['labels_added']} labels")
        return stats
    
    def _detect_structure(self, source_path: Path) -> str:
        """
        Detecta la estructura del dataset fuente
        
        Returns:
            'yolo' (train/val/test), 'flat' (imágenes y labels en misma carpeta), o 'external'
        """
        # Verificar estructura YOLO estándar
        if (source_path / "train" / "images").exists():
            return "yolo"
        
        # Verificar estructura plana (imágenes y labels juntos)
        images = list(source_path.glob("*.jpg")) + list(source_path.glob("*.png"))
        labels = list(source_path.glob("*.txt"))
        if images and labels:
            return "flat"
        
        # Estructura externa (requiere conversión)
        return "external"
    
    def _normalize_and_add(self, source_path: Path, structure: str,
                          source_type: str, source_name: str,
                          metadata: Optional[Dict]) -> Dict:
        """
        Normaliza y agrega datos al Dataset Maestro
        
        Returns:
            Estadísticas de la operación
        """
        stats = {
            "images_added": 0,
            "images_skipped": 0,
            "labels_added": 0,
            "labels_skipped": 0,
            "duplicates_found": 0
        }
        
        # Crear directorios en current si no existen
        images_dir = self.current_dir / "images"
        labels_dir = self.current_dir / "labels"
        images_dir.mkdir(parents=True, exist_ok=True)
        labels_dir.mkdir(parents=True, exist_ok=True)
        
        if structure == "yolo":
            # Estructura YOLO: train/val/test
            for split in ["train", "val", "test"]:
                split_images = source_path / split / "images"
                split_labels = source_path / split / "labels"
                
                if split_images.exists():
                    stats_split = self._copy_images_and_labels(
                        split_images, split_labels, images_dir, labels_dir, source_name
                    )
                    stats["images_added"] += stats_split["images_added"]
                    stats["images_skipped"] += stats_split["images_skipped"]
                    stats["labels_added"] += stats_split["labels_added"]
                    stats["labels_skipped"] += stats_split["labels_skipped"]
                    stats["duplicates_found"] += stats_split["duplicates_found"]
        
        elif structure == "flat":
            # Estructura plana: imágenes y labels en misma carpeta
            stats = self._copy_images_and_labels(
                source_path, source_path, images_dir, labels_dir, source_name
            )
        
        else:
            # Estructura externa: requiere conversión (se maneja en external_dataset_integrator)
            logger.warning(f"Estructura '{structure}' requiere conversión previa")
            stats["images_skipped"] = 1  # Marcar como pendiente
        
        return stats
    
    def _copy_images_and_labels(self, source_images_dir: Path, source_labels_dir: Path,
                               target_images_dir: Path, target_labels_dir: Path,
                               source_name: str) -> Dict:
        """
        Copia imágenes y labels desde fuente al Dataset Maestro
        
        Returns:
            Estadísticas de la operación
        """
        stats = {
            "images_added": 0,
            "images_skipped": 0,
            "labels_added": 0,
            "labels_skipped": 0,
            "duplicates_found": 0
        }
        
        # Buscar imágenes
        image_files = list(source_images_dir.glob("*.jpg")) + list(source_images_dir.glob("*.png"))

        for img_file in image_files:
            try:
                # Calcular hash para detectar duplicados
                img_hash = self._calculate_image_hash(img_file)
                
                if img_hash in self.image_hashes:
                    stats["duplicates_found"] += 1
                    stats["images_skipped"] += 1
                    logger.debug(f"Duplicado detectado: {img_file.name}")
                    continue
                
                # Generar nombre único con prefijo de fuente
                safe_source_name = source_name.replace(" ", "_").replace("/", "_")
                new_img_name = f"{safe_source_name}_{img_file.name}"
                target_img_path = target_images_dir / new_img_name
                
                # Copiar imagen
                shutil.copy2(img_file, target_img_path)
                self.image_hashes.add(img_hash)
                stats["images_added"] += 1
                
                # Buscar label correspondiente
                label_file = source_labels_dir / img_file.with_suffix('.txt').name
                if label_file.exists():
                    target_label_path = target_labels_dir / f"{safe_source_name}_{label_file.name}"
                    shutil.copy2(label_file, target_label_path)
                    stats["labels_added"] += 1
                else:
                    stats["labels_skipped"] += 1
                    logger.debug(f"Label no encontrado para {img_file.name}")
            
            except Exception as e:
                logger.error(f"Error al copiar {img_file}: {e}")
                stats["images_skipped"] += 1
        
        return stats
    
    def _update_statistics(self, new_stats: Dict, source_name: str):
        """Actualiza estadísticas globales del Dataset Maestro"""
        self.metadata["statistics"]["total_images"] = len(self.image_hashes)
        self.metadata["statistics"]["total_labels"] = (
            self.metadata["statistics"].get("total_labels", 0) + new_stats["labels_added"]
        )
        
        # Estadísticas por fuente
        if "by_source" not in self.metadata["statistics"]:
            self.metadata["statistics"]["by_source"] = {}
        
        self.metadata["statistics"]["by_source"][source_name] = {
            "images": new_stats["images_added"],
            "labels": new_stats["labels_added"],
            "duplicates": new_stats["duplicates_found"]
        }
    
    def get_statistics(self) -> Dict:
        """Obtiene estadísticas del Dataset Maestro"""
        # Contar imágenes y labels actuales
        images_dir = self.current_dir / "images"
        labels_dir = self.current_dir / "labels"
        
        if images_dir.exists():
            image_count = len(list(images_dir.glob("*.jpg")) + list(images_dir.glob("*.png")))
        else:
            image_count = 0
        
        if labels_dir.exists():
            label_count = len(list(labels_dir.glob("*.txt")))
        else:
            label_count = 0
        
        return {
            "total_images": image_count,
            "total_labels": label_count,
            "sources_count": len(self.metadata["sources"]),
            "sources": self.metadata["sources"],
            "metadata": self.metadata["statistics"]
        }
    
    def generate_distribution(self, output_dir: Path,
                            train_percent: float = 70,
                            val_percent: float = 20,
                            test_percent: float = 10) -> Dict:
        """
        Genera distribución train/val/test desde el Dataset Maestro
        
        Args:
            output_dir: Directorio donde generar la distribución
            train_percent: Porcentaje para entrenamiento
            val_percent: Porcentaje para validación
            test_percent: Porcentaje para test
        
        Returns:
            Estadísticas de la distribución
        """
        import random
        
        # Validar porcentajes
        total_percent = train_percent + val_percent + test_percent
        if abs(total_percent - 100.0) > 0.01:
            raise ValueError(f"Los porcentajes deben sumar 100%, actual: {total_percent}%")
        
        output_dir = Path(output_dir)
        images_dir = self.current_dir / "images"
        labels_dir = self.current_dir / "labels"
        
        if not images_dir.exists():
            raise ValueError("No hay imágenes en el Dataset Maestro")
        
        # Obtener todas las imágenes
        image_files = list(images_dir.glob("*.jpg")) + list(images_dir.glob("*.png"))
        random.shuffle(image_files)
        
        total_images = len(image_files)
        if total_images == 0:
            raise ValueError("No hay imágenes para distribuir")
        
        # Calcular divisiones
        train_count = int(total_images * train_percent / 100)
        val_count = int(total_images * val_percent / 100)
        test_count = total_images - train_count - val_count
        
        # Asegurar mínimo 1 imagen en val (requerido por YOLO)
        if total_images >= 3 and val_count == 0:
            val_count = 1
            train_count = max(1, train_count - 1)
            test_count = total_images - train_count - val_count
        
        # Dividir
        train_images = image_files[:train_count]
        val_images = image_files[train_count:train_count + val_count]
        test_images = image_files[train_count + val_count:]
        
        # Crear estructura YOLO
        for split, images in [("train", train_images), ("val", val_images), ("test", test_images)]:
            split_images_dir = output_dir / split / "images"
            split_labels_dir = output_dir / split / "labels"
            split_images_dir.mkdir(parents=True, exist_ok=True)
            split_labels_dir.mkdir(parents=True, exist_ok=True)
            
            for img_file in images:
                # Copiar imagen
                shutil.copy2(img_file, split_images_dir / img_file.name)
                
                # Copiar label si existe
                label_file = labels_dir / img_file.with_suffix('.txt').name
                if label_file.exists():
                    shutil.copy2(label_file, split_labels_dir / label_file.name)
        
        stats = {
            "train": len(train_images),
            "val": len(val_images),
            "test": len(test_images),
            "total": total_images
        }
        
        logger.info(f"Distribución generada: {stats['train']} train, {stats['val']} val, {stats['test']} test")
        return stats
    
    def create_version(self, version_name: Optional[str] = None) -> str:
        """
        Crea una versión del Dataset Maestro actual
        
        Args:
            version_name: Nombre de la versión (opcional, se genera automáticamente)
        
        Returns:
            ID de la versión creada
        """
        if version_name is None:
            version_name = f"v{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        version_dir = self.versions_dir / version_name
        version_dir.mkdir(parents=True, exist_ok=True)
        
        # Copiar current a versión
        if self.current_dir.exists():
            shutil.copytree(self.current_dir, version_dir / "current", dirs_exist_ok=True)
        
        # Guardar metadata de la versión
        version_metadata = {
            "version": version_name,
            "created": datetime.now().isoformat(),
            "statistics": self.get_statistics()
        }
        
        version_metadata_file = version_dir / "metadata.json"
        with open(version_metadata_file, 'w', encoding='utf-8') as f:
            json.dump(version_metadata, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Versión '{version_name}' creada")
        return version_name
    
    def _validate_source(self, source_path: Path, source_type: str) -> Dict:
        """
        Valida una fuente antes de agregarla al Dataset Maestro
        
        Args:
            source_path: Ruta a la fuente
            source_type: Tipo de fuente
        
        Returns:
            Dict con resultados de validación
        """
        structure = self._detect_structure(source_path)
        
        if structure == "yolo":
            # Validar estructura YOLO
            validation_results = []
            for split in ["train", "val", "test"]:
                split_images = source_path / split / "images"
                split_labels = source_path / split / "labels"
                
                if split_images.exists() and split_labels.exists():
                    result = self.validator.validate_dataset(split_images, split_labels)
                    validation_results.append(result)
            
            # Combinar resultados
            if validation_results:
                combined = {
                    "valid": all(r["valid"] for r in validation_results),
                    "total_images": sum(r["total_images"] for r in validation_results),
                    "valid_images": sum(r["valid_images"] for r in validation_results),
                    "total_labels": sum(r["total_labels"] for r in validation_results),
                    "valid_labels": sum(r["valid_labels"] for r in validation_results),
                    "duplicates": sum(r["duplicates"] for r in validation_results),
                    "errors": [err for r in validation_results for err in r["errors"]],
                    "warnings": [warn for r in validation_results for warn in r["warnings"]]
                }
                return combined
        
        elif structure == "flat":
            # Validar estructura plana
            return self.validator.validate_dataset(source_path, source_path)
        
        else:
            # Estructura externa: no validar aquí (se valida después de conversión)
            return {
                "valid": True,
                "warnings": [f"Estructura '{structure}' requiere conversión previa"]
            }
