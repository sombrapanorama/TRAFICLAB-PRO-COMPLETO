"""
Integrador de Datasets Externos
================================

Descarga, convierte y normaliza datasets externos (COCO, BDD100K, OpenDD, SDD) 
al formato YOLO para integrarlos al Dataset Maestro.

Funcionalidades:
- Descarga de COCO, BDD100K, OpenDD, SDD
- Conversión a formato YOLO
- Mapeo de clases al proyecto
- Validación de estructura
"""

import json
import logging
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from datetime import datetime
import urllib.request
import zipfile
import tarfile

from utils.config_manager import get_config_manager, get_base_path
from core.dataset_maestro import DatasetMaestro

logger = logging.getLogger(__name__)


class ExternalDatasetIntegrator:
    """
    Integrador de datasets externos
    
    Descarga y convierte datasets públicos (COCO, BDD100K, etc.)
    al formato YOLO para integrarlos al Dataset Maestro.
    """
    
    def __init__(self, project_root: Optional[Path] = None):
        """
        Inicializa el integrador
        
        Args:
            project_root: Ruta raíz del proyecto (opcional)
        """
        self.config = get_config_manager()
        
        if project_root is None:
            project_root = get_base_path()
        self.project_root = Path(project_root)
        
        # Directorio para datasets externos descargados
        self.external_dir = self.project_root / "data" / "external_datasets"
        self.external_dir.mkdir(parents=True, exist_ok=True)
        
        # Mapeo de clases del proyecto
        self.project_classes = self.config.get("classes.custom_classes", 
            ["Auto", "Bus", "Camion", "Ciclista", "Moto", "Peaton"])
        
        # Dataset Maestro para agregar datos
        self.dataset_maestro = DatasetMaestro(project_root)
        
        logger.info(f"ExternalDatasetIntegrator inicializado")
    
    def integrate_coco(self, coco_path: Optional[Path] = None,
                      download: bool = False,
                      coco_url: Optional[str] = None) -> Dict:
        """
        Integra dataset COCO
        
        Args:
            coco_path: Ruta al dataset COCO (si ya está descargado)
            download: Si True, descarga COCO automáticamente
            coco_url: URL para descargar COCO (opcional)
        
        Returns:
            Dict con estadísticas de integración
        """
        logger.info("Integrando dataset COCO...")
        
        if download:
            coco_path = self._download_coco(coco_url)
            if coco_path is None:
                return {"error": "No se pudo descargar COCO"}
        
        if coco_path is None:
            raise ValueError("Debe proporcionar coco_path o habilitar download=True")
        
        coco_path = Path(coco_path)
        if not coco_path.exists():
            raise ValueError(f"Ruta COCO no existe: {coco_path}")
        
        # Convertir COCO a YOLO
        yolo_path = self._convert_coco_to_yolo(coco_path)
        
        if yolo_path is None:
            return {"error": "Error al convertir COCO a YOLO"}
        
        # Agregar al Dataset Maestro
        stats = self.dataset_maestro.add_source(
            source_path=yolo_path,
            source_type="coco",
            source_name=f"coco_{datetime.now().strftime('%Y%m%d')}",
            metadata={
                "original_path": str(coco_path),
                "license": "CC BY 4.0",
                "converted": datetime.now().isoformat()
            }
        )
        
        logger.info(f"COCO integrado: {stats['images_added']} imágenes")
        return stats
    
    def integrate_bdd100k(self, bdd_path: Optional[Path] = None,
                         download: bool = False) -> Dict:
        """
        Integra dataset BDD100K
        
        Args:
            bdd_path: Ruta al dataset BDD100K (si ya está descargado)
            download: Si True, descarga BDD100K automáticamente
        
        Returns:
            Dict con estadísticas de integración
        """
        logger.info("Integrando dataset BDD100K...")
        
        if download:
            bdd_path = self._download_bdd100k()
            if bdd_path is None:
                return {"error": "No se pudo descargar BDD100K"}
        
        if bdd_path is None:
            raise ValueError("Debe proporcionar bdd_path o habilitar download=True")
        
        bdd_path = Path(bdd_path)
        if not bdd_path.exists():
            raise ValueError(f"Ruta BDD100K no existe: {bdd_path}")
        
        # Convertir BDD100K a YOLO
        yolo_path = self._convert_bdd100k_to_yolo(bdd_path)
        
        if yolo_path is None:
            return {"error": "Error al convertir BDD100K a YOLO"}
        
        # Agregar al Dataset Maestro
        stats = self.dataset_maestro.add_source(
            source_path=yolo_path,
            source_type="bdd100k",
            source_name=f"bdd100k_{datetime.now().strftime('%Y%m%d')}",
            metadata={
                "original_path": str(bdd_path),
                "license": "BDD100K Dataset License",
                "converted": datetime.now().isoformat()
            }
        )
        
        logger.info(f"BDD100K integrado: {stats['images_added']} imágenes")
        return stats
    
    def integrate_opendd(self, opendd_path: Optional[Path] = None) -> Dict:
        """
        Integra dataset OpenDD
        
        Args:
            opendd_path: Ruta al dataset OpenDD
        
        Returns:
            Dict con estadísticas de integración
        """
        logger.info("Integrando dataset OpenDD...")
        
        if opendd_path is None:
            raise ValueError("Debe proporcionar opendd_path")
        
        opendd_path = Path(opendd_path)
        if not opendd_path.exists():
            raise ValueError(f"Ruta OpenDD no existe: {opendd_path}")
        
        # Convertir OpenDD a YOLO
        yolo_path = self._convert_opendd_to_yolo(opendd_path)
        
        if yolo_path is None:
            return {"error": "Error al convertir OpenDD a YOLO"}
        
        # Agregar al Dataset Maestro
        stats = self.dataset_maestro.add_source(
            source_path=yolo_path,
            source_type="opendd",
            source_name=f"opendd_{datetime.now().strftime('%Y%m%d')}",
            metadata={
                "original_path": str(opendd_path),
                "license": "OpenDD Dataset License",
                "converted": datetime.now().isoformat()
            }
        )
        
        logger.info(f"OpenDD integrado: {stats['images_added']} imágenes")
        return stats
    
    def integrate_sdd(self, sdd_path: Optional[Path] = None) -> Dict:
        """
        Integra dataset SDD (Stanford Drone Dataset)
        
        Args:
            sdd_path: Ruta al dataset SDD
        
        Returns:
            Dict con estadísticas de integración
        """
        logger.info("Integrando dataset SDD...")
        
        if sdd_path is None:
            raise ValueError("Debe proporcionar sdd_path")
        
        sdd_path = Path(sdd_path)
        if not sdd_path.exists():
            raise ValueError(f"Ruta SDD no existe: {sdd_path}")
        
        # Convertir SDD a YOLO
        yolo_path = self._convert_sdd_to_yolo(sdd_path)
        
        if yolo_path is None:
            return {"error": "Error al convertir SDD a YOLO"}
        
        # Agregar al Dataset Maestro
        stats = self.dataset_maestro.add_source(
            source_path=yolo_path,
            source_type="sdd",
            source_name=f"sdd_{datetime.now().strftime('%Y%m%d')}",
            metadata={
                "original_path": str(sdd_path),
                "license": "SDD Dataset License",
                "converted": datetime.now().isoformat()
            }
        )
        
        logger.info(f"SDD integrado: {stats['images_added']} imágenes")
        return stats
    
    def _download_coco(self, url: Optional[str] = None) -> Optional[Path]:
        """
        Descarga dataset COCO
        
        Args:
            url: URL para descargar (opcional, usa default si None)
        
        Returns:
            Ruta al dataset descargado, o None si falla
        """
        # NOTA: COCO requiere registro y aceptación de términos
        # Esta función es un placeholder que el usuario debe completar
        # con sus credenciales y URLs específicas
        
        logger.warning("Descarga automática de COCO no implementada. "
                      "Por favor descarga manualmente desde: https://cocodataset.org/")
        logger.info("Una vez descargado, usa integrate_coco(coco_path=...)")
        
        return None
    
    def _download_bdd100k(self) -> Optional[Path]:
        """
        Descarga dataset BDD100K
        
        Returns:
            Ruta al dataset descargado, o None si falla
        """
        # NOTA: BDD100K requiere registro
        logger.warning("Descarga automática de BDD100K no implementada. "
                      "Por favor descarga manualmente desde: https://bdd100k.com/")
        logger.info("Una vez descargado, usa integrate_bdd100k(bdd_path=...)")
        
        return None
    
    def _convert_coco_to_yolo(self, coco_path: Path) -> Optional[Path]:
        """
        Convierte dataset COCO a formato YOLO.
        Procesa train y val por separado: instances_train2017.json + train2017 -> train/,
        instances_val2017.json + val2017 -> val/.
        """
        logger.info("Convirtiendo COCO a YOLO...")
        coco_path = Path(coco_path)

        # Base: puede ser coco_path o coco_path/coco_2017
        base = coco_path
        annotations_dir = base / "annotations"
        if not annotations_dir.exists():
            for sub in base.iterdir():
                if sub.is_dir() and (sub / "annotations").exists():
                    base = sub
                    annotations_dir = base / "annotations"
                    break
            else:
                annotations_dir = next((coco_path / d for d in coco_path.iterdir() if d.is_dir() and (d / "annotations").exists()), None)
                if annotations_dir is None:
                    annotations_dir = next((p for p in coco_path.rglob("annotations") if p.is_dir()), None)
                if annotations_dir is None:
                    logger.error("No se encontró carpeta annotations en COCO")
                    return None
                base = annotations_dir.parent

        ann_dir = base / "annotations" if (base / "annotations").exists() else annotations_dir
        train_ann = ann_dir / "instances_train2017.json"
        val_ann = ann_dir / "instances_val2017.json"
        if not train_ann.exists():
            train_ann = next((p for p in base.rglob("instances_train*.json")), None)
        if not val_ann.exists():
            val_ann = next((p for p in base.rglob("instances_val*.json")), None)

        train_images_dir = base / "train2017"
        val_images_dir = base / "val2017"
        if not train_images_dir.exists():
            train_images_dir = next((p for p in base.rglob("train2017") if p.is_dir()), None)
        if not val_images_dir.exists():
            val_images_dir = next((p for p in base.rglob("val2017") if p.is_dir()), None)

        output_dir = self.external_dir / "coco_yolo"
        output_dir.mkdir(parents=True, exist_ok=True)
        coco_to_project = self._get_coco_class_mapping()

        def process_split(
            annotations_file: Path,
            images_dir: Path,
            out_images: Path,
            out_labels: Path,
            split_name: str,
        ) -> int:
            if not annotations_file or not annotations_file.exists() or not images_dir or not images_dir.exists():
                return 0
            try:
                print(f"   Cargando anotaciones COCO ({split_name})... puede tardar 1-2 min.")
                with open(annotations_file, "r", encoding="utf-8") as f:
                    coco_data = json.load(f)
                print(f"   Listo. Procesando imágenes {split_name}...")
            except Exception as e:
                logger.error("Error al leer %s: %s", annotations_file, e)
                return 0
            images_dict = {img["id"]: img for img in coco_data.get("images", [])}
            annotations_by_image: Dict[int, List[Dict]] = {}
            for ann in coco_data.get("annotations", []):
                image_id = ann["image_id"]
                if image_id not in annotations_by_image:
                    annotations_by_image[image_id] = []
                annotations_by_image[image_id].append(ann)
            converted = 0
            for image_id, image_info in images_dict.items():
                image_filename = image_info["file_name"]
                image_path = images_dir / image_filename
                if not image_path.exists():
                    continue
                shutil.copy2(image_path, out_images / image_filename)
                if image_id in annotations_by_image:
                    label_file = out_labels / Path(image_filename).with_suffix(".txt").name
                    self._write_yolo_labels(
                        label_file,
                        annotations_by_image[image_id],
                        image_info,
                        coco_to_project,
                    )
                converted += 1
                if converted % 5000 == 0:
                    logger.info("COCO %s: convertidas %d imágenes...", split_name, converted)
            return converted

        train_images = output_dir / "train" / "images"
        train_labels = output_dir / "train" / "labels"
        train_images.mkdir(parents=True, exist_ok=True)
        train_labels.mkdir(parents=True, exist_ok=True)
        total = 0
        if train_ann and train_ann.exists() and train_images_dir and train_images_dir.exists():
            n = process_split(train_ann, train_images_dir, train_images, train_labels, "train")
            total += n
            logger.info("COCO train: %d imágenes", n)
        val_images = output_dir / "val" / "images"
        val_labels = output_dir / "val" / "labels"
        val_images.mkdir(parents=True, exist_ok=True)
        val_labels.mkdir(parents=True, exist_ok=True)
        if val_ann and val_ann.exists() and val_images_dir and val_images_dir.exists():
            n = process_split(val_ann, val_images_dir, val_images, val_labels, "val")
            total += n
            logger.info("COCO val: %d imágenes", n)
        if total == 0:
            logger.error("No se convirtió ninguna imagen COCO")
            return None
        logger.info("COCO convertido: %d imágenes (train + val)", total)
        return output_dir
    
    def _convert_bdd100k_to_yolo(self, bdd_path: Path) -> Optional[Path]:
        """
        Convierte dataset BDD100K a formato YOLO.
        Soporta:
        - Estructura Kaggle: images/train, images/val + labels/det_20/det_*.json
        - Estructura oficial: images/100k/train, images/100k/val + labels/det_20/
        - Legacy: bdd100k_labels_images_train.json
        """
        logger.info("Convirtiendo BDD100K a YOLO...")
        
        output_dir = self.external_dir / "bdd100k_yolo"
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Detectar estructura de imágenes (Kaggle: images/train, oficial: images/100k/train)
        images_train = bdd_path / "images" / "train"
        images_val = bdd_path / "images" / "val"
        if not images_train.exists():
            images_train = bdd_path / "images" / "100k" / "train"
            images_val = bdd_path / "images" / "100k" / "val"
        
        if not images_train.exists():
            logger.error("Estructura BDD100K no encontrada: falta images/train o images/100k/train")
            self._log_bdd100k_instructions(bdd_path)
            return None
        
        # Preferir Detection 2020 (Scalabel): labels/det_20/det_train.json, det_val.json
        det_train_json = bdd_path / "labels" / "det_20" / "det_train.json"
        det_val_json = bdd_path / "labels" / "det_20" / "det_val.json"
        legacy_json = bdd_path / "bdd100k_labels_images_train.json"
        
        if det_train_json.exists():
            return self._convert_bdd100k_det20_to_yolo(
                bdd_path, output_dir, images_train, images_val, det_train_json, det_val_json
            )
        if legacy_json.exists():
            return self._convert_bdd100k_legacy_to_yolo(
                bdd_path, output_dir, images_train, legacy_json
            )
        
        logger.error("Estructura BDD100K no encontrada: faltan etiquetas de detección")
        det20_dir = bdd_path / "labels" / "det_20"
        msg = (
            "Para integrar BDD100K descargado desde Kaggle, descarga también "
            "'Detection 2020 Labels' (53 MB) desde https://bdd100k.com/ (o https://dl.cv.ethz.ch/bdd100k/data/) "
            "y coloca det_train.json y det_val.json en:\n  %s"
        ) % det20_dir
        logger.info(msg)
        print(msg)  # Visible en consola cuando se ejecuta el script de setup
        return None
    
    def _log_bdd100k_instructions(self, bdd_path: Path) -> None:
        """Indica cómo obtener las etiquetas de detección BDD100K."""
        det20_dir = bdd_path / "labels" / "det_20"
        msg = (
            "Para integrar BDD100K, descarga 'Detection 2020 Labels' desde https://bdd100k.com/ "
            "y coloca det_train.json y det_val.json en: %s"
        ) % det20_dir
        logger.info(msg)
        print(msg)
    
    def _convert_bdd100k_det20_to_yolo(
        self,
        bdd_path: Path,
        output_dir: Path,
        images_train: Path,
        images_val: Path,
        det_train_json: Path,
        det_val_json: Path,
    ) -> Optional[Path]:
        """Convierte BDD100K Detection 2020 (Scalabel) a YOLO."""
        # Mapeo category_id (1-10) a clase del proyecto
        # 1 pedestrian, 2 rider, 3 car, 4 truck, 5 bus, 6 train, 7 motorcycle, 8 bicycle, 9/10 traffic
        id_to_project = {
            1: 5,   # pedestrian -> Peaton
            2: 5,   # rider -> Peaton
            3: 0,   # car -> Auto
            4: 2,   # truck -> Camion
            5: 1,   # bus -> Bus
            6: 2,   # train -> Camion
            7: 4,   # motorcycle -> Moto
            8: 3,   # bicycle -> Ciclista
            # 9 traffic light, 10 traffic sign -> omitidos
        }
        
        train_images_out = output_dir / "train" / "images"
        train_labels_out = output_dir / "train" / "labels"
        train_images_out.mkdir(parents=True, exist_ok=True)
        train_labels_out.mkdir(parents=True, exist_ok=True)
        
        def process_split(json_path: Path, images_dir: Path, out_images: Path, out_labels: Path) -> int:
            if not json_path.exists() or not images_dir.exists():
                return 0
            try:
                with open(json_path, "r", encoding="utf-8") as f:
                    frames = json.load(f)
            except Exception as e:
                logger.error("Error al leer %s: %s", json_path, e)
                return 0
            # Lista de imágenes reales en disco (ordenada) para mapeo por índice
            image_files = sorted(f for f in images_dir.iterdir() if f.suffix.lower() in (".jpg", ".jpeg", ".png"))
            if not image_files:
                logger.warning("No hay imágenes en %s", images_dir)
                return 0
            converted = 0
            for idx, frame in enumerate(frames):
                if idx >= len(image_files):
                    break
                actual_name = image_files[idx].name
                img_path = images_dir / actual_name
                if not img_path.exists():
                    continue
                shutil.copy2(img_path, out_images / actual_name)
                size = frame.get("size", {})
                w = size.get("width", 1280)
                h = size.get("height", 720)
                label_file = out_labels / Path(actual_name).with_suffix(".txt").name
                self._write_bdd100k_scalabel_frame(label_file, frame, w, h, id_to_project)
                converted += 1
                if converted % 1000 == 0:
                    logger.info("Convertidas %d imágenes...", converted)
            if len(frames) > len(image_files) and converted > 0:
                logger.info("Mapeo por índice: %d frames → %d imágenes en %s", len(frames), converted, images_dir.name)
            return converted
        
        total = 0
        total += process_split(det_train_json, images_train, train_images_out, train_labels_out)
        if det_val_json.exists() and images_val.exists():
            val_images_out = output_dir / "val" / "images"
            val_labels_out = output_dir / "val" / "labels"
            val_images_out.mkdir(parents=True, exist_ok=True)
            val_labels_out.mkdir(parents=True, exist_ok=True)
            total += process_split(det_val_json, images_val, val_images_out, val_labels_out)
        
        logger.info("BDD100K (det_20) convertido: %d imágenes", total)
        return output_dir if total > 0 else None
    
    def _write_bdd100k_scalabel_frame(
        self,
        label_file: Path,
        frame: Dict,
        img_w: int,
        img_h: int,
        category_id_to_project: Dict[int, int],
    ) -> None:
        """Escribe un archivo YOLO desde un frame Scalabel (det_20)."""
        with open(label_file, "w") as f:
            for label in frame.get("labels", []):
                cid = label.get("category_id")
                if cid is None or cid not in category_id_to_project:
                    continue
                box2d = label.get("box2d", {})
                x1 = box2d.get("x1", 0)
                y1 = box2d.get("y1", 0)
                x2 = box2d.get("x2", 0)
                y2 = box2d.get("y2", 0)
                if img_w <= 0 or img_h <= 0:
                    continue
                w = x2 - x1
                h = y2 - y1
                x_center = (x1 + w / 2) / img_w
                y_center = (y1 + h / 2) / img_h
                w_norm = w / img_w
                h_norm = h / img_h
                x_center = max(0, min(1, x_center))
                y_center = max(0, min(1, y_center))
                w_norm = max(0, min(1, w_norm))
                h_norm = max(0, min(1, h_norm))
                proj_id = category_id_to_project[cid]
                f.write(f"{proj_id} {x_center:.6f} {y_center:.6f} {w_norm:.6f} {h_norm:.6f}\n")
    
    def _convert_bdd100k_legacy_to_yolo(
        self,
        bdd_path: Path,
        output_dir: Path,
        images_dir: Path,
        labels_json: Path,
    ) -> Optional[Path]:
        """Convierte BDD100K legacy (bdd100k_labels_images_train.json) a YOLO."""
        bdd_to_project = self._get_bdd100k_class_mapping()
        try:
            with open(labels_json, "r", encoding="utf-8") as f:
                bdd_labels = json.load(f)
        except Exception as e:
            logger.error("Error al leer labels BDD100K: %s", e)
            return None
        
        train_images = output_dir / "train" / "images"
        train_labels = output_dir / "train" / "labels"
        train_images.mkdir(parents=True, exist_ok=True)
        train_labels.mkdir(parents=True, exist_ok=True)
        
        converted = 0
        for label_data in bdd_labels:
            image_name = label_data.get("name", "")
            image_path = images_dir / image_name
            if not image_path.exists():
                continue
            shutil.copy2(image_path, train_images / image_name)
            label_file = train_labels / Path(image_name).with_suffix(".txt").name
            self._write_bdd100k_yolo_labels(label_file, label_data, bdd_to_project)
            converted += 1
            if converted % 1000 == 0:
                logger.info("Convertidas %d imágenes...", converted)
        
        logger.info("BDD100K (legacy) convertido: %d imágenes", converted)
        return output_dir if converted > 0 else None
    
    def _convert_opendd_to_yolo(self, opendd_path: Path) -> Optional[Path]:
        """
        Convierte dataset OpenDD a formato YOLO
        
        Args:
            opendd_path: Ruta al dataset OpenDD
        
        Returns:
            Ruta al dataset YOLO convertido
        """
        logger.info("Convirtiendo OpenDD a YOLO...")
        
        # OpenDD estructura específica (ajustar según formato real)
        output_dir = self.external_dir / "opendd_yolo"
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Implementación placeholder - ajustar según formato real de OpenDD
        logger.warning("Conversión de OpenDD requiere conocimiento del formato específico")
        logger.info("Por favor implementa según la estructura real del dataset OpenDD")
        
        return None
    
    def _convert_sdd_to_yolo(self, sdd_path: Path) -> Optional[Path]:
        """
        Convierte dataset SDD a formato YOLO
        
        Args:
            sdd_path: Ruta al dataset SDD
        
        Returns:
            Ruta al dataset YOLO convertido
        """
        logger.info("Convirtiendo SDD a YOLO...")
        
        # SDD estructura específica (ajustar según formato real)
        output_dir = self.external_dir / "sdd_yolo"
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Implementación placeholder - ajustar según formato real de SDD
        logger.warning("Conversión de SDD requiere conocimiento del formato específico")
        logger.info("Por favor implementa según la estructura real del dataset SDD")
        
        return None
    
    def _get_coco_class_mapping(self) -> Dict[int, int]:
        """
        Mapea clases COCO a clases del proyecto
        
        Returns:
            Dict {coco_class_id: project_class_id}
        """
        # Clases COCO relevantes:
        # 0: person -> Peaton (4)
        # 1: bicycle -> Ciclista (3)
        # 2: car -> Auto (0)
        # 3: motorcycle -> Moto (4)
        # 5: bus -> Bus (1)
        # 7: truck -> Camion (2)
        
        mapping = {
            0: 5,  # person -> Peaton
            1: 3,  # bicycle -> Ciclista
            2: 0,  # car -> Auto
            3: 4,  # motorcycle -> Moto
            5: 1,  # bus -> Bus
            7: 2,  # truck -> Camion
        }
        
        return mapping
    
    def _get_bdd100k_class_mapping(self) -> Dict[str, int]:
        """
        Mapea clases BDD100K a clases del proyecto
        
        Returns:
            Dict {bdd_class_name: project_class_id}
        """
        # Clases BDD100K relevantes:
        # 'car' -> Auto (0)
        # 'bus' -> Bus (1)
        # 'truck' -> Camion (2)
        # 'bike' -> Ciclista (3)
        # 'motor' -> Moto (4)
        # 'person' -> Peaton (5)
        
        mapping = {
            'car': 0,
            'bus': 1,
            'truck': 2,
            'bike': 3,
            'motor': 4,
            'person': 5,
        }
        
        return mapping
    
    def _write_yolo_labels(self, label_file: Path, annotations: List[Dict],
                          image_info: Dict, class_mapping: Dict[int, int]):
        """
        Escribe labels YOLO desde anotaciones COCO
        
        Args:
            label_file: Archivo de salida .txt
            annotations: Lista de anotaciones COCO
            image_info: Información de la imagen (width, height)
            class_mapping: Mapeo de clases COCO a proyecto
        """
        img_w = image_info.get('width', 1)
        img_h = image_info.get('height', 1)
        
        with open(label_file, 'w') as f:
            for ann in annotations:
                coco_class = ann['category_id']
                
                # Mapear clase
                if coco_class not in class_mapping:
                    continue  # Clase no relevante
                
                project_class = class_mapping[coco_class]
                
                # Convertir bbox COCO (x, y, w, h) a YOLO (x_center, y_center, w, h) normalizado
                bbox = ann['bbox']  # [x, y, width, height]
                x, y, w, h = bbox
                
                # Centro y dimensiones normalizadas
                x_center = (x + w / 2) / img_w
                y_center = (y + h / 2) / img_h
                w_norm = w / img_w
                h_norm = h / img_h
                
                # Validar que esté en [0, 1]
                x_center = max(0, min(1, x_center))
                y_center = max(0, min(1, y_center))
                w_norm = max(0, min(1, w_norm))
                h_norm = max(0, min(1, h_norm))
                
                f.write(f"{project_class} {x_center:.6f} {y_center:.6f} {w_norm:.6f} {h_norm:.6f}\n")
    
    def _write_bdd100k_yolo_labels(self, label_file: Path, label_data: Dict,
                                   class_mapping: Dict[str, int]):
        """
        Escribe labels YOLO desde datos BDD100K
        
        Args:
            label_file: Archivo de salida .txt
            label_data: Datos de label BDD100K
            class_mapping: Mapeo de clases BDD100K a proyecto
        """
        img_w = label_data.get('width', 1280)
        img_h = label_data.get('height', 720)
        
        with open(label_file, 'w') as f:
            for label in label_data.get('labels', []):
                if label.get('category') != 'object':
                    continue
                
                bdd_class = label.get('category2', '')
                if bdd_class not in class_mapping:
                    continue
                
                project_class = class_mapping[bdd_class]
                
                # BBox BDD100K: box2d {x1, y1, x2, y2}
                box2d = label.get('box2d', {})
                x1 = box2d.get('x1', 0)
                y1 = box2d.get('y1', 0)
                x2 = box2d.get('x2', 0)
                y2 = box2d.get('y2', 0)
                
                # Convertir a formato YOLO
                w = x2 - x1
                h = y2 - y1
                x_center = (x1 + w / 2) / img_w
                y_center = (y1 + h / 2) / img_h
                w_norm = w / img_w
                h_norm = h / img_h
                
                # Validar
                x_center = max(0, min(1, x_center))
                y_center = max(0, min(1, y_center))
                w_norm = max(0, min(1, w_norm))
                h_norm = max(0, min(1, h_norm))
                
                f.write(f"{project_class} {x_center:.6f} {y_center:.6f} {w_norm:.6f} {h_norm:.6f}\n")
