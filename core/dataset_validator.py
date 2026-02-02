"""
Validador de Calidad de Dataset
================================

Valida calidad de frames y anotaciones antes de agregarlos al Dataset Maestro.

Validaciones:
- Formato de imágenes (resolución mínima, formato válido)
- Anotaciones YOLO (coordenadas válidas, clases válidas)
- Duplicados (hash de imagen)
- Balance de clases
- Calidad visual (blur, contraste)
"""

import cv2
import hashlib
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Set
from collections import Counter
import numpy as np

logger = logging.getLogger(__name__)


class DatasetValidator:
    """
    Validador de calidad para frames y anotaciones
    """
    
    def __init__(self, strict_mode: bool = False, min_resolution: Tuple[int, int] = (640, 480)):
        """
        Inicializa el validador
        
        Args:
            strict_mode: Si True, aplica validaciones más estrictas
            min_resolution: Resolución mínima (ancho, alto)
        """
        self.strict_mode = strict_mode
        self.min_resolution = min_resolution
        self.image_hashes: Set[str] = set()
    
    def validate_image(self, image_path: Path) -> Tuple[bool, Optional[str]]:
        """
        Valida formato y calidad de una imagen
        
        Args:
            image_path: Ruta a la imagen
        
        Returns:
            (es_válida, mensaje_error)
        """
        if not image_path.exists():
            return False, f"Imagen no existe: {image_path}"
        
        # Verificar extensión
        if image_path.suffix.lower() not in ['.jpg', '.jpeg', '.png']:
            return False, f"Formato no soportado: {image_path.suffix}"
        
        try:
            # Cargar imagen
            img = cv2.imread(str(image_path))
            if img is None:
                return False, "No se pudo cargar la imagen"
            
            h, w = img.shape[:2]
            
            # Validar resolución mínima
            if w < self.min_resolution[0] or h < self.min_resolution[1]:
                if self.strict_mode:
                    return False, f"Resolución insuficiente: {w}x{h} < {self.min_resolution[0]}x{self.min_resolution[1]}"
                else:
                    logger.warning(f"Resolución baja: {w}x{h}")
            
            # Validar calidad visual (solo en modo estricto)
            if self.strict_mode:
                # Detectar blur usando Laplacian variance
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
                
                if laplacian_var < 100:  # Umbral de blur
                    return False, f"Imagen muy borrosa (varianza Laplacian: {laplacian_var:.2f})"
                
                # Validar contraste
                contrast = gray.std()
                if contrast < 20:  # Umbral de contraste mínimo
                    return False, f"Contraste insuficiente: {contrast:.2f}"
            
            return True, None
        
        except Exception as e:
            return False, f"Error al validar imagen: {e}"
    
    def validate_yolo_annotation(self, label_path: Path, image_path: Path, 
                                valid_classes: Optional[List[int]] = None) -> Tuple[bool, Optional[str]]:
        """
        Valida anotación YOLO
        
        Args:
            label_path: Ruta al archivo .txt con anotaciones
            image_path: Ruta a la imagen correspondiente
            valid_classes: Lista de IDs de clases válidas (opcional)
        
        Returns:
            (es_válida, mensaje_error)
        """
        if not label_path.exists():
            return False, f"Label no existe: {label_path}"
        
        try:
            # Cargar imagen para obtener dimensiones
            img = cv2.imread(str(image_path))
            if img is None:
                return False, "No se pudo cargar imagen para validar anotación"
            
            img_h, img_w = img.shape[:2]
            
            # Leer anotaciones
            with open(label_path, 'r') as f:
                lines = f.readlines()
            
            for line_num, line in enumerate(lines, 1):
                line = line.strip()
                if not line:
                    continue
                
                parts = line.split()
                if len(parts) != 5:
                    return False, f"Línea {line_num}: Formato incorrecto (esperado: class x y w h)"
                
                try:
                    class_id = int(parts[0])
                    x_center = float(parts[1])
                    y_center = float(parts[2])
                    width = float(parts[3])
                    height = float(parts[4])
                except ValueError:
                    return False, f"Línea {line_num}: Valores no numéricos"
                
                # Validar clase
                if valid_classes is not None and class_id not in valid_classes:
                    return False, f"Línea {line_num}: Clase {class_id} no válida"
                
                # Validar coordenadas normalizadas (deben estar en [0, 1])
                if not (0.0 <= x_center <= 1.0 and 0.0 <= y_center <= 1.0):
                    return False, f"Línea {line_num}: Centro fuera de rango [0, 1]"
                
                if not (0.0 < width <= 1.0 and 0.0 < height <= 1.0):
                    return False, f"Línea {line_num}: Dimensiones fuera de rango (0, 1]"
                
                # Validar que el bbox esté dentro de la imagen
                x1 = (x_center - width / 2) * img_w
                y1 = (y_center - height / 2) * img_h
                x2 = (x_center + width / 2) * img_w
                y2 = (y_center + height / 2) * img_h
                
                if x1 < 0 or y1 < 0 or x2 > img_w or y2 > img_h:
                    if self.strict_mode:
                        return False, f"Línea {line_num}: BBox fuera de límites de imagen"
                    else:
                        logger.warning(f"Línea {line_num}: BBox parcialmente fuera de límites")
                
                # Validar tamaño mínimo del bbox (en modo estricto)
                if self.strict_mode:
                    bbox_w_px = width * img_w
                    bbox_h_px = height * img_h
                    if bbox_w_px < 10 or bbox_h_px < 10:
                        return False, f"Línea {line_num}: BBox muy pequeño ({bbox_w_px:.1f}x{bbox_h_px:.1f}px)"
            
            return True, None
        
        except Exception as e:
            return False, f"Error al validar anotación: {e}"
    
    def is_duplicate(self, image_path: Path) -> bool:
        """
        Comprueba si una imagen ya existe por hash (solo lectura, no añade al set).
        Usar en validación para no contaminar image_hashes del maestro.
        """
        try:
            img_hash = self._calculate_image_hash(image_path)
            return img_hash in self.image_hashes
        except Exception as e:
            logger.error(f"Error al calcular hash: {e}")
            return False

    def check_duplicate(self, image_path: Path) -> Tuple[bool, Optional[str]]:
        """
        Verifica si una imagen es duplicada usando hash.
        Si no es duplicado, añade el hash al set (usar solo al agregar imágenes al maestro).
        """
        try:
            img_hash = self._calculate_image_hash(image_path)
            
            if img_hash in self.image_hashes:
                return True, img_hash
            
            self.image_hashes.add(img_hash)
            return False, img_hash
        
        except Exception as e:
            logger.error(f"Error al calcular hash: {e}")
            return False, None
    
    def _calculate_image_hash(self, image_path: Path) -> str:
        """Calcula hash MD5 de una imagen"""
        hash_md5 = hashlib.md5()
        with open(image_path, 'rb') as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hash_md5.update(chunk)
        return hash_md5.hexdigest()
    
    def validate_class_balance(self, labels_dir: Path, 
                             min_samples_per_class: int = 10) -> Tuple[bool, Dict]:
        """
        Valida balance de clases en un directorio de labels
        
        Args:
            labels_dir: Directorio con archivos .txt
            min_samples_per_class: Mínimo de muestras por clase
        
        Returns:
            (es_balanceado, estadísticas)
        """
        class_counts = Counter()
        
        for label_file in labels_dir.glob("*.txt"):
            try:
                with open(label_file, 'r') as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            parts = line.split()
                            if len(parts) >= 1:
                                class_id = int(parts[0])
                                class_counts[class_id] += 1
            except Exception as e:
                logger.warning(f"Error al leer {label_file}: {e}")
        
        # Verificar balance
        is_balanced = True
        issues = []
        
        if len(class_counts) == 0:
            is_balanced = False
            issues.append("No se encontraron anotaciones")
        else:
            min_count = min(class_counts.values())
            max_count = max(class_counts.values())
            
            # Verificar mínimo por clase
            classes_below_min = [cls for cls, count in class_counts.items() 
                                if count < min_samples_per_class]
            if classes_below_min:
                is_balanced = False
                issues.append(f"Clases con menos de {min_samples_per_class} muestras: {classes_below_min}")
            
            # Verificar desbalance extremo (solo en modo estricto)
            if self.strict_mode and max_count > 0:
                imbalance_ratio = max_count / min_count if min_count > 0 else float('inf')
                if imbalance_ratio > 10:  # Más de 10x diferencia
                    is_balanced = False
                    issues.append(f"Desbalance extremo: ratio {imbalance_ratio:.1f}x")
        
        stats = {
            "class_counts": dict(class_counts),
            "total_annotations": sum(class_counts.values()),
            "num_classes": len(class_counts),
            "min_count": min(class_counts.values()) if class_counts else 0,
            "max_count": max(class_counts.values()) if class_counts else 0,
            "is_balanced": is_balanced,
            "issues": issues
        }
        
        return is_balanced, stats
    
    def validate_dataset(self, images_dir: Path, labels_dir: Path,
                        valid_classes: Optional[List[int]] = None) -> Dict:
        """
        Valida un dataset completo
        
        Args:
            images_dir: Directorio con imágenes
            labels_dir: Directorio con labels
            valid_classes: Lista de IDs de clases válidas
        
        Returns:
            Dict con resultados de validación:
            {
                'valid': bool,
                'total_images': int,
                'valid_images': int,
                'total_labels': int,
                'valid_labels': int,
                'duplicates': int,
                'class_balance': {...},
                'errors': List[str],
                'warnings': List[str]
            }
        """
        results = {
            'valid': True,
            'total_images': 0,
            'valid_images': 0,
            'total_labels': 0,
            'valid_labels': 0,
            'duplicates': 0,
            'class_balance': {},
            'errors': [],
            'warnings': []
        }
        
        # Validar imágenes
        image_files = list(images_dir.glob("*.jpg")) + list(images_dir.glob("*.png"))
        results['total_images'] = len(image_files)
        
        for img_file in image_files:
            # Validar imagen
            is_valid, error_msg = self.validate_image(img_file)
            if is_valid:
                results['valid_images'] += 1
            else:
                results['errors'].append(f"{img_file.name}: {error_msg}")
                results['valid'] = False
            
            # Verificar duplicados (solo comprobar, no añadir hashes al set del maestro)
            is_dup = self.is_duplicate(img_file)
            if is_dup:
                results['duplicates'] += 1
                if self.strict_mode:
                    results['errors'].append(f"{img_file.name}: Duplicado detectado")
                    results['valid'] = False
                else:
                    results['warnings'].append(f"{img_file.name}: Duplicado detectado")
        
        # Validar labels
        label_files = list(labels_dir.glob("*.txt"))
        results['total_labels'] = len(label_files)
        
        for label_file in label_files:
            # Buscar imagen correspondiente
            img_file = images_dir / label_file.with_suffix('.jpg').name
            if not img_file.exists():
                img_file = images_dir / label_file.with_suffix('.png').name
            
            if img_file.exists():
                is_valid, error_msg = self.validate_yolo_annotation(
                    label_file, img_file, valid_classes
                )
                if is_valid:
                    results['valid_labels'] += 1
                else:
                    results['errors'].append(f"{label_file.name}: {error_msg}")
                    if self.strict_mode:
                        results['valid'] = False
            else:
                results['warnings'].append(f"{label_file.name}: Imagen correspondiente no encontrada")
        
        # Validar balance de clases
        is_balanced, balance_stats = self.validate_class_balance(labels_dir)
        results['class_balance'] = balance_stats
        
        if not is_balanced:
            results['warnings'].extend(balance_stats.get('issues', []))
            if self.strict_mode:
                results['valid'] = False
        
        logger.info(f"Validación completada: {results['valid_images']}/{results['total_images']} imágenes válidas, "
                   f"{results['valid_labels']}/{results['total_labels']} labels válidos")
        
        return results
