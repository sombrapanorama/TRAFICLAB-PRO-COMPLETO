#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Script para Evaluar Modelo con Métricas COCO
=============================================

Evalúa el modelo YOLO entrenado usando métricas COCO estándar (mAP@0.5, mAP@0.5:0.95, precision, recall)
en el dataset COCO de validación. Útil para verificar si el modelo mejoró después de entrenar con COCO.

Uso:
    # Evaluar modelo best.pt más reciente en COCO val (recomendado)
    python scripts/evaluar_video_coco.py
    
    # Evaluar modelo específico
    python scripts/evaluar_video_coco.py --modelo ruta/al/modelo.pt
    
    # Evaluar video específico frame por frame (opcional)
    python scripts/evaluar_video_coco.py --video ruta/al/video.mp4 --modelo ruta/al/modelo.pt
"""

import sys
import os
import json
import argparse
from pathlib import Path
from typing import Dict, List, Optional
from datetime import datetime
import cv2
import numpy as np

# Configurar encoding para Windows
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ultralytics import YOLO
from utils.yolo_utils import load_model

try:
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    PYCOCOTOOLS_AVAILABLE = True
except ImportError:
    PYCOCOTOOLS_AVAILABLE = False
    print("⚠️  pycocotools no está instalado. Instala con: pip install pycocotools")
    print("   Usando métricas YOLO integradas como alternativa...")

print("\n" + "=" * 80)
print("EVALUACIÓN DE VIDEO CON MÉTRICAS COCO")
print("=" * 80)
print()


def cargar_anotaciones_coco(coco_annotations_path: Path) -> Optional[Dict]:
    """
    Carga anotaciones COCO desde archivo JSON
    
    Args:
        coco_annotations_path: Ruta al archivo instances_val2017.json
    
    Returns:
        Dict con datos COCO o None si hay error
    """
    try:
        with open(coco_annotations_path, 'r', encoding='utf-8') as f:
            coco_data = json.load(f)
        return coco_data
    except Exception as e:
        print(f"❌ Error al cargar anotaciones COCO: {e}")
        return None


def extraer_detecciones_video(video_path: Path, model_path: Path, 
                               confidence_threshold: float = 0.25,
                               max_frames: Optional[int] = None) -> List[Dict]:
    """
    Extrae detecciones del modelo en un video frame por frame
    
    Args:
        video_path: Ruta al video
        model_path: Ruta al modelo YOLO
        confidence_threshold: Umbral de confianza
        max_frames: Máximo número de frames a procesar (None = todos)
    
    Returns:
        Lista de detecciones en formato COCO
    """
    print(f"📹 Procesando video: {video_path.name}")
    print(f"   Modelo: {model_path.name}")
    print()
    
    # Cargar modelo
    model = load_model(str(model_path), device=0)
    if not model:
        raise RuntimeError("No se pudo cargar el modelo")
    
    # Abrir video
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"No se pudo abrir el video: {video_path}")
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    print(f"   Resolución: {width}x{height}")
    print(f"   FPS: {fps:.2f}")
    print(f"   Total frames: {total_frames:,}")
    if max_frames:
        print(f"   Procesando: {max_frames:,} frames")
    print()
    
    detecciones = []
    frame_id = 0
    detection_id = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        if max_frames and frame_id >= max_frames:
            break
        
        # Ejecutar modelo
        results = model(frame, conf=confidence_threshold, verbose=False)
        
        # Procesar detecciones
        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for i in range(len(boxes)):
                    box = boxes.xyxy[i].cpu().numpy()  # [x1, y1, x2, y2]
                    conf = float(boxes.conf[i].cpu().numpy())
                    cls = int(boxes.cls[i].cpu().numpy())
                    
                    # Convertir a formato COCO: [x, y, width, height]
                    x1, y1, x2, y2 = box
                    x = float(x1)
                    y = float(y1)
                    w = float(x2 - x1)
                    h = float(y2 - y1)
                    
                    deteccion = {
                        'id': detection_id,
                        'image_id': frame_id,
                        'category_id': cls,
                        'bbox': [x, y, w, h],
                        'score': conf,
                        'area': w * h
                    }
                    detecciones.append(deteccion)
                    detection_id += 1
        
        frame_id += 1
        if frame_id % 100 == 0:
            print(f"   Procesados {frame_id:,}/{total_frames:,} frames... ({len(detecciones)} detecciones)")
    
    cap.release()
    
    print(f"\n✅ Video procesado: {frame_id:,} frames, {len(detecciones):,} detecciones")
    return detecciones, width, height, frame_id


def crear_dataset_coco_detecciones(detecciones: List[Dict], 
                                   num_frames: int,
                                   width: int, height: int,
                                   classes: Dict[int, str]) -> Dict:
    """
    Crea estructura COCO para detecciones
    
    Args:
        detecciones: Lista de detecciones
        num_frames: Número de frames procesados
        width: Ancho de las imágenes
        height: Alto de las imágenes
        classes: Diccionario de clases {id: nombre}
    
    Returns:
        Dict en formato COCO
    """
    # Crear imágenes
    images = []
    for i in range(num_frames):
        images.append({
            'id': i,
            'width': width,
            'height': height,
            'file_name': f'frame_{i:06d}.jpg'
        })
    
    # Crear categorías
    categories = []
    for cls_id, cls_name in classes.items():
        categories.append({
            'id': cls_id,
            'name': cls_name,
            'supercategory': 'vehicle' if cls_id < 6 else 'person'
        })
    
    coco_format = {
        'images': images,
        'annotations': detecciones,
        'categories': categories,
        'info': {
            'description': 'Video detections',
            'version': '1.0',
            'year': datetime.now().year
        }
    }
    
    return coco_format


def evaluar_con_coco(detecciones_coco: Dict, coco_gt_path: Path) -> Optional[Dict]:
    """
    Evalúa detecciones usando pycocotools contra ground truth COCO
    
    Args:
        detecciones_coco: Detecciones en formato COCO
        coco_gt_path: Ruta al archivo de anotaciones COCO (instances_val2017.json)
    
    Returns:
        Dict con métricas o None si hay error
    """
    if not PYCOCOTOOLS_AVAILABLE:
        print("⚠️  pycocotools no disponible, usando métricas YOLO integradas")
        return None
    
    try:
        # Cargar ground truth
        coco_gt = COCO(str(coco_gt_path))
        
        # Guardar detecciones temporalmente
        import tempfile
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            json.dump(detecciones_coco, f)
            detections_path = f.name
        
        # Cargar detecciones
        coco_dt = coco_gt.loadRes(detections_path)
        
        # Crear evaluador
        coco_eval = COCOeval(coco_gt, coco_dt, 'bbox')
        
        # Evaluar
        coco_eval.evaluate()
        coco_eval.accumulate()
        coco_eval.summarize()
        
        # Extraer métricas
        metrics = {
            'mAP@0.5:0.95': float(coco_eval.stats[0]),
            'mAP@0.5': float(coco_eval.stats[1]),
            'mAP@0.75': float(coco_eval.stats[2]),
            'mAP_small': float(coco_eval.stats[3]),
            'mAP_medium': float(coco_eval.stats[4]),
            'mAP_large': float(coco_eval.stats[5]),
            'AR@1': float(coco_eval.stats[6]),
            'AR@10': float(coco_eval.stats[7]),
            'AR@100': float(coco_eval.stats[8]),
            'AR_small': float(coco_eval.stats[9]),
            'AR_medium': float(coco_eval.stats[10]),
            'AR_large': float(coco_eval.stats[11])
        }
        
        # Limpiar archivo temporal
        os.unlink(detections_path)
        
        return metrics
        
    except Exception as e:
        print(f"❌ Error en evaluación COCO: {e}")
        import traceback
        traceback.print_exc()
        return None


def crear_data_yaml_coco(coco_yolo_path: Path, output_path: Path, classes: Dict[int, str]) -> Path:
    """
    Crea archivo data.yaml para YOLO desde dataset COCO YOLO convertido
    
    Args:
        coco_yolo_path: Ruta al dataset COCO YOLO (data/external_datasets/coco_yolo)
        output_path: Ruta donde guardar data.yaml
        classes: Diccionario de clases {id: nombre}
    
    Returns:
        Ruta al archivo creado
    """
    train_images_path = coco_yolo_path / "train" / "images"
    val_images_path = coco_yolo_path / "val" / "images"
    
    # Verificar que exista la estructura YOLO
    if not val_images_path.exists():
        raise ValueError(f"No se encontró dataset COCO YOLO val en: {coco_yolo_path}")
    
    # YOLO requiere train y val, usar val para ambos si train no existe
    train_path = "train" if train_images_path.exists() else "val"
    
    yaml_content = f"""# Dataset COCO YOLO para evaluación
# Generado automáticamente

path: {coco_yolo_path}
train: {train_path}
val: val

# Número de clases
nc: {len(classes)}

# Nombres de las clases
names:
"""
    for cls_id, cls_name in sorted(classes.items()):
        yaml_content += f"  {cls_id}: '{cls_name}'\n"
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(yaml_content)
    
    return output_path


def evaluar_con_yolo_integrado(model_path: Path, coco_yolo_path: Path) -> Optional[Dict]:
    """
    Evalúa usando las métricas integradas de YOLO
    
    Args:
        model_path: Ruta al modelo
        coco_yolo_path: Ruta al dataset COCO YOLO (data/external_datasets/coco_yolo)
    
    Returns:
        Dict con métricas
    """
    try:
        print("🔄 Evaluando con métricas YOLO integradas...")
        print()
        
        model = YOLO(str(model_path))
        
        # Obtener clases del modelo
        classes = model.names if hasattr(model, 'names') else {}
        
        # Crear data.yaml temporal
        import tempfile
        temp_dir = Path(tempfile.mkdtemp())
        data_yaml = crear_data_yaml_coco(coco_yolo_path, temp_dir / "coco_val.yaml", classes)
        
        val_images_path = coco_yolo_path / "val" / "images"
        val_labels_path = coco_yolo_path / "val" / "labels"
        
        print(f"   Dataset YOLO: {coco_yolo_path}")
        print(f"   Imágenes val: {val_images_path}")
        print(f"   Labels val: {val_labels_path}")
        print(f"   Clases: {len(classes)}")
        print()
        
        # Contar imágenes y labels
        num_images = len(list(val_images_path.glob("*.jpg"))) + len(list(val_images_path.glob("*.png")))
        num_labels = len(list(val_labels_path.glob("*.txt"))) if val_labels_path.exists() else 0
        print(f"   Imágenes en val: {num_images:,}")
        print(f"   Labels en val: {num_labels:,}")
        print()
        
        # Validar en dataset COCO
        results = model.val(
            data=str(data_yaml),
            imgsz=640,
            conf=0.25,
            iou=0.45,
            verbose=True,
            save_json=False  # No guardar JSON de resultados
        )
        
        # Limpiar archivo temporal
        import shutil
        shutil.rmtree(temp_dir, ignore_errors=True)
        
        # Función auxiliar para convertir métricas a float (maneja arrays de NumPy)
        def safe_float(value):
            if value is None:
                return None
            try:
                import numpy as np
                if isinstance(value, np.ndarray):
                    # Si es un array, usar el valor medio o el primer elemento según el caso
                    if value.size == 1:
                        return float(value.item())
                    else:
                        # Para métricas por clase, usar el promedio
                        return float(value.mean())
                return float(value)
            except (ValueError, TypeError, AttributeError):
                return None
        
        if hasattr(results, 'box'):
            metrics = {
                'mAP@0.5:0.95': safe_float(results.box.map) if hasattr(results.box, 'map') else None,
                'mAP@0.5': safe_float(results.box.map50) if hasattr(results.box, 'map50') else None,
                'precision': safe_float(results.box.p) if hasattr(results.box, 'p') else None,
                'recall': safe_float(results.box.r) if hasattr(results.box, 'r') else None
            }
            
            # También intentar obtener métricas por clase si están disponibles
            if hasattr(results.box, 'maps') and results.box.maps is not None:
                try:
                    import numpy as np
                    maps = results.box.maps
                    if isinstance(maps, np.ndarray) and maps.size > 0:
                        metrics['mAP_por_clase'] = {
                            i: float(maps[i]) if i < len(maps) else None
                            for i in range(len(classes))
                        }
                except:
                    pass
            
            return metrics
        
        return None
        
    except Exception as e:
        print(f"❌ Error en evaluación YOLO: {e}")
        import traceback
        traceback.print_exc()
        return None


def encontrar_modelo_best() -> Optional[Path]:
    """
    Busca el modelo best.pt más reciente en múltiples ubicaciones
    
    Returns:
        Ruta al modelo best.pt o None si no se encuentra
    """
    # Ubicaciones posibles para buscar modelos
    ubicaciones_busqueda = [
        PROJECT_ROOT / "runs" / "detect" / "*/weights/best.pt",
        PROJECT_ROOT / "runs" / "*/weights/best.pt",
        PROJECT_ROOT / "models" / "*.pt",
        PROJECT_ROOT / "Modelos" / "*.pt",
        Path(r"D:\TraficLabPro\models") / "*.pt",
        Path(r"c:\Entrenamiento Yolo\trafficlab_pro\Modelos") / "*.pt",
        Path(r"C:\Entrenamiento Yolo\trafficlab_pro\models") / "*.pt",
    ]
    
    modelos_encontrados = []
    
    # Buscar best.pt en runs/
    runs_dir = PROJECT_ROOT / "runs"
    if runs_dir.exists():
        best_models = list(runs_dir.glob("*/weights/best.pt"))
        modelos_encontrados.extend(best_models)
    
    # Buscar modelos .pt en otras ubicaciones
    for ubicacion in ubicaciones_busqueda[2:]:  # Desde models/ en adelante
        if ubicacion.parent.exists():
            modelos = list(ubicacion.parent.glob(ubicacion.name))
            modelos_encontrados.extend(modelos)
    
    if not modelos_encontrados:
        return None
    
    # Ordenar por fecha de modificación (más reciente primero)
    modelos_encontrados.sort(key=lambda x: x.stat().st_mtime, reverse=True)
    
    # Priorizar best.pt sobre otros modelos
    best_pt_models = [m for m in modelos_encontrados if m.name == "best.pt"]
    if best_pt_models:
        return best_pt_models[0]
    
    return modelos_encontrados[0]


def main():
    parser = argparse.ArgumentParser(description='Evaluar modelo con métricas COCO')
    parser.add_argument('--video', type=str, default=None,
                       help='Ruta al video a evaluar (opcional, si no se especifica solo evalúa modelo en COCO)')
    parser.add_argument('--modelo', type=str, default=None,
                       help='Ruta al modelo YOLO (default: busca best.pt más reciente)')
    parser.add_argument('--coco-val-path', type=str, default=None,
                       help='Ruta al dataset COCO val (default: data/external_datasets/downloads/coco_2017)')
    parser.add_argument('--confidence', type=float, default=0.25,
                       help='Umbral de confianza (default: 0.25)')
    parser.add_argument('--max-frames', type=int, default=None,
                       help='Máximo número de frames a procesar (default: todos)')
    parser.add_argument('--usar-yolo-val', action='store_true',
                       help='Usar validación YOLO integrada en lugar de pycocotools')
    
    args = parser.parse_args()
    
    # Buscar modelo si no se especifica
    if args.modelo:
        model_path = Path(args.modelo)
    else:
        print("🔍 Buscando modelo best.pt más reciente...")
        model_path = encontrar_modelo_best()
        if not model_path:
            print("❌ No se encontró modelo best.pt en runs/")
            print("   Especifica manualmente con --modelo RUTA")
            return 1
        print(f"✅ Modelo encontrado: {model_path}")
    
    if not model_path.exists():
        print(f"❌ Modelo no encontrado: {model_path}")
        return 1
    
    # Si se especifica video, procesarlo
    video_path = Path(args.video) if args.video else None
    if video_path and not video_path.exists():
        print(f"❌ Video no encontrado: {video_path}")
        return 1
    
    # Determinar ruta COCO YOLO (convertido)
    if args.coco_val_path:
        coco_yolo_path = Path(args.coco_val_path)
    else:
        # Buscar dataset COCO YOLO convertido
        coco_yolo_path = PROJECT_ROOT / "data" / "external_datasets" / "coco_yolo"
        
        # Si no existe, buscar en la ruta original
        if not coco_yolo_path.exists():
            coco_val_path = PROJECT_ROOT / "data" / "external_datasets" / "downloads" / "coco_2017"
            coco_annotations_path = coco_val_path / "annotations" / "instances_val2017.json"
            
            if not coco_annotations_path.exists():
                print(f"❌ No se encontró dataset COCO YOLO en: {coco_yolo_path}")
                print(f"   Y tampoco dataset COCO original en: {coco_val_path}")
                print("   Ejecuta primero: python scripts/integrar_coco.py")
                return 1
            else:
                print(f"⚠️  Dataset COCO YOLO no encontrado, pero existe COCO original")
                print("   Convirtiendo COCO a YOLO primero...")
                # Intentar convertir
                from core.external_dataset_integrator import ExternalDatasetIntegrator
                integrator = ExternalDatasetIntegrator()
                yolo_path = integrator._convert_coco_to_yolo(coco_val_path)
                if yolo_path:
                    coco_yolo_path = yolo_path
                else:
                    print("❌ Error al convertir COCO a YOLO")
                    return 1
    
    # Si se especificó video, evaluarlo frame por frame
    if video_path and not args.usar_yolo_val and PYCOCOTOOLS_AVAILABLE:
        print("📊 MODO: Evaluación frame por frame con pycocotools")
        print()
        
        # Extraer detecciones del video
        detecciones, width, height, num_frames = extraer_detecciones_video(
            video_path, model_path, args.confidence, args.max_frames
        )
        
        if not detecciones:
            print("⚠️  No se encontraron detecciones en el video")
            return 1
        
        # Obtener clases del modelo
        model = load_model(str(model_path), device=0)
        classes = model.names if hasattr(model, 'names') else {}
        
        # Crear formato COCO
        detecciones_coco = crear_dataset_coco_detecciones(
            detecciones, num_frames, width, height, classes
        )
        
        # Evaluar
        print("\n" + "=" * 80)
        print("EVALUANDO CON MÉTRICAS COCO")
        print("=" * 80)
        print()
        
        # Para evaluación de video, necesitamos las anotaciones originales
        coco_val_path = PROJECT_ROOT / "data" / "external_datasets" / "downloads" / "coco_2017"
        coco_annotations_path = coco_val_path / "annotations" / "instances_val2017.json"
        
        if not coco_annotations_path.exists():
            print(f"⚠️  No se encontraron anotaciones COCO en: {coco_annotations_path}")
            print("   No se puede evaluar video sin ground truth COCO")
            return 1
        
        metrics = evaluar_con_coco(detecciones_coco, coco_annotations_path)
        
        if metrics:
            print("\n" + "=" * 80)
            print("✅ RESULTADOS DE EVALUACIÓN COCO")
            print("=" * 80)
            print()
            print(f"mAP@0.5:0.95: {metrics['mAP@0.5:0.95']:.4f}")
            print(f"mAP@0.5:      {metrics['mAP@0.5']:.4f}")
            print(f"mAP@0.75:     {metrics['mAP@0.75']:.4f}")
            print()
            print("Por tamaño de objeto:")
            print(f"  mAP small:  {metrics['mAP_small']:.4f}")
            print(f"  mAP medium: {metrics['mAP_medium']:.4f}")
            print(f"  mAP large:  {metrics['mAP_large']:.4f}")
            print()
            print("Average Recall:")
            print(f"  AR@1:       {metrics['AR@1']:.4f}")
            print(f"  AR@10:      {metrics['AR@10']:.4f}")
            print(f"  AR@100:     {metrics['AR@100']:.4f}")
            print()
    
    # Opción 2: Evaluar modelo directamente en dataset COCO val (recomendado)
    if not video_path or args.usar_yolo_val:
        print("📊 MODO: Evaluación YOLO integrada en dataset COCO val")
        print()
        
        if not (coco_yolo_path / "val" / "images").exists():
            print(f"❌ Dataset COCO YOLO val no encontrado en: {coco_yolo_path / 'val' / 'images'}")
            return 1
        
        metrics = evaluar_con_yolo_integrado(model_path, coco_yolo_path)
        
        if metrics:
            print("\n" + "=" * 80)
            print("✅ RESULTADOS DE EVALUACIÓN COCO")
            print("=" * 80)
            print()
            print(f"Modelo evaluado: {model_path.name}")
            print()
            if metrics.get('mAP@0.5:0.95') is not None:
                print(f"mAP@0.5:0.95: {metrics['mAP@0.5:0.95']:.4f}")
            if metrics.get('mAP@0.5') is not None:
                print(f"mAP@0.5:      {metrics['mAP@0.5']:.4f}")
            if metrics.get('precision') is not None:
                print(f"Precision:    {metrics['precision']:.4f}")
            if metrics.get('recall') is not None:
                print(f"Recall:        {metrics['recall']:.4f}")
            print()
            print("💡 Estas métricas indican el rendimiento del modelo en el dataset COCO val")
            print("   Compara con métricas anteriores para ver si mejoró después de entrenar con COCO")
            print()
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
