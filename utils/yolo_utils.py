"""
Utilidades para YOLO
"""

import torch
from pathlib import Path
from typing import List, Dict, Optional, Tuple
import logging

try:
    from ultralytics import YOLO
    from ultralytics.engine.results import Results
except ImportError:
    YOLO = None
    Results = None

logger = logging.getLogger(__name__)


def load_model(model_path: str, device: Optional[int] = None) -> Optional[object]:
    """
    Carga un modelo YOLO. Ultralytics gestiona automáticamente el dispositivo.
    
    Args:
        model_path: Ruta al modelo .pt
        device: Dispositivo (None para auto-detectar, 0 para GPU, 'cpu' para CPU)
                Nota: Este parámetro se usa solo para logging. El dispositivo real
                se especifica al llamar model.predict() o model.train()
    
    Returns:
        Modelo YOLO o None
    """
    if not YOLO:
        logger.error("Ultralytics YOLO no está instalado")
        return None
    
    # Auto-detectar dispositivo si no se especifica (solo para logging)
    if device is None:
        if torch.cuda.is_available():
            device = 0
            logger.info(f"GPU detectada: {torch.cuda.get_device_name(0)}")
        else:
            device = 'cpu'
            logger.info("No se detectó GPU, usando CPU")
    
    try:
        # Cargar modelo - Ultralytics gestiona el dispositivo automáticamente
        model = YOLO(model_path)
        
        # Logging informativo sobre GPU disponible
        if device != 'cpu' and torch.cuda.is_available():
            logger.info(f"Modelo cargado: {Path(model_path).name}")
            logger.info(f"[GPU] GPU disponible: {torch.cuda.get_device_name(device)}")
            logger.info(f"[CUDA] CUDA disponible - Dispositivos: {torch.cuda.device_count()}")
            logger.info(f"[CUDA] Memoria GPU disponible: {torch.cuda.get_device_properties(device).total_memory / 1024**3:.2f} GB")
        else:
            logger.info(f"Modelo cargado: {Path(model_path).name} (CPU)")
        
        logger.info(f"Modelo listo: {Path(model_path).name} - Dispositivo será gestionado por Ultralytics")
        return model
    except Exception as e:
        logger.error(f"Error al cargar modelo {model_path}: {e}", exc_info=True)
        return None


def predict_frame(model: object, frame, conf: float = 0.25, 
                 device: Optional[int] = None, half: bool = True, 
                 imgsz: Optional[int] = None) -> Optional[Results]:
    """
    Predice en un frame. Ultralytics gestiona automáticamente el dispositivo.
    
    Args:
        model: Modelo YOLO
        frame: Frame (numpy array)
        conf: Umbral de confianza
        device: Dispositivo (None para auto-detectar, 0 para GPU, 'cpu' para CPU)
        half: Usar FP16 (optimización RTX, solo en GPU)
        imgsz: Tamaño de imagen para predicción. None = 1080 (para extracción/etiquetado)
               Para entrenamiento, usar 640 directamente en model.train()
    
    Returns:
        Resultados de YOLO
    """
    if not model:
        return None
    
    # Auto-detectar dispositivo si no se especifica
    if device is None:
        if torch.cuda.is_available():
            device = 0
            logger.debug(f"[GPU] Auto-detectado: GPU {device}")
        else:
            device = 'cpu'
            half = False  # FP16 solo funciona en GPU
            logger.debug("[CPU] GPU no disponible, usando CPU")
    
    # Determinar device para pasar a model.predict()
    # Ultralytics acepta int (0) para GPU o 'cpu' para CPU
    predict_device = device if device != 'cpu' else 'cpu'
    
    # Ajustar half según dispositivo
    if device == 'cpu':
        half = False
    
    # Tamaño de imagen: por defecto 1080 para extracción/etiquetado (alta resolución)
    # El entrenamiento usa 640 directamente en model.train(), no aquí
    if imgsz is None:
        imgsz = 1080  # Alta resolución para extracción y etiquetado
    
    try:
        # Confiar en Ultralytics para gestionar el dispositivo
        results = model.predict(
            source=frame,
            conf=conf,
            device=predict_device,  # Ultralytics gestiona automáticamente
            half=half,
            verbose=False,
            imgsz=imgsz,  # Usar 1080 para extracción/etiquetado
            stream=False
        )
        
        return results[0] if results else None
    except Exception as e:
        logger.error(f"Error en predicción: {e}", exc_info=True)
        # Si falla con GPU, intentar con CPU como fallback
        if device != 'cpu':
            logger.warning(f"[GPU] Error con GPU, intentando con CPU como fallback...")
            try:
                results = model.predict(
                    source=frame,
                    conf=conf,
                    device='cpu',
                    half=False,
                    verbose=False,
                    imgsz=imgsz  # Mantener mismo tamaño
                )
                return results[0] if results else None
            except Exception as cpu_err:
                logger.error(f"Error también con CPU: {cpu_err}")
        return None


def extract_detections(results: Results) -> List[Dict]:
    """
    Extrae detecciones de resultados YOLO
    
    Returns:
        Lista de detecciones con formato:
        {
            'class_id': int,
            'class_name': str,
            'confidence': float,
            'bbox': [x1, y1, x2, y2]
        }
    """
    if not results or not hasattr(results, 'boxes'):
        return []
    
    detections = []
    boxes = results.boxes
    
    if boxes is None or len(boxes) == 0:
        return []
    
    for i in range(len(boxes)):
        cls_id = int(boxes.cls[i])
        conf = float(boxes.conf[i])
        bbox = boxes.xyxy[i].cpu().numpy()
        
        class_name = results.names[cls_id] if hasattr(results, 'names') else str(cls_id)
        
        detections.append({
            'class_id': cls_id,
            'class_name': class_name,
            'confidence': conf,
            'bbox': bbox.tolist()
        })
    
    return detections


def save_yolo_label(detections: List[Dict], output_path: Path, 
                   img_width: int, img_height: int):
    """
    Guarda anotaciones en formato YOLO (.txt)
    Soporta tanto bounding boxes como segmentación (polígonos)
    
    Args:
        detections: Lista de detecciones
        output_path: Ruta del archivo .txt
        img_width: Ancho de la imagen
        img_height: Alto de la imagen
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w') as f:
        for det in detections:
            class_id = det['class_id']
            
            # Si tiene polígono, guardar como segmentación
            if 'polygon' in det and det['polygon'] is not None:
                polygon = det['polygon']
                # Convertir QPolygon a puntos normalizados
                points = []
                for i in range(polygon.size()):
                    point = polygon.at(i)
                    x_norm = point.x() / img_width
                    y_norm = point.y() / img_height
                    # Asegurar rango [0, 1]
                    x_norm = max(0, min(1, x_norm))
                    y_norm = max(0, min(1, y_norm))
                    points.append(f"{x_norm:.6f} {y_norm:.6f}")
                
                # Formato YOLO segmentación: class_id x1 y1 x2 y2 x3 y3 ...
                f.write(f"{class_id} {' '.join(points)}\n")
            else:
                # Convertir bbox [x1, y1, x2, y2] a formato YOLO [cx, cy, w, h] normalizado
                x1, y1, x2, y2 = det['bbox']
                
                cx = ((x1 + x2) / 2) / img_width
                cy = ((y1 + y2) / 2) / img_height
                w = (x2 - x1) / img_width
                h = (y2 - y1) / img_height
                
                # Asegurar que esté en rango [0, 1]
                cx = max(0, min(1, cx))
                cy = max(0, min(1, cy))
                w = max(0, min(1, w))
                h = max(0, min(1, h))
                
                f.write(f"{class_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")


def check_gpu_available() -> Tuple[bool, Optional[str]]:
    """
    Verifica si hay GPU disponible
    
    Returns:
        (disponible, nombre_gpu)
    """
    if torch.cuda.is_available():
        return True, torch.cuda.get_device_name(0)
    return False, None


def get_device_info() -> Tuple[str, str]:
    """
    Obtiene información del dispositivo que se usará
    
    Returns:
        (tipo_dispositivo, nombre_dispositivo)
        tipo_dispositivo: "GPU" o "CPU"
        nombre_dispositivo: Nombre de la GPU o "CPU"
    """
    if torch.cuda.is_available():
        return "GPU", torch.cuda.get_device_name(0)
    return "CPU", "CPU"


def clear_gpu_cache():
    """Limpia la caché de CUDA"""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def verify_gpu_usage(model, device: int = 0) -> bool:
    """
    Verifica que el modelo realmente esté usando GPU
    
    Returns:
        True si está usando GPU, False si no
    """
    try:
        if not torch.cuda.is_available():
            return False
        
        # Verificar que el modelo tiene parámetros en GPU
        if hasattr(model, 'model'):
            for param in model.model.parameters():
                if param.device.type != 'cuda':
                    logger.warning(f"[GPU] Parámetro encontrado en {param.device.type}, no en GPU")
                    return False
        
        # Verificar memoria GPU
        memory_used = torch.cuda.memory_allocated(device) / 1024**2
        if memory_used > 0:
            logger.info(f"[GPU] ✅ Verificación: Modelo usando GPU (memoria: {memory_used:.2f} MB)")
            return True
        else:
            logger.warning(f"[GPU] ⚠️ Verificación: No se detectó uso de memoria GPU")
            return False
    except Exception as e:
        logger.error(f"[GPU] Error en verificación: {e}")
        return False


def detect_gpu_type() -> Tuple[str, str, str]:
    """
    Detecta el tipo de GPU y devuelve información completa
    
    Returns:
        Tupla (tipo_gpu, nombre_gpu, device_str)
        - tipo_gpu: "RTX", "GTX", "Tesla", "Quadro", "CPU", o "Unknown"
        - nombre_gpu: Nombre completo de la GPU
        - device_str: String del dispositivo ('cuda:0' o 'cpu')
    """
    try:
        if not torch.cuda.is_available():
            return "CPU", "CPU", "cpu"
        
        gpu_name = torch.cuda.get_device_name(0)
        gpu_name_upper = gpu_name.upper()
        
        if "RTX" in gpu_name_upper:
            gpu_type = "RTX"
        elif "GTX" in gpu_name_upper:
            gpu_type = "GTX"
        elif "TESLA" in gpu_name_upper:
            gpu_type = "Tesla"
        elif "QUADRO" in gpu_name_upper:
            gpu_type = "Quadro"
        else:
            gpu_type = "Unknown"
        
        return gpu_type, gpu_name, "cuda:0"
    except Exception as e:
        logger.warning(f"Error al detectar tipo de GPU: {e}")
        return "Unknown", "Unknown", "cpu"


def track_video(model: object, video_path: str, conf: float = 0.25,
               device: Optional[int] = None, persist: bool = True,
               tracker: str = 'bytetrack.yaml', imgsz: Optional[int] = None,
               half: Optional[bool] = None) -> Optional[object]:
    """
    Procesa un video completo con tracking de objetos optimizado con GPU
    
    Args:
        model: Modelo YOLO
        video_path: Ruta al video
        conf: Umbral de confianza
        device: Dispositivo (None para auto-detectar, 0 para GPU, 'cpu' para CPU)
        persist: Si True, mantiene tracks entre frames
        tracker: Tipo de tracker ('bytetrack.yaml' o 'botsort.yaml')
        imgsz: Tamaño de imagen para procesamiento (None para auto, recomendado: 1280 para velocidad)
        half: Usar FP16 (None para auto-detectar según dispositivo, True acelera en GPU)
    
    Returns:
        Resultados de tracking (generador de Results)
    """
    if not model:
        logger.error("Modelo no proporcionado")
        return None
    
    try:
        # Auto-detectar dispositivo si no se especifica
        if device is None:
            if torch.cuda.is_available():
                device = 0
            else:
                device = 'cpu'
        
        # Auto-detectar half según dispositivo (FP16 acelera significativamente en GPU)
        if half is None:
            half = (device != 'cpu' and torch.cuda.is_available())
        
        # Preparar parámetros para model.track()
        track_params = {
            'source': video_path,
            'conf': conf,
            'device': device,
            'persist': persist,
            'tracker': tracker,
            'verbose': False,
            'stream': True  # Retornar generador para procesar frame por frame
        }
        
        # Agregar imgsz si se especifica (optimización de velocidad)
        if imgsz is not None:
            track_params['imgsz'] = imgsz
        
        # Agregar half si hay GPU (FP16 para acelerar)
        if half and device != 'cpu':
            track_params['half'] = True
        
        # Procesar video con tracking optimizado
        results = model.track(**track_params)
        
        logger.info(f"Tracking iniciado para video: {video_path} (device: {device}, half: {half}, imgsz: {imgsz})")
        return results
        
    except Exception as e:
        logger.error(f"Error en tracking de video: {e}", exc_info=True)
        return None
