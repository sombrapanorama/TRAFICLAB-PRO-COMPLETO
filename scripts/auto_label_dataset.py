"""
Script de Auto-Labeling con Teacher Manager
===========================================

Usa YOLO11x (modelo maestro) para auto-etiquetar frames sin anotaciones.
Procesa frames en dataset_maestro/ y genera labels YOLO automáticamente.
"""

import sys
from pathlib import Path

# Agregar raíz del proyecto al path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import logging
import argparse
from typing import Optional

from utils.config_manager import get_base_path
from core.teacher_manager import TeacherManager
from core.dataset_maestro import DatasetMaestro

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def auto_label_frames(frames_dir: Path, output_dir: Path,
                     confidence_threshold: float = 0.5,
                     teacher_manager: Optional[TeacherManager] = None) -> dict:
    """
    Auto-labeling de frames en un directorio
    
    Args:
        frames_dir: Directorio con frames a etiquetar
        output_dir: Directorio donde guardar labels
        confidence_threshold: Umbral de confianza
        teacher_manager: Instancia de TeacherManager (opcional)
    
    Returns:
        Dict con estadísticas
    """
    if teacher_manager is None:
        teacher_manager = TeacherManager()
    
    if not teacher_manager.is_available():
        logger.error("Teacher Manager no está disponible")
        return {'total_frames': 0, 'labeled_frames': 0, 'total_detections': 0, 'errors': 0}
    
    stats = teacher_manager.auto_label_batch(
        frames_dir=frames_dir,
        output_dir=output_dir,
        confidence_threshold=confidence_threshold
    )
    
    return stats


def auto_label_dataset_maestro(confidence_threshold: float = 0.5,
                              frames_subdir: str = "current/images") -> dict:
    """
    Auto-labeling de frames en Dataset Maestro
    
    Args:
        confidence_threshold: Umbral de confianza
        frames_subdir: Subdirectorio con frames (relativo a dataset_maestro/)
    
    Returns:
        Dict con estadísticas
    """
    project_root = get_base_path()
    dataset_maestro = DatasetMaestro(project_root)
    
    # Obtener ruta de frames
    frames_dir = dataset_maestro.maestro_dir / frames_subdir
    labels_dir = dataset_maestro.maestro_dir / frames_subdir.replace("images", "labels")
    
    if not frames_dir.exists():
        logger.error(f"Directorio de frames no encontrado: {frames_dir}")
        return {'total_frames': 0, 'labeled_frames': 0, 'total_detections': 0, 'errors': 0}
    
    logger.info(f"Auto-labeling frames en: {frames_dir}")
    logger.info(f"Guardando labels en: {labels_dir}")
    
    # Inicializar Teacher Manager
    teacher_manager = TeacherManager()
    
    # Auto-labeling
    stats = auto_label_frames(
        frames_dir=frames_dir,
        output_dir=labels_dir,
        confidence_threshold=confidence_threshold,
        teacher_manager=teacher_manager
    )
    
    # Descargar modelo de memoria
    teacher_manager.unload_model()
    
    return stats


def main():
    """Función principal"""
    parser = argparse.ArgumentParser(description='Auto-labeling con Teacher Manager')
    parser.add_argument('--frames-dir', type=str, help='Directorio con frames a etiquetar')
    parser.add_argument('--output-dir', type=str, help='Directorio donde guardar labels')
    parser.add_argument('--confidence', type=float, default=0.5, help='Umbral de confianza (default: 0.5)')
    parser.add_argument('--dataset-maestro', action='store_true', 
                       help='Procesar frames en dataset_maestro/current/images/')
    
    args = parser.parse_args()
    
    logger.info("=" * 60)
    logger.info("AUTO-LABELING CON TEACHER MANAGER (YOLO11x)")
    logger.info("=" * 60)
    
    if args.dataset_maestro:
        # Procesar Dataset Maestro
        logger.info("\nProcesando frames en Dataset Maestro...")
        stats = auto_label_dataset_maestro(confidence_threshold=args.confidence)
    elif args.frames_dir and args.output_dir:
        # Procesar directorio específico
        frames_dir = Path(args.frames_dir)
        output_dir = Path(args.output_dir)
        
        logger.info(f"\nProcesando frames en: {frames_dir}")
        logger.info(f"Guardando labels en: {output_dir}")
        
        teacher_manager = TeacherManager()
        stats = auto_label_frames(
            frames_dir=frames_dir,
            output_dir=output_dir,
            confidence_threshold=args.confidence,
            teacher_manager=teacher_manager
        )
        teacher_manager.unload_model()
    else:
        logger.error("Debe especificar --frames-dir y --output-dir, o usar --dataset-maestro")
        return
    
    # Mostrar estadísticas
    logger.info("\n" + "=" * 60)
    logger.info("AUTO-LABELING COMPLETADO")
    logger.info("=" * 60)
    logger.info(f"Total frames procesados: {stats['total_frames']}")
    logger.info(f"Frames etiquetados: {stats['labeled_frames']}")
    logger.info(f"Total detecciones: {stats['total_detections']}")
    logger.info(f"Errores: {stats['errors']}")
    
    if stats['total_frames'] > 0:
        success_rate = (stats['labeled_frames'] / stats['total_frames']) * 100
        logger.info(f"Tasa de éxito: {success_rate:.1f}%")


if __name__ == "__main__":
    main()
