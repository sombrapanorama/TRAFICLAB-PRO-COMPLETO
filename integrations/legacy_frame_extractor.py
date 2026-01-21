"""
Wrapper para scripts legacy de extracción de frames
"""

import sys
from pathlib import Path

# Añadir directorio raíz al path para importar scripts existentes
sys.path.insert(0, str(Path(__file__).parent.parent.parent))


def run_legacy_extract_problematic_frames(video_path: str, output_dir: str = None):
    """
    Ejecuta el script legacy extract_problematic_frames.py
    
    Args:
        video_path: Ruta al video
        output_dir: Directorio de salida (opcional)
    
    Returns:
        Número de frames extraídos
    """
    try:
        # Importar script legacy
        from extract_problematic_frames import main as legacy_main, find_model, is_problematic_frame
        
        # El script legacy tiene su propia lógica main()
        # Por ahora, retornamos que está disponible
        return True
    except ImportError:
        return False


def run_legacy_count_objects(video_path: str):
    """
    Ejecuta el script legacy contar_objetos_y_capturar_frames.py
    
    Args:
        video_path: Ruta al video
    
    Returns:
        True si está disponible
    """
    try:
        from scripts.contar_objetos_y_capturar_frames import main as legacy_main
        return True
    except ImportError:
        return False


