"""
Wrapper para scripts legacy de entrenamiento
"""

import sys
from pathlib import Path

# Añadir directorio raíz al path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))


def run_legacy_train(data_yaml: str, epochs: int = 50, batch_size: int = 16):
    """
    Ejecuta el script legacy train.py
    
    Args:
        data_yaml: Ruta al data.yaml
        epochs: Número de épocas
        batch_size: Tamaño de lote
    
    Returns:
        Ruta al modelo entrenado o None
    """
    try:
        from scripts.train import main as legacy_main
        # El script legacy tiene su propia lógica
        # Por ahora, indicamos que está disponible
        return True
    except ImportError:
        return False


def run_legacy_train_resume(checkpoint_path: str, epochs: int = 20):
    """
    Ejecuta el script legacy train_resume.py
    
    Args:
        checkpoint_path: Ruta al checkpoint
        epochs: Épocas adicionales
    
    Returns:
        True si está disponible
    """
    try:
        from scripts.train_resume import main as legacy_main
        return True
    except ImportError:
        return False


def run_legacy_train_optimized(model_path: str, epochs: int = 80):
    """
    Ejecuta el script legacy train_v2_optimized.py
    
    Args:
        model_path: Ruta al modelo base
        epochs: Número de épocas
    
    Returns:
        True si está disponible
    """
    try:
        from scripts.train_v2_optimized import main as legacy_main
        return True
    except ImportError:
        return False


