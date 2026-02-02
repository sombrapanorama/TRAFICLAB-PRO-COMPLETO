"""
Script para continuar entrenamiento desde un checkpoint
=======================================================

Uso:
    python scripts/continuar_entrenamiento.py --checkpoint runs/detect/experimento/weights/last.pt
    python scripts/continuar_entrenamiento.py --checkpoint runs/detect/experimento/weights/last.pt --epochs 100
"""

import sys
import argparse
from pathlib import Path
from datetime import datetime
import logging

# Agregar raíz del proyecto al path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from core.trainer_manager import TrainerManager
from utils.config_manager import get_config_manager

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def main():
    """Función principal"""
    parser = argparse.ArgumentParser(description='Continuar entrenamiento desde checkpoint')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Ruta al checkpoint (last.pt o best.pt)')
    parser.add_argument('--epochs', type=int, default=None,
                       help='Número total de épocas (default: desde configuración)')
    parser.add_argument('--data-yaml', type=str, default=None,
                       help='Ruta al data.yaml (default: data/training_dataset/data.yaml)')
    
    args = parser.parse_args()
    
    print("=" * 80)
    print("CONTINUAR ENTRENAMIENTO DESDE CHECKPOINT")
    print("=" * 80)
    print()
    
    # Verificar checkpoint
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.is_absolute():
        checkpoint_path = PROJECT_ROOT / checkpoint_path
    
    if not checkpoint_path.exists():
        print(f"[ERROR] Checkpoint no encontrado: {checkpoint_path}")
        return 1
    
    print(f"[OK] Checkpoint encontrado: {checkpoint_path}")
    
    # Buscar data.yaml
    if args.data_yaml:
        data_yaml = Path(args.data_yaml)
        if not data_yaml.is_absolute():
            data_yaml = PROJECT_ROOT / data_yaml
    else:
        # Buscar en training_dataset
        data_yaml = PROJECT_ROOT / "data" / "training_dataset" / "data.yaml"
        if not data_yaml.exists():
            print(f"[ERROR] data.yaml no encontrado en: {data_yaml}")
            print("   Especifica con --data-yaml RUTA")
            return 1
    
    if not data_yaml.exists():
        print(f"[ERROR] data.yaml no encontrado: {data_yaml}")
        return 1
    
    print(f"[OK] data.yaml encontrado: {data_yaml}")
    
    # Obtener nombre del experimento desde el checkpoint
    # El checkpoint está en runs/detect/experimento/weights/last.pt
    experiment_dir = checkpoint_path.parent.parent
    experiment_name = experiment_dir.name
    
    print(f"[OK] Continuando experimento: {experiment_name}")
    print()
    
    # Configurar épocas si se especificó
    config = get_config_manager()
    if args.epochs:
        # Temporalmente actualizar configuración
        original_epochs = config.get("training.epochs", 50)
        config.config["training"]["epochs"] = args.epochs
        print(f"[INFO] Epocas totales configuradas: {args.epochs}")
    
    # Iniciar entrenamiento desde checkpoint
    trainer_manager = TrainerManager()
    
    print("=" * 80)
    print("CONTINUANDO ENTRENAMIENTO...")
    print("=" * 80)
    print()
    
    try:
        result = trainer_manager.train_model(
            model_path=str(checkpoint_path),
            data_yaml=str(data_yaml),
            experiment_name=experiment_name,
            checkpoint_path=str(checkpoint_path)
        )
        
        print()
        print("=" * 80)
        print("[OK] ENTRENAMIENTO COMPLETADO")
        print("=" * 80)
        print()
        print(f"Modelo guardado en: {result['model_path']}")
        print(f"Experimento: {result['experiment_name']}")
        print()
        print("Metricas finales:")
        metrics = result.get('metrics', {})
        print(f"  mAP@0.5: {metrics.get('map50', 'N/A')}")
        print(f"  mAP@0.5:0.95: {metrics.get('map50_95', 'N/A')}")
        print(f"  Precision: {metrics.get('precision', 'N/A')}")
        print(f"  Recall: {metrics.get('recall', 'N/A')}")
        print()
        
        return 0
        
    except KeyboardInterrupt:
        print()
        print("[INFO] Entrenamiento interrumpido por el usuario")
        print(f"      Puedes continuar mañana con:")
        print(f"      python scripts/continuar_entrenamiento.py --checkpoint {checkpoint_path.relative_to(PROJECT_ROOT)}")
        return 0
    except Exception as e:
        print(f"[ERROR] Error durante el entrenamiento: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
