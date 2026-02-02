"""
Script para entrenar modelo YOLO con Dataset Maestro (incluye COCO)
====================================================================

Este script:
1. Genera distribución train/val/test desde Dataset Maestro
2. Crea data.yaml para YOLO
3. Inicia entrenamiento con modelo base
"""

import sys
from pathlib import Path
from datetime import datetime
import logging

# Agregar raíz del proyecto al path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from core.dataset_maestro import DatasetMaestro
from core.trainer_manager import TrainerManager
from utils.config_manager import get_config_manager

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def main():
    """Función principal"""
    print("=" * 80)
    print("ENTRENAMIENTO CON DATASET MAESTRO (INCLUYE COCO)")
    print("=" * 80)
    print()
    
    # 1. Verificar Dataset Maestro
    logger.info("1. Verificando Dataset Maestro...")
    dataset_maestro = DatasetMaestro()
    stats = dataset_maestro.get_statistics()
    
    print(f"   Total imágenes: {stats['total_images']:,}")
    print(f"   Total labels: {stats['total_labels']:,}")
    print(f"   Fuentes: {stats['sources_count']}")
    print()
    
    if stats['total_images'] == 0:
        print("❌ Error: No hay imágenes en el Dataset Maestro")
        print("   Ejecuta primero: python scripts/integrar_coco.py")
        return 1
    
    # Mostrar fuentes
    print("   Fuentes de datos:")
    for source in stats['sources']:
        source_stats = source.get('statistics', {})
        images_added = source_stats.get('images_added', 0)
        if images_added > 0:
            print(f"   - {source['name']}: {images_added:,} imágenes")
    print()
    
    # 2. Generar distribución train/val/test
    logger.info("2. Generando distribución train/val/test...")
    output_dataset_dir = PROJECT_ROOT / "data" / "training_dataset"
    
    # Limpiar directorio anterior si existe
    if output_dataset_dir.exists():
        import shutil
        logger.info(f"   Limpiando directorio anterior: {output_dataset_dir}")
        shutil.rmtree(output_dataset_dir)
    
    try:
        distribution_stats = dataset_maestro.generate_distribution(
            output_dir=output_dataset_dir,
            train_percent=70,
            val_percent=20,
            test_percent=10
        )
        
        print(f"   ✅ Distribución generada:")
        print(f"      Train: {distribution_stats['train']:,} imágenes")
        print(f"      Val: {distribution_stats['val']:,} imágenes")
        print(f"      Test: {distribution_stats['test']:,} imágenes")
        print()
    except Exception as e:
        print(f"❌ Error al generar distribución: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    # 3. Crear data.yaml
    logger.info("3. Creando data.yaml...")
    config = get_config_manager()
    classes = config.get("classes.custom_classes", 
                        ['Auto', 'Bus', 'Camion', 'Ciclista', 'Moto', 'Peaton'])
    
    trainer_manager = TrainerManager()
    try:
        data_yaml = trainer_manager.create_data_yaml(
            dataset_dir=output_dataset_dir,
            classes=classes,
            output_path=output_dataset_dir / "data.yaml"
        )
        print(f"   ✅ data.yaml creado: {data_yaml}")
        print()
    except Exception as e:
        print(f"❌ Error al crear data.yaml: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    # 4. Buscar modelo base
    logger.info("4. Buscando modelo base...")
    model_base = config.get("training.model_base", "yolo11n.pt")
    
    # Verificar si es ruta absoluta o nombre de modelo
    model_path = Path(model_base)
    if not model_path.exists():
        # Buscar en directorio models/
        models_dir = PROJECT_ROOT / "models"
        if models_dir.exists():
            model_files = list(models_dir.glob("*.pt"))
            if model_files:
                # Usar el más reciente
                model_path = max(model_files, key=lambda p: p.stat().st_mtime)
                print(f"   ✅ Modelo encontrado: {model_path.name}")
            else:
                print(f"   ⚠️  No se encontró modelo en {models_dir}")
                print(f"   Usando modelo base de Ultralytics: {model_base}")
                model_path = model_base
        else:
            print(f"   Usando modelo base de Ultralytics: {model_base}")
            model_path = model_base
    else:
        print(f"   ✅ Modelo encontrado: {model_path}")
    
    print()
    
    # 5. Iniciar entrenamiento
    logger.info("5. Iniciando entrenamiento...")
    experiment_name = f"trafficlab_coco_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    
    # Configurar épocas (por defecto 50, pero se puede cambiar)
    # Para entrenamiento largo, puedes usar más épocas
    epochs = config.get("training.epochs", 50)
    
    print(f"   Nombre del experimento: {experiment_name}")
    print(f"   Modelo base: {model_path}")
    print(f"   Dataset: {output_dataset_dir}")
    print(f"   Epocas: {epochs}")
    print(f"   Checkpoints: Se guardan cada 10 epocas (best.pt y last.pt)")
    print()
    print("=" * 80)
    print("INICIANDO ENTRENAMIENTO...")
    print("=" * 80)
    print("NOTA: Puedes interrumpir con Ctrl+C y continuar mañana con:")
    print(f"      python scripts/continuar_entrenamiento.py --checkpoint runs/detect/{experiment_name}/weights/last.pt")
    print("=" * 80)
    print()
    
    try:
        result = trainer_manager.train_model(
            model_path=str(model_path),
            data_yaml=str(data_yaml),
            experiment_name=experiment_name
        )
        
        print()
        print("=" * 80)
        print("✅ ENTRENAMIENTO COMPLETADO")
        print("=" * 80)
        print()
        print(f"Modelo guardado en: {result['model_path']}")
        print(f"Experimento: {result['experiment_name']}")
        print()
        print("Métricas finales:")
        metrics = result.get('metrics', {})
        print(f"  mAP@0.5: {metrics.get('map50', 'N/A')}")
        print(f"  mAP@0.5:0.95: {metrics.get('map50_95', 'N/A')}")
        print(f"  Precision: {metrics.get('precision', 'N/A')}")
        print(f"  Recall: {metrics.get('recall', 'N/A')}")
        print()
        
        return 0
        
    except Exception as e:
        print(f"❌ Error durante el entrenamiento: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
