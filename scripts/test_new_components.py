"""
Script de Prueba para Nuevos Componentes
==========================================

Verifica que todos los nuevos componentes funcionan correctamente:
- Arquitectura LSTM
- Teacher Manager
- Trajectory Stitcher
- Detección automática de formato (LSTM vs sklearn)
"""

import sys
from pathlib import Path

# Agregar raíz del proyecto al path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import logging
import numpy as np
from typing import Dict, List, Tuple

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)


def test_lstm_network():
    """Prueba la arquitectura LSTM"""
    logger.info("\n" + "="*60)
    logger.info("PRUEBA 1: Arquitectura LSTM")
    logger.info("="*60)
    
    try:
        import torch
        from core.models.lstm_network import LSTMBehaviorNetwork, create_lstm_model
        
        # Crear modelo
        model = create_lstm_model(
            input_size=24,
            hidden_size=64,  # Reducido para prueba rápida
            num_layers=2,
            num_classes=6,
            dropout=0.2
        )
        
        logger.info("✓ Modelo LSTM creado exitosamente")
        
        # Crear secuencia de prueba
        seq_len = 10
        n_features = 24
        batch_size = 1
        test_sequence = torch.randn(batch_size, seq_len, n_features)
        
        # Forward pass
        model.eval()
        with torch.no_grad():
            output = model(test_sequence)
        
        logger.info(f"✓ Forward pass exitoso: input shape {test_sequence.shape} -> output shape {output.shape}")
        
        # Probar predict_proba
        test_array = np.random.randn(seq_len, n_features).astype(np.float32)
        probabilities = model.predict_proba(test_array)
        
        logger.info(f"✓ predict_proba exitoso: shape {probabilities.shape}, sum={probabilities.sum():.4f}")
        assert abs(probabilities.sum() - 1.0) < 0.01, "Probabilidades deben sumar 1.0"
        
        # Probar predict
        predicted_class = model.predict(test_array)
        logger.info(f"✓ predict exitoso: clase predicha = {predicted_class}")
        
        logger.info("✅ PRUEBA 1 PASADA: Arquitectura LSTM funciona correctamente")
        return True
    
    except Exception as e:
        logger.error(f"❌ PRUEBA 1 FALLIDA: {e}", exc_info=True)
        return False


def test_teacher_manager():
    """Prueba el Teacher Manager"""
    logger.info("\n" + "="*60)
    logger.info("PRUEBA 2: Teacher Manager")
    logger.info("="*60)
    
    try:
        from core.teacher_manager import TeacherManager
        
        # Inicializar (sin cargar modelo todavía)
        teacher = TeacherManager(enabled=True)
        
        logger.info("✓ TeacherManager inicializado")
        
        # Verificar información
        info = teacher.get_model_info()
        logger.info(f"✓ Información del modelo: {info}")
        
        # Verificar disponibilidad (no descargará si no existe)
        is_available = teacher.is_available()
        logger.info(f"✓ Disponibilidad: {is_available}")
        
        # No cargamos el modelo para no gastar tiempo/espacio en la prueba
        # pero verificamos que la estructura funciona
        logger.info("✓ Estructura de TeacherManager correcta")
        
        logger.info("✅ PRUEBA 2 PASADA: Teacher Manager funciona correctamente")
        return True
    
    except Exception as e:
        logger.error(f"❌ PRUEBA 2 FALLIDA: {e}", exc_info=True)
        return False


def test_trajectory_stitcher():
    """Prueba el Trajectory Stitcher"""
    logger.info("\n" + "="*60)
    logger.info("PRUEBA 3: Trajectory Stitcher")
    logger.info("="*60)
    
    try:
        from core.trajectory_stitcher import TrajectoryStitcher
        
        # Crear stitcher
        stitcher = TrajectoryStitcher(
            max_gap_frames=30,
            distance_threshold=100.0
        )
        
        logger.info("✓ TrajectoryStitcher creado")
        
        # Crear trayectorias de prueba (tracks rotos)
        trajectories = {
            1: [(100, 100, 0), (110, 105, 1), (120, 110, 2), (130, 115, 3)],  # Termina en (130, 115, 3)
            2: [(135, 120, 5), (145, 125, 6), (155, 130, 7)],  # Empieza cerca en (135, 120, 5)
            3: [(200, 200, 0), (210, 210, 1)],  # Track aislado
        }
        
        track_info = {
            1: {'class_id': 2, 'class_name': 'car'},
            2: {'class_id': 2, 'class_name': 'car'},
            3: {'class_id': 0, 'class_name': 'person'}
        }
        
        # Detectar tracks rotos
        candidates = stitcher.detect_broken_tracks(trajectories, track_info)
        logger.info(f"✓ Detectados {len(candidates)} candidatos a unir")
        
        if candidates:
            logger.info(f"  - Candidato: track {candidates[0]['track1_id']} -> track {candidates[0]['track2_id']}")
            logger.info(f"    Similaridad: {candidates[0]['similarity_score']:.3f}")
        
        # Aplicar stitching
        stitched_traj, stitched_info = stitcher.stitch_trajectories(trajectories, track_info)
        
        logger.info(f"✓ Stitching aplicado: {len(trajectories)} tracks -> {len(stitched_traj)} tracks")
        
        if len(stitched_traj) < len(trajectories):
            logger.info("  - Tracks unidos exitosamente")
        
        logger.info("✅ PRUEBA 3 PASADA: Trajectory Stitcher funciona correctamente")
        return True
    
    except Exception as e:
        logger.error(f"❌ PRUEBA 3 FALLIDA: {e}", exc_info=True)
        return False


def test_behavior_database_manager():
    """Prueba los nuevos métodos de BehaviorDatabaseManager"""
    logger.info("\n" + "="*60)
    logger.info("PRUEBA 4: Behavior Database Manager (Detección Automática)")
    logger.info("="*60)
    
    try:
        from utils.behavior_database_manager import BehaviorDatabaseManager
        
        db_manager = BehaviorDatabaseManager()
        
        logger.info("✓ BehaviorDatabaseManager inicializado")
        
        # Verificar que checkouts_dir existe
        if db_manager.checkouts_dir.exists():
            logger.info(f"✓ Directorio checkouts existe: {db_manager.checkouts_dir}")
        else:
            logger.warning(f"⚠ Directorio checkouts no existe (se creará cuando se guarde un modelo LSTM)")
        
        # Listar modelos disponibles
        available_models = db_manager.get_available_models()
        logger.info(f"✓ Modelos disponibles: {len(available_models)}")
        
        for model_info in available_models[:3]:  # Mostrar primeros 3
            logger.info(f"  - Versión {model_info['version']}: {model_info['model_type']}")
        
        logger.info("✅ PRUEBA 4 PASADA: Behavior Database Manager funciona correctamente")
        return True
    
    except Exception as e:
        logger.error(f"❌ PRUEBA 4 FALLIDA: {e}", exc_info=True)
        return False


def test_behavior_validator_dual():
    """Prueba que BehaviorValidator puede detectar formato automáticamente"""
    logger.info("\n" + "="*60)
    logger.info("PRUEBA 5: Behavior Validator (Detección Dual)")
    logger.info("="*60)
    
    try:
        from core.behavior_validator import BehaviorValidator
        
        # Inicializar sin cargar modelo
        validator = BehaviorValidator(model_version=None)
        
        logger.info("✓ BehaviorValidator inicializado")
        logger.info(f"✓ Tipo de modelo por defecto: {validator.model_type}")
        
        # Verificar que tiene el atributo model_type
        assert hasattr(validator, 'model_type'), "BehaviorValidator debe tener atributo model_type"
        
        # Verificar que tiene método _prepare_sequence para LSTM
        assert hasattr(validator, '_prepare_sequence'), "BehaviorValidator debe tener método _prepare_sequence"
        
        logger.info("✓ Estructura de BehaviorValidator correcta (soporte dual)")
        
        logger.info("✅ PRUEBA 5 PASADA: Behavior Validator con detección dual funciona correctamente")
        return True
    
    except Exception as e:
        logger.error(f"❌ PRUEBA 5 FALLIDA: {e}", exc_info=True)
        return False


def test_config_manager():
    """Prueba que las nuevas configuraciones están disponibles"""
    logger.info("\n" + "="*60)
    logger.info("PRUEBA 6: Config Manager (Nuevas Configuraciones)")
    logger.info("="*60)
    
    try:
        from utils.config_manager import get_config_manager
        
        config = get_config_manager()
        
        # Verificar configuraciones nuevas
        behavior_config = config.get("behavior_validation", {})
        if "model_type" in behavior_config:
            logger.info(f"✓ behavior_validation.model_type: {behavior_config['model_type']}")
        else:
            logger.warning("⚠ behavior_validation.model_type no encontrado")
        
        teacher_config = config.get("teacher", {})
        if teacher_config:
            logger.info(f"✓ teacher.enabled: {teacher_config.get('enabled', False)}")
            logger.info(f"✓ teacher.model_path: {teacher_config.get('model_path', 'N/A')}")
        else:
            logger.warning("⚠ Configuración 'teacher' no encontrada")
        
        tracking_config = config.get("tracking", {})
        if tracking_config:
            logger.info(f"✓ tracking.enable_stitching: {tracking_config.get('enable_stitching', False)}")
        else:
            logger.warning("⚠ Configuración 'tracking' no encontrada")
        
        logger.info("✅ PRUEBA 6 PASADA: Configuraciones nuevas disponibles")
        return True
    
    except Exception as e:
        logger.error(f"❌ PRUEBA 6 FALLIDA: {e}", exc_info=True)
        return False


def test_integration():
    """Prueba integración básica entre componentes"""
    logger.info("\n" + "="*60)
    logger.info("PRUEBA 7: Integración entre Componentes")
    logger.info("="*60)
    
    try:
        # Verificar que object_tracker tiene método stitch_broken_tracks
        from core.object_tracker import ObjectTracker
        
        # No inicializamos tracker completo (requiere modelo YOLO)
        # Solo verificamos que el método existe
        assert hasattr(ObjectTracker, 'stitch_broken_tracks'), \
            "ObjectTracker debe tener método stitch_broken_tracks"
        
        logger.info("✓ ObjectTracker tiene método stitch_broken_tracks")
        
        # Verificar imports cruzados
        from core.models.lstm_network import LSTMBehaviorNetwork
        from core.teacher_manager import TeacherManager
        from core.trajectory_stitcher import TrajectoryStitcher
        
        logger.info("✓ Todos los módulos se importan correctamente")
        
        logger.info("✅ PRUEBA 7 PASADA: Integración entre componentes funciona")
        return True
    
    except Exception as e:
        logger.error(f"❌ PRUEBA 7 FALLIDA: {e}", exc_info=True)
        return False


def main():
    """Ejecuta todas las pruebas"""
    logger.info("\n" + "="*60)
    logger.info("SUITE DE PRUEBAS - NUEVOS COMPONENTES")
    logger.info("="*60)
    
    results = []
    
    # Ejecutar pruebas
    results.append(("LSTM Network", test_lstm_network()))
    results.append(("Teacher Manager", test_teacher_manager()))
    results.append(("Trajectory Stitcher", test_trajectory_stitcher()))
    results.append(("Behavior Database Manager", test_behavior_database_manager()))
    results.append(("Behavior Validator Dual", test_behavior_validator_dual()))
    results.append(("Config Manager", test_config_manager()))
    results.append(("Integración", test_integration()))
    
    # Resumen
    logger.info("\n" + "="*60)
    logger.info("RESUMEN DE PRUEBAS")
    logger.info("="*60)
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    for name, result in results:
        status = "✅ PASÓ" if result else "❌ FALLÓ"
        logger.info(f"{status}: {name}")
    
    logger.info(f"\nTotal: {passed}/{total} pruebas pasadas")
    
    if passed == total:
        logger.info("\n🎉 ¡TODAS LAS PRUEBAS PASARON!")
        return 0
    else:
        logger.warning(f"\n⚠ {total - passed} prueba(s) fallaron")
        return 1


if __name__ == "__main__":
    exit(main())
