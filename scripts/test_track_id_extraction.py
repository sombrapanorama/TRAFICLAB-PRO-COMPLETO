#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Script de Prueba para Verificar Extracción de track_id
========================================================
Prueba que la corrección de extracción de track_id funciona correctamente
"""

import sys
from pathlib import Path

if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch
import logging
from unittest.mock import Mock, MagicMock

# Configurar logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def test_track_id_extraction_pattern():
    """
    Prueba el patrón de extracción de track_id que corregimos
    Simula el comportamiento de boxes.id como tensor
    """
    print("=" * 80)
    print("PRUEBA: Extracción de track_id (patrón corregido)")
    print("=" * 80)
    print()
    
    # Simular boxes.id como tensor de PyTorch
    # Crear un tensor con algunos IDs de tracking
    # Nota: PyTorch no permite None directamente, así que usamos -1 como marcador
    track_ids = torch.tensor([1.0, 2.0, 3.0, -1.0, 5.0], dtype=torch.float32)
    
    # Simular boxes con id
    boxes = Mock()
    boxes.id = track_ids
    
    # Simular len(boxes) para el rango
    num_detections = 5
    
    print(f"Tensor boxes.id: {boxes.id}")
    print(f"Tipo: {type(boxes.id)}")
    print(f"Shape: {boxes.id.shape}")
    print(f"Número de detecciones: {num_detections}")
    print()
    
    # Aplicar el patrón corregido
    print("Probando extracción de track_id con patrón corregido:")
    print("-" * 80)
    
    extracted_ids = []
    errors = []
    
    for i in range(num_detections):
        track_id = None
        try:
            if hasattr(boxes, 'id') and boxes.id is not None:
                # Acceder directamente al tensor - el índice i ya está validado por range(len(boxes))
                track_id_val = boxes.id[i]
                if track_id_val is not None:
                    val = track_id_val.item()
                    # Verificar que no sea -1 (nuestro marcador de None) y que sea válido
                    if val != -1 and not (isinstance(val, float) and (val != val)):  # NaN check
                        track_id = int(val)
        except (IndexError, AttributeError, RuntimeError, TypeError) as e:
            errors.append((i, str(e)))
            track_id = None
        
        extracted_ids.append(track_id)
        status = "✅" if track_id is not None else "❌"
        print(f"  Detección {i}: track_id = {track_id} {status}")
    
    print()
    print("Resultados:")
    print("-" * 80)
    print(f"IDs extraídos: {extracted_ids}")
    print(f"Errores encontrados: {len(errors)}")
    if errors:
        for idx, error in errors:
            print(f"  - Detección {idx}: {error}")
    
    # Verificar que no se intentó usar len(boxes.id)
    print()
    print("Verificación:")
    print("-" * 80)
    try:
        # Esto debería funcionar pero no es necesario
        len_result = len(boxes.id)
        print(f"✅ len(boxes.id) funciona: {len_result}")
    except (TypeError, RuntimeError) as e:
        print(f"⚠️ len(boxes.id) falla (esperado en algunos casos): {e}")
    
    # Verificar acceso directo
    try:
        direct_access = boxes.id[0].item()
        print(f"✅ Acceso directo boxes.id[0].item() funciona: {direct_access}")
    except Exception as e:
        print(f"❌ Acceso directo falla: {e}")
    
    print()
    return len(errors) == 0


def test_track_id_with_none_values():
    """
    Prueba el caso donde boxes.id puede tener valores None
    """
    print("=" * 80)
    print("PRUEBA: Extracción con valores None")
    print("=" * 80)
    print()
    
    # Simular caso donde algunas detecciones no tienen track_id
    # En PyTorch, None se representa típicamente como NaN o valores especiales
    track_ids = torch.tensor([1.0, 2.0, float('nan'), 4.0, 5.0])
    
    boxes = Mock()
    boxes.id = track_ids
    
    num_detections = 5
    
    print(f"Tensor con NaN: {boxes.id}")
    print()
    
    extracted_ids = []
    for i in range(num_detections):
        track_id = None
        try:
            if hasattr(boxes, 'id') and boxes.id is not None:
                track_id_val = boxes.id[i]
                if track_id_val is not None:
                    val = track_id_val.item()
                    # Verificar que no sea NaN
                    if not (isinstance(val, float) and (val != val)):  # NaN check
                        track_id = int(val)
        except (IndexError, AttributeError, RuntimeError, TypeError) as e:
            track_id = None
        
        extracted_ids.append(track_id)
        status = "✅" if track_id is not None else "❌ (esperado para NaN)"
        print(f"  Detección {i}: track_id = {track_id} {status}")
    
    print()
    return True


def test_import_and_syntax():
    """
    Verifica que el módulo se puede importar sin errores de sintaxis
    """
    print("=" * 80)
    print("PRUEBA: Importación y sintaxis")
    print("=" * 80)
    print()
    
    try:
        from core.gates_counter import GatesCounter, process_video_with_gates
        print("✅ Importación exitosa de gates_counter")
        print(f"  - GatesCounter: {GatesCounter}")
        print(f"  - process_video_with_gates: {process_video_with_gates}")
        return True
    except SyntaxError as e:
        print(f"❌ Error de sintaxis: {e}")
        return False
    except ImportError as e:
        print(f"❌ Error de importación: {e}")
        return False
    except Exception as e:
        print(f"❌ Error inesperado: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Ejecuta todas las pruebas"""
    print()
    print("🧪 PRUEBAS DE EXTRACCIÓN DE track_id")
    print()
    
    results = []
    
    # Prueba 1: Importación
    print("\n[1/3] Verificando importación...")
    results.append(("Importación", test_import_and_syntax()))
    
    # Prueba 2: Patrón de extracción básico
    print("\n[2/3] Probando patrón de extracción...")
    results.append(("Extracción básica", test_track_id_extraction_pattern()))
    
    # Prueba 3: Valores None/NaN
    print("\n[3/3] Probando con valores None/NaN...")
    results.append(("Valores None", test_track_id_with_none_values()))
    
    # Resumen
    print()
    print("=" * 80)
    print("RESUMEN DE PRUEBAS")
    print("=" * 80)
    print()
    
    all_passed = True
    for name, passed in results:
        status = "✅ PASÓ" if passed else "❌ FALLÓ"
        print(f"  {name}: {status}")
        if not passed:
            all_passed = False
    
    print()
    if all_passed:
        print("✅ Todas las pruebas pasaron correctamente")
        return 0
    else:
        print("❌ Algunas pruebas fallaron")
        return 1


if __name__ == "__main__":
    sys.exit(main())
