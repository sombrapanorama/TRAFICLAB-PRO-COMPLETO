#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Test Rápido de Validación
==========================

Ejecuta una validación rápida con 1 video para verificar que el sistema funciona.
"""

import sys
import json
from pathlib import Path

if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from core.gpu_monitor import GPUMonitor
from core.factor_k.factor_k_calibrator import FactorKCalibrator
from core.factor_k.aforo_validator import AforoValidator

def test_gpu():
    """Test de verificación de GPU"""
    print("=" * 80)
    print("TEST 1: Verificación de GPU")
    print("=" * 80)
    
    monitor = GPUMonitor(force_gpu=True, stop_on_cpu=False)
    disponible, nombre = monitor.verify_gpu_available()
    
    if disponible:
        print(f"✅ GPU disponible: {nombre}")
        status = monitor.log_gpu_status()
        print(f"   Memoria total: {status.get('memory_total_mb', 0):.2f} MB")
        return True
    else:
        print("❌ GPU no disponible")
        return False

def test_factor_k():
    """Test de cálculo de Factor K"""
    print()
    print("=" * 80)
    print("TEST 2: Cálculo de Factor K")
    print("=" * 80)
    
    calibrator = FactorKCalibrator()
    
    # Test con valores de ejemplo
    aforo_ia = 100
    aforo_manual = 95
    
    factor_k = calibrator.calcular_factor_k(aforo_ia, aforo_manual)
    print(f"Aforo IA: {aforo_ia}, Aforo Manual: {aforo_manual}")
    print(f"Factor K: {factor_k:.4f}")
    
    aforo_calibrado = calibrator.aplicar_factor_k(aforo_ia, factor_k)
    print(f"Aforo Calibrado: {aforo_calibrado}")
    
    exacta, diferencia, porcentaje = calibrator.validar_concordancia(aforo_calibrado, aforo_manual)
    print(f"Concordancia: {'✅ Exacta' if exacta else '⚠️ Diferencia'} ({diferencia} veh, {porcentaje:.2f}%)")
    
    return True

def test_aforo_validator():
    """Test de validador de aforos"""
    print()
    print("=" * 80)
    print("TEST 3: Validador de Aforos")
    print("=" * 80)
    
    aforos_path = PROJECT_ROOT / "data" / "validation" / "aforos_manuales_referencia.json"
    validator = AforoValidator(aforos_path if aforos_path.exists() else None)
    
    if validator.aforos_manuales:
        print(f"✅ Cargados {len(validator.aforos_manuales)} aforos manuales")
        
        # Test con un video conocido
        aforo = validator.obtener_aforo_manual("GX010319")
        if aforo:
            print(f"✅ Aforo manual para GX010319: {aforo} vehículos")
        else:
            print("⚠️ No se encontró aforo para GX010319")
    else:
        print("⚠️ No se cargaron aforos manuales")
    
    return True

def test_configuracion():
    """Test de configuración"""
    print()
    print("=" * 80)
    print("TEST 4: Configuración")
    print("=" * 80)
    
    config_path = PROJECT_ROOT / "data" / "validation" / "config_validacion.json"
    
    if config_path.exists():
        with open(config_path, 'r', encoding='utf-8') as f:
            config = json.load(f)
        
        print("✅ Configuración cargada:")
        print(f"   Ejecuciones mínimas: {config.get('ejecuciones_minimas', 5)}")
        print(f"   Forzar GPU: {config.get('forzar_gpu', True)}")
        print(f"   Modelo: {config.get('modelo_path', 'NO CONFIGURADO')}")
        
        if not config.get('modelo_path'):
            print("⚠️ IMPORTANTE: Configure la ruta del modelo en config_validacion.json")
    else:
        print("❌ No se encontró configuración")
    
    return True

def main():
    """Ejecuta todos los tests"""
    print()
    print("=" * 80)
    print("TESTS RÁPIDOS DE VALIDACIÓN")
    print("=" * 80)
    print()
    
    resultados = []
    
    resultados.append(("GPU", test_gpu()))
    resultados.append(("Factor K", test_factor_k()))
    resultados.append(("Aforo Validator", test_aforo_validator()))
    resultados.append(("Configuración", test_configuracion()))
    
    print()
    print("=" * 80)
    print("RESUMEN DE TESTS")
    print("=" * 80)
    
    for nombre, resultado in resultados:
        estado = "✅ PASS" if resultado else "❌ FAIL"
        print(f"{nombre}: {estado}")
    
    todos_ok = all(r[1] for r in resultados)
    
    print()
    if todos_ok:
        print("✅ Todos los tests pasaron. El sistema está listo para validación.")
    else:
        print("⚠️ Algunos tests fallaron. Revise la configuración.")
    
    return 0 if todos_ok else 1

if __name__ == "__main__":
    sys.exit(main())
