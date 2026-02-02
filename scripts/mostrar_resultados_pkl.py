#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Muestra resultados del PKL"""

import sys
import pickle
from pathlib import Path
from datetime import datetime

if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')

PROJECT_ROOT = Path(__file__).parent.parent
pkl_path = PROJECT_ROOT / "results" / "pkl" / "GX010665_resultados.pkl"

if not pkl_path.exists():
    print(f"❌ Archivo PKL no encontrado: {pkl_path}")
    sys.exit(1)

with open(pkl_path, 'rb') as f:
    d = pickle.load(f)

print("=" * 80)
print("RESULTADOS DEL PROCESAMIENTO")
print("=" * 80)
print(f"📹 Video: {Path(d['video_path']).name}")
print(f"🎬 Total frames: {d['total_frames']:,}")
print(f"⏱️  FPS: {d['fps']:.2f}")
print()
print(f"📊 Total trayectorias: {d['total_trayectorias']}")
print(f"🚗 Total conteo: {d['total_conteo']}")
print()
print("CONTEO POR CLASE:")
for cid, cnt in sorted(d['conteo_por_clase'].items()):
    print(f"  Clase {cid}: {cnt} vehículos")
print()

if 'comparacion_aforo' in d:
    comp = d['comparacion_aforo']
    print("=" * 80)
    print("COMPARACIÓN CON AFORO MANUAL")
    print("=" * 80)
    aforo_manual = comp['aforo_manual']
    print(f"📋 Aforo Manual Total: {aforo_manual.get('total', 'N/A')}")
    if aforo_manual.get('por_clase'):
        print("📋 Aforo Manual por Clase:")
        for cid, cnt in sorted(aforo_manual['por_clase'].items()):
            print(f"  Clase {cid}: {cnt} vehículos")
    print(f"📝 Método: {aforo_manual.get('metodo', 'N/A')}")
    print()
    
    prec = comp['precision']
    print("=" * 80)
    print("PRECISIÓN TOTAL")
    print("=" * 80)
    p_total = prec['total']
    print(f"🤖 IA: {p_total['ia']} vehículos")
    print(f"👤 Manual: {p_total['manual']} vehículos")
    print(f"📊 Diferencia: {p_total['diferencia']} vehículos")
    print(f"✅ Precisión: {p_total['precision_porcentual']:.2f}%")
    print()
    
    print("=" * 80)
    print("PRECISIÓN POR CLASE")
    print("=" * 80)
    for cid in sorted(prec['por_clase'].keys()):
        p = prec['por_clase'][cid]
        print(f"Clase {cid}:")
        print(f"  🤖 IA: {p['ia']} vehículos")
        print(f"  👤 Manual: {p['manual']} vehículos")
        print(f"  📊 Diferencia: {p['diferencia']} vehículos")
        print(f"  ✅ Precisión: {p['precision_porcentual']:.2f}%")
        print()
    
    # Calcular y aplicar Factor K
    sys.path.insert(0, str(PROJECT_ROOT))
    from core.factor_k.factor_k_calibrator import FactorKCalibrator
    
    calibrator = FactorKCalibrator()
    aforo_ia_total = d['total_conteo']
    aforo_manual_total = aforo_manual.get('total')
    
    if aforo_manual_total and aforo_ia_total > 0:
        # Calcular Factor K
        factor_k = calibrator.calcular_factor_k(
            aforo_ia_total,
            aforo_manual_total,
            umbral_minimo=1,
            k_min=0.01,
            k_max=100.0
        )
        
        if factor_k:
            # Aplicar Factor K
            aforo_calibrado = calibrator.aplicar_factor_k(aforo_ia_total, factor_k)
            
            print("=" * 80)
            print("FACTOR K Y CALIBRACIÓN")
            print("=" * 80)
            print(f"🔢 Factor K calculado: {factor_k:.6f}")
            print(f"📊 Aforo IA (crudo): {aforo_ia_total} vehículos")
            print(f"📊 Aforo Calibrado: {aforo_calibrado:.2f} vehículos")
            print(f"📊 Aforo Manual: {aforo_manual_total} vehículos")
            print(f"📊 Diferencia: {abs(aforo_calibrado - aforo_manual_total):.2f} vehículos")
            
            # Calcular Factor K por clase si hay datos
            factor_k_por_clase = {}
            conteo_calibrado_por_clase = {}
            if aforo_manual.get('por_clase'):
                print()
                print("FACTOR K POR CLASE:")
                for cid in sorted(d['conteo_por_clase'].keys()):
                    conteo_ia_clase = d['conteo_por_clase'].get(cid, 0)
                    conteo_manual_clase = aforo_manual['por_clase'].get(cid, 0)
                    if conteo_ia_clase > 0 and conteo_manual_clase > 0:
                        k_clase = calibrator.calcular_factor_k(
                            conteo_ia_clase,
                            conteo_manual_clase,
                            umbral_minimo=1,
                            k_min=0.01,
                            k_max=100.0
                        )
                        if k_clase:
                            factor_k_por_clase[cid] = k_clase
                            conteo_calibrado_por_clase[cid] = calibrator.aplicar_factor_k(conteo_ia_clase, k_clase)
                            print(f"  Clase {cid}: K={k_clase:.6f}, IA={conteo_ia_clase} → Calibrado={conteo_calibrado_por_clase[cid]:.2f}, Manual={conteo_manual_clase}")
            
            # Guardar en PKL
            d['factor_k'] = {
                'total': factor_k,
                'por_clase': factor_k_por_clase,
                'fecha': datetime.now().isoformat()
            }
            d['conteo_calibrado'] = {
                'total': aforo_calibrado,
                'por_clase': conteo_calibrado_por_clase
            }
            
            # Guardar PKL actualizado
            with open(pkl_path, 'wb') as f:
                pickle.dump(d, f)
            
            print()
            print("✅ Factor K calculado y guardado en PKL")
            print(f"✅ Aforo calibrado: {aforo_calibrado:.2f} vehículos (objetivo: {aforo_manual_total})")

print("=" * 80)
print(f"📁 Archivo PKL: {pkl_path}")
print("=" * 80)
