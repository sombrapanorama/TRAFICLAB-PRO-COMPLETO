#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Procesar Video GX010665 y Comparar con Excel
============================================

Procesa el video GX010665.MP4, extrae el aforo del Excel,
y compara resultados para calcular Factor K.
"""

import sys
import json
from pathlib import Path
from datetime import datetime
import logging

if sys.platform == 'win32':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except:
        pass

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Configurar logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

try:
    import pandas as pd
    PANDAS_AVAILABLE = True
except ImportError:
    PANDAS_AVAILABLE = False
    logger.error("pandas no está instalado. Instalar con: pip install pandas openpyxl")

from core.model_validator import ModelValidator
from core.factor_k.factor_k_calibrator import FactorKCalibrator
from utils.config_manager import get_config_manager

# Rutas
VIDEO_PATH = Path(r"D:\TraficLabPro\version 1\GX010665.MP4")
EXCEL_PATH = Path(r"D:\TraficLabPro\version 1\YAHUARA MAÑANA TIPICO CL 5A GX010665.xlsx")


def leer_aforo_excel(excel_path: Path) -> dict:
    """
    Lee el aforo del Excel usando múltiples métodos
    
    Returns:
        Dict con información del aforo
    """
    if not PANDAS_AVAILABLE:
        return {'error': 'pandas no está instalado'}
    
    print(f"Leyendo Excel: {excel_path.name}")
    
    try:
        excel_file = pd.ExcelFile(excel_path)
        print(f"Hojas disponibles: {excel_file.sheet_names}")
        
        aforo_info = {
            'excel_path': str(excel_path),
            'hojas': excel_file.sheet_names,
            'aforo_total': None,
            'metodo': None
        }
        
        # Método 1: Buscar fila "TOTAL" o "TOTALES"
        for sheet_name in excel_file.sheet_names:
            df = pd.read_excel(excel_path, sheet_name=sheet_name)
            
            for idx, row in df.iterrows():
                row_str = ' '.join([str(v) for v in row.values if pd.notna(v)]).upper()
                if 'TOTAL' in row_str:
                    # Intentar extraer números
                    for val in row.values:
                        if pd.notna(val) and isinstance(val, (int, float)) and val > 0:
                            aforo_info['aforo_total'] = int(val)
                            aforo_info['hoja'] = sheet_name
                            aforo_info['fila'] = idx + 1
                            aforo_info['metodo'] = f"Fila TOTAL en hoja {sheet_name}"
                            print(f"✅ Aforo encontrado: {val} vehículos (hoja: {sheet_name}, fila: {idx+1})")
                            return aforo_info
        
        # Método 2: Celda F17:O15 (método matriz coherencia - fila 17, columna 15)
        for sheet_name in excel_file.sheet_names[:3]:  # Primeras 3 hojas
            try:
                df = pd.read_excel(excel_path, sheet_name=sheet_name, header=None)
                # Fila 17 (índice 16), Columna 15 (índice 14)
                if len(df) > 16 and len(df.columns) > 14:
                    valor = df.iloc[16, 14]
                    if pd.notna(valor) and isinstance(valor, (int, float)) and valor > 0:
                        aforo_info['aforo_total'] = int(valor)
                        aforo_info['hoja'] = sheet_name
                        aforo_info['metodo'] = f"Celda F17:O15 (método matriz coherencia)"
                        print(f"✅ Aforo encontrado (celda específica): {valor} vehículos")
                        return aforo_info
            except Exception as e:
                logger.debug(f"Error en hoja {sheet_name}: {e}")
                continue
        
        # Método 3: Sumar columna numérica
        for sheet_name in excel_file.sheet_names:
            df = pd.read_excel(excel_path, sheet_name=sheet_name)
            for col in df.columns:
                if df[col].dtype in ['int64', 'float64']:
                    suma = df[col].sum()
                    if suma > 0 and suma < 100000:  # Rango razonable
                        aforo_info['aforo_total'] = int(suma)
                        aforo_info['hoja'] = sheet_name
                        aforo_info['columna'] = str(col)
                        aforo_info['metodo'] = f"Suma de columna {col} en hoja {sheet_name}"
                        print(f"✅ Aforo encontrado (suma): {suma} vehículos")
                        return aforo_info
        
        return aforo_info
        
    except Exception as e:
        logger.error(f"Error leyendo Excel: {e}", exc_info=True)
        return {'error': str(e)}


def obtener_modelo_default() -> str:
    """Obtiene la ruta del modelo por defecto"""
    carpetas_modelos = [
        PROJECT_ROOT / "Modelos",
        PROJECT_ROOT / "models",
        Path(r"D:\TraficLabPro\models")
    ]
    
    for carpeta in carpetas_modelos:
        if carpeta.exists():
            modelos = list(carpeta.glob("*.pt"))
            if modelos:
                # Ordenar por fecha de modificación (más reciente primero)
                modelos.sort(key=lambda x: x.stat().st_mtime, reverse=True)
                logger.info(f"Modelo encontrado: {modelos[0]}")
                return str(modelos[0])
    
    return ""


def main():
    """Función principal"""
    print("=" * 100)
    print("PROCESAMIENTO Y COMPARACIÓN - GX010665")
    print("=" * 100)
    print()
    
    # Verificar archivos
    if not VIDEO_PATH.exists():
        print(f"❌ Video no encontrado: {VIDEO_PATH}")
        return 1
    
    if not EXCEL_PATH.exists():
        print(f"❌ Excel no encontrado: {EXCEL_PATH}")
        return 1
    
    print(f"✅ Video encontrado: {VIDEO_PATH.name}")
    print(f"✅ Excel encontrado: {EXCEL_PATH.name}")
    print()
    
    # Leer aforo del Excel
    print("=" * 100)
    print("PASO 1: LEYENDO AFORO DEL EXCEL")
    print("=" * 100)
    aforo_excel = leer_aforo_excel(EXCEL_PATH)
    
    if aforo_excel.get('error'):
        print(f"❌ No se pudo leer el Excel: {aforo_excel['error']}")
        return 1
    
    if aforo_excel.get('aforo_total') is None:
        print("⚠️ No se pudo extraer el aforo del Excel automáticamente")
        print("Por favor, ingrese el aforo manualmente:")
        try:
            aforo_manual = int(input("Aforo manual (vehículos): "))
            aforo_excel['aforo_total'] = aforo_manual
            aforo_excel['metodo'] = 'Ingreso manual'
        except (ValueError, KeyboardInterrupt):
            print("❌ Aforo inválido o cancelado")
            return 1
    
    aforo_manual = aforo_excel['aforo_total']
    print(f"\n📊 Aforo Manual del Excel: {aforo_manual:,} vehículos")
    print(f"   Método: {aforo_excel.get('metodo', 'Desconocido')}")
    print()
    
    # Obtener modelo
    print("=" * 100)
    print("PASO 2: CONFIGURANDO MODELO")
    print("=" * 100)
    
    try:
        CONFIG = get_config_manager()
        modelo_path = CONFIG.get("model_management.default_model", "")
    except:
        modelo_path = ""
    
    if not modelo_path or not Path(modelo_path).exists():
        modelo_path = obtener_modelo_default()
    
    if not modelo_path or not Path(modelo_path).exists():
        print("❌ No se encontró modelo. Por favor configure en trafficlab_config.json")
        print("   O coloque un modelo .pt en: Modelos/, models/, o runs/detect/")
        return 1
    
    print(f"✅ Modelo: {Path(modelo_path).name}")
    print(f"   Ruta completa: {modelo_path}")
    print()
    
    # Procesar video (5 ejecuciones)
    print("=" * 100)
    print("PASO 3: PROCESANDO VIDEO (5 EJECUCIONES)")
    print("=" * 100)
    print("⚠️  Esto puede tardar varios minutos...")
    print()
    
    try:
        model_validator = ModelValidator(ejecuciones_minimas=5, forzar_gpu=True)
        
        resultado = model_validator.validar_video(
            str(VIDEO_PATH),
            modelo_path,
            lines_config=None,  # Sin gates configurados
            confidence_threshold=0.68
        )
    except Exception as e:
        print(f"❌ Error procesando video: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    # Obtener aforo promedio
    estadisticas = resultado.get('estadisticas', {})
    aforo_promedio = estadisticas.get('aforo_promedio', 0)
    aforo_std = estadisticas.get('aforo_std', 0)
    
    if aforo_promedio is None:
        print("❌ No se obtuvieron resultados válidos del procesamiento")
        return 1
    
    print()
    print("=" * 100)
    print("RESULTADOS DEL PROCESAMIENTO")
    print("=" * 100)
    print(f"Aforo IA Promedio: {aforo_promedio:.0f} vehículos")
    print(f"Desviación Estándar: {aforo_std:.2f} vehículos")
    print(f"Coeficiente de Variación: {estadisticas.get('coeficiente_variacion', 0):.2f}%")
    print(f"Ejecuciones exitosas: {estadisticas.get('ejecuciones_exitosas', 0)}/{estadisticas.get('total_ejecuciones', 0)}")
    print()
    
    # Calcular Factor K
    print("=" * 100)
    print("PASO 4: CÁLCULO DE FACTOR K")
    print("=" * 100)
    print()
    
    factor_k_calibrator = FactorKCalibrator()
    
    factor_k = factor_k_calibrator.calcular_factor_k(
        int(aforo_promedio),
        aforo_manual
    )
    
    if factor_k:
        aforo_calibrado = factor_k_calibrator.aplicar_factor_k(
            int(aforo_promedio),
            factor_k
        )
        
        exacta, diferencia, porcentaje = factor_k_calibrator.validar_concordancia(
            aforo_calibrado,
            aforo_manual
        )
        
        print(f"Aforo IA Crudo: {int(aforo_promedio):,} vehículos")
        print(f"Aforo Manual Real: {aforo_manual:,} vehículos")
        print(f"Factor K: {factor_k:.4f}")
        print(f"Aforo Calibrado: {aforo_calibrado:,} vehículos")
        print()
        
        if exacta:
            print("✅ CONCORDANCIA EXACTA")
        elif porcentaje <= 1.0:
            print(f"✅ CONCORDANCIA DENTRO DE TOLERANCIA ({porcentaje:.2f}%)")
        else:
            print(f"⚠️ DIFERENCIA: {diferencia} vehículos ({porcentaje:.2f}%)")
        
        print()
        
        # Resumen de GPU
        gpu_summary = resultado.get('gpu_summary', {})
        if gpu_summary.get('gpu_used'):
            print(f"✅ GPU usada correctamente: {gpu_summary.get('gpu_name', 'N/A')}")
            print(f"   Utilización promedio: {gpu_summary.get('avg_gpu_utilization', 0):.1f}%")
            print(f"   Memoria promedio: {gpu_summary.get('avg_gpu_memory_used', 0):.1f} MB")
        else:
            print("❌ ERROR: GPU no fue usada")
        
        # Guardar resultado
        resultado_completo = {
            'video': VIDEO_PATH.name,
            'video_path': str(VIDEO_PATH),
            'excel_path': str(EXCEL_PATH),
            'aforo_excel': aforo_excel,
            'aforo_manual': aforo_manual,
            'aforo_ia_promedio': float(aforo_promedio),
            'aforo_ia_std': float(aforo_std),
            'factor_k': float(factor_k),
            'aforo_calibrado': aforo_calibrado,
            'concordancia_exacta': exacta,
            'diferencia': diferencia,
            'porcentaje_diferencia': float(porcentaje),
            'gpu_used': gpu_summary.get('gpu_used', False),
            'gpu_name': gpu_summary.get('gpu_name', 'N/A'),
            'timestamp': datetime.now().isoformat(),
            'estadisticas': estadisticas,
            'resultados_ejecuciones': resultado.get('ejecuciones', [])
        }
        
        output_file = PROJECT_ROOT / "results" / "validation" / f"gx010665_comparacion_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(resultado_completo, f, indent=2, ensure_ascii=False)
        
        print()
        print(f"📄 Resultado guardado en: {output_file}")
        
    else:
        print("❌ No se pudo calcular Factor K")
        return 1
    
    print()
    print("=" * 100)
    print("✅ PROCESAMIENTO COMPLETADO")
    print("=" * 100)
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
