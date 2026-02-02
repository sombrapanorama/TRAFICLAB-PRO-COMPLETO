#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Procesar Video y Exportar a PKL con Comparación de Aforo Manual
================================================================

Procesa video sin gates, exporta resultados a PKL con:
- Total de trayectorias
- Total de conteo
- Conteo por clase
- Coordenadas de tracking

Luego compara con aforo manual de Excel y calcula precisión por clase.
"""

import sys
import time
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

from core.object_tracker import ObjectTracker
from utils.config_manager import get_config_manager

# Rutas
VIDEO_DIR = Path(r"D:\TraficLabPro\version 1")
MODEL_DIR = Path(r"D:\TraficLabPro\models")
OUTPUT_DIR = PROJECT_ROOT / "results" / "pkl"


def obtener_video():
    """Obtiene el video del directorio"""
    videos = list(VIDEO_DIR.glob("*.MP4")) + list(VIDEO_DIR.glob("*.mp4"))
    if videos:
        return videos[0]
    return None


def obtener_modelo():
    """Obtiene el modelo más reciente"""
    if not MODEL_DIR.exists():
        logger.error(f"Directorio de modelos no encontrado: {MODEL_DIR}")
        return None
    
    modelos = list(MODEL_DIR.glob("*.pt"))
    if not modelos:
        logger.error(f"No se encontraron modelos en: {MODEL_DIR}")
        return None
    
    # Ordenar por fecha de modificación (más reciente primero)
    modelos.sort(key=lambda x: x.stat().st_mtime, reverse=True)
    logger.info(f"✅ Modelo encontrado: {modelos[0].name}")
    return str(modelos[0])


def leer_aforo_excel_por_clase(excel_path: Path) -> dict:
    """
    Lee el aforo del Excel por clase (autos, buses, etc.)
    
    Returns:
        Dict con estructura: {
            'total': int,
            'por_clase': {class_id: count},
            'metodo': str
        }
    """
    if not PANDAS_AVAILABLE:
        return {'error': 'pandas no está instalado'}
    
    if not excel_path.exists():
        return {'error': f'Excel no encontrado: {excel_path}'}
    
    logger.info(f"Leyendo Excel: {excel_path.name}")
    
    try:
        excel_file = pd.ExcelFile(excel_path)
        logger.info(f"Hojas disponibles: {excel_file.sheet_names}")
        
        aforo_info = {
            'excel_path': str(excel_path),
            'hojas': excel_file.sheet_names,
            'total': None,
            'por_clase': {},
            'metodo': None
        }
        
        # Método 1: Buscar fila "TOTAL" o "TOTALES"
        for sheet_name in excel_file.sheet_names:
            df = pd.read_excel(excel_path, sheet_name=sheet_name)
            
            # Buscar fila con TOTAL
            for idx, row in df.iterrows():
                row_str = ' '.join([str(v) for v in row.values if pd.notna(v)]).upper()
                if 'TOTAL' in row_str:
                    # Intentar extraer números de la fila
                    valores = [v for v in row.values if pd.notna(v) and isinstance(v, (int, float)) and v > 0]
                    if valores:
                        # Si hay múltiples valores, el mayor probablemente es el total
                        aforo_info['total'] = int(max(valores))
                        aforo_info['hoja'] = sheet_name
                        aforo_info['fila'] = idx + 1
                        aforo_info['metodo'] = f"Fila TOTAL en hoja {sheet_name}"
                        logger.info(f"✅ Aforo total encontrado: {aforo_info['total']} vehículos")
                        
                        # Intentar extraer conteo por clase si hay columnas con nombres de clases
                        # Buscar en columnas adyacentes
                        for col_idx, col_name in enumerate(df.columns):
                            if isinstance(col_name, str):
                                col_name_upper = col_name.upper()
                                # Buscar nombres de clases comunes
                                if any(clase in col_name_upper for clase in ['AUTO', 'CAR', 'BUS', 'CAMION', 'MOTO']):
                                    try:
                                        valor = df.iloc[idx, col_idx]
                                        if pd.notna(valor) and isinstance(valor, (int, float)) and valor > 0:
                                            # Mapear nombre a class_id (simplificado)
                                            # 0=moto, 1=auto, 2=bus, 3=camion (ajustar según tu modelo)
                                            if 'AUTO' in col_name_upper or 'CAR' in col_name_upper:
                                                aforo_info['por_clase'][1] = int(valor)
                                            elif 'BUS' in col_name_upper:
                                                aforo_info['por_clase'][2] = int(valor)
                                            elif 'CAMION' in col_name_upper:
                                                aforo_info['por_clase'][3] = int(valor)
                                            elif 'MOTO' in col_name_upper:
                                                aforo_info['por_clase'][0] = int(valor)
                                    except:
                                        pass
                        
                        return aforo_info
        
        # Método 2: Sumar columna numérica
        for sheet_name in excel_file.sheet_names:
            df = pd.read_excel(excel_path, sheet_name=sheet_name)
            for col in df.columns:
                if df[col].dtype in ['int64', 'float64']:
                    suma = df[col].sum()
                    if suma > 0 and suma < 100000:  # Rango razonable
                        aforo_info['total'] = int(suma)
                        aforo_info['hoja'] = sheet_name
                        aforo_info['columna'] = str(col)
                        aforo_info['metodo'] = f"Suma de columna {col} en hoja {sheet_name}"
                        logger.info(f"✅ Aforo total encontrado (suma): {aforo_info['total']} vehículos")
                        return aforo_info
        
        return aforo_info
        
    except Exception as e:
        logger.error(f"Error leyendo Excel: {e}", exc_info=True)
        return {'error': str(e)}


def calcular_precision_por_clase(conteo_ia: dict, aforo_manual: dict) -> dict:
    """
    Calcula precisión por clase comparando IA vs Manual
    
    Args:
        conteo_ia: {class_id: count} - Conteo de la IA
        aforo_manual: {class_id: count} - Aforo manual
        
    Returns:
        Dict con precisión por clase y total
    """
    resultados = {
        'por_clase': {},
        'total': {
            'ia': sum(conteo_ia.values()),
            'manual': aforo_manual.get('total', 0),
            'diferencia': 0,
            'precision_porcentual': 0.0
        }
    }
    
    # Calcular por clase
    todas_las_clases = set(conteo_ia.keys()) | set(aforo_manual.get('por_clase', {}).keys())
    
    for class_id in todas_las_clases:
        ia_count = conteo_ia.get(class_id, 0)
        manual_count = aforo_manual.get('por_clase', {}).get(class_id, 0)
        
        diferencia = abs(ia_count - manual_count)
        
        if manual_count > 0:
            precision = (1 - abs(ia_count - manual_count) / manual_count) * 100
        else:
            precision = 100.0 if ia_count == 0 else 0.0
        
        resultados['por_clase'][class_id] = {
            'ia': ia_count,
            'manual': manual_count,
            'diferencia': diferencia,
            'precision_porcentual': precision
        }
    
    # Calcular total
    total_ia = resultados['total']['ia']
    total_manual = resultados['total']['manual']
    resultados['total']['diferencia'] = abs(total_ia - total_manual)
    
    if total_manual > 0:
        resultados['total']['precision_porcentual'] = (1 - abs(total_ia - total_manual) / total_manual) * 100
    else:
        resultados['total']['precision_porcentual'] = 100.0 if total_ia == 0 else 0.0
    
    return resultados


def main():
    """Función principal"""
    print("=" * 100)
    print("PROCESAMIENTO DE VIDEO Y EXPORTACIÓN A PKL")
    print("=" * 100)
    print()
    
    # Obtener video
    video_path = obtener_video()
    if not video_path:
        print(f"❌ No se encontró video en: {VIDEO_DIR}")
        return 1
    
    print(f"✅ Video encontrado: {video_path.name}")
    
    # Obtener modelo
    modelo_path = obtener_modelo()
    if not modelo_path:
        print(f"❌ No se encontró modelo en: {MODEL_DIR}")
        return 1
    
    print(f"✅ Modelo: {Path(modelo_path).name}")
    print()
    
    # Buscar Excel (opcional)
    excel_path = None
    excel_files = list(VIDEO_DIR.glob("*.xlsx")) + list(VIDEO_DIR.glob("*.XLSX"))
    if excel_files:
        excel_path = excel_files[0]
        print(f"✅ Excel encontrado: {excel_path.name}")
    else:
        print("⚠️  No se encontró Excel en el directorio del video")
        print("   La comparación con aforo manual se omitirá")
    print()
    
    # Procesar video
    print("=" * 100)
    print("PASO 1: PROCESANDO VIDEO (SIN GATES)")
    print("=" * 100)
    print()
    
    inicio = time.time()
    
    try:
        # Crear tracker
        tracker = ObjectTracker(
            model_path=modelo_path,
            tracker_type='bytetrack',
            conf_threshold=0.68,
            persist=True,
            device=0
        )
        
        # Procesar video
        print("Procesando video...")
        resultado = tracker.process_video(
            str(video_path),
            output_dir=None,  # No guardar JSON, solo PKL
            progress_callback=lambda current, total: print(f"  Progreso: {current}/{total} frames ({current/total*100:.1f}%)") if current % 100 == 0 or current == 1 else None
        )
        
        tiempo_procesamiento = time.time() - inicio
        
        print()
        print(f"✅ Procesamiento completado en {tiempo_procesamiento:.2f} segundos")
        print(f"   - Total frames: {resultado['total_frames']}")
        print(f"   - Total tracks: {resultado['total_tracks']}")
        print()
        
        # Exportar a PKL
        print("=" * 100)
        print("PASO 2: EXPORTANDO A PKL")
        print("=" * 100)
        print()
        
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        pkl_path = OUTPUT_DIR / f"{video_path.stem}_resultados.pkl"
        
        # Obtener FPS
        import cv2
        cap = cv2.VideoCapture(str(video_path))
        fps = cap.get(cv2.CAP_PROP_FPS) if cap.isOpened() else 30.0
        cap.release()
        
        pkl_file = tracker.exportar_resultados_pkl(
            str(video_path),
            str(pkl_path),
            fps=fps
        )
        
        print(f"✅ Resultados exportados a: {pkl_file}")
        print()
        
        # Cargar PKL para mostrar resumen
        import pickle
        with open(pkl_file, 'rb') as f:
            datos_pkl = pickle.load(f)
        
        print("📊 RESUMEN DE RESULTADOS:")
        print(f"   - Total trayectorias: {datos_pkl['total_trayectorias']}")
        print(f"   - Total conteo: {datos_pkl['total_conteo']}")
        print(f"   - Conteo por clase:")
        for class_id, count in sorted(datos_pkl['conteo_por_clase'].items()):
            print(f"     * Clase {class_id}: {count} vehículos")
        print()
        
        # Comparar con aforo manual si hay Excel
        if excel_path:
            print("=" * 100)
            print("PASO 3: COMPARACIÓN CON AFORO MANUAL")
            print("=" * 100)
            print()
            
            aforo_manual = leer_aforo_excel_por_clase(excel_path)
            
            if 'error' in aforo_manual:
                print(f"⚠️  Error leyendo Excel: {aforo_manual['error']}")
            elif aforo_manual.get('total') is None:
                print("⚠️  No se pudo extraer aforo del Excel automáticamente")
            else:
                print(f"📊 Aforo Manual del Excel:")
                print(f"   - Total: {aforo_manual['total']} vehículos")
                if aforo_manual.get('por_clase'):
                    print(f"   - Por clase:")
                    for class_id, count in sorted(aforo_manual['por_clase'].items()):
                        print(f"     * Clase {class_id}: {count} vehículos")
                print(f"   - Método: {aforo_manual.get('metodo', 'Desconocido')}")
                print()
                
                # Calcular precisión
                precision = calcular_precision_por_clase(
                    datos_pkl['conteo_por_clase'],
                    aforo_manual
                )
                
                print("📈 PRECISIÓN POR CLASE:")
                print()
                for class_id in sorted(set(datos_pkl['conteo_por_clase'].keys()) | set(aforo_manual.get('por_clase', {}).keys())):
                    if class_id in precision['por_clase']:
                        p = precision['por_clase'][class_id]
                        print(f"   Clase {class_id}:")
                        print(f"     - IA: {p['ia']} vehículos")
                        print(f"     - Manual: {p['manual']} vehículos")
                        print(f"     - Diferencia: {p['diferencia']} vehículos")
                        print(f"     - Precisión: {p['precision_porcentual']:.2f}%")
                        print()
                
                print("📊 PRECISIÓN TOTAL:")
                p_total = precision['total']
                print(f"   - IA: {p_total['ia']} vehículos")
                print(f"   - Manual: {p_total['manual']} vehículos")
                print(f"   - Diferencia: {p_total['diferencia']} vehículos")
                print(f"   - Precisión: {p_total['precision_porcentual']:.2f}%")
                print()
                
                # Guardar comparación en PKL
                datos_pkl['comparacion_aforo'] = {
                    'aforo_manual': aforo_manual,
                    'precision': precision,
                    'excel_path': str(excel_path)
                }
                
                with open(pkl_file, 'wb') as f:
                    pickle.dump(datos_pkl, f)
                
                print(f"✅ Comparación guardada en PKL")
        
        print()
        print("=" * 100)
        print("✅ PROCESO COMPLETADO")
        print("=" * 100)
        print(f"📁 Archivo PKL: {pkl_file}")
        print()
        
        return 0
        
    except Exception as e:
        logger.error(f"Error procesando video: {e}", exc_info=True)
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
