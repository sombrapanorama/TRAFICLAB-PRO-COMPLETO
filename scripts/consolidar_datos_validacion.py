#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Script de Consolidación de Datos de Validación
===============================================

Busca y copia archivos necesarios de proyectos anteriores para validación:
- Matrices de coherencia
- Aforos manuales
- Índice de videos disponibles
"""

import json
import shutil
import sys
from pathlib import Path
from typing import Dict, List
from datetime import datetime

if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')

# Rutas de origen
RUTAS_ORIGEN = {
    'sistema_rilsa': Path(r"D:\SISTEMA_RILSA_FINAL\CEREBRO_ANALITICA\00_BASE_DATOS"),
    'videos_organizados': Path(r"D:\VIDEOS_AFORO_ORGANIZADOS"),
    'aforador': Path(r"C:\AFORADOR"),
    'memorybank': Path(r"D:\memorybank")
}

# Rutas de destino
PROJECT_ROOT = Path(__file__).parent.parent
DATA_VALIDATION = PROJECT_ROOT / "data" / "validation"
DATA_VALIDATION.mkdir(parents=True, exist_ok=True)


def buscar_archivos_json(ruta: Path, patron: str) -> List[Path]:
    """Busca archivos JSON que coincidan con el patrón"""
    archivos = []
    if ruta.exists():
        archivos.extend(ruta.glob(f"*{patron}*.json"))
    return archivos


def copiar_matriz_coherencia():
    """Copia la matriz de coherencia del proyecto anterior"""
    origen = RUTAS_ORIGEN['sistema_rilsa'] / "MATRIZ_COHERENCIA_AFOROS_MANUALES.json"
    destino = DATA_VALIDATION / "matriz_coherencia.json"
    
    if origen.exists():
        shutil.copy2(origen, destino)
        print(f"✅ Matriz de coherencia copiada: {destino}")
        return True
    else:
        print(f"⚠️ No se encontró matriz de coherencia en: {origen}")
        return False


def copiar_tabla_verdad():
    """Copia la tabla de verdad del proyecto anterior"""
    origen = RUTAS_ORIGEN['sistema_rilsa'] / "TABLA_VERDAD_AFOROS_MANUALES_AUDITADOS.json"
    destino = DATA_VALIDATION / "aforos_manuales_referencia.json"
    
    if origen.exists():
        shutil.copy2(origen, destino)
        print(f"✅ Tabla de verdad copiada: {destino}")
        return True
    else:
        print(f"⚠️ No se encontró tabla de verdad en: {origen}")
        return False


def crear_indice_videos():
    """Crea índice de videos disponibles en todas las ubicaciones"""
    videos_encontrados = []
    
    # Buscar en D:\VIDEOS_AFORO_ORGANIZADOS
    ruta_videos = RUTAS_ORIGEN['videos_organizados']
    if ruta_videos.exists():
        extensiones = ['.mp4', '.MP4', '.avi', '.AVI', '.mov', '.MOV']
        for ext in extensiones:
            videos = list(ruta_videos.glob(f"*{ext}"))
            for video in videos:
                videos_encontrados.append({
                    'nombre': video.name,
                    'ruta': str(video),
                    'tamaño_mb': video.stat().st_size / (1024 * 1024),
                    'ubicacion': 'VIDEOS_AFORO_ORGANIZADOS'
                })
    
    # Buscar en C:\AFORADOR
    ruta_aforador = RUTAS_ORIGEN['aforador']
    if ruta_aforador.exists():
        for video_path in ruta_aforador.rglob("*.mp4"):
            if video_path.is_file():
                videos_encontrados.append({
                    'nombre': video_path.name,
                    'ruta': str(video_path),
                    'tamaño_mb': video_path.stat().st_size / (1024 * 1024),
                    'ubicacion': 'AFORADOR'
                })
    
    # Crear índice
    indice = {
        'version': '1.0',
        'fecha_creacion': datetime.now().isoformat(),
        'total_videos': len(videos_encontrados),
        'videos': videos_encontrados
    }
    
    archivo_indice = DATA_VALIDATION / "videos_validacion.json"
    with open(archivo_indice, 'w', encoding='utf-8') as f:
        json.dump(indice, f, indent=2, ensure_ascii=False)
    
    print(f"✅ Índice de videos creado: {archivo_indice}")
    print(f"   Total videos encontrados: {len(videos_encontrados)}")
    
    return indice


def extraer_aforos_manuales_de_matriz():
    """Extrae aforos manuales de la matriz de coherencia"""
    matriz_path = DATA_VALIDATION / "matriz_coherencia.json"
    
    if not matriz_path.exists():
        print("⚠️ No se encontró matriz de coherencia")
        return {}
    
    with open(matriz_path, 'r', encoding='utf-8') as f:
        matriz = json.load(f)
    
    aforos = {}
    matriz_coherencia = matriz.get('matriz_coherencia', {})
    
    for video_name, datos in matriz_coherencia.items():
        aforo = datos.get('volumen_validado_hcm_final', 0)
        if aforo > 0:
            aforos[video_name] = aforo
    
    # Guardar aforos simplificados
    aforos_simples = {
        'version': '1.0',
        'fecha_creacion': datetime.now().isoformat(),
        'aforos_manuales': aforos
    }
    
    archivo_aforos = DATA_VALIDATION / "aforos_manuales_simples.json"
    with open(archivo_aforos, 'w', encoding='utf-8') as f:
        json.dump(aforos_simples, f, indent=2, ensure_ascii=False)
    
    print(f"✅ Aforos manuales extraídos: {len(aforos)} videos")
    return aforos


def main():
    """Función principal"""
    print("=" * 80)
    print("CONSOLIDACIÓN DE DATOS DE VALIDACIÓN")
    print("=" * 80)
    print()
    
    # Copiar matrices
    print("[1] Copiando matrices de coherencia...")
    copiar_matriz_coherencia()
    copiar_tabla_verdad()
    print()
    
    # Extraer aforos manuales
    print("[2] Extrayendo aforos manuales...")
    extraer_aforos_manuales_de_matriz()
    print()
    
    # Crear índice de videos
    print("[3] Creando índice de videos...")
    crear_indice_videos()
    print()
    
    print("=" * 80)
    print("✅ CONSOLIDACIÓN COMPLETADA")
    print("=" * 80)
    print(f"Datos disponibles en: {DATA_VALIDATION}")
    print()
    print("Archivos creados:")
    for archivo in DATA_VALIDATION.glob("*.json"):
        print(f"  - {archivo.name}")


if __name__ == "__main__":
    main()
