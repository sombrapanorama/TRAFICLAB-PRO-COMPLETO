"""
Script para descargar imágenes y GIFs de movimiento de Roboflow
para usar en la presentación
"""

import requests
import os
from pathlib import Path
from urllib.parse import urlparse
import time

# URLs de recursos de Roboflow (ejemplos - ajustar según necesidad)
ROBOFLOW_RESOURCES = {
    'detection_demo': 'https://media.roboflow.com/inference/soccer.mp4',  # Ejemplo de video
    'tracking_demo': 'https://storage.googleapis.com/roboflow-platform-assets/detection/tracking.gif',
    'counting_demo': 'https://storage.googleapis.com/roboflow-platform-assets/detection/counting.gif',
    'analysis_demo': 'https://storage.googleapis.com/roboflow-platform-assets/detection/analysis.gif',
}

# URLs alternativas de recursos visuales de Roboflow
ROBOFLOW_IMAGES = [
    'https://roboflow.com/images/hero-detection.png',
    'https://roboflow.com/images/hero-tracking.png',
    'https://roboflow.com/images/hero-counting.png',
    'https://roboflow.com/images/hero-analysis.png',
]

def descargar_archivo(url: str, destino: str) -> bool:
    """Descarga un archivo desde una URL"""
    try:
        print(f"📥 Descargando: {url}")
        response = requests.get(url, stream=True, timeout=30)
        response.raise_for_status()
        
        os.makedirs(os.path.dirname(destino), exist_ok=True)
        
        with open(destino, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
        
        print(f"✅ Descargado: {destino}")
        return True
    except requests.exceptions.RequestException as e:
        print(f"❌ Error al descargar {url}: {e}")
        return False
    except Exception as e:
        print(f"❌ Error inesperado: {e}")
        return False

def descargar_recursos_roboflow():
    """Descarga recursos visuales de Roboflow"""
    
    # Crear directorio para recursos
    base_dir = Path(__file__).parent.parent
    recursos_dir = base_dir / 'presentacion_recursos'
    recursos_dir.mkdir(exist_ok=True)
    
    print("🚀 Iniciando descarga de recursos de Roboflow...")
    print(f"📁 Directorio destino: {recursos_dir}\n")
    
    descargados = 0
    fallidos = 0
    
    # Descargar GIFs y videos
    for nombre, url in ROBOFLOW_RESOURCES.items():
        extension = '.gif' if 'gif' in url.lower() else '.mp4'
        destino = recursos_dir / f"{nombre}{extension}"
        
        if descargar_archivo(url, str(destino)):
            descargados += 1
        else:
            fallidos += 1
        
        time.sleep(1)  # Pausa entre descargas
    
    # Descargar imágenes
    for i, url in enumerate(ROBOFLOW_IMAGES):
        extension = '.png'
        destino = recursos_dir / f"roboflow_image_{i+1}{extension}"
        
        if descargar_archivo(url, str(destino)):
            descargados += 1
        else:
            fallidos += 1
        
        time.sleep(1)
    
    print(f"\n📊 Resumen:")
    print(f"   ✅ Descargados: {descargados}")
    print(f"   ❌ Fallidos: {fallidos}")
    print(f"\n💡 Nota: Algunos recursos pueden no estar disponibles.")
    print(f"   Puede descargar manualmente desde: https://roboflow.com/")
    
    return recursos_dir

def crear_guia_descarga_manual():
    """Crea una guía para descargar recursos manualmente"""
    
    guia = """
# Guía para Descargar Recursos Visuales de Roboflow

## Recursos Recomendados para la Presentación

### 1. GIFs de Demostración
Visite https://roboflow.com/ y busque:
- GIFs de detección de objetos
- GIFs de tracking de vehículos
- GIFs de conteo automático
- GIFs de análisis de tráfico

### 2. Imágenes de Características
- Screenshots de la interfaz de Roboflow
- Ejemplos de detección en tiempo real
- Visualizaciones de tracking
- Gráficos de análisis

### 3. Videos de Demostración
- Videos cortos mostrando detección
- Ejemplos de análisis de tráfico
- Demostraciones de tracking

## Cómo Descargar

1. Visite https://roboflow.com/
2. Navegue a las secciones de:
   - Detection
   - Tracking
   - Counting
   - Analysis
3. Use herramientas de captura de pantalla o descarga directa
4. Guarde los recursos en: `presentacion_recursos/`

## Recursos Alternativos

Si no puede descargar de Roboflow, puede usar:
- Screenshots de su propia aplicación TrafficLab Pro
- Capturas de videos de análisis de tráfico
- Gráficos generados por el sistema
- Diagramas de flujo del proceso

## Insertar en Presentación

Una vez descargados, use el script `insertar_imagenes_presentacion.py`
para agregar automáticamente las imágenes a la presentación.
"""
    
    base_dir = Path(__file__).parent.parent
    guia_path = base_dir / 'GUIA_DESCARGA_ROBOFLOW.md'
    
    with open(guia_path, 'w', encoding='utf-8') as f:
        f.write(guia)
    
    print(f"✅ Guía creada: {guia_path}")
    return guia_path

if __name__ == "__main__":
    try:
        import requests
        recursos_dir = descargar_recursos_roboflow()
        guia = crear_guia_descarga_manual()
        print(f"\n✅ Proceso completado!")
        print(f"   Recursos en: {recursos_dir}")
        print(f"   Guía en: {guia}")
    except ImportError:
        print("❌ Error: requests no está instalado.")
        print("   Instale con: pip install requests")
        print("\n📝 Creando guía de descarga manual...")
        crear_guia_descarga_manual()
    except Exception as e:
        print(f"❌ Error: {e}")
        crear_guia_descarga_manual()
