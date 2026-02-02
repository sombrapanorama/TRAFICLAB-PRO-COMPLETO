"""
Script maestro para crear la presentación completa de TrafficLab Pro
Ejecuta todos los pasos necesarios para generar la presentación de ventas
"""

import sys
from pathlib import Path
import os

def verificar_dependencias():
    """Verifica que las dependencias necesarias estén instaladas"""
    dependencias = {
        'pptx': 'python-pptx',
        'requests': 'requests'
    }
    
    faltantes = []
    for modulo, paquete in dependencias.items():
        try:
            __import__(modulo)
        except ImportError:
            faltantes.append(paquete)
    
    if faltantes:
        print("❌ Faltan las siguientes dependencias:")
        for paquete in faltantes:
            print(f"   - {paquete}")
        print("\n💡 Instale con:")
        print(f"   pip install {' '.join(faltantes)}")
        return False
    
    return True

def main():
    """Función principal"""
    # Configurar codificación UTF-8 para Windows
    import io
    import sys
    if sys.platform == 'win32':
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')
    
    print("=" * 70)
    print("GENERADOR DE PRESENTACION TRAFFICLAB PRO")
    print("=" * 70)
    print()
    
    # Verificar dependencias
    print("Verificando dependencias...")
    if not verificar_dependencias():
        sys.exit(1)
    print("Todas las dependencias estan instaladas\n")
    
    # Paso 1: Generar presentación base
    print("Paso 1: Generando presentacion base...")
    try:
        from generar_presentacion import crear_presentacion
        presentacion_path = crear_presentacion()
        print(f"Presentacion base creada: {presentacion_path}\n")
    except Exception as e:
        print(f"Error al generar presentacion: {e}\n")
        sys.exit(1)
    
    # Paso 2: Intentar descargar recursos de Roboflow
    print("Paso 2: Descargando recursos de Roboflow...")
    try:
        from descargar_recursos_roboflow import descargar_recursos_roboflow, crear_guia_descarga_manual
        recursos_dir = descargar_recursos_roboflow()
        print(f"Recursos descargados en: {recursos_dir}\n")
        
        # Paso 3: Insertar imágenes en la presentación
        print("Paso 3: Insertando imagenes en la presentacion...")
        try:
            from insertar_imagenes_presentacion import insertar_imagenes_en_presentacion
            if insertar_imagenes_en_presentacion(presentacion_path):
                print("Imagenes insertadas correctamente\n")
        except Exception as e:
            print(f"Advertencia: No se pudieron insertar imagenes: {e}")
            print("   Puede insertarlas manualmente mas tarde\n")
    except Exception as e:
        print(f"Advertencia: No se pudieron descargar recursos automaticamente: {e}")
        print("   Se creara una guia para descarga manual...\n")
        try:
            from descargar_recursos_roboflow import crear_guia_descarga_manual
            guia = crear_guia_descarga_manual()
            print(f"Guia creada: {guia}\n")
        except:
            pass
    
    # Resumen final
    print("=" * 70)
    print("PROCESO COMPLETADO")
    print("=" * 70)
    print(f"\nPresentacion: {presentacion_path}")
    print("\nProximos pasos:")
    print("   1. Revise la presentacion generada")
    print("   2. Descargue imagenes/GIFs de Roboflow manualmente si es necesario")
    print("   3. Use insertar_imagenes_presentacion.py para agregar imagenes")
    print("   4. Personalice el contenido segun sus necesidades")
    print("\nLos colores usados son coherentes con empresas de ingenieria")
    print("   (azules profesionales y grises)")
    print()

if __name__ == "__main__":
    main()
