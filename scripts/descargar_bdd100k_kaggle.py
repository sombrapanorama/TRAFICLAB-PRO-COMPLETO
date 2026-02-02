#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Script para descargar BDD100K desde Kaggle
Dataset: https://www.kaggle.com/datasets/alesssaulea/bdd100k
"""

import sys
import os
import json
from pathlib import Path
from dotenv import load_dotenv

# Configurar encoding para Windows
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Cargar variables de entorno
env_file = PROJECT_ROOT / ".env"
if env_file.exists():
    load_dotenv(env_file, override=True)
    print(f"✅ Archivo .env encontrado: {env_file}")

def setup_kaggle_credentials():
    """Configura las credenciales de Kaggle"""
    # Intentar leer desde .env directamente también
    kaggle_username = os.getenv("KAGGLE_USERNAME")
    kaggle_token = os.getenv("KAGGLE_API_TOKEN")
    
    # Si no están en variables de entorno, leer directamente del archivo .env
    if not kaggle_username or not kaggle_token:
        env_file = PROJECT_ROOT / ".env"
        if env_file.exists():
            with open(env_file, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if line.startswith("KAGGLE_USERNAME=") and not kaggle_username:
                        kaggle_username = line.split("=", 1)[1].strip()
                        os.environ["KAGGLE_USERNAME"] = kaggle_username
                    elif line.startswith("KAGGLE_API_TOKEN=") and not kaggle_token:
                        kaggle_token = line.split("=", 1)[1].strip()
                        os.environ["KAGGLE_API_TOKEN"] = kaggle_token
    
    if not kaggle_username or not kaggle_token:
        print("❌ Error: Credenciales de Kaggle no encontradas")
        print("   Verifica que KAGGLE_USERNAME y KAGGLE_API_TOKEN estén en .env")
        return False
    
    # Crear directorio .kaggle si no existe
    kaggle_dir = Path.home() / ".kaggle"
    kaggle_dir.mkdir(exist_ok=True)
    kaggle_json = kaggle_dir / "kaggle.json"
    
    # Crear/actualizar kaggle.json
    kaggle_config = {
        "username": kaggle_username,
        "key": kaggle_token
    }
    
    try:
        with open(kaggle_json, 'w', encoding='utf-8') as f:
            json.dump(kaggle_config, f, indent=2)
        # Establecer permisos correctos (solo lectura para el usuario)
        if sys.platform != 'win32':
            os.chmod(kaggle_json, 0o600)
        print(f"✅ Credenciales de Kaggle configuradas en: {kaggle_json}")
        return True
    except Exception as e:
        print(f"❌ Error al crear kaggle.json: {e}")
        return False

def download_dataset():
    """Descarga el dataset BDD100K desde Kaggle"""
    try:
        import kaggle
    except ImportError:
        print("❌ Error: kaggle no está instalado")
        print("   Instala con: pip install kaggle")
        return False
    
    # Configurar credenciales
    if not setup_kaggle_credentials():
        return False
    
    # Dataset específico del usuario
    dataset = "alesssaulea/bdd100k"
    
    # Directorio de salida
    output_dir = PROJECT_ROOT / "data" / "external_datasets" / "downloads" / "bdd100k_kaggle"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n📥 Descargando dataset: {dataset}")
    print(f"📁 Destino: {output_dir}")
    print("⏳ Esto puede tardar varios minutos dependiendo de tu conexión...\n")
    
    try:
        # Autenticar
        kaggle.api.authenticate()
        
        # Descargar dataset
        kaggle.api.dataset_download_files(
            dataset,
            path=str(output_dir),
            unzip=True
        )
        
        print(f"\n✅ Dataset descargado exitosamente en: {output_dir}")
        return True
        
    except Exception as e:
        error_msg = str(e)
        print(f"\n❌ Error al descargar el dataset: {error_msg}")
        
        if "403" in error_msg or "Forbidden" in error_msg:
            print("\n⚠️  Error 403: Necesitas aceptar los términos del dataset primero")
            print("   1. Visita: https://www.kaggle.com/datasets/alesssaulea/bdd100k")
            print("   2. Haz clic en 'New Notebook' o 'Download'")
            print("   3. Acepta los términos del dataset")
            print("   4. Luego ejecuta este script nuevamente")
        elif "404" in error_msg or "Not Found" in error_msg:
            print("\n⚠️  Error 404: Dataset no encontrado")
            print("   Verifica que la URL del dataset sea correcta")
        else:
            print("\n💡 Sugerencias:")
            print("   - Verifica tus credenciales de Kaggle en .env")
            print("   - Asegúrate de tener conexión a internet")
            print("   - Verifica que el dataset sea público o tengas acceso")
        
        return False

if __name__ == "__main__":
    print("=" * 80)
    print("DESCARGAR BDD100K DESDE KAGGLE".center(80))
    print("=" * 80)
    
    success = download_dataset()
    
    if success:
        print("\n" + "=" * 80)
        print("✅ Descarga completada exitosamente".center(80))
        print("=" * 80)
        sys.exit(0)
    else:
        print("\n" + "=" * 80)
        print("❌ La descarga falló".center(80))
        print("=" * 80)
        sys.exit(1)
