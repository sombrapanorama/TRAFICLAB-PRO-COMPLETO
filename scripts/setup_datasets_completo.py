#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Script Completo de Setup de Datasets
=====================================

Descarga e integra automáticamente COCO y BDD100K al Dataset Maestro.

Uso:
    python scripts/setup_datasets_completo.py
    python scripts/setup_datasets_completo.py --no-integrate
    python scripts/setup_datasets_completo.py --only-integrate
    python scripts/setup_datasets_completo.py --force
"""

import sys
import os
import argparse
from pathlib import Path
from typing import Dict, Optional
import time

# Configurar encoding para Windows
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from core.external_dataset_integrator import ExternalDatasetIntegrator
from core.dataset_maestro import DatasetMaestro

# Colores para output
class Colors:
    GREEN = '\033[92m'
    RED = '\033[91m'
    YELLOW = '\033[93m'
    BLUE = '\033[94m'
    CYAN = '\033[96m'
    RESET = '\033[0m'
    BOLD = '\033[1m'

def print_header(text: str):
    """Imprime un encabezado"""
    print(f"\n{Colors.BOLD}{Colors.CYAN}{'='*80}{Colors.RESET}")
    print(f"{Colors.BOLD}{Colors.CYAN}{text.center(80)}{Colors.RESET}")
    print(f"{Colors.BOLD}{Colors.CYAN}{'='*80}{Colors.RESET}\n")

def print_success(text: str):
    """Imprime mensaje de éxito"""
    print(f"{Colors.GREEN}✅ {text}{Colors.RESET}")

def print_error(text: str):
    """Imprime mensaje de error"""
    print(f"{Colors.RED}❌ {text}{Colors.RESET}")

def print_warning(text: str):
    """Imprime mensaje de advertencia"""
    print(f"{Colors.YELLOW}⚠️  {text}{Colors.RESET}")

def print_info(text: str):
    """Imprime mensaje informativo"""
    print(f"{Colors.BLUE}ℹ️  {text}{Colors.RESET}")

def check_kaggle_credentials() -> bool:
    """Verifica que las credenciales de Kaggle estén configuradas"""
    # Verificar archivo kaggle.json
    kaggle_dir = Path.home() / ".kaggle"
    kaggle_json = kaggle_dir / "kaggle.json"
    
    if kaggle_json.exists():
        print_success(f"Kaggle credentials encontradas en: {kaggle_json}")
        return True
    
    # Verificar variables de entorno
    if os.getenv("KAGGLE_API_TOKEN") and os.getenv("KAGGLE_USERNAME"):
        print_success("Kaggle credentials encontradas en variables de entorno")
        return True
    
    # Verificar en .env
    env_file = PROJECT_ROOT / ".env"
    if env_file.exists():
        with open(env_file, 'r', encoding='utf-8') as f:
            content = f.read()
            if "KAGGLE_API_TOKEN" in content and "KAGGLE_USERNAME" in content:
                print_success("Kaggle credentials encontradas en .env")
                # Cargar variables de entorno desde .env
                from dotenv import load_dotenv
                load_dotenv(env_file)
                return True
    
    print_warning("Kaggle credentials no encontradas")
    print_info("Para descargar BDD100K, configura:")
    print_info("  1. Archivo: ~/.kaggle/kaggle.json")
    print_info("  2. O variables de entorno: KAGGLE_API_TOKEN y KAGGLE_USERNAME")
    print_info("  3. O en archivo .env del proyecto")
    return False

def download_coco_roboflow(output_dir: Path) -> Optional[Path]:
    """Descarga COCO desde sitio oficial"""
    print_info("Descargando COCO desde sitio oficial...")
    print_info("Esto puede tardar 1-3 horas (depende de tu conexión)...")
    print_warning("⚠️  Se descargarán ~25 GB de datos")
    
    try:
        import requests
        import zipfile
        from tqdm import tqdm
        import urllib3
        
        # Suprimir advertencias SSL si es necesario
        urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
        
        base_url = "http://images.cocodataset.org"
        coco_dir = output_dir / "coco_2017"
        coco_dir.mkdir(parents=True, exist_ok=True)
        
        files_to_download = [
            {
                "url": f"{base_url}/zips/train2017.zip",
                "filename": "train2017.zip",
                "description": "Train images"
            },
            {
                "url": f"{base_url}/zips/val2017.zip",
                "filename": "val2017.zip",
                "description": "Val images"
            },
            {
                "url": f"{base_url}/annotations/annotations_trainval2017.zip",
                "filename": "annotations_trainval2017.zip",
                "description": "Annotations"
            }
        ]
        
        downloaded_files = []
        
        for file_info in files_to_download:
            zip_path = coco_dir / file_info["filename"]
            
            # Verificar si ya existe y está completo
            if zip_path.exists():
                file_size = zip_path.stat().st_size
                # Verificar tamaño aproximado según el archivo
                expected_sizes = {
                    "train2017.zip": 18 * 1024 * 1024 * 1024,  # ~18 GB
                    "val2017.zip": 1 * 1024 * 1024 * 1024,     # ~1 GB
                    "annotations_trainval2017.zip": 241 * 1024 * 1024  # ~241 MB
                }
                expected_size = expected_sizes.get(file_info["filename"], 0)
                
                if expected_size > 0 and file_size >= expected_size * 0.95:  # 95% del tamaño esperado
                    print_info(f"⏭️  {file_info['filename']} ya existe y parece completo ({file_size/1e9:.2f} GB), omitiendo...")
                    downloaded_files.append(zip_path)
                    continue
                elif file_size > 1024 * 1024:  # Si tiene más de 1 MB, intentar reanudar
                    print_warning(f"📥 Archivo parcial encontrado: {file_info['filename']} ({file_size/1e9:.2f} GB)")
                    print_info("   Reanudando descarga desde donde se quedó...")
                else:
                    # Archivo muy pequeño, probablemente corrupto, eliminarlo
                    print_warning(f"⚠️  Archivo muy pequeño detectado, eliminando y reiniciando descarga...")
                    zip_path.unlink()
            
            # Descargar con reintentos y descarga resumible
            max_retries = 3
            retry_count = 0
            download_success = False
            
            while retry_count < max_retries and not download_success:
                try:
                    # Verificar tamaño actual del archivo parcial
                    resume_pos = 0
                    if zip_path.exists():
                        resume_pos = zip_path.stat().st_size
                    
                    # Preparar headers para descarga resumible
                    headers = {}
                    if resume_pos > 0:
                        headers['Range'] = f'bytes={resume_pos}-'
                        print_info(f"   Reanudando desde byte {resume_pos:,} ({resume_pos/1e9:.2f} GB)")
                    
                    print_info(f"📥 Descargando {file_info['description']}...")
                    print_info(f"   URL: {file_info['url']}")
                    
                    # Intentar con verificación SSL deshabilitada si hay problemas
                    try:
                        response = requests.get(
                            file_info["url"], 
                            stream=True, 
                            timeout=120,  # Timeout más largo
                            headers=headers,
                            verify=False  # Deshabilitar verificación SSL para evitar problemas
                        )
                    except requests.exceptions.SSLError:
                        print_warning("⚠️  Problema con SSL, intentando con verificación deshabilitada...")
                        response = requests.get(
                            file_info["url"], 
                            stream=True, 
                            timeout=120,
                            headers=headers,
                            verify=False
                        )
                    
                    # Verificar respuesta
                    if resume_pos > 0 and response.status_code == 416:
                        # Rango no válido, el archivo puede estar completo o el servidor no soporta Range
                        print_warning("⚠️  El servidor no soporta descarga resumible o el archivo está completo")
                        # Verificar si el archivo está completo comparando tamaños
                        content_length = response.headers.get('content-length')
                        if content_length and zip_path.exists():
                            total_size = int(content_length)
                            if zip_path.stat().st_size >= total_size * 0.95:
                                print_success(f"{file_info['description']} ya está completo")
                                downloaded_files.append(zip_path)
                                download_success = True
                                break
                        # Si no está completo, eliminar y reiniciar
                        zip_path.unlink()
                        resume_pos = 0
                        headers = {}
                        response = requests.get(
                            file_info["url"], 
                            stream=True, 
                            timeout=120,
                            headers=headers,
                            verify=False
                        )
                    
                    response.raise_for_status()
                    
                    # Obtener tamaño total
                    content_length = response.headers.get('content-length')
                    if content_length:
                        total_size = int(content_length) + resume_pos
                    else:
                        total_size = resume_pos  # Si no hay content-length, usar tamaño actual
                    
                    # Modo de escritura: 'ab' (append binary) si reanudando, 'wb' si nueva descarga
                    mode = 'ab' if resume_pos > 0 else 'wb'
                    
                    with open(zip_path, mode) as f, tqdm(
                        desc=file_info["description"],
                        total=total_size,
                        initial=resume_pos,
                        unit='B',
                        unit_scale=True,
                        unit_divisor=1024,
                    ) as bar:
                        for chunk in response.iter_content(chunk_size=8192):
                            if chunk:
                                f.write(chunk)
                                bar.update(len(chunk))
                                # Forzar escritura a disco periódicamente
                                if bar.n % (10 * 1024 * 1024) == 0:  # Cada 10 MB
                                    f.flush()
                    
                    print_success(f"{file_info['description']} descargado")
                    downloaded_files.append(zip_path)
                    download_success = True
                    
                except requests.exceptions.RequestException as e:
                    retry_count += 1
                    if retry_count < max_retries:
                        wait_time = retry_count * 5  # Esperar 5, 10, 15 segundos
                        print_warning(f"⚠️  Error de conexión (intento {retry_count}/{max_retries}): {e}")
                        print_info(f"   Reintentando en {wait_time} segundos...")
                        time.sleep(wait_time)
                    else:
                        print_error(f"Error al descargar {file_info['filename']} después de {max_retries} intentos: {e}")
                        # NO eliminar el archivo parcial - puede ser útil para reanudar después
                        if zip_path.exists():
                            file_size = zip_path.stat().st_size
                            if file_size > 1024 * 1024:  # Si tiene más de 1 MB, mantenerlo
                                print_info(f"   Archivo parcial guardado ({file_size/1e9:.2f} GB) - puedes reanudar más tarde")
                            else:
                                zip_path.unlink()  # Solo eliminar si es muy pequeño
                        return None
                except Exception as e:
                    print_error(f"Error inesperado al descargar {file_info['filename']}: {e}")
                    import traceback
                    traceback.print_exc()
                    # NO eliminar el archivo parcial
                    if zip_path.exists():
                        file_size = zip_path.stat().st_size
                        if file_size > 1024 * 1024:
                            print_info(f"   Archivo parcial guardado ({file_size/1e9:.2f} GB) - puedes reanudar más tarde")
                        else:
                            zip_path.unlink()
                    return None
        
        # Extraer archivos
        if downloaded_files:
            print_info("📦 Extrayendo archivos...")
            for zip_path in downloaded_files:
                print_info(f"   Extrayendo {zip_path.name}...")
                try:
                    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                        zip_ref.extractall(coco_dir)
                    print_success(f"{zip_path.name} extraído")
                except Exception as e:
                    print_error(f"Error al extraer {zip_path.name}: {e}")
                    return None
            
            # Verificar estructura
            train_dir = coco_dir / "train2017"
            val_dir = coco_dir / "val2017"
            annotations_dir = coco_dir / "annotations"
            
            if train_dir.exists() and val_dir.exists() and annotations_dir.exists():
                print_success("COCO descargado y extraído correctamente")
                return coco_dir
        
        return None
        
    except ImportError:
        print_error("requests o tqdm no están instalados")
        print_info("Instala con: pip install requests tqdm")
        return None
    except Exception as e:
        print_error(f"Error al descargar COCO: {e}")
        return None

def download_bdd100k_kaggle(output_dir: Path) -> Optional[Path]:
    """Descarga BDD100K desde Kaggle"""
    import json
    import os
    
    # Cargar credenciales desde .env primero
    env_file = PROJECT_ROOT / ".env"
    kaggle_username = None
    kaggle_token = None
    
    if env_file.exists():
        from dotenv import load_dotenv
        load_dotenv(env_file)
        
        # Leer credenciales desde .env
        with open(env_file, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line.startswith("KAGGLE_USERNAME="):
                    kaggle_username = line.split("=", 1)[1].strip()
                    os.environ["KAGGLE_USERNAME"] = kaggle_username
                elif line.startswith("KAGGLE_API_TOKEN="):
                    kaggle_token = line.split("=", 1)[1].strip()
                    os.environ["KAGGLE_API_TOKEN"] = kaggle_token
    
    # Si no están en variables de entorno, intentar obtenerlas
    if not kaggle_username:
        kaggle_username = os.getenv("KAGGLE_USERNAME")
    if not kaggle_token:
        kaggle_token = os.getenv("KAGGLE_API_TOKEN")
    
    # Crear o actualizar archivo kaggle.json con las credenciales
    if kaggle_username and kaggle_token:
        kaggle_dir = Path.home() / ".kaggle"
        kaggle_dir.mkdir(exist_ok=True)
        kaggle_json = kaggle_dir / "kaggle.json"
        
        # Crear/actualizar kaggle.json con formato correcto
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
            print_success(f"Credenciales de Kaggle configuradas en: {kaggle_json}")
        except Exception as e:
            print_warning(f"No se pudo crear kaggle.json: {e}")
    
    if not check_kaggle_credentials():
        return None
    
    print_info("Descargando BDD100K desde Kaggle...")
    print_info("Esto puede tardar 15-30 minutos...")
    print_warning("⚠️  Se descargarán ~7.6 GB de datos")
    
    try:
        import kaggle
        
        # Reinicializar API con credenciales actualizadas
        kaggle.api.authenticate()
        
        # Dataset de BDD100K en Kaggle
        dataset = "bdd100k/bdd100k"
        output_dir.mkdir(parents=True, exist_ok=True)
        
        print_info(f"Descargando a: {output_dir}")
        
        # Descargar dataset
        kaggle.api.dataset_download_files(
            dataset,
            path=str(output_dir),
            unzip=True
        )
        
        print_success("BDD100K descargado exitosamente")
        return output_dir
        
    except ImportError:
        print_error("kaggle no está instalado")
        print_info("Instala con: pip install kaggle")
        return None
    except Exception as e:
        error_msg = str(e)
        print_error(f"Error al descargar BDD100K: {error_msg}")
        
        if "403" in error_msg or "Forbidden" in error_msg:
            print_warning("Error 403: Necesitas aceptar los términos del dataset primero")
            print_info("1. Visita: https://www.kaggle.com/datasets/bdd100k/bdd100k")
            print_info("2. Click en 'New Notebook' o 'Download'")
            print_info("3. Acepta los términos del dataset")
            print_info("4. Luego ejecuta este script nuevamente")
        else:
            print_info("Verifica tus credenciales de Kaggle en .env")
        
        return None

def find_coco_dataset() -> Optional[Path]:
    """Busca dataset COCO en ubicaciones comunes"""
    possible_paths = [
        PROJECT_ROOT / "data" / "external_datasets" / "downloads" / "coco_roboflow",
        PROJECT_ROOT / "data" / "external_datasets" / "downloads" / "coco_2017",
        PROJECT_ROOT / "data" / "external_datasets" / "coco_yolo",
    ]
    
    for path in possible_paths:
        if path.exists():
            # Verificar que tenga contenido
            if any(path.rglob("*.json")) or any(path.rglob("train/images")):
                return path
    
    return None

def find_bdd100k_dataset() -> Optional[Path]:
    """Busca dataset BDD100K en ubicaciones comunes"""
    possible_paths = [
        PROJECT_ROOT / "data" / "external_datasets" / "downloads" / "bdd100k_kaggle",
        PROJECT_ROOT / "data" / "external_datasets" / "downloads" / "bdd100k",
        PROJECT_ROOT / "data" / "external_datasets" / "bdd100k_yolo",
    ]
    
    for path in possible_paths:
        if path.exists():
            # Verificar que tenga contenido
            if any(path.rglob("*.json")) or any(path.rglob("images")):
                return path
    
    return None

def integrate_coco(coco_path: Path, force: bool = False) -> bool:
    """Integra COCO al Dataset Maestro"""
    print_header("INTEGRANDO COCO AL DATASET MAESTRO")
    
    try:
        integrator = ExternalDatasetIntegrator()
        
        # Verificar si ya está integrado
        maestro = DatasetMaestro()
        stats = maestro.get_statistics()
        
        coco_integrated = any(
            source.get('name', '').startswith('coco_')
            for source in stats.get('sources', [])
        )
        
        if coco_integrated and not force:
            print_warning("COCO ya está integrado")
            print_info("Usa --force para re-integrar")
            return True
        
        print_info(f"Integrando desde: {coco_path}")
        stats = integrator.integrate_coco(coco_path=coco_path)
        
        if "error" in stats:
            print_error(f"Error: {stats['error']}")
            return False
        
        print_success("COCO integrado exitosamente")
        print_info(f"  Imágenes agregadas: {stats.get('images_added', 0):,}")
        print_info(f"  Anotaciones agregadas: {stats.get('annotations_added', 0):,}")
        return True
        
    except Exception as e:
        print_error(f"Error al integrar COCO: {e}")
        import traceback
        traceback.print_exc()
        return False

def integrate_bdd100k(bdd_path: Path, force: bool = False) -> bool:
    """Integra BDD100K al Dataset Maestro"""
    print_header("INTEGRANDO BDD100K AL DATASET MAESTRO")
    
    try:
        integrator = ExternalDatasetIntegrator()
        
        # Verificar si ya está integrado
        maestro = DatasetMaestro()
        stats = maestro.get_statistics()
        
        bdd_integrated = any(
            source.get('name', '').startswith('bdd100k_')
            for source in stats.get('sources', [])
        )
        
        if bdd_integrated and not force:
            print_warning("BDD100K ya está integrado")
            print_info("Usa --force para re-integrar")
            return True
        
        print_info(f"Integrando desde: {bdd_path}")
        stats = integrator.integrate_bdd100k(bdd_path=bdd_path)
        
        if "error" in stats:
            print_error(f"Error: {stats['error']}")
            return False
        
        print_success("BDD100K integrado exitosamente")
        print_info(f"  Imágenes agregadas: {stats.get('images_added', 0):,}")
        print_info(f"  Anotaciones agregadas: {stats.get('annotations_added', 0):,}")
        return True
        
    except Exception as e:
        print_error(f"Error al integrar BDD100K: {e}")
        import traceback
        traceback.print_exc()
        return False

def verify_final_state():
    """Verifica el estado final del Dataset Maestro"""
    print_header("VERIFICANDO ESTADO FINAL")
    
    try:
        maestro = DatasetMaestro()
        stats = maestro.get_statistics()
        
        print_info(f"Total imágenes en Dataset Maestro: {stats['total_images']:,}")
        print_info(f"Total labels: {stats['total_labels']:,}")
        print_info(f"Fuentes: {stats['sources_count']}")
        
        if stats['sources_count'] > 0:
            print("\nFuentes integradas:")
            for source in stats['sources']:
                source_stats = source.get('statistics', {})
                images = source_stats.get('images_added', 0)
                if images > 0:
                    print_success(f"  - {source['name']}: {images:,} imágenes")
        
        return True
        
    except Exception as e:
        print_error(f"Error al verificar estado: {e}")
        return False

def main():
    """Función principal"""
    parser = argparse.ArgumentParser(description='Setup completo de datasets')
    parser.add_argument('--no-integrate', action='store_true',
                       help='Solo descargar, no integrar')
    parser.add_argument('--only-integrate', action='store_true',
                       help='Solo integrar datasets ya descargados')
    parser.add_argument('--force', action='store_true',
                       help='Forzar re-descarga/re-integración')
    parser.add_argument('--skip-coco', action='store_true',
                       help='Omitir COCO')
    parser.add_argument('--skip-bdd100k', action='store_true',
                       help='Omitir BDD100K')
    
    args = parser.parse_args()
    
    print_header("SETUP COMPLETO DE DATASETS")
    
    downloads_dir = PROJECT_ROOT / "data" / "external_datasets" / "downloads"
    downloads_dir.mkdir(parents=True, exist_ok=True)
    
    results = {"coco": False, "bdd100k": False}
    
    # Descargar COCO
    if not args.skip_coco and not args.only_integrate:
        print_header("DESCARGANDO COCO")
        coco_path = find_coco_dataset()
        
        if coco_path is None or args.force:
            coco_path = download_coco_roboflow(downloads_dir / "coco_roboflow")
            if coco_path is None:
                coco_path = find_coco_dataset()
        
        if coco_path and coco_path.exists():
            print_success(f"COCO encontrado en: {coco_path}")
            results["coco"] = True
        else:
            print_warning("COCO no encontrado. Debes descargarlo manualmente.")
            print_info("Ver instrucciones en: INSTRUCCIONES_DESCARGA_DATASETS.md")
    
    # Descargar BDD100K
    if not args.skip_bdd100k and not args.only_integrate:
        print_header("DESCARGANDO BDD100K")
        bdd_path = find_bdd100k_dataset()
        
        if bdd_path is None or args.force:
            bdd_path = download_bdd100k_kaggle(downloads_dir / "bdd100k_kaggle")
            if bdd_path is None:
                bdd_path = find_bdd100k_dataset()
        
        if bdd_path and bdd_path.exists():
            print_success(f"BDD100K encontrado en: {bdd_path}")
            results["bdd100k"] = True
        else:
            print_warning("BDD100K no encontrado.")
    
    # Integrar datasets
    if not args.no_integrate:
        # Integrar COCO
        if not args.skip_coco:
            coco_path = find_coco_dataset()
            if coco_path and coco_path.exists():
                if integrate_coco(coco_path, force=args.force):
                    results["coco"] = True
            else:
                print_warning("COCO no encontrado para integrar")
        
        # Integrar BDD100K
        if not args.skip_bdd100k:
            bdd_path = find_bdd100k_dataset()
            if bdd_path and bdd_path.exists():
                if integrate_bdd100k(bdd_path, force=args.force):
                    results["bdd100k"] = True
            else:
                print_warning("BDD100K no encontrado para integrar")
    
    # Verificar estado final
    verify_final_state()
    
    # Resumen final
    print_header("RESUMEN FINAL")
    
    if results["coco"]:
        print_success("COCO: ✅ Descargado e integrado")
    else:
        print_warning("COCO: ⚠️  Pendiente")
    
    if results["bdd100k"]:
        print_success("BDD100K: ✅ Descargado e integrado")
    else:
        print_warning("BDD100K: ⚠️  Pendiente")
    
    print("\n" + "="*80)
    print("PRÓXIMOS PASOS:")
    print("="*80)
    print("1. Verificar integración: python scripts/verificar_entrenamiento.py")
    print("2. Entrenar modelo: python scripts/entrenar_con_coco.py")
    print()
    
    return 0

if __name__ == "__main__":
    sys.exit(main())
