#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Script rápido para verificar resultados y clases del modelo
"""

import sys
import json
from pathlib import Path
from collections import defaultdict

if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

def main():
    resultados_dir = PROJECT_ROOT / "results" / "test_gx010665"
    
    if not resultados_dir.exists():
        print("❌ No existe el directorio de resultados")
        return
    
    # Buscar el JSON más reciente
    json_files = list(resultados_dir.glob("GX010665_eventos_*.json"))
    if not json_files:
        print("❌ No se encontraron archivos JSON")
        return
    
    json_files.sort(key=lambda x: x.stat().st_mtime, reverse=True)
    ultimo_json = json_files[0]
    
    print(f"📄 Revisando: {ultimo_json.name}")
    print()
    
    with open(ultimo_json, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    print(f"Video: {Path(data['video_path']).name}")
    print(f"FPS: {data['fps']}")
    print(f"Total eventos: {data['total_events']}")
    print()
    
    if data['total_events'] == 0:
        print("⚠️  No hay eventos registrados")
        print("   Esto puede significar que:")
        print("   - El video no tiene vehículos detectados")
        print("   - No hay tracking activo")
        print("   - El procesamiento aún no ha terminado")
        return
    
    # Analizar eventos por clase
    eventos_por_clase = defaultdict(int)
    for evento in data['events']:
        clase = evento.get('clase', -1)
        eventos_por_clase[clase] += 1
    
    print("📊 Eventos por clase (ID):")
    for clase_id, count in sorted(eventos_por_clase.items()):
        print(f"   Clase {clase_id}: {count} eventos")
    print()
    
    # Buscar CSV de tabla de resumen
    csv_files = list(resultados_dir.glob("GX010665_tabla_resumen_*.csv"))
    if csv_files:
        csv_files.sort(key=lambda x: x.stat().st_mtime, reverse=True)
        ultimo_csv = csv_files[0]
        print(f"📊 Tabla de resumen encontrada: {ultimo_csv.name}")
        print()
        print("Primeras 10 líneas:")
        with open(ultimo_csv, 'r', encoding='utf-8-sig') as f:
            lines = f.readlines()[:11]  # Header + 10 líneas
            for line in lines:
                print(f"   {line.strip()}")
    else:
        print("⚠️  No se encontró tabla de resumen CSV")
        print("   Esto puede significar que no hay eventos o el procesamiento no terminó")
    
    print()
    print("=" * 80)
    print("💡 Para ver las clases del modelo, ejecuta el script completo:")
    print("   python scripts\\test_gx010665.py")
    print("=" * 80)

if __name__ == "__main__":
    main()
