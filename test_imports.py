"""
Script de prueba para verificar que todos los imports funcionen correctamente
"""
import sys
from pathlib import Path

# Configurar path igual que en main.py
if getattr(sys, 'frozen', False):
    if hasattr(sys, '_MEIPASS'):
        meipass_path = Path(sys._MEIPASS)
        if str(meipass_path) not in sys.path:
            sys.path.insert(0, str(meipass_path))
    exe_dir = Path(sys.executable).parent
    if str(exe_dir) not in sys.path:
        sys.path.insert(0, str(exe_dir))
else:
    base_path = Path(__file__).parent
    if str(base_path) not in sys.path:
        sys.path.insert(0, str(base_path))

print("=" * 50)
print("TEST DE IMPORTS")
print("=" * 50)
print(f"sys.path[0:3] = {sys.path[0:3]}")
print()

# Probar imports
imports_to_test = [
    'gui.main_window',
    'gui.labeling_ui',
    'gui.drive_manager_ui',
    'gui.annotation_editor',
    'gui.frame_viewer',
    'gui.training_monitor',
    'gui.drive_config_dialog',
    'gui.favorites_dialog',
    'gui.oauth_auth_dialog',
    'gui.styles',
    'gui.user_selection_dialog',
    'core.trainer_manager',
    'core.collaborative_manager',
    'core.cloud_sync',
    'core.model_manager',
    'core.smart_extractor',
    'core.auto_assigner',
    'core.dataset_backup_manager',
    'utils.config_manager',
    'utils.video_utils',
    'utils.yolo_utils',
]

failed = []
for module_name in imports_to_test:
    try:
        __import__(module_name)
        print(f"✓ {module_name}")
    except ImportError as e:
        print(f"✗ {module_name}: {e}")
        failed.append(module_name)

print()
print("=" * 50)
if failed:
    print(f"ERROR: {len(failed)} módulos fallaron")
    for f in failed:
        print(f"  - {f}")
    sys.exit(1)
else:
    print("✓ Todos los imports funcionan correctamente")
    sys.exit(0)
