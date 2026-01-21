"""
Punto de entrada principal de TrafficLab Pro
"""

import sys
import logging
import traceback
from pathlib import Path
from datetime import datetime

# IMPORTANTE: Protección contra multiprocessing en Windows
# Esto evita que se ejecute la aplicación cuando se importa como módulo en procesos hijos
if __name__ == "__main__":
    # Solo importar multiprocessing cuando estamos en el proceso principal
    import multiprocessing
    # Necesario para PyInstaller y multiprocessing en Windows
    multiprocessing.freeze_support()
    
    # Verificar si estamos en un proceso hijo de multiprocessing
    # Si el módulo se está importando en un proceso hijo, no ejecutar la aplicación
    if hasattr(multiprocessing, 'current_process'):
        try:
            current_process = multiprocessing.current_process()
            # Si no es el proceso principal, salir silenciosamente
            if current_process.name != 'MainProcess':
                # Este es un proceso hijo, solo importar lo necesario y salir
                # No ejecutar la aplicación GUI
                sys.exit(0)
        except Exception:
            # Si hay algún error al verificar, continuar normalmente
            pass

from PyQt6.QtWidgets import QApplication, QDialog, QMessageBox
from PyQt6.QtCore import Qt

# Función para obtener ruta base portable
def get_base_path():
    """Obtiene la ruta base del proyecto, compatible con PyInstaller"""
    if getattr(sys, 'frozen', False):
        # Ejecutando desde .exe
        # Los módulos compilados están en sys._MEIPASS
        if hasattr(sys, '_MEIPASS'):
            return Path(sys._MEIPASS)
        else:
            return Path(sys.executable).parent
    else:
        # Ejecutando desde código fuente
        return Path(__file__).parent

# Configurar path para imports
# Esto debe hacerse ANTES de cualquier import de módulos locales
if getattr(sys, 'frozen', False):
    # Ejecutando desde .exe
    # Los módulos están en sys._MEIPASS
    if hasattr(sys, '_MEIPASS'):
        meipass_path = Path(sys._MEIPASS)
        meipass_str = str(meipass_path)
        # Agregar _MEIPASS al path (máxima prioridad)
        if meipass_str not in sys.path:
            sys.path.insert(0, meipass_str)
        # Verificar que el directorio gui exista
        gui_dir = meipass_path / 'gui'
        if not gui_dir.exists():
            # Si no existe, intentar desde el directorio del ejecutable
            exe_dir = Path(sys.executable).parent
            exe_gui_dir = exe_dir / 'gui'
            if exe_gui_dir.exists() and str(exe_dir) not in sys.path:
                sys.path.insert(0, str(exe_dir))
    # También agregar el directorio del .exe para archivos de configuración
    exe_dir = Path(sys.executable).parent
    exe_dir_str = str(exe_dir)
    if exe_dir_str not in sys.path:
        sys.path.insert(0, exe_dir_str)
else:
    # Ejecutando desde código fuente
    base_path = get_base_path()
    base_path_str = str(base_path)
    if base_path_str not in sys.path:
        sys.path.insert(0, base_path_str)

# Ahora hacer los imports
# IMPORTANTE: Estos imports deben estar aquí para que PyInstaller los detecte
# El orden importa: primero los que no dependen de otros módulos locales

# Importar módulos principales con manejo robusto de errores
# Esto es necesario porque PyInstaller puede tener problemas con algunos módulos
try:
    from utils.config_manager import get_config_manager
except ImportError as e:
    # Si falla, verificar y ajustar el path
    if getattr(sys, 'frozen', False):
        if hasattr(sys, '_MEIPASS'):
            if sys._MEIPASS not in sys.path:
                sys.path.insert(0, sys._MEIPASS)
    from utils.config_manager import get_config_manager

try:
    from gui.user_selection_dialog import UserSelectionDialog
except ImportError as e:
    # Si falla, intentar importar el módulo completo primero
    if getattr(sys, 'frozen', False):
        if hasattr(sys, '_MEIPASS'):
            if sys._MEIPASS not in sys.path:
                sys.path.insert(0, sys._MEIPASS)
            # Verificar que el módulo exista
            gui_dir = Path(sys._MEIPASS) / 'gui'
            if not gui_dir.exists():
                raise ImportError(f"Directorio gui no encontrado en {sys._MEIPASS}")
    # Reintentar import
    import gui.user_selection_dialog  # NOQA: F401
    from gui.user_selection_dialog import UserSelectionDialog

try:
    from gui.main_window import MainWindow
except ImportError as e:
    # Si falla, verificar y ajustar el path
    if getattr(sys, 'frozen', False):
        if hasattr(sys, '_MEIPASS'):
            if sys._MEIPASS not in sys.path:
                sys.path.insert(0, sys._MEIPASS)
    from gui.main_window import MainWindow

# Configurar logging con manejo de errores
try:
    # Determinar ruta del log según si estamos en .exe o código fuente
    if getattr(sys, 'frozen', False):
        log_path = Path(sys.executable).parent / 'trafficlab_pro.log'
    else:
        log_path = Path(__file__).parent / 'trafficlab_pro.log'
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(str(log_path), encoding='utf-8'),
            logging.StreamHandler(sys.stdout)
        ]
    )
except Exception as e:
    # Si falla el logging, usar solo consola
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[logging.StreamHandler(sys.stdout)]
    )
    print(f"Advertencia: No se pudo configurar logging a archivo: {e}")

logger = logging.getLogger(__name__)


def excepthook(exc_type, exc_value, exc_traceback):
    """Maneja excepciones no capturadas globalmente"""
    if issubclass(exc_type, KeyboardInterrupt):
        sys.__excepthook__(exc_type, exc_value, exc_traceback)
        return
    
    error_msg = "".join(traceback.format_exception(exc_type, exc_value, exc_traceback))
    
    # Intentar escribir al log
    try:
        logger.critical(f"Excepción no capturada:\n{error_msg}", exc_info=(exc_type, exc_value, exc_traceback))
    except:
        # Si falla el logging, imprimir a consola
        print(f"ERROR CRÍTICO:\n{error_msg}")
    
    # Intentar mostrar mensaje en GUI si la aplicación está corriendo
    try:
        app = QApplication.instance()
        if app:
            QMessageBox.critical(
                None,
                "Error Crítico",
                f"Ha ocurrido un error inesperado:\n\n{exc_type.__name__}: {exc_value}\n\n"
                f"Revisa el archivo de log para más detalles.\n\n"
                f"La aplicación se cerrará."
            )
            # Dar tiempo para que el usuario vea el mensaje
            import time
            time.sleep(2)
    except Exception as e:
        # Si no se puede mostrar el mensaje, al menos imprimirlo
        print(f"No se pudo mostrar mensaje de error: {e}")
        print(f"Error original: {error_msg}")
    
    # No cerrar inmediatamente, dejar que el sistema lo haga
    sys.exit(1)


def check_user_configured() -> bool:
    """Verifica si hay un usuario configurado"""
    try:
        import json
        from pathlib import Path
        
        # Buscar en el directorio del .exe o del código fuente
        if getattr(sys, 'frozen', False):
            # Desde .exe: buscar en el directorio del ejecutable
            project_root = Path(sys.executable).parent
        else:
            # Desde código fuente: usar get_base_path()
            project_root = get_base_path()
        
        config_file = project_root / "collaborative_config.json"
        
        # Si no existe y no estamos en .exe, buscar en la raíz (para migración)
        if not config_file.exists() and not getattr(sys, 'frozen', False):
            root_config = project_root.parent / "collaborative_config.json"
            if root_config.exists():
                # Migrar el archivo
                import shutil
                shutil.copy2(root_config, config_file)
                logger.info(f"Migrado collaborative_config.json a {config_file}")
        
        if not config_file.exists():
            return False
        
        with open(config_file, 'r', encoding='utf-8') as f:
            config = json.load(f)
            current_user = config.get('current_user', '')
            team_members = config.get('team_members', {})
            
            # Verificar que el usuario esté configurado y sea válido
            if current_user and current_user in team_members:
                return True
        
        return False
    except Exception as e:
        logger.warning(f"Error al verificar usuario: {e}")
        return False


def main():
    """Función principal"""
    try:
        # Configurar excepthook global para capturar errores no manejados
        sys.excepthook = excepthook
        
        logger.info("Iniciando TrafficLab Pro...")
        
        # Crear aplicación PyQt6
        app = QApplication(sys.argv)
        app.setApplicationName("TrafficLab Pro")
        app.setOrganizationName("TrafficLab")
        
        # Configurar estilo
        app.setStyle('Fusion')
        logger.info("Aplicación PyQt6 creada")
        
        # Verificar y configurar usuario si es necesario
        if not check_user_configured():
            logger.info("Usuario no configurado, mostrando diálogo de selección")
            try:
                user_dialog = UserSelectionDialog()
                result = user_dialog.exec()
                if result != QDialog.DialogCode.Accepted:
                    logger.info("Usuario canceló la selección, cerrando aplicación")
                    sys.exit(0)
                logger.info(f"Usuario configurado: {user_dialog.get_selected_user_id()}")
            except Exception as e:
                logger.error(f"Error al mostrar diálogo de selección de usuario: {e}", exc_info=True)
                QMessageBox.critical(
                    None,
                    "Error",
                    f"Error al configurar usuario:\n{str(e)}\n\nLa aplicación se cerrará."
                )
                sys.exit(1)
        
        # Cargar configuración
        try:
            config = get_config_manager()
            logger.info("Configuración cargada")
        except Exception as e:
            logger.error(f"Error al cargar configuración: {e}", exc_info=True)
            QMessageBox.critical(
                None,
                "Error de Configuración",
                f"Error al cargar la configuración:\n{str(e)}\n\nLa aplicación se cerrará."
            )
            sys.exit(1)
        
        # Verificar GPU
        try:
            from utils.yolo_utils import check_gpu_available
            gpu_available, gpu_name = check_gpu_available()
            if gpu_available:
                logger.info(f"GPU detectada: {gpu_name}")
            else:
                logger.warning("No se detectó GPU, se usará CPU")
        except Exception as e:
            logger.warning(f"Error al verificar GPU: {e}")
        
        # Limpiar videos convertidos antiguos (en segundo plano)
        try:
            from utils.video_utils import cleanup_old_converted_videos
            cleanup_old_converted_videos(max_age_days=7)
        except Exception as e:
            logger.debug(f"Error en limpieza de videos convertidos: {e}")
        
        # Aplicar estilos globales
        try:
            from gui.styles import GLOBAL_STYLE
            app.setStyleSheet(GLOBAL_STYLE)
        except Exception as e:
            logger.warning(f"Error al cargar estilos: {e}")
        
        # Crear ventana principal
        try:
            logger.info("Creando ventana principal...")
            window = MainWindow()
            logger.info("Ventana principal creada")
            
            # Asegurar que la ventana se muestre
            window.show()
            window.raise_()
            window.activateWindow()
            
            logger.info("TrafficLab Pro iniciado correctamente")
        except Exception as e:
            logger.critical(f"Error al crear ventana principal: {e}", exc_info=True)
            import traceback
            error_details = traceback.format_exc()
            logger.critical(f"Traceback completo:\n{error_details}")
            
            QMessageBox.critical(
                None,
                "Error Crítico",
                f"Error al crear la ventana principal:\n{str(e)}\n\n"
                f"Revisa el archivo de log para más detalles.\n\n"
                f"La aplicación se cerrará."
            )
            sys.exit(1)
        
        # Ejecutar aplicación
        logger.info("Iniciando bucle de eventos de la aplicación")
        sys.exit(app.exec())
        
    except Exception as e:
        # Capturar cualquier error no manejado en main()
        error_msg = "".join(traceback.format_exception(type(e), e, e.__traceback__))
        print(f"ERROR FATAL en main():\n{error_msg}")
        try:
            logger.critical(f"Error fatal en main(): {error_msg}", exc_info=True)
        except:
            pass
        try:
            app = QApplication.instance()
            if app:
                QMessageBox.critical(
                    None,
                    "Error Fatal",
                    f"Error fatal al iniciar la aplicación:\n{str(e)}\n\n"
                    f"La aplicación se cerrará."
                )
        except:
            pass
        sys.exit(1)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        # Última línea de defensa - capturar cualquier error que no se haya capturado
        error_msg = "".join(traceback.format_exception(type(e), e, e.__traceback__))
        print(f"ERROR FATAL no capturado:\n{error_msg}")
        try:
            # Intentar escribir a un archivo de log de emergencia
            if getattr(sys, 'frozen', False):
                log_file = Path(sys.executable).parent / 'trafficlab_pro_crash.log'
            else:
                log_file = Path(__file__).parent / 'trafficlab_pro_crash.log'
            with open(log_file, 'w', encoding='utf-8') as f:
                f.write(f"CRASH LOG - {datetime.now()}\n")
                f.write("=" * 50 + "\n")
                f.write(error_msg)
        except:
            pass
        sys.exit(1)

