"""
Gestor de Modelos YOLO
- Detección de modelos antiguos
- Sistema de favoritos
- Historial de uso
- Validación de modelos
"""

import json
import os
from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict, List, Optional
import torch

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None


class ModelManager:
    """Gestor de modelos YOLO con favoritos y validación"""
    
    def __init__(self, config_file: str = "model_manager_config.json"):
        from utils.config_manager import get_config_manager
        self.config_manager = get_config_manager()
        
        self.config_file = Path(config_file)
        self.config = self.load_config()
        
        # Configuración de modelos antiguos
        self.max_age_days = self.config_manager.get("model_management.max_age_days", 90)
        self.min_map50 = self.config_manager.get("model_management.min_map50", 0.7)
        
    def load_config(self) -> Dict:
        """Carga la configuración desde JSON"""
        default_config = {
            'favorites': [],
            'last_used': None,
            'usage_history': [],
            'blocked_models': [],
            'auto_scan_directories': self.config_manager.get(
                "model_management.auto_scan_directories",
                ["models", "runs/detect", "modelo_equipo"]
            )
        }
        
        if self.config_file.exists():
            try:
                with open(self.config_file, 'r', encoding='utf-8') as f:
                    loaded = json.load(f)
                    default_config.update(loaded)
            except Exception as e:
                print(f"Error al cargar configuración: {e}")
        
        return default_config
    
    def save_config(self):
        """Guarda la configuración en JSON"""
        try:
            with open(self.config_file, 'w', encoding='utf-8') as f:
                json.dump(self.config, f, indent=2, ensure_ascii=False)
        except Exception as e:
            print(f"Error al guardar configuración: {e}")
    
    def scan_models(self, directories: Optional[List[str]] = None) -> List[Dict]:
        """Escanea directorios buscando modelos .pt (solo dentro de trafficlab_pro)"""
        if directories is None:
            directories = self.config.get('auto_scan_directories', [])
        
        # Obtener directorio base del proyecto (trafficlab_pro)
        project_root = Path(__file__).parent.parent
        
        models = []
        seen_paths = set()  # Evitar duplicados
        
        for directory in directories:
            # Si es relativo, hacerlo relativo al proyecto
            if Path(directory).is_absolute():
                dir_path = Path(directory)
            else:
                dir_path = project_root / directory
            
            if not dir_path.exists():
                continue
            
            # Verificar que el directorio esté dentro del proyecto
            try:
                dir_path.resolve().relative_to(project_root.resolve())
            except ValueError:
                # El directorio está fuera del proyecto, saltarlo
                continue
            
            # Buscar todos los .pt (sin filtrar por nombre)
            for model_file in dir_path.rglob("*.pt"):
                # Verificar que el modelo esté dentro del proyecto
                try:
                    model_file.resolve().relative_to(project_root.resolve())
                except ValueError:
                    # El modelo está fuera del proyecto, saltarlo
                    continue
                
                # Evitar duplicados
                abs_path = str(model_file.absolute())
                if abs_path in seen_paths:
                    continue
                seen_paths.add(abs_path)
                
                # Analizar modelo
                model_info = self.analyze_model(model_file)
                if model_info:
                    models.append(model_info)
        
        return sorted(models, key=lambda x: x['modified_date'], reverse=True)
    
    def analyze_model(self, model_path: Path) -> Optional[Dict]:
        """Analiza un modelo y extrae información"""
        try:
            stat = model_path.stat()
            modified_date = datetime.fromtimestamp(stat.st_mtime)
            age_days = (datetime.now() - modified_date).days
            
            model_info = {
                'path': str(model_path.absolute()),
                'name': model_path.name,
                'directory': str(model_path.parent),
                'modified_date': modified_date.isoformat(),
                'age_days': age_days,
                'size_mb': stat.st_size / (1024 * 1024),
                'is_old': age_days > self.max_age_days,
                'is_favorite': str(model_path.absolute()) in self.config.get('favorites', []),
                'is_blocked': str(model_path.absolute()) in self.config.get('blocked_models', []),
                'yolo_version': None,
                'classes': None,
                'map50': None,
                'is_valid': True,
                'validation_errors': []
            }
            
            # Intentar cargar el modelo para obtener más info
            if YOLO:
                try:
                    model = YOLO(str(model_path))
                    model_info['yolo_version'] = getattr(model, 'version', None)
                    model_info['classes'] = list(model.names.values()) if hasattr(model, 'names') else None
                    
                    # Intentar obtener métricas si están disponibles
                    if hasattr(model, 'metrics'):
                        metrics = model.metrics
                        if hasattr(metrics, 'box'):
                            # Función auxiliar para convertir métricas a float (maneja arrays de NumPy)
                            def safe_float(value):
                                if value is None:
                                    return None
                                try:
                                    import numpy as np
                                    if isinstance(value, np.ndarray):
                                        return float(value.mean())
                                    return float(value)
                                except (ValueError, TypeError, AttributeError):
                                    return None
                            
                            model_info['map50'] = safe_float(metrics.box.map50) if hasattr(metrics.box, 'map50') else None
                            
                            # Validar mAP50
                            if model_info['map50'] and model_info['map50'] < self.min_map50:
                                model_info['is_valid'] = False
                                model_info['validation_errors'].append(
                                    f"mAP50 ({model_info['map50']:.3f}) < mínimo ({self.min_map50})"
                                )
                    
                except Exception as e:
                    model_info['validation_errors'].append(f"Error al cargar: {str(e)}")
                    model_info['is_valid'] = False
            
            # Validar antigüedad
            if model_info['is_old']:
                model_info['validation_errors'].append(
                    f"Modelo antiguo ({age_days} días, máximo: {self.max_age_days})"
                )
                model_info['is_valid'] = False
            
            # Validar si está bloqueado
            if model_info['is_blocked']:
                model_info['validation_errors'].append("Modelo bloqueado por el usuario")
                model_info['is_valid'] = False
            
            return model_info
            
        except Exception as e:
            print(f"Error al analizar modelo {model_path}: {e}")
            return None
    
    def is_model_allowed(self, model_path: str) -> tuple[bool, List[str]]:
        """Verifica si un modelo está permitido para usar"""
        model_path_abs = str(Path(model_path).absolute())
        errors = []
        
        # Verificar si está en favoritos
        is_favorite = model_path_abs in self.config.get('favorites', [])
        
        # Verificar si es el último usado
        is_last_used = model_path_abs == self.config.get('last_used')
        
        # Verificar si está bloqueado
        if model_path_abs in self.config.get('blocked_models', []):
            return False, ["Modelo bloqueado por el usuario"]
        
        # Analizar el modelo
        model_info = self.analyze_model(Path(model_path))
        if not model_info:
            return False, ["No se pudo analizar el modelo"]
        
        # Si es favorito o último usado, permitir incluso si es antiguo (con advertencia)
        if is_favorite or is_last_used:
            if model_info['is_old']:
                errors.append(f"⚠️ Modelo antiguo ({model_info['age_days']} días) - permitido por favorito/último usado")
            if not model_info['is_valid']:
                errors.append(f"⚠️ {', '.join(model_info['validation_errors'])} - permitido por favorito/último usado")
            return True, errors
        
        # Si no es favorito ni último usado, aplicar validaciones estrictas
        if not model_info['is_valid']:
            return False, model_info['validation_errors']
        
        return True, []
    
    def add_favorite(self, model_path: str):
        """Añade un modelo a favoritos"""
        model_path_abs = str(Path(model_path).absolute())
        favorites = self.config.get('favorites', [])
        
        if model_path_abs not in favorites:
            favorites.append(model_path_abs)
            self.config['favorites'] = favorites
            self.save_config()
    
    def remove_favorite(self, model_path: str):
        """Elimina un modelo de favoritos"""
        model_path_abs = str(Path(model_path).absolute())
        favorites = self.config.get('favorites', [])
        
        if model_path_abs in favorites:
            favorites.remove(model_path_abs)
            self.config['favorites'] = favorites
            self.save_config()
    
    def block_model(self, model_path: str):
        """Bloquea un modelo (no se puede usar)"""
        model_path_abs = str(Path(model_path).absolute())
        blocked = self.config.get('blocked_models', [])
        
        if model_path_abs not in blocked:
            blocked.append(model_path_abs)
            self.config['blocked_models'] = blocked
            self.save_config()
    
    def unblock_model(self, model_path: str):
        """Desbloquea un modelo"""
        model_path_abs = str(Path(model_path).absolute())
        blocked = self.config.get('blocked_models', [])
        
        if model_path_abs in blocked:
            blocked.remove(model_path_abs)
            self.config['blocked_models'] = blocked
            self.save_config()
    
    def set_last_used(self, model_path: str):
        """Marca un modelo como último usado"""
        model_path_abs = str(Path(model_path).absolute())
        self.config['last_used'] = model_path_abs
        
        # Añadir al historial
        history = self.config.get('usage_history', [])
        entry = {
            'path': model_path_abs,
            'timestamp': datetime.now().isoformat(),
            'name': Path(model_path).name
        }
        
        # Evitar duplicados consecutivos
        if not history or history[-1]['path'] != model_path_abs:
            history.append(entry)
            # Mantener solo últimos 50
            self.config['usage_history'] = history[-50:]
        
        self.save_config()
    
    def get_allowed_models(self) -> List[Dict]:
        """Obtiene lista de modelos permitidos"""
        all_models = self.scan_models()
        allowed = []
        
        for model in all_models:
            is_allowed, _ = self.is_model_allowed(model['path'])
            if is_allowed:
                allowed.append(model)
        
        return allowed
    
    def get_favorites(self) -> List[Dict]:
        """Obtiene lista de modelos favoritos"""
        all_models = self.scan_models()
        favorites = []
        
        for model in all_models:
            if model['is_favorite']:
                favorites.append(model)
        
        return favorites
    
    def scan_best_models(self) -> List[Dict]:
        """
        Escanea específicamente los mejores modelos (best.pt) de cada entrenamiento
        en runs/*/weights/best.pt y lee métricas desde results.csv
        
        Returns:
            Lista de modelos con métricas enriquecidas
        """
        project_root = Path(__file__).parent.parent
        runs_dir = project_root / "runs"
        
        if not runs_dir.exists():
            return []
        
        models = []
        seen_experiments = set()  # Un solo modelo por experimento
        
        # Escanear runs/*/weights/best.pt
        for best_pt in runs_dir.glob("*/weights/best.pt"):
            # Obtener nombre del experimento (carpeta padre de weights)
            experiment_dir = best_pt.parent.parent
            experiment_name = experiment_dir.name
            
            # Evitar duplicados por experimento
            if experiment_name in seen_experiments:
                continue
            seen_experiments.add(experiment_name)
            
            # Verificar que el modelo esté dentro del proyecto
            try:
                best_pt.resolve().relative_to(project_root.resolve())
            except ValueError:
                continue
            
            # Leer métricas desde CSV si existe
            csv_path = experiment_dir / "results.csv"
            metrics_from_csv = None
            if csv_path.exists():
                metrics_from_csv = self.read_metrics_from_csv(csv_path)
            
            # Analizar modelo
            model_info = self.analyze_model(best_pt)
            if not model_info:
                continue
            
            # Enriquecer con información del experimento y métricas del CSV
            model_info['experiment_name'] = experiment_name
            model_info['experiment_dir'] = str(experiment_dir)
            
            # Si hay métricas del CSV, usarlas (son más precisas)
            if metrics_from_csv:
                model_info['map50'] = metrics_from_csv.get('map50', model_info.get('map50'))
                model_info['map50_95'] = metrics_from_csv.get('map50_95')
                model_info['precision'] = metrics_from_csv.get('precision')
                model_info['recall'] = metrics_from_csv.get('recall')
                model_info['epochs'] = metrics_from_csv.get('epochs')
            
            models.append(model_info)
        
        # Ordenar por mAP50 descendente
        return sorted(models, key=lambda x: x.get('map50', 0) or 0, reverse=True)
    
    def read_metrics_from_csv(self, csv_path: Path) -> Optional[Dict]:
        """
        Lee métricas desde results.csv de Ultralytics
        
        Args:
            csv_path: Ruta al archivo results.csv
            
        Returns:
            Diccionario con métricas o None si hay error
        """
        try:
            # Intentar usar pandas si está disponible
            try:
                import pandas as pd
                df = pd.read_csv(csv_path)
                
                # Obtener última fila (métricas finales)
                if len(df) == 0:
                    return None
                
                last_row = df.iloc[-1]
                
                # Extraer métricas (nombres de columnas pueden variar)
                metrics = {}
                
                # Buscar columnas que contengan las métricas
                for col in df.columns:
                    col_lower = col.lower()
                    # mAP50 (buscar específicamente metrics/mAP50(B))
                    if 'map50' in col_lower and 'map50-95' not in col_lower and 'map50_95' not in col_lower:
                        val = last_row[col]
                        if pd.notna(val):
                            metrics['map50'] = float(val)
                    # mAP50-95
                    elif 'map50-95' in col_lower or 'map50_95' in col_lower:
                        val = last_row[col]
                        if pd.notna(val):
                            metrics['map50_95'] = float(val)
                    # Precision (buscar metrics/precision(B))
                    elif 'precision' in col_lower:
                        val = last_row[col]
                        if pd.notna(val):
                            metrics['precision'] = float(val)
                    # Recall (buscar metrics/recall(B))
                    elif 'recall' in col_lower:
                        val = last_row[col]
                        if pd.notna(val):
                            metrics['recall'] = float(val)
                
                # Obtener epochs (puede estar en la columna 'epoch' o ser el índice)
                if 'epoch' in df.columns:
                    metrics['epochs'] = int(last_row['epoch'])
                else:
                    metrics['epochs'] = len(df) - 1  # Índice de la última fila
                
                return metrics
                
            except ImportError:
                # Fallback a csv module nativo
                import csv
                with open(csv_path, 'r', encoding='utf-8') as f:
                    reader = csv.DictReader(f)
                    rows = list(reader)
                    
                    if not rows:
                        return None
                    
                    # Última fila
                    last_row = rows[-1]
                    
                    metrics = {}
                    
                    # Buscar métricas en las columnas
                    for key, value in last_row.items():
                        key_lower = key.lower()
                        try:
                            if 'map50' in key_lower and 'map50-95' not in key_lower and 'map50_95' not in key_lower:
                                metrics['map50'] = float(value)
                            elif 'map50-95' in key_lower or 'map50_95' in key_lower:
                                metrics['map50_95'] = float(value)
                            elif 'precision' in key_lower:
                                metrics['precision'] = float(value)
                            elif 'recall' in key_lower:
                                metrics['recall'] = float(value)
                            elif 'epoch' in key_lower:
                                metrics['epochs'] = int(value)
                        except (ValueError, TypeError):
                            continue
                    
                    return metrics if metrics else None
                    
        except Exception as e:
            print(f"Error al leer CSV {csv_path}: {e}")
            return None

