"""
Cerebro de la IA
================

Registra aprendizaje, conocimiento y rendimiento del sistema.

Funcionalidades:
- Registrar eventos de aprendizaje (correcciones, mejoras, errores)
- Mantener base de conocimiento acumulado
- Rastrear rendimiento por versión de modelo
- Generar insights sobre patrones de mejora
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Any
from datetime import datetime

from utils.config_manager import get_base_path

logger = logging.getLogger(__name__)


class AIBrain:
    """
    Cerebro de la IA - Memoria del sistema
    
    Registra y analiza todos los eventos de aprendizaje para mejorar continuamente.
    """
    
    def __init__(self, project_root: Optional[Path] = None, enabled: bool = True):
        """
        Inicializa el cerebro de la IA
        
        Args:
            project_root: Ruta raíz del proyecto (opcional)
            enabled: Si False, deshabilita todas las operaciones (modo compatible)
        """
        self.enabled = enabled
        
        if project_root is None:
            project_root = get_base_path()
        self.project_root = Path(project_root)
        
        # Directorio
        self.brain_dir = self.project_root / "data" / "ai_brain"
        
        # Archivos
        self.learning_history_file = self.brain_dir / "learning_history.json"
        self.knowledge_base_file = self.brain_dir / "knowledge_base.json"
        self.performance_tracking_file = self.brain_dir / "performance_tracking.json"
        
        # Crear directorio si no existe
        if self.enabled:
            self.brain_dir.mkdir(parents=True, exist_ok=True)
            self._initialize_files()
        
        logger.info(f"AIBrain inicializado (enabled={self.enabled})")
    
    def _initialize_files(self):
        """Inicializa archivos si no existen"""
        # Inicializar learning_history.json
        if not self.learning_history_file.exists():
            history = {
                "events": [],
                "created": datetime.now().isoformat(),
                "last_updated": datetime.now().isoformat()
            }
            with open(self.learning_history_file, 'w', encoding='utf-8') as f:
                json.dump(history, f, indent=2, ensure_ascii=False)
        
        # Inicializar knowledge_base.json
        if not self.knowledge_base_file.exists():
            knowledge = {
                "patterns": {
                    "common_corrections": {},
                    "problematic_classes": [],
                    "reliable_classes": []
                },
                "insights": {
                    "last_updated": datetime.now().isoformat(),
                    "total_corrections": 0,
                    "correction_rate": 0.0
                }
            }
            with open(self.knowledge_base_file, 'w', encoding='utf-8') as f:
                json.dump(knowledge, f, indent=2, ensure_ascii=False)
        
        # Inicializar performance_tracking.json
        if not self.performance_tracking_file.exists():
            tracking = {
                "models": {},
                "last_updated": datetime.now().isoformat()
            }
            with open(self.performance_tracking_file, 'w', encoding='utf-8') as f:
                json.dump(tracking, f, indent=2, ensure_ascii=False)
    
    def record_learning(self, event_type: str, data: Dict) -> bool:
        """
        Registra evento de aprendizaje
        
        Args:
            event_type: Tipo de evento ('correction_applied', 'model_trained', 'improvement_detected', etc.)
            data: Datos del evento
        
        Returns:
            True si se registró exitosamente
        """
        if not self.enabled:
            return False
        
        try:
            # Cargar historial
            with open(self.learning_history_file, 'r', encoding='utf-8') as f:
                history = json.load(f)
            
            # Crear evento
            event = {
                "timestamp": datetime.now().isoformat(),
                "event_type": event_type,
                "data": data
            }
            
            # Agregar evento
            history["events"].append(event)
            history["last_updated"] = datetime.now().isoformat()
            
            # Mantener solo últimos N eventos (evitar archivo muy grande)
            max_events = 10000
            if len(history["events"]) > max_events:
                history["events"] = history["events"][-max_events:]
            
            # Guardar
            with open(self.learning_history_file, 'w', encoding='utf-8') as f:
                json.dump(history, f, indent=2, ensure_ascii=False)
            
            logger.debug(f"Evento registrado: {event_type}")
            
            # Actualizar conocimiento si es corrección
            if event_type == "correction_applied":
                self._update_knowledge_from_correction(data)
            
            return True
        
        except Exception as e:
            logger.error(f"Error al registrar evento: {e}")
            return False
    
    def _update_knowledge_from_correction(self, data: Dict):
        """Actualiza conocimiento basado en corrección"""
        try:
            yolo_class = data.get('yolo_class')
            corrected_class = data.get('corrected_class')
            
            if yolo_class is None or corrected_class is None:
                return
            
            # Cargar conocimiento
            with open(self.knowledge_base_file, 'r', encoding='utf-8') as f:
                knowledge = json.load(f)
            
            # Actualizar correcciones comunes
            correction_key = f"{yolo_class}->{corrected_class}"
            if correction_key not in knowledge["patterns"]["common_corrections"]:
                knowledge["patterns"]["common_corrections"][correction_key] = {
                    "count": 0,
                    "confidence": 0.0
                }
            
            knowledge["patterns"]["common_corrections"][correction_key]["count"] += 1
            
            # Actualizar insights
            knowledge["insights"]["total_corrections"] = knowledge["insights"].get("total_corrections", 0) + 1
            knowledge["insights"]["last_updated"] = datetime.now().isoformat()
            
            # Guardar
            with open(self.knowledge_base_file, 'w', encoding='utf-8') as f:
                json.dump(knowledge, f, indent=2, ensure_ascii=False)
        
        except Exception as e:
            logger.error(f"Error al actualizar conocimiento: {e}")
    
    def get_knowledge(self, query: str) -> Optional[Dict]:
        """
        Consulta conocimiento acumulado
        
        Args:
            query: Tipo de consulta ('common_corrections', 'problematic_classes', 'insights', etc.)
        
        Returns:
            Dict con conocimiento solicitado, o None si no existe
        """
        if not self.enabled or not self.knowledge_base_file.exists():
            return None
        
        try:
            with open(self.knowledge_base_file, 'r', encoding='utf-8') as f:
                knowledge = json.load(f)
            
            if query == "common_corrections":
                return knowledge.get("patterns", {}).get("common_corrections", {})
            elif query == "problematic_classes":
                return knowledge.get("patterns", {}).get("problematic_classes", [])
            elif query == "reliable_classes":
                return knowledge.get("patterns", {}).get("reliable_classes", [])
            elif query == "insights":
                return knowledge.get("insights", {})
            elif query == "all":
                return knowledge
            else:
                return None
        
        except Exception as e:
            logger.error(f"Error al consultar conocimiento: {e}")
            return None
    
    def track_performance(self, model_version: str, metrics: Dict,
                         corrections_applied: Optional[int] = None,
                         improvement_rate: Optional[float] = None) -> bool:
        """
        Rastrea rendimiento por versión de modelo
        
        Args:
            model_version: Versión del modelo (ej: "yolo_v002")
            metrics: Métricas del modelo (map50, precision, recall, etc.)
            corrections_applied: Número de correcciones aplicadas (opcional)
            improvement_rate: Tasa de mejora (opcional)
        
        Returns:
            True si se rastreó exitosamente
        """
        if not self.enabled:
            return False
        
        try:
            # Cargar tracking
            with open(self.performance_tracking_file, 'r', encoding='utf-8') as f:
                tracking = json.load(f)
            
            # Actualizar o crear entrada
            tracking["models"][model_version] = {
                "metrics": metrics,
                "corrections_applied": corrections_applied,
                "improvement_rate": improvement_rate,
                "last_updated": datetime.now().isoformat()
            }
            
            tracking["last_updated"] = datetime.now().isoformat()
            
            # Guardar
            with open(self.performance_tracking_file, 'w', encoding='utf-8') as f:
                json.dump(tracking, f, indent=2, ensure_ascii=False)
            
            logger.info(f"Rendimiento rastreado para modelo {model_version}")
            return True
        
        except Exception as e:
            logger.error(f"Error al rastrear rendimiento: {e}")
            return False
    
    def generate_insights(self) -> Dict:
        """
        Genera insights automáticos sobre patrones de mejora
        
        Returns:
            Dict con insights generados
        """
        if not self.enabled:
            return {}
        
        try:
            insights = {
                "generated_at": datetime.now().isoformat(),
                "corrections_analysis": {},
                "performance_trends": {},
                "recommendations": []
            }
            
            # Analizar correcciones comunes
            knowledge = self.get_knowledge("all")
            if knowledge:
                common_corrections = knowledge.get("patterns", {}).get("common_corrections", {})
                
                if common_corrections:
                    # Encontrar correcciones más frecuentes
                    sorted_corrections = sorted(
                        common_corrections.items(),
                        key=lambda x: x[1].get("count", 0),
                        reverse=True
                    )
                    
                    insights["corrections_analysis"]["top_corrections"] = [
                        {
                            "correction": k,
                            "count": v.get("count", 0)
                        }
                        for k, v in sorted_corrections[:5]
                    ]
            
            # Analizar tendencias de rendimiento
            if self.performance_tracking_file.exists():
                with open(self.performance_tracking_file, 'r', encoding='utf-8') as f:
                    tracking = json.load(f)
                
                models = tracking.get("models", {})
                if models:
                    # Calcular tendencias
                    model_versions = sorted(models.keys())
                    if len(model_versions) >= 2:
                        latest = models[model_versions[-1]]
                        previous = models[model_versions[-2]]
                        
                        latest_map50 = latest.get("metrics", {}).get("map50", 0)
                        previous_map50 = previous.get("metrics", {}).get("map50", 0)
                        
                        if latest_map50 > previous_map50:
                            insights["performance_trends"]["trend"] = "improving"
                            insights["performance_trends"]["improvement"] = latest_map50 - previous_map50
                        else:
                            insights["performance_trends"]["trend"] = "declining"
                            insights["performance_trends"]["decline"] = previous_map50 - latest_map50
            
            # Generar recomendaciones
            if insights.get("corrections_analysis", {}).get("top_corrections"):
                top_correction = insights["corrections_analysis"]["top_corrections"][0]
                insights["recommendations"].append(
                    f"Corrección más común: {top_correction['correction']} "
                    f"({top_correction['count']} veces). Considerar mejorar detección de estas clases."
                )
            
            return insights
        
        except Exception as e:
            logger.error(f"Error al generar insights: {e}")
            return {"error": str(e)}
    
    def get_learning_history(self, event_type: Optional[str] = None,
                            limit: Optional[int] = None) -> List[Dict]:
        """
        Obtiene historial de aprendizaje
        
        Args:
            event_type: Filtrar por tipo de evento (opcional)
            limit: Límite de eventos a retornar (opcional)
        
        Returns:
            Lista de eventos
        """
        if not self.enabled or not self.learning_history_file.exists():
            return []
        
        try:
            with open(self.learning_history_file, 'r', encoding='utf-8') as f:
                history = json.load(f)
            
            events = history.get("events", [])
            
            # Filtrar por tipo si se especifica
            if event_type:
                events = [e for e in events if e.get("event_type") == event_type]
            
            # Limitar si se especifica
            if limit:
                events = events[-limit:]
            
            return events
        
        except Exception as e:
            logger.error(f"Error al obtener historial: {e}")
            return []
