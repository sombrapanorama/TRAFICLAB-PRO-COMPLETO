"""
Calibrador de Factor K Consciente del Comportamiento
====================================================

Ajusta el Factor K basado en la calidad de clasificación y patrones de comportamiento
"""

import logging
from typing import Dict, Optional, Tuple
from collections import defaultdict

from core.factor_k.factor_k_calibrator import FactorKCalibrator

logger = logging.getLogger(__name__)


class BehaviorAwareCalibrator(FactorKCalibrator):
    """
    Extiende FactorKCalibrator para ajustar Factor K basado en:
    - Calidad de clasificación por comportamiento
    - Patrones de comportamiento aprendidos
    - Confianza en las clasificaciones
    """
    
    def __init__(self):
        """Inicializa el calibrador"""
        super().__init__()
    
    def calcular_factor_k_con_comportamiento(
        self,
        aforo_ia_crudo: int,
        aforo_manual_real: int,
        calidad_clasificacion: Optional[float] = None,
        validated_classes: Optional[Dict[int, int]] = None,
        yolo_classes: Optional[Dict[int, int]] = None,
        trajectory_features: Optional[Dict[int, Dict]] = None,
        umbral_minimo: int = 30,
        k_min: float = 0.7,
        k_max: float = 1.5
    ) -> Optional[float]:
        """
        Calcula Factor K ajustado por calidad de clasificación y comportamiento
        
        Args:
            aforo_ia_crudo: Conteo de la IA sin calibrar
            aforo_manual_real: Aforo manual de referencia
            calidad_clasificacion: Calidad promedio de clasificación (0-1), None = no ajustar
            validated_classes: Dict {track_id: clase_validada} si hay validación por comportamiento
            yolo_classes: Dict {track_id: clase_yolo} para comparar
            trajectory_features: Dict {track_id: características} para análisis adicional
            umbral_minimo: Umbral mínimo de aforo IA
            k_min: Valor mínimo permitido para K
            k_max: Valor máximo permitido para K
            
        Returns:
            Factor K ajustado o None
        """
        # Calcular Factor K base
        factor_k_base = self.calcular_factor_k(
            aforo_ia_crudo,
            aforo_manual_real,
            umbral_minimo=umbral_minimo,
            k_min=k_min,
            k_max=k_max
        )
        
        if factor_k_base is None:
            return None
        
        # Si no hay información de comportamiento, retornar Factor K base
        if calidad_clasificacion is None and not validated_classes:
            return factor_k_base
        
        # Calcular ajuste basado en calidad de clasificación
        ajuste = 1.0
        
        # Ajuste 1: Calidad de clasificación
        if calidad_clasificacion is not None:
            # Si la calidad es baja (< 0.7), el Factor K necesita más ajuste
            # Calidad alta (> 0.9) = menos ajuste necesario
            if calidad_clasificacion < 0.7:
                # Clasificación de baja calidad: Factor K necesita más corrección
                ajuste *= (1.0 + (0.7 - calidad_clasificacion) * 0.1)  # Hasta 3% más ajuste
                logger.info(
                    f"[FACTOR_K_COMPORTAMIENTO] Calidad baja ({calidad_clasificacion:.2f}), "
                    f"ajuste aplicado: {ajuste:.4f}"
                )
            elif calidad_clasificacion > 0.9:
                # Clasificación de alta calidad: Factor K más confiable
                ajuste *= (1.0 - (calidad_clasificacion - 0.9) * 0.05)  # Hasta 0.5% menos ajuste
                logger.info(
                    f"[FACTOR_K_COMPORTAMIENTO] Calidad alta ({calidad_clasificacion:.2f}), "
                    f"ajuste aplicado: {ajuste:.4f}"
                )
        
        # Ajuste 2: Correcciones de clasificación
        if validated_classes and yolo_classes:
            total_tracks = len(yolo_classes)
            if total_tracks > 0:
                correcciones = sum(
                    1 for tid in yolo_classes.keys()
                    if validated_classes.get(tid) != yolo_classes.get(tid)
                )
                tasa_correccion = correcciones / total_tracks
                
                # Si hay muchas correcciones, la clasificación YOLO es menos confiable
                # Factor K necesita más ajuste
                if tasa_correccion > 0.2:  # Más del 20% de correcciones
                    ajuste_extra = 1.0 + (tasa_correccion - 0.2) * 0.15  # Hasta 12% más ajuste
                    ajuste *= ajuste_extra
                    logger.info(
                        f"[FACTOR_K_COMPORTAMIENTO] Tasa de corrección alta ({tasa_correccion:.2%}), "
                        f"ajuste extra: {ajuste_extra:.4f}"
                    )
                elif tasa_correccion < 0.05:  # Menos del 5% de correcciones
                    ajuste_extra = 1.0 - (0.05 - tasa_correccion) * 0.1  # Hasta 0.5% menos ajuste
                    ajuste *= ajuste_extra
                    logger.info(
                        f"[FACTOR_K_COMPORTAMIENTO] Tasa de corrección baja ({tasa_correccion:.2%}), "
                        f"ajuste extra: {ajuste_extra:.4f}"
                    )
        
        # Aplicar ajuste al Factor K
        factor_k_ajustado = factor_k_base * ajuste
        
        # Aplicar clipping
        factor_k_final = max(k_min, min(k_max, factor_k_ajustado))
        
        if factor_k_final != factor_k_base:
            logger.info(
                f"[FACTOR_K_COMPORTAMIENTO] Factor K ajustado: "
                f"{factor_k_base:.4f} → {factor_k_final:.4f} "
                f"(ajuste: {ajuste:.4f})"
            )
        else:
            logger.info(
                f"[FACTOR_K_COMPORTAMIENTO] Factor K sin ajuste: {factor_k_base:.4f}"
            )
        
        return factor_k_final
    
    def calcular_factor_k_por_patron_comportamiento(
        self,
        aforo_ia_por_patron: Dict[str, int],
        aforo_manual_por_patron: Dict[str, int],
        umbral_minimo: int = 30,
        k_min: float = 0.7,
        k_max: float = 1.5
    ) -> Dict[str, Optional[float]]:
        """
        Calcula Factor K separado por patrón de comportamiento
        
        Args:
            aforo_ia_por_patron: Dict {patron: conteo_ia}
            aforo_manual_por_patron: Dict {patron: conteo_manual}
            umbral_minimo: Umbral mínimo
            k_min: Valor mínimo
            k_max: Valor máximo
            
        Returns:
            Dict {patron: factor_k}
        """
        factores_k = {}
        
        for patron in set(list(aforo_ia_por_patron.keys()) + list(aforo_manual_por_patron.keys())):
            aforo_ia = aforo_ia_por_patron.get(patron, 0)
            aforo_manual = aforo_manual_por_patron.get(patron, 0)
            
            if aforo_ia > 0 and aforo_manual > 0:
                factor_k = self.calcular_factor_k(
                    aforo_ia,
                    aforo_manual,
                    umbral_minimo=umbral_minimo,
                    k_min=k_min,
                    k_max=k_max
                )
                factores_k[patron] = factor_k
                
                if factor_k:
                    logger.info(
                        f"[FACTOR_K_PATRON] Patrón '{patron}': "
                        f"K={factor_k:.4f} (IA={aforo_ia}, Manual={aforo_manual})"
                    )
        
        return factores_k
    
    def calcular_calidad_clasificacion_promedio(
        self,
        validation_results: Dict[int, Tuple[int, float, Dict]]
    ) -> float:
        """
        Calcula la calidad promedio de clasificación desde resultados de validación
        
        Args:
            validation_results: Dict {track_id: (validated_class, confidence, details)}
            
        Returns:
            Calidad promedio (0-1)
        """
        if not validation_results:
            return 1.0  # Sin validación, asumir calidad perfecta
        
        confidences = []
        for track_id, (validated_class, confidence, details) in validation_results.items():
            confidences.append(confidence)
        
        if not confidences:
            return 1.0
        
        calidad_promedio = sum(confidences) / len(confidences)
        return float(calidad_promedio)
