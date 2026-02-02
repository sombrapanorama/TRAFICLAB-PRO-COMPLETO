"""
Calculador de Factor K
======================

Calcula el Factor K que corrige la diferencia entre el conteo de la IA
y el aforo manual real.

Factor K = Aforo Manual Real / Aforo IA Crudo
"""

import logging
from typing import Dict, List, Tuple, Optional
from statistics import mean, stdev
import numpy as np

logger = logging.getLogger(__name__)


class FactorKCalibrator:
    """
    Calcula y aplica el Factor K para calibrar conteos de IA
    """
    
    def calcular_factor_k(self, aforo_ia_crudo: int, aforo_manual_real: int, 
                         umbral_minimo: int = 30, k_min: float = 0.7, k_max: float = 1.5) -> Optional[float]:
        """
        Calcula el Factor K con umbrales mínimos y clipping
        
        Args:
            aforo_ia_crudo: Conteo de la IA sin calibrar
            aforo_manual_real: Aforo manual de referencia
            umbral_minimo: Umbral mínimo de aforo IA para calcular K (default: 30)
            k_min: Valor mínimo permitido para K (default: 0.7)
            k_max: Valor máximo permitido para K (default: 1.5)
            
        Returns:
            Factor K o None si no se puede calcular
        """
        if aforo_ia_crudo == 0:
            logger.warning("Aforo IA crudo es 0, no se puede calcular Factor K")
            return None
        
        if aforo_ia_crudo < umbral_minimo:
            logger.warning(f"Aforo IA crudo ({aforo_ia_crudo}) es menor que umbral mínimo ({umbral_minimo}), no se calcula Factor K")
            return None
        
        factor_k = aforo_manual_real / aforo_ia_crudo
        
        # Aplicar clipping
        factor_k_clipped = max(k_min, min(k_max, factor_k))
        if factor_k != factor_k_clipped:
            logger.warning(f"Factor K ajustado por clipping: {factor_k:.4f} → {factor_k_clipped:.4f}")
            factor_k = factor_k_clipped
        
        logger.info(f"Factor K calculado: {factor_k:.4f} ({aforo_manual_real} / {aforo_ia_crudo})")
        return factor_k
    
    def aplicar_factor_k(self, aforo_ia_crudo: int, factor_k: float) -> int:
        """
        Aplica el Factor K al aforo crudo
        
        Args:
            aforo_ia_crudo: Conteo de la IA sin calibrar
            factor_k: Factor K a aplicar
            
        Returns:
            Aforo calibrado
        """
        aforo_calibrado = int(aforo_ia_crudo * factor_k)
        logger.debug(f"Aforo calibrado: {aforo_calibrado} ({aforo_ia_crudo} × {factor_k:.4f})")
        return aforo_calibrado
    
    def calcular_factor_k_por_clase_direccion(self,
                                              entrance_counts: Dict[str, Dict[int, int]],
                                              exit_counts: Dict[str, Dict[int, int]],
                                              aforos_manuales: Dict[str, Dict[int, int]],
                                              umbral_minimo: int = 30,
                                              k_min: float = 0.7,
                                              k_max: float = 1.5) -> Dict[Tuple[str, int], float]:
        """
        Calcula Factor K por clase y dirección usando ponderación por volumen.
        
        K_clase_dir = ∑Manual_clase_dir / ∑Auto_clase_dir
        
        Args:
            entrance_counts: Dict[direccion][class_id] -> conteo de entradas automático
            exit_counts: Dict[direccion][class_id] -> conteo de salidas automático
            aforos_manuales: Dict[direccion][class_id] -> aforo manual de referencia (mismo formato)
            umbral_minimo: Umbral mínimo de aforo automático para calcular K (default: 30)
            k_min: Valor mínimo permitido para K (default: 0.7)
            k_max: Valor máximo permitido para K (default: 1.5)
            
        Returns:
            Dict[(direction, class_id), factor_k] - Factor K por combinación clase+dirección
        """
        factores_k = {}
        
        # Combinar entradas y salidas para obtener totales automáticos por clase+dirección
        for direction in set(list(entrance_counts.keys()) + list(exit_counts.keys())):
            entrance = entrance_counts.get(direction, {})
            exit = exit_counts.get(direction, {})
            manual = aforos_manuales.get(direction, {})
            
            # Obtener todas las clases presentes
            clases = set(list(entrance.keys()) + list(exit.keys()) + list(manual.keys()))
            
            for class_id in clases:
                auto_entrance = entrance.get(class_id, 0)
                auto_exit = exit.get(class_id, 0)
                auto_total = auto_entrance + auto_exit
                
                manual_total = manual.get(class_id, 0)
                
                # Calcular K solo si hay suficiente volumen
                if auto_total >= umbral_minimo and manual_total > 0:
                    factor_k = manual_total / auto_total
                    
                    # Aplicar clipping
                    factor_k_clipped = max(k_min, min(k_max, factor_k))
                    if factor_k != factor_k_clipped:
                        logger.debug(
                            f"K({direction}, {class_id}) ajustado por clipping: "
                            f"{factor_k:.4f} → {factor_k_clipped:.4f}"
                        )
                        factor_k = factor_k_clipped
                    
                    factores_k[(direction, class_id)] = factor_k
                    logger.info(
                        f"K({direction}, clase {class_id}): {factor_k:.4f} "
                        f"({manual_total} manual / {auto_total} auto)"
                    )
                elif auto_total > 0 and auto_total < umbral_minimo:
                    logger.warning(
                        f"K({direction}, clase {class_id}) no calculado: "
                        f"aforo automático ({auto_total}) < umbral mínimo ({umbral_minimo})"
                    )
                elif auto_total == 0:
                    logger.warning(
                        f"K({direction}, clase {class_id}) no calculado: aforo automático es 0"
                    )
        
        return factores_k
    
    def aplicar_factor_k_por_clase_direccion(self,
                                             entrance_counts: Dict[str, Dict[int, int]],
                                             exit_counts: Dict[str, Dict[int, int]],
                                             factores_k: Dict[Tuple[str, int], float]) -> Tuple[Dict[str, Dict[int, int]], Dict[str, Dict[int, int]]]:
        """
        Aplica Factor K específico por clase+dirección a los conteos.
        
        Args:
            entrance_counts: Dict[direccion][class_id] -> conteo de entradas crudo
            exit_counts: Dict[direccion][class_id] -> conteo de salidas crudo
            factores_k: Dict[(direction, class_id), factor_k] - Factores K por combinación
            
        Returns:
            Tuple[entrance_counts_calibrado, exit_counts_calibrado]
        """
        entrance_calibrado = {}
        exit_calibrado = {}
        
        # Calibrar entradas
        for direction, class_counts in entrance_counts.items():
            entrance_calibrado[direction] = {}
            for class_id, count_crudo in class_counts.items():
                key = (direction, class_id)
                if key in factores_k:
                    count_calibrado = int(count_crudo * factores_k[key])
                    entrance_calibrado[direction][class_id] = count_calibrado
                    logger.debug(
                        f"Entrada({direction}, clase {class_id}): "
                        f"{count_crudo} × {factores_k[key]:.4f} = {count_calibrado}"
                    )
                else:
                    # Si no hay K específico, mantener valor original
                    entrance_calibrado[direction][class_id] = count_crudo
                    logger.warning(
                        f"Entrada({direction}, clase {class_id}): sin K específico, manteniendo valor original"
                    )
        
        # Calibrar salidas
        for direction, class_counts in exit_counts.items():
            exit_calibrado[direction] = {}
            for class_id, count_crudo in class_counts.items():
                key = (direction, class_id)
                if key in factores_k:
                    count_calibrado = int(count_crudo * factores_k[key])
                    exit_calibrado[direction][class_id] = count_calibrado
                    logger.debug(
                        f"Salida({direction}, clase {class_id}): "
                        f"{count_crudo} × {factores_k[key]:.4f} = {count_calibrado}"
                    )
                else:
                    # Si no hay K específico, mantener valor original
                    exit_calibrado[direction][class_id] = count_crudo
                    logger.warning(
                        f"Salida({direction}, clase {class_id}): sin K específico, manteniendo valor original"
                    )
        
        return entrance_calibrado, exit_calibrado
    
    def calibrar_movimientos(self, 
                             line_entrance_counts: Dict[str, Dict[int, int]],
                             line_exit_counts: Dict[str, Dict[int, int]],
                             factor_k: float,
                             aforo_total_calibrado: int) -> Tuple[Dict[str, Dict[int, int]], Dict[str, Dict[int, int]]]:
        """
        Calibra los movimientos (entradas/salidas) proporcionalmente después de calcular el Factor K.
        
        Primero se calibra el total, luego se distribuyen proporcionalmente las entradas y salidas
        manteniendo la relación original entre ellas.
        
        Args:
            line_entrance_counts: Dict[direccion][class_id] -> conteo de entradas crudo
            line_exit_counts: Dict[direccion][class_id] -> conteo de salidas crudo
            factor_k: Factor K calculado con totales
            aforo_total_calibrado: Aforo total calibrado (debe coincidir con aforo manual)
            
        Returns:
            Tuple[line_entrance_counts_calibrado, line_exit_counts_calibrado]
        """
        # Calcular totales crudos de entradas y salidas
        total_entradas_crudo = sum(
            sum(counts.values()) 
            for counts in line_entrance_counts.values()
        )
        total_salidas_crudo = sum(
            sum(counts.values()) 
            for counts in line_exit_counts.values()
        )
        total_movimientos_crudo = total_entradas_crudo + total_salidas_crudo
        
        if total_movimientos_crudo == 0:
            logger.warning("No hay movimientos para calibrar")
            return line_entrance_counts.copy(), line_exit_counts.copy()
        
        # Calcular proporciones de entradas y salidas
        proporcion_entradas = total_entradas_crudo / total_movimientos_crudo if total_movimientos_crudo > 0 else 0.5
        proporcion_salidas = total_salidas_crudo / total_movimientos_crudo if total_movimientos_crudo > 0 else 0.5
        
        # Distribuir el aforo total calibrado proporcionalmente
        total_entradas_calibrado = int(aforo_total_calibrado * proporcion_entradas)
        total_salidas_calibrado = aforo_total_calibrado - total_entradas_calibrado  # Asegurar que sumen exactamente
        
        logger.info(
            f"Calibrando movimientos: Entradas {total_entradas_crudo}→{total_entradas_calibrado}, "
            f"Salidas {total_salidas_crudo}→{total_salidas_calibrado} "
            f"(proporción: {proporcion_entradas:.2%}/{proporcion_salidas:.2%})"
        )
        
        # Calibrar entradas y salidas por dirección y clase
        entrance_counts_calibrado = {}
        exit_counts_calibrado = {}
        
        # Calibrar entradas
        for direction, class_counts in line_entrance_counts.items():
            entrance_counts_calibrado[direction] = {}
            total_direccion_entradas = sum(class_counts.values())
            
            if total_direccion_entradas > 0:
                # Calcular cuántas entradas calibradas corresponden a esta dirección
                # Mantener la proporción de esta dirección respecto al total
                proporcion_direccion = total_direccion_entradas / total_entradas_crudo if total_entradas_crudo > 0 else 0
                entradas_direccion_calibrado = int(total_entradas_calibrado * proporcion_direccion)
                
                # Distribuir entre clases manteniendo proporciones
                for class_id, count_crudo in class_counts.items():
                    proporcion_clase = count_crudo / total_direccion_entradas if total_direccion_entradas > 0 else 0
                    count_calibrado = int(entradas_direccion_calibrado * proporcion_clase)
                    entrance_counts_calibrado[direction][class_id] = count_calibrado
        
        # Calibrar salidas
        for direction, class_counts in line_exit_counts.items():
            exit_counts_calibrado[direction] = {}
            total_direccion_salidas = sum(class_counts.values())
            
            if total_direccion_salidas > 0:
                # Calcular cuántas salidas calibradas corresponden a esta dirección
                proporcion_direccion = total_direccion_salidas / total_salidas_crudo if total_salidas_crudo > 0 else 0
                salidas_direccion_calibrado = int(total_salidas_calibrado * proporcion_direccion)
                
                # Distribuir entre clases manteniendo proporciones
                for class_id, count_crudo in class_counts.items():
                    proporcion_clase = count_crudo / total_direccion_salidas if total_direccion_salidas > 0 else 0
                    count_calibrado = int(salidas_direccion_calibrado * proporcion_clase)
                    exit_counts_calibrado[direction][class_id] = count_calibrado
        
        # Verificar que la suma coincida (ajustar diferencias por redondeo)
        suma_entradas = sum(sum(counts.values()) for counts in entrance_counts_calibrado.values())
        suma_salidas = sum(sum(counts.values()) for counts in exit_counts_calibrado.values())
        suma_total = suma_entradas + suma_salidas
        
        if suma_total != aforo_total_calibrado:
            diferencia = aforo_total_calibrado - suma_total
            logger.debug(f"Ajustando diferencia por redondeo: {diferencia} vehículos")
            
            # Ajustar en la dirección con más movimientos para compensar redondeo
            if diferencia != 0:
                # Encontrar la dirección con más entradas o salidas
                max_entradas = 0
                max_direccion_entradas = None
                for direction, counts in entrance_counts_calibrado.items():
                    total = sum(counts.values())
                    if total > max_entradas:
                        max_entradas = total
                        max_direccion_entradas = direction
                
                max_salidas = 0
                max_direccion_salidas = None
                for direction, counts in exit_counts_calibrado.items():
                    total = sum(counts.values())
                    if total > max_salidas:
                        max_salidas = total
                        max_direccion_salidas = direction
                
                # Ajustar proporcionalmente
                if diferencia > 0:
                    if max_direccion_entradas and max_entradas > 0:
                        # Ajustar en la clase más numerosa de esa dirección
                        if entrance_counts_calibrado[max_direccion_entradas]:
                            max_class = max(
                                entrance_counts_calibrado[max_direccion_entradas].items(),
                                key=lambda x: x[1]
                            )[0]
                            entrance_counts_calibrado[max_direccion_entradas][max_class] += diferencia
                    elif max_direccion_salidas and max_salidas > 0:
                        if exit_counts_calibrado[max_direccion_salidas]:
                            max_class = max(
                                exit_counts_calibrado[max_direccion_salidas].items(),
                                key=lambda x: x[1]
                            )[0]
                            exit_counts_calibrado[max_direccion_salidas][max_class] += diferencia
                else:
                    # diferencia < 0, restar
                    if max_direccion_entradas and max_entradas > 0:
                        if entrance_counts_calibrado[max_direccion_entradas]:
                            max_class = max(
                                entrance_counts_calibrado[max_direccion_entradas].items(),
                                key=lambda x: x[1]
                            )[0]
                            entrance_counts_calibrado[max_direccion_entradas][max_class] = max(
                                0, entrance_counts_calibrado[max_direccion_entradas][max_class] + diferencia
                            )
                    elif max_direccion_salidas and max_salidas > 0:
                        if exit_counts_calibrado[max_direccion_salidas]:
                            max_class = max(
                                exit_counts_calibrado[max_direccion_salidas].items(),
                                key=lambda x: x[1]
                            )[0]
                            exit_counts_calibrado[max_direccion_salidas][max_class] = max(
                                0, exit_counts_calibrado[max_direccion_salidas][max_class] + diferencia
                            )
        
        logger.info(
            f"✅ Movimientos calibrados: {suma_entradas} entradas + {suma_salidas} salidas = "
            f"{suma_entradas + suma_salidas} total (objetivo: {aforo_total_calibrado})"
        )
        
        return entrance_counts_calibrado, exit_counts_calibrado
    
    def validar_concordancia(self, aforo_calibrado: int, aforo_manual_real: int, 
                            tolerancia: float = 0.01) -> Tuple[bool, float, float]:
        """
        Valida que el aforo calibrado coincida con el manual
        
        Args:
            aforo_calibrado: Aforo después de aplicar Factor K
            aforo_manual_real: Aforo manual de referencia
            tolerancia: Tolerancia porcentual (default 1%)
            
        Returns:
            (concordancia_exacta, diferencia_absoluta, porcentaje_diferencia)
        """
        diferencia = abs(aforo_calibrado - aforo_manual_real)
        porcentaje_dif = (diferencia / aforo_manual_real * 100) if aforo_manual_real > 0 else 0
        
        concordancia_exacta = (diferencia == 0)
        dentro_tolerancia = porcentaje_dif <= (tolerancia * 100)
        
        if concordancia_exacta:
            logger.info(f"✅ Concordancia exacta: {aforo_calibrado} = {aforo_manual_real}")
        elif dentro_tolerancia:
            logger.info(f"✅ Concordancia dentro de tolerancia: {diferencia} veh ({porcentaje_dif:.2f}%)")
        else:
            logger.warning(f"⚠️ Diferencia fuera de tolerancia: {diferencia} veh ({porcentaje_dif:.2f}%)")
        
        return concordancia_exacta, diferencia, porcentaje_dif
    
    def calcular_factor_k_promedio(self, resultados_validacion: List[Dict]) -> Optional[float]:
        """
        Calcula el Factor K promedio de múltiples ejecuciones
        
        Args:
            resultados_validacion: Lista de resultados de validación
                Cada resultado debe tener: 'aforo_ia_crudo', 'aforo_manual_real'
            
        Returns:
            Factor K promedio o None
        """
        factores_k = []
        
        for resultado in resultados_validacion:
            aforo_ia = resultado.get('aforo_ia_crudo', 0)
            aforo_manual = resultado.get('aforo_manual_real', 0)
            
            if aforo_ia > 0 and aforo_manual > 0:
                factor_k = self.calcular_factor_k(aforo_ia, aforo_manual)
                if factor_k is not None:
                    factores_k.append(factor_k)
        
        if not factores_k:
            logger.warning("No se pudieron calcular factores K")
            return None
        
        factor_k_promedio = mean(factores_k)
        if len(factores_k) > 1:
            factor_k_std = stdev(factores_k)
            logger.info(f"Factor K promedio: {factor_k_promedio:.4f} (std: {factor_k_std:.4f}, n={len(factores_k)})")
        else:
            logger.info(f"Factor K: {factor_k_promedio:.4f}")
        
        return factor_k_promedio
    
    def calcular_factor_k_global_ponderado(self, resultados_validacion: List[Dict],
                                           umbral_minimo: int = 30,
                                           k_min: float = 0.7,
                                           k_max: float = 1.5) -> Optional[float]:
        """
        Calcula Factor K global usando ponderación por volumen en vez de promediar Ks individuales.
        
        K = ∑Manual_total / ∑Auto_total
        
        Esto es más robusto que promediar Ks individuales porque reduce ruido y absorbe
        errores de tracking.
        
        Args:
            resultados_validacion: Lista de resultados de validación
                Cada resultado debe tener: 'aforo_ia_crudo', 'aforo_manual_real'
            umbral_minimo: Umbral mínimo de aforo IA total para calcular K (default: 30)
            k_min: Valor mínimo permitido para K (default: 0.7)
            k_max: Valor máximo permitido para K (default: 1.5)
            
        Returns:
            Factor K global ponderado o None
        """
        suma_auto = 0
        suma_manual = 0
        
        for resultado in resultados_validacion:
            aforo_ia = resultado.get('aforo_ia_crudo', 0)
            aforo_manual = resultado.get('aforo_manual_real', 0)
            
            if aforo_ia > 0 and aforo_manual > 0:
                suma_auto += aforo_ia
                suma_manual += aforo_manual
        
        if suma_auto == 0:
            logger.warning("Suma de aforos automáticos es 0, no se puede calcular Factor K ponderado")
            return None
        
        if suma_auto < umbral_minimo:
            logger.warning(
                f"Suma de aforos automáticos ({suma_auto}) es menor que umbral mínimo ({umbral_minimo}), "
                "no se calcula Factor K ponderado"
            )
            return None
        
        factor_k = suma_manual / suma_auto
        
        # Aplicar clipping
        factor_k_clipped = max(k_min, min(k_max, factor_k))
        if factor_k != factor_k_clipped:
            logger.warning(f"Factor K ponderado ajustado por clipping: {factor_k:.4f} → {factor_k_clipped:.4f}")
            factor_k = factor_k_clipped
        
        logger.info(
            f"Factor K global ponderado: {factor_k:.4f} "
            f"({suma_manual} manual total / {suma_auto} auto total, n={len(resultados_validacion)})"
        )
        
        return factor_k
    
    def generar_reporte_factor_k(self, resultados: List[Dict]) -> Dict:
        """
        Genera reporte completo de Factor K
        
        Args:
            resultados: Lista de resultados de validación
            
        Returns:
            Dict con reporte completo
        """
        reporte = {
            'total_videos': len(resultados),
            'videos_con_factor_k': 0,
            'factores_k': [],
            'factor_k_promedio': None,
            'factor_k_std': None,
            'factor_k_min': None,
            'factor_k_max': None,
            'concordancias_exactas': 0,
            'concordancias_tolerancia': 0,
            'videos': []
        }
        
        factores_k = []
        concordancias_exactas = 0
        concordancias_tolerancia = 0
        
        for resultado in resultados:
            video_info = {
                'video': resultado.get('video', 'unknown'),
                'aforo_ia_crudo': resultado.get('aforo_ia_crudo', 0),
                'aforo_manual_real': resultado.get('aforo_manual_real', 0),
                'factor_k': None,
                'aforo_calibrado': None,
                'concordancia_exacta': False,
                'diferencia': None,
                'porcentaje_diferencia': None
            }
            
            aforo_ia = video_info['aforo_ia_crudo']
            aforo_manual = video_info['aforo_manual_real']
            
            if aforo_ia > 0 and aforo_manual > 0:
                factor_k = self.calcular_factor_k(aforo_ia, aforo_manual)
                if factor_k is not None:
                    video_info['factor_k'] = factor_k
                    factores_k.append(factor_k)
                    reporte['videos_con_factor_k'] += 1
                    
                    aforo_calibrado = self.aplicar_factor_k(aforo_ia, factor_k)
                    video_info['aforo_calibrado'] = aforo_calibrado
                    
                    exacta, diferencia, porcentaje = self.validar_concordancia(
                        aforo_calibrado, aforo_manual
                    )
                    video_info['concordancia_exacta'] = exacta
                    video_info['diferencia'] = diferencia
                    video_info['porcentaje_diferencia'] = porcentaje
                    
                    if exacta:
                        concordancias_exactas += 1
                    elif porcentaje <= 1.0:  # Dentro de 1%
                        concordancias_tolerancia += 1
        
        if factores_k:
            reporte['factores_k'] = factores_k
            reporte['factor_k_promedio'] = mean(factores_k)
            if len(factores_k) > 1:
                reporte['factor_k_std'] = stdev(factores_k)
            reporte['factor_k_min'] = min(factores_k)
            reporte['factor_k_max'] = max(factores_k)
        
        reporte['concordancias_exactas'] = concordancias_exactas
        reporte['concordancias_tolerancia'] = concordancias_tolerancia
        reporte['videos'] = [r for r in resultados]  # Incluir todos los resultados
        
        return reporte
