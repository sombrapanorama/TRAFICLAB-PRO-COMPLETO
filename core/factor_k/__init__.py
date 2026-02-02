"""
Módulo de Factor K - Sistema de Calibración y Validación
========================================================

Este módulo contiene las herramientas para calcular y validar el Factor K,
que es el multiplicador de corrección que ajusta el conteo de la IA para
que coincida con el aforo manual real.

Factor K = Aforo Manual Real / Aforo IA Crudo
"""

from .factor_k_calibrator import FactorKCalibrator
from .aforo_validator import AforoValidator
from .report_generator import ReportGenerator
from .event_exporter import EventExporter

__all__ = ['FactorKCalibrator', 'AforoValidator', 'ReportGenerator', 'EventExporter']
