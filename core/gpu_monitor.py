"""
Monitor de GPU/CUDA
===================

Verifica y monitorea el uso exclusivo de GPU durante el procesamiento.
Detecta si se está usando CPU y detiene la ejecución si es necesario.
"""

import logging
import torch
from typing import Dict, Tuple, Optional, List
from datetime import datetime
import time

logger = logging.getLogger(__name__)


class GPUMonitor:
    """
    Monitor que verifica y fuerza el uso exclusivo de GPU
    """
    
    def __init__(self, device: int = 0, force_gpu: bool = True, stop_on_cpu: bool = True):
        """
        Inicializa el monitor de GPU
        
        Args:
            device: Índice del dispositivo GPU (0, 1, etc.)
            force_gpu: Si True, fuerza uso de GPU
            stop_on_cpu: Si True, detiene ejecución si detecta CPU
        """
        self.device = device
        self.force_gpu = force_gpu
        self.stop_on_cpu = stop_on_cpu
        self.monitoring_active = False
        self.gpu_usage_log: List[Dict] = []
        
    def verify_gpu_available(self) -> Tuple[bool, Optional[str]]:
        """
        Verifica si hay GPU disponible
        
        Returns:
            (disponible, nombre_gpu)
        """
        try:
            if not torch.cuda.is_available():
                return False, None
            
            gpu_name = torch.cuda.get_device_name(self.device)
            return True, gpu_name
        except Exception as e:
            logger.error(f"Error verificando GPU: {e}")
            return False, None
    
    def check_model_on_gpu(self, model) -> bool:
        """
        Verifica que el modelo esté en GPU
        
        Args:
            model: Modelo YOLO
            
        Returns:
            True si está en GPU, False si no
        """
        try:
            if not torch.cuda.is_available():
                return False
            
            # Verificar parámetros del modelo
            if hasattr(model, 'model'):
                # Modelo Ultralytics tiene .model
                for name, param in model.model.named_parameters():
                    if param.device.type != 'cuda':
                        logger.warning(f"[GPU] Parámetro {name} en {param.device.type}, no en GPU")
                        return False
            
            # Verificar memoria GPU
            memory_used = torch.cuda.memory_allocated(self.device) / 1024**2  # MB
            if memory_used > 0:
                logger.info(f"[GPU] ✅ Modelo usando GPU (memoria: {memory_used:.2f} MB)")
                return True
            else:
                logger.warning(f"[GPU] ⚠️ No se detectó uso de memoria GPU")
                return False
                
        except Exception as e:
            logger.error(f"[GPU] Error verificando modelo en GPU: {e}")
            return False
    
    def start_monitoring(self):
        """Inicia el monitoreo de GPU"""
        self.monitoring_active = True
        self.gpu_usage_log = []
        logger.info("[GPU] Monitoreo iniciado")
    
    def stop_monitoring(self):
        """Detiene el monitoreo de GPU"""
        self.monitoring_active = False
        logger.info("[GPU] Monitoreo detenido")
    
    def log_gpu_status(self) -> Dict:
        """
        Registra el estado actual de GPU
        
        Returns:
            Dict con información de GPU
        """
        status = {
            'timestamp': datetime.now().isoformat(),
            'cuda_available': torch.cuda.is_available(),
            'device': self.device,
            'memory_allocated_mb': 0,
            'memory_reserved_mb': 0,
            'memory_total_mb': 0,
            'gpu_name': None
        }
        
        if torch.cuda.is_available():
            try:
                status['gpu_name'] = torch.cuda.get_device_name(self.device)
                status['memory_allocated_mb'] = torch.cuda.memory_allocated(self.device) / 1024**2
                status['memory_reserved_mb'] = torch.cuda.memory_reserved(self.device) / 1024**2
                props = torch.cuda.get_device_properties(self.device)
                status['memory_total_mb'] = props.total_memory / 1024**2
            except Exception as e:
                logger.error(f"Error obteniendo información de GPU: {e}")
        
        if self.monitoring_active:
            self.gpu_usage_log.append(status)
        
        return status
    
    def verify_and_force_gpu(self) -> Tuple[bool, str]:
        """
        Verifica GPU disponible y fuerza su uso
        
        Returns:
            (éxito, mensaje)
        """
        if not self.force_gpu:
            return True, "GPU no forzado (modo permitido)"
        
        disponible, nombre = self.verify_gpu_available()
        
        if not disponible:
            mensaje = "GPU no disponible"
            if self.stop_on_cpu:
                logger.error(f"[GPU] ❌ {mensaje} - Deteniendo ejecución")
                raise RuntimeError(f"{mensaje}. Se requiere GPU para continuar.")
            else:
                logger.warning(f"[GPU] ⚠️ {mensaje} - Continuando con CPU")
                return False, mensaje
        
        logger.info(f"[GPU] ✅ GPU disponible: {nombre}")
        return True, f"GPU disponible: {nombre}"
    
    def get_gpu_summary(self) -> Dict:
        """
        Obtiene resumen del uso de GPU durante el monitoreo
        
        Returns:
            Dict con estadísticas de GPU
        """
        if not self.gpu_usage_log:
            return {
                'total_logs': 0,
                'gpu_used': False,
                'avg_memory_mb': 0,
                'max_memory_mb': 0
            }
        
        memory_values = [log['memory_allocated_mb'] for log in self.gpu_usage_log if log['cuda_available']]
        
        return {
            'total_logs': len(self.gpu_usage_log),
            'gpu_used': any(log['cuda_available'] for log in self.gpu_usage_log),
            'avg_memory_mb': sum(memory_values) / len(memory_values) if memory_values else 0,
            'max_memory_mb': max(memory_values) if memory_values else 0,
            'gpu_name': self.gpu_usage_log[0].get('gpu_name') if self.gpu_usage_log else None
        }
