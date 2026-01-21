"""
Mapeo de Clases YOLO a Categorías de Ingeniería de Tráfico
"""

import logging
from typing import Dict, Optional

logger = logging.getLogger(__name__)


class VehicleClassMapper:
    """
    Mapea clases YOLO a categorías estándar de ingeniería de tráfico
    """
    
    def __init__(self):
        """Inicializa el mapeador"""
        # Mapeo de clases YOLO comunes a categorías de aforo
        self.class_mapping = {
            # Autos (vehículos livianos)
            'car': 'AUTOS',
            'auto': 'AUTOS',
            'vehicle': 'AUTOS',
            'carro': 'AUTOS',
            'automovil': 'AUTOS',
            'automóvil': 'AUTOS',
            'autos': 'AUTOS',
            'vehiculo': 'AUTOS',
            'vehículo': 'AUTOS',
            
            # Buses
            'bus': 'BUSES',
            'micro': 'BUSES',
            'microbus': 'BUSES',
            'autobus': 'BUSES',
            'autobús': 'BUSES',
            'buses': 'BUSES',
            
            # Camiones
            'truck': 'CAMIONES',
            'camion': 'CAMIONES',
            'camión': 'CAMIONES',
            'camioneta': 'CAMIONES',
            'pickup': 'CAMIONES',
            'camiones': 'CAMIONES',
            
            # Motos
            'motorcycle': 'MOTOS',
            'moto': 'MOTOS',
            'motocicleta': 'MOTOS',
            'motocicletas': 'MOTOS',
            
            # Bicicletas
            'bicycle': 'BICICLETAS',
            'bicicleta': 'BICICLETAS',
            'bike': 'BICICLETAS',
            'ciclista': 'BICICLETAS',
            'ciclistas': 'BICICLETAS',
            
            # Peatones
            'person': 'PEATONES',
            'persona': 'PEATONES',
            'personas': 'PEATONES',
            'pedestrian': 'PEATONES',
            'peaton': 'PEATONES',
            'peatón': 'PEATONES',
            'peatones': 'PEATONES',
            'people': 'PEATONES',
            
            # Otros (se clasifican como AUTOS por defecto)
            'unknown': 'AUTOS',
            'other': 'AUTOS'
        }
        
        # Mapeo por ID de clase (tu dataset data.yaml):
        # 0 Auto, 1 Bus, 2 Camion, 3 Ciclista, 4 Moto, 5 Peaton
        self.id_mapping = {
            0: 'AUTOS',
            1: 'BUSES',
            2: 'CAMIONES',
            3: 'BICICLETAS',
            4: 'MOTOS',
            5: 'PEATONES',
        }
    
    def map_to_engineering_class(self, class_id: int, class_name: str = "") -> str:
        """
        Mapea una clase YOLO a categoría de ingeniería
        
        Args:
            class_id: ID numérico de la clase
            class_name: Nombre de la clase (opcional)
            
        Returns:
            Categoría de ingeniería
        """
        # Intentar por nombre primero (más preciso)
        if class_name:
            class_name_lower = class_name.lower().strip()
            
            # Buscar coincidencia exacta
            if class_name_lower in self.class_mapping:
                return self.class_mapping[class_name_lower]
            
            # Buscar coincidencia parcial
            for key, value in self.class_mapping.items():
                if key in class_name_lower or class_name_lower in key:
                    return value
        
        # Intentar por ID
        if class_id in self.id_mapping:
            return self.id_mapping[class_id]
        
        # Por defecto (clasificar como AUTOS)
        logger.debug(f"Clase no mapeada: ID={class_id}, Name={class_name}. Usando 'AUTOS'")
        return 'AUTOS'
    
    def add_custom_mapping(self, class_id: int, class_name: str, 
                          engineering_class: str):
        """
        Agrega un mapeo personalizado
        
        Args:
            class_id: ID de la clase
            class_name: Nombre de la clase
            engineering_class: Categoría de ingeniería
        """
        if class_name:
            self.class_mapping[class_name.lower()] = engineering_class
        if class_id is not None:
            self.id_mapping[class_id] = engineering_class
        
        logger.info(f"Mapeo personalizado agregado: {class_name} ({class_id}) -> {engineering_class}")
    
    def get_all_mappings(self) -> Dict:
        """
        Obtiene todos los mapeos
        
        Returns:
            Dict con mapeos por nombre e ID
        """
        return {
            'by_name': self.class_mapping.copy(),
            'by_id': self.id_mapping.copy()
        }
