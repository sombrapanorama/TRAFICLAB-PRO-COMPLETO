"""
Gestor de Zonas de Conteo RILSA
Gestiona líneas, polígonos y pares entrada/salida para análisis de tráfico
"""

import json
import logging
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass

try:
    from shapely.geometry import LineString, Polygon, Point
    SHAPELY_AVAILABLE = True
except ImportError:
    SHAPELY_AVAILABLE = False
    logging.warning("shapely no disponible. ZoneManager deshabilitado.")

logger = logging.getLogger(__name__)


@dataclass
class Zone:
    """Representa una zona de conteo"""
    zone_id: str
    zone_type: str  # 'line', 'polygon', 'entry_exit_pair', 'entry_line', 'exit_line'
    name: str
    geometry: any  # Shapely geometry
    points: List[Tuple[float, float]]  # Puntos originales
    metadata: Dict = None
    
    def is_entry_line(self) -> bool:
        """Verifica si es una línea de entrada"""
        return (self.zone_type == 'entry_line' or 
                (self.zone_type == 'line' and 
                 ('entrada' in self.name.lower() or 'entry' in self.name.lower())))
    
    def is_exit_line(self) -> bool:
        """Verifica si es una línea de salida"""
        return (self.zone_type == 'exit_line' or 
                (self.zone_type == 'line' and 
                 ('salida' in self.name.lower() or 'exit' in self.name.lower())))


class ZoneManager:
    """
    Gestor de zonas de conteo para análisis RILSA
    """
    
    def __init__(self, config_path: Optional[Path] = None):
        """
        Inicializa el gestor de zonas
        
        Args:
            config_path: Ruta al archivo de configuración de zonas
        """
        if not SHAPELY_AVAILABLE:
            raise ImportError("shapely no está instalado. Instala con: pip install shapely")
        
        # Ruta de configuración
        if config_path is None:
            project_root = Path(__file__).parent.parent
            config_path = project_root / "zones_config.json"
        
        self.config_path = Path(config_path)
        self.zones: Dict[str, Zone] = {}
        
        # Inicializar líneas predefinidas
        self._initialize_predefined_lines()
        
        # Cargar zonas si existe configuración
        if self.config_path.exists():
            self.load_zones()
        
        logger.info(f"ZoneManager inicializado. {len(self.zones)} zonas cargadas.")
    
    def _initialize_predefined_lines(self):
        """Inicializa líneas predefinidas de entrada y salida"""
        predefined_lines = [
            # Líneas de entrada
            ("entrada_norte", "Línea Entrada Norte", "entry_line", "Norte"),
            ("entrada_sur", "Línea Entrada Sur", "entry_line", "Sur"),
            ("entrada_este", "Línea Entrada Este", "entry_line", "Este"),
            ("entrada_oeste", "Línea Entrada Oeste", "entry_line", "Oeste"),
            # Líneas de salida
            ("salida_norte", "Línea Salida Norte", "exit_line", "Norte"),
            ("salida_sur", "Línea Salida Sur", "exit_line", "Sur"),
            ("salida_este", "Línea Salida Este", "exit_line", "Este"),
            ("salida_oeste", "Línea Salida Oeste", "exit_line", "Oeste"),
        ]
        
        for zone_id, name, zone_type, direction in predefined_lines:
            # Crear línea temporal (será actualizada cuando se configure)
            # Por defecto, línea horizontal en el centro
            if zone_id not in self.zones:
                try:
                    if SHAPELY_AVAILABLE:
                        # Línea temporal (será reemplazada cuando se configure)
                        temp_line = LineString([(0, 0), (100, 0)])
                        zone = Zone(
                            zone_id=zone_id,
                            zone_type=zone_type,
                            name=name,
                            geometry=temp_line,
                            points=[(0, 0), (100, 0)],
                            metadata={
                                'direction': direction,
                                'predefined': True,
                                'configured': False
                            }
                        )
                        self.zones[zone_id] = zone
                except Exception as e:
                    logger.warning(f"Error al inicializar línea predefinida {zone_id}: {e}")
    
    def get_entry_lines(self) -> Dict[str, Zone]:
        """Obtiene todas las líneas de entrada"""
        return self.get_entry_lines_filtered(include_disabled=False)
    
    def get_exit_lines(self) -> Dict[str, Zone]:
        """Obtiene todas las líneas de salida"""
        return self.get_exit_lines_filtered(include_disabled=False)

    def get_entry_lines_filtered(self, include_disabled: bool = False) -> Dict[str, Zone]:
        """Obtiene líneas de entrada (opcionalmente incluyendo deshabilitadas)."""
        result: Dict[str, Zone] = {}
        for zone_id, zone in self.zones.items():
            if not zone.is_entry_line():
                continue
            enabled = True
            if zone.metadata is not None:
                enabled = zone.metadata.get('enabled', True)
            if (not include_disabled) and (not enabled):
                continue
            result[zone_id] = zone
        return result

    def get_exit_lines_filtered(self, include_disabled: bool = False) -> Dict[str, Zone]:
        """Obtiene líneas de salida (opcionalmente incluyendo deshabilitadas)."""
        result: Dict[str, Zone] = {}
        for zone_id, zone in self.zones.items():
            if not zone.is_exit_line():
                continue
            enabled = True
            if zone.metadata is not None:
                enabled = zone.metadata.get('enabled', True)
            if (not include_disabled) and (not enabled):
                continue
            result[zone_id] = zone
        return result

    def set_zone_enabled(self, zone_id: str, enabled: bool) -> bool:
        """Activa/desactiva una zona (para conteo)."""
        zone = self.zones.get(zone_id)
        if not zone:
            return False
        if zone.metadata is None:
            zone.metadata = {}
        zone.metadata['enabled'] = bool(enabled)
        return True

    # -------------------------
    # Polígonos direccionales (N/S/E/O) para OD
    # -------------------------
    def get_direction_polygons_filtered(self, include_disabled: bool = False) -> Dict[str, Zone]:
        """
        Retorna polígonos usados para OD (un polígono por brazo/dirección).
        Se filtra por metadata.direction y metadata.enabled/configured.
        """
        result: Dict[str, Zone] = {}
        for zone_id, zone in self.zones.items():
            if zone.zone_type != 'polygon':
                continue
            md = zone.metadata or {}
            direction = (md.get('direction') or '').strip().capitalize()
            if direction not in ['Norte', 'Sur', 'Este', 'Oeste']:
                continue
            enabled = md.get('enabled', True)
            configured = md.get('configured', len(zone.points) >= 3)
            if not include_disabled and not enabled:
                continue
            if not configured or not zone.points or len(zone.points) < 3:
                continue
            result[zone_id] = zone
        return result

    def create_custom_direction_polygon(self, direction: str, name: Optional[str] = None) -> str:
        """Crea un polígono direccional (sin configurar) y retorna su zone_id."""
        direction_norm = (direction or "Custom").strip().capitalize()
        base_id = f"zona_{direction_norm.lower()}"
        zone_id = self._generate_unique_zone_id(base_id)
        display_name = name or f"Zona {direction_norm} {zone_id.split('_')[-1] if '_' in zone_id else ''}".strip()

        # Geometría temporal; puntos vacíos => no se usa para conteo hasta configurar
        temp_poly = Polygon([(0, 0), (100, 0), (100, 100)])
        zone = Zone(
            zone_id=zone_id,
            zone_type='polygon',
            name=display_name,
            geometry=temp_poly,
            points=[],
            metadata={
                'direction': direction_norm,
                'predefined': False,
                'configured': False,
                'enabled': True
            }
        )
        self.zones[zone_id] = zone
        logger.info(f"Nueva zona poligonal direccional creada: {zone_id} ({display_name})")
        return zone_id

    def configure_polygon(self, zone_id: str, vertices: List[Tuple[float, float]]) -> bool:
        """Configura/actualiza un polígono existente con sus vértices."""
        if zone_id not in self.zones:
            logger.error(f"Polígono no encontrado: {zone_id}")
            return False
        zone = self.zones[zone_id]
        if zone.zone_type != 'polygon':
            logger.error(f"Zona {zone_id} no es un polígono (tipo: {zone.zone_type})")
            return False
        if len(vertices) < 3:
            logger.error("Un polígono necesita al menos 3 vértices")
            return False
        try:
            if vertices[0] != vertices[-1]:
                vertices = vertices + [vertices[0]]
            poly = Polygon(vertices)
            if not poly.is_valid:
                poly = poly.buffer(0)
            zone.geometry = poly
            zone.points = vertices[:-1] if vertices[0] == vertices[-1] else vertices
            if zone.metadata is None:
                zone.metadata = {}
            zone.metadata['configured'] = True
            zone.metadata.setdefault('enabled', True)
            logger.info(f"Polígono configurado: {zone_id} ({zone.name})")
            return True
        except Exception as e:
            logger.error(f"Error al configurar polígono {zone_id}: {e}", exc_info=True)
            return False

    def delete_all_custom_entry_exit_lines(self) -> int:
        """
        Elimina todas las líneas de entrada/salida creadas por el usuario (no predefinidas).
        Retorna cuántas fueron eliminadas.
        """
        to_delete = []
        for zone_id, zone in self.zones.items():
            if zone.zone_type not in ['entry_line', 'exit_line']:
                continue
            is_predefined = bool(zone.metadata.get('predefined', False)) if zone.metadata else False
            if not is_predefined:
                to_delete.append(zone_id)
        for zone_id in to_delete:
            self.zones.pop(zone_id, None)
        if to_delete:
            logger.info(f"Eliminadas {len(to_delete)} líneas custom (entry/exit).")
        return len(to_delete)

    def _generate_unique_zone_id(self, base_id: str) -> str:
        """Genera un zone_id único agregando sufijo incremental."""
        if base_id not in self.zones:
            return base_id
        i = 2
        while f"{base_id}_{i}" in self.zones:
            i += 1
        return f"{base_id}_{i}"

    def create_custom_entry_line(self, direction: str, name: Optional[str] = None) -> str:
        """Crea una nueva línea de entrada (sin configurar) y retorna su zone_id."""
        direction_norm = (direction or "Custom").strip().capitalize()
        base_id = f"entrada_{direction_norm.lower()}"
        zone_id = self._generate_unique_zone_id(base_id)
        display_name = name or f"Línea Entrada {direction_norm} {zone_id.split('_')[-1] if '_' in zone_id else ''}".strip()

        # Crear geometría temporal; puntos vacíos => no se usa para conteo hasta configurar
        temp_line = LineString([(0, 0), (100, 0)])
        zone = Zone(
            zone_id=zone_id,
            zone_type='entry_line',
            name=display_name,
            geometry=temp_line,
            points=[],
            metadata={
                'direction': direction_norm,
                'predefined': False,
                'configured': False,
                'enabled': True
            }
        )
        self.zones[zone_id] = zone
        logger.info(f"Nueva línea de entrada creada: {zone_id} ({display_name})")
        return zone_id

    def create_custom_exit_line(self, direction: str, name: Optional[str] = None) -> str:
        """Crea una nueva línea de salida (sin configurar) y retorna su zone_id."""
        direction_norm = (direction or "Custom").strip().capitalize()
        base_id = f"salida_{direction_norm.lower()}"
        zone_id = self._generate_unique_zone_id(base_id)
        display_name = name or f"Línea Salida {direction_norm} {zone_id.split('_')[-1] if '_' in zone_id else ''}".strip()

        temp_line = LineString([(0, 0), (100, 0)])
        zone = Zone(
            zone_id=zone_id,
            zone_type='exit_line',
            name=display_name,
            geometry=temp_line,
            points=[],
            metadata={
                'direction': direction_norm,
                'predefined': False,
                'configured': False,
                'enabled': True
            }
        )
        self.zones[zone_id] = zone
        logger.info(f"Nueva línea de salida creada: {zone_id} ({display_name})")
        return zone_id
    
    def configure_predefined_line(self, zone_id: str, points: List[Tuple[float, float]]) -> bool:
        """
        Configura los puntos de una línea predefinida
        
        Args:
            zone_id: ID de la línea predefinida
            points: Lista de puntos [(x1, y1), (x2, y2)]
            
        Returns:
            True si se configuró correctamente
        """
        if zone_id not in self.zones:
            logger.error(f"Línea predefinida no encontrada: {zone_id}")
            return False
        
        if len(points) < 2:
            logger.error("Una línea necesita al menos 2 puntos")
            return False
        
        try:
            zone = self.zones[zone_id]
            line = LineString(points)
            
            # Actualizar la zona
            zone.geometry = line
            zone.points = points
            if zone.metadata:
                zone.metadata['configured'] = True
            else:
                zone.metadata = {'configured': True}
            
            logger.info(f"Línea predefinida configurada: {zone_id} ({zone.name})")
            return True
            
        except Exception as e:
            logger.error(f"Error al configurar línea predefinida: {e}")
            return False
    
    def add_line_zone(self, zone_id: str, points: List[Tuple[float, float]], 
                     name: str = "", direction: str = "bidirectional") -> bool:
        """
        Agrega una zona de línea (para cruces)
        
        Args:
            zone_id: ID único de la zona
            points: Lista de [(x1, y1), (x2, y2)] - mínimo 2 puntos
            name: Nombre descriptivo de la zona
            direction: 'bidirectional', 'forward', 'backward'
            
        Returns:
            True si se agregó correctamente
        """
        if len(points) < 2:
            logger.error("Una línea necesita al menos 2 puntos")
            return False
        
        try:
            line = LineString(points)
            
            zone = Zone(
                zone_id=zone_id,
                zone_type='line',
                name=name or zone_id,
                geometry=line,
                points=points,
                metadata={'direction': direction}
            )
            
            self.zones[zone_id] = zone
            logger.info(f"Zona de línea agregada: {zone_id} ({name})")
            return True
            
        except Exception as e:
            logger.error(f"Error al agregar zona de línea: {e}")
            return False
    
    def add_polygon_zone(self, zone_id: str, vertices: List[Tuple[float, float]], 
                        name: str = "") -> bool:
        """
        Agrega una zona poligonal (para áreas de conteo)
        
        Args:
            zone_id: ID único de la zona
            vertices: Lista de vértices [(x1, y1), (x2, y2), ...] - mínimo 3 puntos
            name: Nombre descriptivo de la zona
            
        Returns:
            True si se agregó correctamente
        """
        if len(vertices) < 3:
            logger.error("Un polígono necesita al menos 3 vértices")
            return False
        
        try:
            # Cerrar el polígono si no está cerrado
            if vertices[0] != vertices[-1]:
                vertices = vertices + [vertices[0]]
            
            polygon = Polygon(vertices)
            
            if not polygon.is_valid:
                logger.warning(f"Polígono inválido, intentando corregir...")
                polygon = polygon.buffer(0)  # Corregir polígono inválido
            
            zone = Zone(
                zone_id=zone_id,
                zone_type='polygon',
                name=name or zone_id,
                geometry=polygon,
                points=vertices[:-1] if vertices[0] == vertices[-1] else vertices,
                metadata={'configured': True, 'enabled': True}
            )
            
            self.zones[zone_id] = zone
            logger.info(f"Zona poligonal agregada: {zone_id} ({name})")
            return True
            
        except Exception as e:
            logger.error(f"Error al agregar zona poligonal: {e}")
            return False
    
    def add_entry_exit_pair(self, zone_id: str, entry_zone_id: str, 
                           exit_zone_id: str, name: str = "") -> bool:
        """
        Agrega un par entrada/salida para movimientos RILSA
        
        Args:
            zone_id: ID del par entrada/salida
            entry_zone_id: ID de la zona de entrada
            exit_zone_id: ID de la zona de salida
            name: Nombre descriptivo
            
        Returns:
            True si se agregó correctamente
        """
        if entry_zone_id not in self.zones:
            logger.error(f"Zona de entrada no encontrada: {entry_zone_id}")
            return False
        
        if exit_zone_id not in self.zones:
            logger.error(f"Zona de salida no encontrada: {exit_zone_id}")
            return False
        
        try:
            entry_zone = self.zones[entry_zone_id]
            exit_zone = self.zones[exit_zone_id]
            
            zone = Zone(
                zone_id=zone_id,
                zone_type='entry_exit_pair',
                name=name or zone_id,
                geometry=None,  # No tiene geometría propia
                points=[],  # No tiene puntos propios
                metadata={
                    'entry_zone_id': entry_zone_id,
                    'exit_zone_id': exit_zone_id,
                    'entry_zone': entry_zone,
                    'exit_zone': exit_zone
                }
            )
            
            self.zones[zone_id] = zone
            logger.info(f"Par entrada/salida agregado: {zone_id} ({name})")
            return True
            
        except Exception as e:
            logger.error(f"Error al agregar par entrada/salida: {e}")
            return False
    
    def check_line_crossing(self, trajectory: List[Tuple[float, float, int]], 
                          zone_id: str) -> List[Dict]:
        """
        Verifica si una trayectoria cruzó una línea
        
        Args:
            trajectory: Lista de (x, y, frame_number)
            zone_id: ID de la zona de línea
            
        Returns:
            Lista de cruces detectados:
            [
                {
                    'frame_number': int,
                    'point': (x, y),
                    'direction': 'forward' o 'backward'
                },
                ...
            ]
        """
        if zone_id not in self.zones:
            return []
        
        zone = self.zones[zone_id]
        # Aceptar líneas normales y líneas de entrada/salida predefinidas
        if zone.zone_type not in ['line', 'entry_line', 'exit_line']:
            # Solo loguear en debug, no warning (es normal que algunas zonas no sean líneas)
            logger.debug(f"Zona {zone_id} no es una línea (tipo: {zone.zone_type})")
            return []
        
        # Verificar que la línea esté configurada (y marcada como configurada)
        configured = True
        if zone.metadata is not None:
            configured = zone.metadata.get('configured', True)
        if (not configured) or (not zone.points) or (len(zone.points) < 2):
            # Línea no configurada - no es un error, solo debug
            logger.debug(f"Línea {zone_id} no configurada (configured={configured}, points={len(zone.points) if zone.points else 0})")
            return []
        
        crossings = []
        line = zone.geometry
        
        for i in range(len(trajectory) - 1):
            x1, y1, t1 = trajectory[i]
            x2, y2, t2 = trajectory[i + 1]
            
            # Crear segmento de trayectoria
            segment = LineString([(x1, y1), (x2, y2)])
            
            # Verificar intersección
            if line.intersects(segment):
                intersection = line.intersection(segment)
                
                # Obtener punto de intersección
                if hasattr(intersection, 'coords'):
                    point = intersection.coords[0]
                else:
                    point = (x2, y2)  # Usar punto final como aproximación
                
                # Determinar dirección
                direction = 'forward'
                if zone.metadata and zone.metadata.get('direction') == 'backward':
                    direction = 'backward'
                elif zone.metadata and zone.metadata.get('direction') == 'bidirectional':
                    # Determinar dirección basado en el ángulo
                    # Simplificado: usar dirección del movimiento
                    direction = 'forward'  # Por defecto
                
                crossings.append({
                    'frame_number': t2,
                    'point': (float(point[0]), float(point[1])),
                    'direction': direction
                })
        
        return crossings
    
    def check_polygon_entry(self, trajectory: List[Tuple[float, float, int]], 
                           zone_id: str) -> List[Dict]:
        """
        Verifica si una trayectoria entró/salió de un polígono
        
        Args:
            trajectory: Lista de (x, y, frame_number)
            zone_id: ID de la zona poligonal
            
        Returns:
            Lista de entradas/salidas:
            [
                {
                    'frame_number': int,
                    'point': (x, y),
                    'event': 'entry' o 'exit'
                },
                ...
            ]
        """
        if zone_id not in self.zones:
            return []
        
        zone = self.zones[zone_id]
        if zone.zone_type != 'polygon':
            logger.warning(f"Zona {zone_id} no es un polígono")
            return []

        # Respetar enabled/configured para evitar detecciones espurias
        md = zone.metadata or {}
        if not md.get('enabled', True):
            return []
        configured = md.get('configured', len(zone.points) >= 3)
        if (not configured) or (not zone.points) or (len(zone.points) < 3):
            return []
        
        events = []
        polygon = zone.geometry
        was_inside = False
        
        # Buffer para vehículos grandes (buses/camiones): usar un círculo pequeño alrededor del centro
        # en lugar de solo el punto, para mejorar detección cuando el bbox es grande
        buffer_radius = 25.0  # píxeles (ajustable según resolución del video)
        
        for x, y, t in trajectory:
            point = Point(float(x), float(y))
            # Para vehículos grandes, verificar si el polígono contiene el punto O intersecta un buffer
            # Esto ayuda con buses/camiones que tienen bboxes grandes
            is_inside = polygon.contains(point)
            if not is_inside:
                # Si el punto no está dentro, intentar con buffer (para vehículos grandes)
                try:
                    point_buffered = point.buffer(buffer_radius)
                    is_inside = polygon.intersects(point_buffered)
                except Exception:
                    # Si buffer falla, usar solo el punto
                    pass
            
            if is_inside and not was_inside:
                # Entrada
                events.append({
                    'frame_number': t,
                    'point': (float(x), float(y)),
                    'event': 'entry'
                })
            elif not is_inside and was_inside:
                # Salida
                events.append({
                    'frame_number': t,
                    'point': (float(x), float(y)),
                    'event': 'exit'
                })
            
            was_inside = is_inside
        
        return events
    
    def get_zone(self, zone_id: str) -> Optional[Zone]:
        """Obtiene una zona por ID"""
        return self.zones.get(zone_id)
    
    def remove_zone(self, zone_id: str) -> bool:
        """Elimina una zona"""
        if zone_id in self.zones:
            del self.zones[zone_id]
            logger.info(f"Zona eliminada: {zone_id}")
            return True
        return False
    
    def get_all_zones(self) -> Dict[str, Zone]:
        """Obtiene todas las zonas"""
        return self.zones.copy()
    
    def save_zones(self):
        """Guarda las zonas en el archivo de configuración"""
        try:
            data = {
                'zones': {}
            }
            
            # Guardar zonas.
            # - Líneas predefinidas: guardar solo si están configuradas.
            # - Líneas personalizadas (no predefinidas): guardar siempre (aunque no estén configuradas aún),
            #   para que puedan seleccionarse y configurarse después.
            for zone_id, zone in self.zones.items():
                if zone.zone_type in ['entry_line', 'exit_line']:
                    is_predefined = bool(zone.metadata.get('predefined', False)) if zone.metadata else False
                    is_configured = bool(zone.metadata.get('configured', False)) if zone.metadata else False
                    should_save = (not is_predefined) or (is_configured and len(zone.points) >= 2)

                    if should_save:
                        zone_data = {
                            'zone_id': zone.zone_id,
                            'zone_type': zone.zone_type,
                            'name': zone.name,
                            'points': zone.points,
                            'metadata': zone.metadata.copy()
                        }
                        data['zones'][zone_id] = zone_data
                else:
                    # Guardar otras zonas normalmente
                    zone_data = {
                        'zone_id': zone.zone_id,
                        'zone_type': zone.zone_type,
                        'name': zone.name,
                        'points': zone.points,
                        'metadata': zone.metadata or {}
                    }
                    
                    # Para pares entrada/salida, guardar IDs en lugar de objetos
                    if zone.zone_type == 'entry_exit_pair':
                        zone_data['metadata'] = {
                            'entry_zone_id': zone.metadata.get('entry_zone_id'),
                            'exit_zone_id': zone.metadata.get('exit_zone_id')
                        }
                    
                    data['zones'][zone_id] = zone_data
            
            self.config_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.config_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            
            logger.info(f"Zonas guardadas en: {self.config_path}")
            return True
            
        except Exception as e:
            logger.error(f"Error al guardar zonas: {e}")
            return False
    
    def load_zones(self):
        """Carga las zonas desde el archivo de configuración"""
        try:
            # Primero inicializar líneas predefinidas si no están
            if not any(z.zone_type in ['entry_line', 'exit_line'] for z in self.zones.values()):
                self._initialize_predefined_lines()
            
            if not self.config_path.exists():
                logger.info("Archivo de configuración no existe. Usando líneas predefinidas sin configurar.")
                return True
            
            with open(self.config_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # Cargar zonas configuradas
            for zone_id, zone_data in data.get('zones', {}).items():
                zone_type = zone_data.get('zone_type')
                points = zone_data.get('points', [])
                name = zone_data.get('name', zone_id)
                metadata = zone_data.get('metadata', {})
                
                # Si es una línea predefinida, actualizarla
                if zone_id in self.zones and zone_type in ['entry_line', 'exit_line']:
                    if len(points) >= 2:
                        try:
                            line = LineString(points)
                            zone = self.zones[zone_id]
                            zone.geometry = line
                            zone.points = points
                            zone.metadata = metadata or zone.metadata or {}
                            zone.metadata['configured'] = True
                            zone.metadata.setdefault('enabled', True)
                        except Exception as e:
                            logger.warning(f"Error al cargar línea predefinida {zone_id}: {e}")
                    else:
                        # Predefinida guardada sin puntos (no debería pasar, pero mantener metadata)
                        zone = self.zones[zone_id]
                        zone.metadata = metadata or zone.metadata or {}
                        zone.metadata.setdefault('configured', False)
                        zone.metadata.setdefault('enabled', True)

                # Si es una línea entry/exit NO predefinida, crearla (aunque no esté configurada aún)
                elif zone_type in ['entry_line', 'exit_line']:
                    try:
                        if len(points) >= 2:
                            line = LineString(points)
                        else:
                            line = LineString([(0, 0), (100, 0)])
                        zone = Zone(
                            zone_id=zone_id,
                            zone_type=zone_type,
                            name=name,
                            geometry=line,
                            points=points,
                            metadata=metadata or {}
                        )
                        zone.metadata.setdefault('predefined', False)
                        zone.metadata.setdefault('configured', len(points) >= 2 and zone.metadata.get('configured', True) is not False)
                        zone.metadata.setdefault('enabled', True)
                        self.zones[zone_id] = zone
                    except Exception as e:
                        logger.warning(f"Error al cargar línea {zone_type} {zone_id}: {e}")
                
                elif zone_type == 'line':
                    if len(points) >= 2:
                        line = LineString(points)
                        zone = Zone(
                            zone_id=zone_id,
                            zone_type='line',
                            name=name,
                            geometry=line,
                            points=points,
                            metadata=metadata
                        )
                        self.zones[zone_id] = zone
                
                elif zone_type == 'polygon':
                    if len(points) >= 3:
                        # Cerrar polígono si no está cerrado
                        if points[0] != points[-1]:
                            points = points + [points[0]]
                        
                        polygon = Polygon(points)
                        if not polygon.is_valid:
                            polygon = polygon.buffer(0)
                        
                        zone = Zone(
                            zone_id=zone_id,
                            zone_type='polygon',
                            name=name,
                            geometry=polygon,
                            points=points[:-1] if points[0] == points[-1] else points,
                            metadata=metadata
                        )
                        self.zones[zone_id] = zone
                
                elif zone_type == 'entry_exit_pair':
                    # Los pares se cargan después de las zonas individuales
                    pass
            
            # Segunda pasada: cargar pares entrada/salida
            for zone_id, zone_data in data.get('zones', {}).items():
                zone_type = zone_data.get('zone_type')
                if zone_type == 'entry_exit_pair':
                    metadata = zone_data.get('metadata', {})
                    entry_zone_id = metadata.get('entry_zone_id')
                    exit_zone_id = metadata.get('exit_zone_id')
                    
                    if entry_zone_id in self.zones and exit_zone_id in self.zones:
                        entry_zone = self.zones[entry_zone_id]
                        exit_zone = self.zones[exit_zone_id]
                        
                        zone = Zone(
                            zone_id=zone_id,
                            zone_type='entry_exit_pair',
                            name=zone_data.get('name', zone_id),
                            geometry=None,
                            points=[],
                            metadata={
                                'entry_zone_id': entry_zone_id,
                                'exit_zone_id': exit_zone_id,
                                'entry_zone': entry_zone,
                                'exit_zone': exit_zone
                            }
                        )
                        self.zones[zone_id] = zone
            
            logger.info(f"Zonas cargadas desde: {self.config_path}")
            return True
            
        except Exception as e:
            logger.error(f"Error al cargar zonas: {e}")
            return False
