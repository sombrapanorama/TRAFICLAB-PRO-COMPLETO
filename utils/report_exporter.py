"""
Exportador de Reportes de Ingeniería de Tráfico
Genera reportes Excel/PDF con matrices RILSA y análisis de conflictos
Formato compatible con aforos vehiculares estándar
"""

import logging
from pathlib import Path
from typing import List, Dict, Optional
import pandas as pd
from datetime import datetime, timedelta

try:
    from openpyxl import Workbook, load_workbook
    from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
    from openpyxl.utils import get_column_letter
    OPENPYXL_AVAILABLE = True
except ImportError:
    OPENPYXL_AVAILABLE = False
    logging.warning("openpyxl no disponible. Exportación a Excel deshabilitada.")

logger = logging.getLogger(__name__)


# Categorías de vehículos para aforos (orden estándar)
VEHICLE_CATEGORIES = [
    'AUTOS',
    'BUSES', 
    'CAMIONES',
    'BICICLETAS',
    'MOTOS',
    'PEATONES'
]

# Direcciones cardinales
DIRECTIONS = ['NORTE', 'SUR', 'ESTE', 'OESTE']


class ReportExporter:
    """
    Exportador de reportes en formato ingeniería de tráfico
    Compatible con formato de aforos vehiculares estándar
    """
    
    def __init__(self):
        """Inicializa el exportador"""
        if not OPENPYXL_AVAILABLE:
            logger.warning("openpyxl no disponible. Funcionalidad limitada.")
    
    def export_analysis_report(self, movements: List[Dict], conflicts: List[Dict],
                              summary: Dict, output_path: str):
        """
        Exporta reporte completo de análisis en formato de aforos vehiculares
        
        Args:
            movements: Lista de movimientos RILSA
            conflicts: Lista de conflictos detectados
            summary: Resumen del análisis
            output_path: Ruta de salida del archivo Excel
        """
        if not OPENPYXL_AVAILABLE:
            raise ImportError("openpyxl no está instalado. Instala con: pip install openpyxl")
        
        try:
            # Si existe plantilla FORMATO AFOROS.xlsx, usarla y rellenar únicamente datos.
            template_path = Path(__file__).resolve().parents[2] / "FORMATO AFOROS.xlsx"
            if template_path.exists():
                wb = load_workbook(str(template_path))
                self._fill_aforos_template(wb, movements)
                # Guardar con el mismo formato
                wb.save(output_path)
                logger.info(f"Reporte exportado (plantilla) a: {output_path}")
                return

            # Fallback: reporte “genérico”
            wb = Workbook()
            self._create_summary_sheet(wb, summary, movements)
            if movements:
                self._create_rilsa_matrix_sheet(wb, movements)
                self._create_movement_summary_sheet(wb, movements)
            if conflicts:
                self._create_conflicts_sheet(wb, conflicts)
            wb.save(output_path)
            logger.info(f"Reporte exportado a: {output_path}")
            
        except Exception as e:
            logger.error(f"Error al exportar reporte: {e}", exc_info=True)
            raise

    def _fill_aforos_template(self, wb, movements: List[Dict]):
        """
        Rellena la plantilla `FORMATO AFOROS.xlsx` con los conteos por movimiento y por intervalos de 15 minutos.
        La plantilla ya tiene fórmulas para totales (no se tocan).
        """
        if not movements:
            return

        ws = wb.active
        df = pd.DataFrame(movements)
        if df.empty:
            return

        # Normalizar direcciones al lenguaje de la plantilla
        # ESTE -> ORIENTE, OESTE -> OCCIDENTE
        def normalize_dir(text: str) -> str:
            t = (text or "").upper()
            if "NORTE" in t:
                return "NORTE"
            if "SUR" in t:
                return "SUR"
            if "OESTE" in t or "OCCIDENTE" in t:
                return "OCCIDENTE"
            if "ESTE" in t or "ORIENTE" in t:
                return "ORIENTE"
            return t.strip()

        def extract_dir_from_zone_name(name: str) -> str:
            return normalize_dir(name)

        df['origin_dir'] = df['origin_zone'].apply(extract_dir_from_zone_name)
        df['dest_dir'] = df['destination_zone'].apply(extract_dir_from_zone_name)
        df['movement_key'] = df['origin_dir'] + "-" + df['dest_dir']

        # Intervalos relativos al inicio del análisis
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        start_ts = df['timestamp'].min()
        df['minute_offset'] = (df['timestamp'] - start_ts).dt.total_seconds() / 60.0
        df['bucket'] = (df['minute_offset'] // 15).astype(int)

        # Construir counts: movement_key -> bucket -> category -> count
        counts: Dict[str, Dict[int, Dict[str, int]]] = {}
        movements_processed = 0
        movements_skipped = 0
        for _, row in df.iterrows():
            mkey = row.get('movement_key', '')
            cat = row.get('vehicle_type', '')
            if not mkey or not cat:
                movements_skipped += 1
                continue
            b = int(row.get('bucket', 0))
            counts.setdefault(mkey, {}).setdefault(b, {}).setdefault(cat, 0)
            counts[mkey][b][cat] += 1
            movements_processed += 1

        logger.info(f"Movimientos para exportar: {movements_processed} procesados, {movements_skipped} omitidos (sin mkey/cat)")
        logger.info(f"Movimientos únicos por clave: {len(counts)}")

        # Encontrar todas las cabeceras "MOVIMIENTO ..." y rellenar su tabla
        movement_header_cells = []
        total_movements_cells = []  # Celdas de "TOTAL MOVIMIENTOS ..." para limpiar
        for row_cells in ws.iter_rows():
            for cell in row_cells:
                v = cell.value
                if isinstance(v, str) and "MOVIMIENTO" in v.upper():
                    if "TOTAL MOVIMIENTOS" in v.upper():
                        total_movements_cells.append(cell)
                        continue
                    movement_header_cells.append(cell)

        # Helper para extraer direcciones desde el texto de la cabecera
        def parse_header_dirs(text: str) -> Optional[str]:
            t = text.upper().replace("  ", " ")
            dirs = []
            for d in ["NORTE", "SUR", "OCCIDENTE", "ORIENTE", "OESTE", "ESTE"]:
                if d in t:
                    dirs.append(d)
            # Queremos dos direcciones en orden (origen, destino)
            # Manejar ESTE/OESTE -> ORIENTE/OCCIDENTE
            dirs_norm = [normalize_dir(x) for x in dirs]
            # Quitar duplicados manteniendo orden
            out = []
            for x in dirs_norm:
                if x not in out:
                    out.append(x)
            # En cabeceras como "NORTE NORTE" necesitamos permitir repetidos;
            # por eso, si aparecen 2 veces, el método de arriba los colapsa.
            # Solución: detectar explícitamente doble si está en texto.
            for base in ["NORTE", "SUR", "ORIENTE", "OCCIDENTE"]:
                if f"{base} {base}" in t:
                    return f"{base}-{base}"
            if len(out) >= 2:
                return f"{out[0]}-{out[1]}"
            return None

        # Para cada cabecera, ubicar la tabla: categorías en row+1, datos desde row+2
        for cell in movement_header_cells:
            header_text = str(cell.value)
            mkey = parse_header_dirs(header_text)
            if not mkey:
                continue

            header_row = cell.row
            start_col = cell.column  # donde está "AUTOS" en row+1
            time_col = start_col - 1
            cats_row = header_row + 1
            first_interval_row = header_row + 2

            # Determinar fila "Final" buscando en la columna de tiempo
            r = first_interval_row
            interval_rows = []
            final_row = None
            while r < first_interval_row + 50:  # límite de seguridad
                tv = ws.cell(row=r, column=time_col).value
                if isinstance(tv, str) and tv.strip().lower() == "final":
                    final_row = r
                    break
                if tv is None:
                    # si hay hueco grande, parar
                    r += 1
                    continue
                # filas de intervalo: típicamente datetime.time
                interval_rows.append(r)
                r += 1
            if not interval_rows or final_row is None:
                continue

            # Rellenar valores por bucket
            max_bucket_index = len(interval_rows) - 1
            written_for_mkey = 0
            for cat_idx, cat in enumerate(VEHICLE_CATEGORIES):
                col = start_col + cat_idx
                # limpiar filas de intervalos + final
                for rr in interval_rows + [final_row]:
                    ws.cell(row=rr, column=col).value = 0

                # escribir buckets
                mcounts = counts.get(mkey, {})
                final_sum = 0
                for b, by_cat in mcounts.items():
                    v = int(by_cat.get(cat, 0))
                    if v <= 0:
                        continue
                    if b <= max_bucket_index:
                        ws.cell(row=interval_rows[b], column=col).value = v
                        written_for_mkey += v
                    else:
                        final_sum += v
                if final_sum:
                    ws.cell(row=final_row, column=col).value = final_sum
                    written_for_mkey += final_sum
            if written_for_mkey > 0:
                logger.debug(f"Movimiento {mkey}: {written_for_mkey} vehículos escritos")

        # Limpiar TODAS las celdas de "TOTAL MOVIMIENTOS" (Norte, Sur, Este, Oeste, Intersección)
        # para evitar que fórmulas sumen datos residuales de ejecuciones anteriores
        # Estrategia: buscar todas las filas que contengan "TOTAL" o "SUBTOTAL" cerca de las cabeceras
        # y limpiar las columnas de categorías (AUTOS, BUSES, etc.)
        cleaned_total_cells = 0
        for cell in total_movements_cells:
            header_row = cell.row
            # Buscar en un rango amplio alrededor de la cabecera
            for r in range(header_row, header_row + 30):
                row_vals = []
                for c in range(1, 30):
                    val = ws.cell(row=r, column=c).value
                    row_vals.append(val)
                    # Si es una fila de totales/subtotales, limpiar columnas numéricas que podrían ser categorías
                    if isinstance(val, str) and ("SUBTOTAL" in val.upper() or ("TOTAL" in val.upper() and r > header_row)):
                        # Limpiar columnas que probablemente contengan números de categorías
                        # Buscar la fila de encabezados de categorías (típicamente header_row + 1)
                        for cat_col in range(1, 30):
                            hval = ws.cell(row=header_row + 1, column=cat_col).value
                            if isinstance(hval, str):
                                for cat in VEHICLE_CATEGORIES:
                                    if cat.upper() in hval.upper():
                                        old_val = ws.cell(row=r, column=cat_col).value
                                        if isinstance(old_val, (int, float)) and old_val != 0:
                                            ws.cell(row=r, column=cat_col).value = 0
                                            cleaned_total_cells += 1
                                        break
        if cleaned_total_cells > 0:
            logger.info(f"Limpiadas {cleaned_total_cells} celdas de totales residuales")

        # La plantilla ya calcula los totales (TOTAL MOVIMIENTOS ...) vía fórmulas.
        # Pero ahora están limpias, así que las fórmulas solo sumarán lo que escribimos.
        total_written = sum(
            sum(sum(by_cat.values()) for by_cat in mcounts.values())
            for mcounts in counts.values()
        )
        
        # Resumen por categoría para debug
        by_category = {}
        for mcounts in counts.values():
            for by_cat in mcounts.values():
                for cat, cnt in by_cat.items():
                    by_category[cat] = by_category.get(cat, 0) + cnt
        
        logger.info(f"Plantilla de aforos rellenada: {total_written} movimientos escritos en total.")
        logger.info(f"Desglose por categoría: {by_category}")
        logger.info(f"Movimientos recibidos: {len(movements)}, procesados: {movements_processed}, escritos: {total_written}")
        
        if total_written != movements_processed:
            logger.warning(
                f"⚠️ Discrepancia: {movements_processed} movimientos procesados pero {total_written} escritos. "
                f"Algunos movimientos pueden no haber coincidido con las cabeceras del Excel."
            )
    
    def _create_summary_sheet(self, wb: Workbook, summary: Dict, movements: List[Dict] = None):
        """Crea hoja de resumen con formato de aforo vehicular"""
        ws = wb.active
        ws.title = "Resumen"
        
        # Estilos
        title_font = Font(bold=True, size=16)
        header_font = Font(bold=True, size=12)
        header_fill = PatternFill(start_color='366092', end_color='366092', fill_type='solid')
        header_font_white = Font(bold=True, color='FFFFFF')
        border = Border(
            left=Side(style='thin'),
            right=Side(style='thin'),
            top=Side(style='thin'),
            bottom=Side(style='thin')
        )
        
        # Título
        ws['A1'] = "RESUMEN DE AFORO VEHICULAR"
        ws['A1'].font = title_font
        ws.merge_cells('A1:E1')
        
        # Fecha si hay movimientos
        if movements:
            df = pd.DataFrame(movements)
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            ws['A2'] = f"Fecha: {df['timestamp'].min().strftime('%Y-%m-%d')}"
            ws['A2'].font = Font(bold=True)
            ws['C2'] = f"Duración: {df['timestamp'].min().strftime('%H:%M')} - {df['timestamp'].max().strftime('%H:%M')}"
        
        row = 4
        
        # Trayectorias detectadas
        ws[f'A{row}'] = "DETECCIÓN Y TRACKING"
        ws[f'A{row}'].font = header_font
        ws[f'A{row}'].fill = header_fill
        ws[f'A{row}'].font = header_font_white
        ws.merge_cells(f'A{row}:E{row}')
        row += 1
        
        traj_info = summary.get('trajectories', {})
        ws[f'B{row}'] = "Vehículos detectados (tracks):"
        ws[f'D{row}'] = traj_info.get('total_tracks', 0)
        ws[f'D{row}'].font = Font(bold=True)
        row += 2
        
        # Movimientos RILSA
        ws[f'A{row}'] = "MOVIMIENTOS ORIGEN-DESTINO"
        ws[f'A{row}'].font = header_font
        ws[f'A{row}'].fill = header_fill
        ws[f'A{row}'].font = header_font_white
        ws.merge_cells(f'A{row}:E{row}')
        row += 1
        
        mov_info = summary.get('movements', {})
        ws[f'B{row}'] = "Total movimientos registrados:"
        ws[f'D{row}'] = mov_info.get('total', 0)
        ws[f'D{row}'].font = Font(bold=True)
        row += 2
        
        # Tabla de conteo por tipo de vehículo
        if mov_info.get('by_vehicle_type'):
            ws[f'B{row}'] = "TIPO DE VEHÍCULO"
            ws[f'B{row}'].font = Font(bold=True)
            ws[f'B{row}'].fill = PatternFill(start_color='4472C4', end_color='4472C4', fill_type='solid')
            ws[f'B{row}'].font = Font(bold=True, color='FFFFFF')
            ws[f'B{row}'].border = border
            
            ws[f'C{row}'] = "CANTIDAD"
            ws[f'C{row}'].font = Font(bold=True)
            ws[f'C{row}'].fill = PatternFill(start_color='4472C4', end_color='4472C4', fill_type='solid')
            ws[f'C{row}'].font = Font(bold=True, color='FFFFFF')
            ws[f'C{row}'].border = border
            
            ws[f'D{row}'] = "PORCENTAJE"
            ws[f'D{row}'].font = Font(bold=True)
            ws[f'D{row}'].fill = PatternFill(start_color='4472C4', end_color='4472C4', fill_type='solid')
            ws[f'D{row}'].font = Font(bold=True, color='FFFFFF')
            ws[f'D{row}'].border = border
            row += 1
            
            total = mov_info.get('total', 1)
            for vtype in VEHICLE_CATEGORIES:
                count = mov_info['by_vehicle_type'].get(vtype, 0)
                if count > 0 or vtype in ['AUTOS', 'BUSES', 'CAMIONES', 'MOTOS']:
                    ws[f'B{row}'] = vtype
                    ws[f'B{row}'].border = border
                    ws[f'C{row}'] = count
                    ws[f'C{row}'].border = border
                    ws[f'D{row}'] = f"{(count/total*100):.1f}%" if total > 0 else "0%"
                    ws[f'D{row}'].border = border
                    row += 1
        
        row += 1
        
        # Conflictos (si hay)
        conf_info = summary.get('conflicts', {})
        if conf_info.get('total', 0) > 0:
            ws[f'A{row}'] = "CONFLICTOS DETECTADOS"
            ws[f'A{row}'].font = header_font
            ws[f'A{row}'].fill = PatternFill(start_color='C00000', end_color='C00000', fill_type='solid')
            ws[f'A{row}'].font = Font(bold=True, color='FFFFFF')
            ws.merge_cells(f'A{row}:E{row}')
            row += 1
            
            ws[f'B{row}'] = "Total conflictos:"
            ws[f'D{row}'] = conf_info.get('total', 0)
            ws[f'D{row}'].font = Font(bold=True)
            row += 1
            
            if conf_info.get('by_severity'):
                for severity, count in conf_info['by_severity'].items():
                    ws[f'C{row}'] = f"{severity.capitalize()}:"
                    ws[f'D{row}'] = count
                    row += 1
        
        # Ajustar columnas
        ws.column_dimensions['A'].width = 5
        ws.column_dimensions['B'].width = 30
        ws.column_dimensions['C'].width = 15
        ws.column_dimensions['D'].width = 15
        ws.column_dimensions['E'].width = 15
    
    def _create_rilsa_matrix_sheet(self, wb: Workbook, movements: List[Dict]):
        """
        Crea hoja de matriz RILSA en formato de aforos vehiculares
        Organizado por movimientos (ORIGEN-DESTINO) y tipo de vehículo
        """
        ws = wb.create_sheet("Matriz RILSA")
        
        # Crear DataFrame
        df = pd.DataFrame(movements)
        
        if df.empty:
            ws['A1'] = "No hay movimientos registrados"
            return
        
        # Extraer dirección del nombre de zona (ej: "Línea Entrada Norte" -> "NORTE")
        def extract_direction(zone_name):
            zone_upper = zone_name.upper()
            for direction in DIRECTIONS:
                if direction in zone_upper:
                    return direction
            return zone_name.upper()
        
        # Procesar datos
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df['origin_dir'] = df['origin_zone'].apply(extract_direction)
        df['dest_dir'] = df['destination_zone'].apply(extract_direction)
        df['movement'] = df['origin_dir'] + '-' + df['dest_dir']
        
        # Crear intervalos de 15 minutos
        start_time = df['timestamp'].min().floor('15min')
        end_time = df['timestamp'].max().ceil('15min')
        
        # Asignar cada registro a su intervalo
        df['interval_start'] = df['timestamp'].dt.floor('15min')
        df['interval_str'] = df['interval_start'].dt.strftime('%H:%M') + ' - ' + \
                            (df['interval_start'] + timedelta(minutes=15)).dt.strftime('%H:%M')
        
        # Obtener movimientos únicos y ordenarlos
        unique_movements = sorted(df['movement'].unique())
        
        # Estilos
        header_fill = PatternFill(start_color='366092', end_color='366092', fill_type='solid')
        header_font = Font(bold=True, color='FFFFFF')
        subheader_fill = PatternFill(start_color='4472C4', end_color='4472C4', fill_type='solid')
        subheader_font = Font(bold=True, color='FFFFFF')
        border = Border(
            left=Side(style='thin'),
            right=Side(style='thin'),
            top=Side(style='thin'),
            bottom=Side(style='thin')
        )
        center_align = Alignment(horizontal='center', vertical='center')
        
        # Título
        ws['A1'] = "AFORO VEHICULAR - MATRIZ ORIGEN-DESTINO"
        ws['A1'].font = Font(bold=True, size=14)
        ws.merge_cells('A1:H1')
        
        ws['A2'] = f"Fecha: {df['timestamp'].min().strftime('%Y-%m-%d')}"
        ws['A2'].font = Font(bold=True)
        
        # Fila de encabezados de movimientos (fila 4)
        row = 4
        ws.cell(row=row, column=1, value="INTERVALO").font = header_font
        ws.cell(row=row, column=1).fill = header_fill
        ws.cell(row=row, column=1).border = border
        ws.cell(row=row, column=1).alignment = center_align
        
        # Crear encabezados por movimiento y categoría de vehículo
        col = 2
        movement_start_cols = {}
        
        for mov in unique_movements:
            movement_start_cols[mov] = col
            # Encabezado del movimiento (abarca todas las categorías)
            ws.cell(row=row, column=col, value=mov).font = header_font
            ws.cell(row=row, column=col).fill = header_fill
            ws.cell(row=row, column=col).border = border
            ws.cell(row=row, column=col).alignment = center_align
            
            # Merge para el encabezado del movimiento
            end_col = col + len(VEHICLE_CATEGORIES) - 1
            ws.merge_cells(start_row=row, start_column=col, end_row=row, end_column=end_col)
            col = end_col + 1
        
        # Fila de categorías de vehículos (fila 5)
        row = 5
        ws.cell(row=row, column=1, value="").fill = subheader_fill
        ws.cell(row=row, column=1).border = border
        
        col = 2
        for mov in unique_movements:
            for cat in VEHICLE_CATEGORIES:
                ws.cell(row=row, column=col, value=cat).font = subheader_font
                ws.cell(row=row, column=col).fill = subheader_fill
                ws.cell(row=row, column=col).border = border
                ws.cell(row=row, column=col).alignment = center_align
                col += 1
        
        # Obtener intervalos únicos ordenados
        intervals = sorted(df['interval_str'].unique())
        
        # Escribir datos por intervalo
        data_row = 6
        for interval in intervals:
            ws.cell(row=data_row, column=1, value=interval).border = border
            ws.cell(row=data_row, column=1).alignment = center_align
            
            col = 2
            for mov in unique_movements:
                for cat in VEHICLE_CATEGORIES:
                    # Contar vehículos de esta categoría en este movimiento e intervalo
                    count = len(df[(df['interval_str'] == interval) & 
                                  (df['movement'] == mov) & 
                                  (df['vehicle_type'] == cat)])
                    
                    cell = ws.cell(row=data_row, column=col, value=count if count > 0 else 0)
                    cell.border = border
                    cell.alignment = center_align
                    col += 1
            
            data_row += 1
        
        # Fila de totales
        ws.cell(row=data_row, column=1, value="TOTAL").font = Font(bold=True)
        ws.cell(row=data_row, column=1).fill = PatternFill(start_color='FFC000', end_color='FFC000', fill_type='solid')
        ws.cell(row=data_row, column=1).border = border
        ws.cell(row=data_row, column=1).alignment = center_align
        
        col = 2
        for mov in unique_movements:
            for cat in VEHICLE_CATEGORIES:
                total = len(df[(df['movement'] == mov) & (df['vehicle_type'] == cat)])
                cell = ws.cell(row=data_row, column=col, value=total)
                cell.font = Font(bold=True)
                cell.fill = PatternFill(start_color='FFC000', end_color='FFC000', fill_type='solid')
                cell.border = border
                cell.alignment = center_align
                col += 1
        
        # Ajustar anchos de columna
        ws.column_dimensions['A'].width = 15
        for c in range(2, col):
            ws.column_dimensions[get_column_letter(c)].width = 12
        
        logger.info(f"Matriz RILSA creada: {len(intervals)} intervalos, {len(unique_movements)} movimientos")
    
    def _create_movement_summary_sheet(self, wb: Workbook, movements: List[Dict]):
        """
        Crea hoja de resumen por movimiento (totales sin intervalos)
        Formato: filas = movimientos (NORTE-SUR, etc), columnas = tipos de vehículo
        """
        ws = wb.create_sheet("Resumen Movimientos")
        
        df = pd.DataFrame(movements)
        
        if df.empty:
            ws['A1'] = "No hay movimientos registrados"
            return
        
        # Extraer dirección del nombre de zona
        def extract_direction(zone_name):
            zone_upper = zone_name.upper()
            for direction in DIRECTIONS:
                if direction in zone_upper:
                    return direction
            return zone_name.upper()
        
        df['origin_dir'] = df['origin_zone'].apply(extract_direction)
        df['dest_dir'] = df['destination_zone'].apply(extract_direction)
        df['movement'] = df['origin_dir'] + '-' + df['dest_dir']
        
        # Estilos
        header_fill = PatternFill(start_color='366092', end_color='366092', fill_type='solid')
        header_font = Font(bold=True, color='FFFFFF')
        total_fill = PatternFill(start_color='FFC000', end_color='FFC000', fill_type='solid')
        border = Border(
            left=Side(style='thin'),
            right=Side(style='thin'),
            top=Side(style='thin'),
            bottom=Side(style='thin')
        )
        center_align = Alignment(horizontal='center', vertical='center')
        
        # Título
        ws['A1'] = "RESUMEN DE MOVIMIENTOS POR TIPO DE VEHÍCULO"
        ws['A1'].font = Font(bold=True, size=14)
        ws.merge_cells('A1:H1')
        
        # Encabezados
        row = 3
        ws.cell(row=row, column=1, value="MOVIMIENTO").font = header_font
        ws.cell(row=row, column=1).fill = header_fill
        ws.cell(row=row, column=1).border = border
        ws.cell(row=row, column=1).alignment = center_align
        
        col = 2
        for cat in VEHICLE_CATEGORIES:
            ws.cell(row=row, column=col, value=cat).font = header_font
            ws.cell(row=row, column=col).fill = header_fill
            ws.cell(row=row, column=col).border = border
            ws.cell(row=row, column=col).alignment = center_align
            col += 1
        
        # Columna de total
        ws.cell(row=row, column=col, value="TOTAL").font = header_font
        ws.cell(row=row, column=col).fill = header_fill
        ws.cell(row=row, column=col).border = border
        ws.cell(row=row, column=col).alignment = center_align
        
        # Datos por movimiento
        unique_movements = sorted(df['movement'].unique())
        data_row = 4
        
        for mov in unique_movements:
            ws.cell(row=data_row, column=1, value=mov).font = Font(bold=True)
            ws.cell(row=data_row, column=1).border = border
            ws.cell(row=data_row, column=1).alignment = center_align
            
            row_total = 0
            col = 2
            for cat in VEHICLE_CATEGORIES:
                count = len(df[(df['movement'] == mov) & (df['vehicle_type'] == cat)])
                ws.cell(row=data_row, column=col, value=count).border = border
                ws.cell(row=data_row, column=col).alignment = center_align
                row_total += count
                col += 1
            
            # Total de la fila
            ws.cell(row=data_row, column=col, value=row_total).font = Font(bold=True)
            ws.cell(row=data_row, column=col).border = border
            ws.cell(row=data_row, column=col).alignment = center_align
            
            data_row += 1
        
        # Fila de totales
        ws.cell(row=data_row, column=1, value="TOTAL").font = Font(bold=True)
        ws.cell(row=data_row, column=1).fill = total_fill
        ws.cell(row=data_row, column=1).border = border
        ws.cell(row=data_row, column=1).alignment = center_align
        
        grand_total = 0
        col = 2
        for cat in VEHICLE_CATEGORIES:
            total = len(df[df['vehicle_type'] == cat])
            ws.cell(row=data_row, column=col, value=total).font = Font(bold=True)
            ws.cell(row=data_row, column=col).fill = total_fill
            ws.cell(row=data_row, column=col).border = border
            ws.cell(row=data_row, column=col).alignment = center_align
            grand_total += total
            col += 1
        
        ws.cell(row=data_row, column=col, value=grand_total).font = Font(bold=True)
        ws.cell(row=data_row, column=col).fill = total_fill
        ws.cell(row=data_row, column=col).border = border
        ws.cell(row=data_row, column=col).alignment = center_align
        
        # Ajustar anchos
        ws.column_dimensions['A'].width = 15
        for c in range(2, col + 1):
            ws.column_dimensions[get_column_letter(c)].width = 12
        
        logger.info(f"Resumen de movimientos creado: {len(unique_movements)} movimientos")
    
    def _create_conflicts_sheet(self, wb: Workbook, conflicts: List[Dict]):
        """Crea hoja de conflictos"""
        ws = wb.create_sheet("Conflictos")
        
        # Encabezados
        headers = ["Tipo", "Severidad", "PET", "TTC", "DRAC", "Distancia (px)", "Frame"]
        for col, header in enumerate(headers, start=1):
            cell = ws.cell(row=1, column=col)
            cell.value = header
            cell.font = Font(bold=True)
            cell.fill = PatternFill(start_color='dc3545', end_color='dc3545', fill_type='solid')
            cell.font = Font(bold=True, color='FFFFFF')
        
        # Datos
        for i, conflict in enumerate(conflicts, start=2):
            ws.cell(row=i, column=1).value = conflict.get('conflict_type', '')
            ws.cell(row=i, column=2).value = conflict.get('severity', '')
            ws.cell(row=i, column=3).value = conflict.get('pet') if conflict.get('pet') else 'N/A'
            ws.cell(row=i, column=4).value = conflict.get('ttc') if conflict.get('ttc') else 'N/A'
            ws.cell(row=i, column=5).value = conflict.get('drac') if conflict.get('drac') else 'N/A'
            ws.cell(row=i, column=6).value = conflict.get('min_distance', 0)
            ws.cell(row=i, column=7).value = conflict.get('frame_number', 0)
        
        # Ajustar columnas
        for col in range(1, len(headers) + 1):
            ws.column_dimensions[get_column_letter(col)].width = 15
