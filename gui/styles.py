"""
Sistema de Estilos Globales para TrafficLab Pro
Diseño moderno y consistente en toda la aplicación
"""

# Paleta de colores moderna y neutra
COLORS = {
    # Colores base
    'background': '#f8f9fa',
    'surface': '#ffffff',
    'surface_secondary': '#f1f3f5',
    
    # Colores de texto
    'text_primary': '#212529',
    'text_secondary': '#495057',
    'text_tertiary': '#6c757d',
    'text_disabled': '#adb5bd',
    
    # Colores de acento (azul suave y amable)
    'primary': '#4a90e2',
    'primary_hover': '#357abd',
    'primary_pressed': '#2a5f9a',
    'primary_light': '#e3f2fd',
    
    # Colores de estado
    'success': '#198754',
    'success_light': '#d1e7dd',
    'warning': '#ffc107',
    'warning_light': '#fff3cd',
    'error': '#dc3545',
    'error_light': '#f8d7da',
    'info': '#0dcaf0',
    'info_light': '#cff4fc',
    
    # Bordes y separadores
    'border': '#dee2e6',
    'border_light': '#e9ecef',
    'divider': '#e9ecef',
    
    # Sombras
    'shadow_sm': '0 1px 2px rgba(0, 0, 0, 0.05)',
    'shadow': '0 2px 4px rgba(0, 0, 0, 0.1)',
    'shadow_md': '0 4px 6px rgba(0, 0, 0, 0.1)',
    'shadow_lg': '0 10px 15px rgba(0, 0, 0, 0.1)',
}

# Estilos globales
GLOBAL_STYLE = f"""
    QWidget {{
        font-family: 'Segoe UI', 'Roboto', 'Arial', sans-serif;
        font-size: 13px;
        color: {COLORS['text_primary']};
    }}
    
    QMainWindow {{
        background-color: {COLORS['background']};
    }}
    
    QTabWidget::pane {{
        border: 1px solid {COLORS['border']};
        background-color: {COLORS['surface']};
        border-radius: 8px;
        top: -1px;
    }}
    
    QTabBar::tab {{
        background-color: {COLORS['surface_secondary']};
        color: {COLORS['text_secondary']};
        border: none;
        padding: 12px 20px;
        margin-right: 2px;
        border-top-left-radius: 8px;
        border-top-right-radius: 8px;
        font-weight: 500;
        font-size: 13px;
    }}
    
    QTabBar::tab:selected {{
        background-color: {COLORS['surface']};
        color: {COLORS['primary']};
        border-bottom: 2px solid {COLORS['primary']};
        font-weight: 600;
    }}
    
    QTabBar::tab:hover:!selected {{
        background-color: {COLORS['surface']};
        color: {COLORS['text_primary']};
    }}
    
    QPushButton {{
        background-color: {COLORS['primary']};
        color: white;
        border: none;
        border-radius: 8px;
        padding: 10px 20px;
        font-weight: 500;
        font-size: 13px;
        min-height: 40px;
    }}
    
    QPushButton:hover {{
        background-color: {COLORS['primary_hover']};
    }}
    
    QPushButton:pressed {{
        background-color: {COLORS['primary_pressed']};
    }}
    
    QPushButton:disabled {{
        background-color: {COLORS['border_light']};
        color: {COLORS['text_disabled']};
    }}
    
    QLabel {{
        color: {COLORS['text_primary']};
    }}
    
    QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {{
        background-color: {COLORS['surface']};
        border: 1px solid {COLORS['border']};
        border-radius: 6px;
        padding: 8px 12px;
        font-size: 13px;
        min-height: 20px;
    }}
    
    QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {{
        border: 2px solid {COLORS['primary']};
        outline: none;
    }}
    
    QComboBox::drop-down {{
        border: none;
        width: 30px;
    }}
    
    QComboBox::down-arrow {{
        image: none;
        border-left: 4px solid transparent;
        border-right: 4px solid transparent;
        border-top: 6px solid {COLORS['text_secondary']};
        width: 0;
        height: 0;
    }}
    
    QCheckBox {{
        spacing: 8px;
        font-size: 13px;
    }}
    
    QCheckBox::indicator {{
        width: 18px;
        height: 18px;
        border: 2px solid {COLORS['border']};
        border-radius: 4px;
        background-color: {COLORS['surface']};
    }}
    
    QCheckBox::indicator:checked {{
        background-color: {COLORS['primary']};
        border-color: {COLORS['primary']};
        image: none;
    }}
    
    QCheckBox::indicator:checked::after {{
        content: "✓";
        color: white;
        font-weight: bold;
    }}
    
    QProgressBar {{
        border: none;
        border-radius: 4px;
        background-color: {COLORS['border_light']};
        height: 8px;
        text-align: center;
    }}
    
    QProgressBar::chunk {{
        background-color: {COLORS['primary']};
        border-radius: 4px;
    }}
    
    QScrollArea {{
        border: none;
        background-color: transparent;
    }}
    
    QScrollBar:vertical {{
        background-color: {COLORS['surface_secondary']};
        width: 12px;
        border: none;
        border-radius: 6px;
    }}
    
    QScrollBar::handle:vertical {{
        background-color: {COLORS['border']};
        border-radius: 6px;
        min-height: 30px;
    }}
    
    QScrollBar::handle:vertical:hover {{
        background-color: {COLORS['text_tertiary']};
    }}
    
    QTableWidget {{
        background-color: {COLORS['surface']};
        border: 1px solid {COLORS['border']};
        border-radius: 8px;
        gridline-color: {COLORS['border_light']};
        selection-background-color: {COLORS['primary_light']};
    }}
    
    QTableWidget::item {{
        padding: 8px;
    }}
    
    QTableWidget::item:selected {{
        background-color: {COLORS['primary_light']};
        color: {COLORS['text_primary']};
    }}
    
    QHeaderView::section {{
        background-color: {COLORS['surface_secondary']};
        color: {COLORS['text_primary']};
        padding: 10px;
        border: none;
        border-bottom: 2px solid {COLORS['border']};
        font-weight: 600;
        font-size: 12px;
    }}
    
    QListWidget {{
        background-color: {COLORS['surface']};
        border: 1px solid {COLORS['border']};
        border-radius: 8px;
    }}
    
    QListWidget::item {{
        padding: 8px;
        border-bottom: 1px solid {COLORS['border_light']};
    }}
    
    QListWidget::item:selected {{
        background-color: {COLORS['primary_light']};
        color: {COLORS['text_primary']};
    }}
    
    QListWidget::item:hover {{
        background-color: {COLORS['surface_secondary']};
    }}
    
    QGroupBox {{
        border: 1px solid {COLORS['border']};
        border-radius: 8px;
        margin-top: 12px;
        padding-top: 12px;
        font-weight: 600;
        font-size: 14px;
    }}
    
    QGroupBox::title {{
        subcontrol-origin: margin;
        subcontrol-position: top left;
        padding: 0 8px;
        color: {COLORS['text_primary']};
    }}
    
    QMessageBox {{
        background-color: {COLORS['surface']};
    }}
    
    QDialog {{
        background-color: {COLORS['surface']};
    }}
"""

# Paleta de colores para modo oscuro
DARK_COLORS = {
    # Colores base
    'background': '#1e1e1e',
    'surface': '#2d2d2d',
    'surface_secondary': '#3d3d3d',
    
    # Colores de texto
    'text_primary': '#e0e0e0',
    'text_secondary': '#b0b0b0',
    'text_tertiary': '#808080',
    'text_disabled': '#606060',
    
    # Colores de acento (azul suave y amable)
    'primary': '#5a9de8',
    'primary_hover': '#4a8dd8',
    'primary_pressed': '#3a7dc8',
    'primary_light': '#2a3d4e',
    
    # Colores de estado
    'success': '#4caf50',
    'success_light': '#1e3a20',
    'warning': '#ff9800',
    'warning_light': '#3d2a0a',
    'error': '#f44336',
    'error_light': '#3d1a17',
    'info': '#2196f3',
    'info_light': '#0d2a3d',
    
    # Bordes y separadores
    'border': '#404040',
    'border_light': '#353535',
    'divider': '#353535',
}

# Estilos globales para modo oscuro
DARK_STYLE = f"""
    QWidget {{
        font-family: 'Segoe UI', 'Roboto', 'Arial', sans-serif;
        font-size: 13px;
        color: {DARK_COLORS['text_primary']};
        background-color: {DARK_COLORS['background']};
    }}
    
    QMainWindow {{
        background-color: {DARK_COLORS['background']};
    }}
    
    QTabWidget::pane {{
        border: 1px solid {DARK_COLORS['border']};
        background-color: {DARK_COLORS['surface']};
        border-radius: 8px;
        top: -1px;
    }}
    
    QTabBar::tab {{
        background-color: {DARK_COLORS['surface_secondary']};
        color: {DARK_COLORS['text_secondary']};
        border: none;
        padding: 12px 20px;
        margin-right: 2px;
        border-top-left-radius: 8px;
        border-top-right-radius: 8px;
        font-weight: 500;
        font-size: 13px;
    }}
    
    QTabBar::tab:selected {{
        background-color: {DARK_COLORS['surface']};
        color: {DARK_COLORS['primary']};
        border-bottom: 3px solid {DARK_COLORS['primary']};
        font-weight: 600;
    }}
    
    QTabBar::tab:hover:!selected {{
        background-color: {DARK_COLORS['surface']};
        color: {DARK_COLORS['text_primary']};
    }}
    
    QPushButton {{
        background-color: {DARK_COLORS['primary']};
        color: white;
        border: none;
        border-radius: 8px;
        padding: 10px 20px;
        font-weight: 500;
        font-size: 13px;
        min-height: 40px;
    }}
    
    QPushButton:hover {{
        background-color: {DARK_COLORS['primary_hover']};
    }}
    
    QPushButton:pressed {{
        background-color: {DARK_COLORS['primary_pressed']};
    }}
    
    QPushButton:disabled {{
        background-color: {DARK_COLORS['border_light']};
        color: {DARK_COLORS['text_disabled']};
    }}
    
    QLabel {{
        color: {DARK_COLORS['text_primary']};
    }}
    
    QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {{
        background-color: {DARK_COLORS['surface']};
        border: 1px solid {DARK_COLORS['border']};
        border-radius: 6px;
        padding: 8px 12px;
        font-size: 13px;
        min-height: 20px;
        color: {DARK_COLORS['text_primary']};
    }}
    
    QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {{
        border: 2px solid {DARK_COLORS['primary']};
        outline: none;
    }}
    
    QComboBox::drop-down {{
        border: none;
        width: 30px;
    }}
    
    QComboBox::down-arrow {{
        image: none;
        border-left: 4px solid transparent;
        border-right: 4px solid transparent;
        border-top: 6px solid {DARK_COLORS['text_secondary']};
        width: 0;
        height: 0;
    }}
    
    QCheckBox {{
        spacing: 8px;
        font-size: 13px;
        color: {DARK_COLORS['text_primary']};
    }}
    
    QCheckBox::indicator {{
        width: 18px;
        height: 18px;
        border: 2px solid {DARK_COLORS['border']};
        border-radius: 4px;
        background-color: {DARK_COLORS['surface']};
    }}
    
    QCheckBox::indicator:checked {{
        background-color: {DARK_COLORS['primary']};
        border-color: {DARK_COLORS['primary']};
        image: none;
    }}
    
    QCheckBox::indicator:checked::after {{
        content: "✓";
        color: white;
        font-weight: bold;
    }}
    
    QProgressBar {{
        border: none;
        border-radius: 4px;
        background-color: {DARK_COLORS['border_light']};
        height: 8px;
        text-align: center;
    }}
    
    QProgressBar::chunk {{
        background-color: {DARK_COLORS['primary']};
        border-radius: 4px;
    }}
    
    QScrollArea {{
        border: none;
        background-color: transparent;
    }}
    
    QScrollBar:vertical {{
        background-color: {DARK_COLORS['surface_secondary']};
        width: 12px;
        border: none;
        border-radius: 6px;
    }}
    
    QScrollBar::handle:vertical {{
        background-color: {DARK_COLORS['border']};
        border-radius: 6px;
        min-height: 30px;
    }}
    
    QScrollBar::handle:vertical:hover {{
        background-color: {DARK_COLORS['text_tertiary']};
    }}
    
    QTableWidget {{
        background-color: {DARK_COLORS['surface']};
        border: 1px solid {DARK_COLORS['border']};
        border-radius: 8px;
        gridline-color: {DARK_COLORS['border_light']};
        selection-background-color: {DARK_COLORS['primary_light']};
        color: {DARK_COLORS['text_primary']};
    }}
    
    QTableWidget::item {{
        padding: 8px;
    }}
    
    QTableWidget::item:selected {{
        background-color: {DARK_COLORS['primary_light']};
        color: {DARK_COLORS['text_primary']};
    }}
    
    QHeaderView::section {{
        background-color: {DARK_COLORS['surface_secondary']};
        color: {DARK_COLORS['text_primary']};
        padding: 10px;
        border: none;
        border-bottom: 2px solid {DARK_COLORS['border']};
        font-weight: 600;
        font-size: 12px;
    }}
    
    QListWidget {{
        background-color: {DARK_COLORS['surface']};
        border: 1px solid {DARK_COLORS['border']};
        border-radius: 8px;
        color: {DARK_COLORS['text_primary']};
    }}
    
    QListWidget::item {{
        padding: 8px;
        border-bottom: 1px solid {DARK_COLORS['border_light']};
    }}
    
    QListWidget::item:selected {{
        background-color: {DARK_COLORS['primary_light']};
        color: {DARK_COLORS['text_primary']};
    }}
    
    QListWidget::item:hover {{
        background-color: {DARK_COLORS['surface_secondary']};
    }}
    
    QGroupBox {{
        border: 1px solid {DARK_COLORS['border']};
        border-radius: 8px;
        margin-top: 12px;
        padding-top: 12px;
        font-weight: 600;
        font-size: 14px;
        color: {DARK_COLORS['text_primary']};
    }}
    
    QGroupBox::title {{
        subcontrol-origin: margin;
        subcontrol-position: top left;
        padding: 0 8px;
        color: {DARK_COLORS['text_primary']};
    }}
    
    QMessageBox {{
        background-color: {DARK_COLORS['surface']};
    }}
    
    QDialog {{
        background-color: {DARK_COLORS['surface']};
    }}
"""

def get_dark_button_style(variant='primary', size='medium'):
    """Genera estilos para botones con variantes en modo oscuro"""
    sizes = {
        'small': {'padding': '6px 12px', 'font-size': '12px', 'min-height': '32px'},
        'medium': {'padding': '10px 20px', 'font-size': '13px', 'min-height': '40px'},
        'large': {'padding': '14px 28px', 'font-size': '14px', 'min-height': '48px'},
    }
    
    variants = {
        'primary': {
            'bg': DARK_COLORS['primary'],
            'bg_hover': DARK_COLORS['primary_hover'],
            'bg_pressed': DARK_COLORS['primary_pressed'],
            'text': 'white',
        },
        'secondary': {
            'bg': DARK_COLORS['surface_secondary'],
            'bg_hover': DARK_COLORS['border'],
            'bg_pressed': DARK_COLORS['text_tertiary'],
            'text': DARK_COLORS['text_primary'],
        },
        'success': {
            'bg': DARK_COLORS['success'],
            'bg_hover': '#5cbf60',
            'bg_pressed': '#3d8b40',
            'text': 'white',
        },
        'danger': {
            'bg': DARK_COLORS['error'],
            'bg_hover': '#f55a4a',
            'bg_pressed': '#d32f2f',
            'text': 'white',
        },
        'outline': {
            'bg': 'transparent',
            'bg_hover': DARK_COLORS['primary_light'],
            'bg_pressed': DARK_COLORS['primary'],
            'text': DARK_COLORS['primary'],
            'border': f"2px solid {DARK_COLORS['primary']}",
        },
    }
    
    size_style = sizes.get(size, sizes['medium'])
    var_style = variants.get(variant, variants['primary'])
    
    border = var_style.get('border', 'none')
    
    return f"""
        QPushButton {{
            background-color: {var_style['bg']};
            color: {var_style['text']};
            border: {border};
            border-radius: 8px;
            padding: {size_style['padding']};
            font-weight: 500;
            font-size: {size_style['font-size']};
            min-height: {size_style['min-height']};
        }}
        QPushButton:hover {{
            background-color: {var_style['bg_hover']};
        }}
        QPushButton:pressed {{
            background-color: {var_style['bg_pressed']};
        }}
    """

DARK_PANEL_STYLE = f"""
    QWidget {{
        background-color: {DARK_COLORS['surface']};
        border-radius: 8px;
        padding: 12px;
    }}
"""

# Estilos para botones específicos
def get_button_style(variant='primary', size='medium'):
    """Genera estilos para botones con variantes"""
    sizes = {
        'small': {'padding': '6px 12px', 'font-size': '12px', 'min-height': '32px'},
        'medium': {'padding': '10px 20px', 'font-size': '13px', 'min-height': '40px'},
        'large': {'padding': '14px 28px', 'font-size': '14px', 'min-height': '48px'},
    }
    
    variants = {
        'primary': {
            'bg': COLORS['primary'],
            'bg_hover': COLORS['primary_hover'],
            'bg_pressed': COLORS['primary_pressed'],
            'text': 'white',
        },
        'secondary': {
            'bg': COLORS['surface_secondary'],
            'bg_hover': COLORS['border'],
            'bg_pressed': COLORS['text_tertiary'],
            'text': COLORS['text_primary'],
        },
        'success': {
            'bg': COLORS['success'],
            'bg_hover': '#157347',
            'bg_pressed': '#146c43',
            'text': 'white',
        },
        'danger': {
            'bg': COLORS['error'],
            'bg_hover': '#bb2d3b',
            'bg_pressed': '#b02a37',
            'text': 'white',
        },
        'outline': {
            'bg': 'transparent',
            'bg_hover': COLORS['primary_light'],
            'bg_pressed': COLORS['primary'],
            'text': COLORS['primary'],
            'border': f"2px solid {COLORS['primary']}",
        },
    }
    
    size_style = sizes.get(size, sizes['medium'])
    var_style = variants.get(variant, variants['primary'])
    
    border = var_style.get('border', 'none')
    
    return f"""
        QPushButton {{
            background-color: {var_style['bg']};
            color: {var_style['text']};
            border: {border};
            border-radius: 8px;
            padding: {size_style['padding']};
            font-weight: 500;
            font-size: {size_style['font-size']};
            min-height: {size_style['min-height']};
        }}
        QPushButton:hover {{
            background-color: {var_style['bg_hover']};
        }}
        QPushButton:pressed {{
            background-color: {var_style['bg_pressed']};
        }}
    """

# Estilos para paneles/cards
CARD_STYLE = f"""
    QWidget {{
        background-color: {COLORS['surface']};
        border: 1px solid {COLORS['border']};
        border-radius: 12px;
        padding: 16px;
    }}
"""

PANEL_STYLE = f"""
    QWidget {{
        background-color: {COLORS['surface']};
        border-radius: 8px;
        padding: 12px;
    }}
"""

DARK_PANEL_STYLE = f"""
    QWidget {{
        background-color: {DARK_COLORS['surface']};
        border-radius: 8px;
        padding: 12px;
    }}
"""

# Estilos para inputs mejorados
INPUT_STYLE = f"""
    QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {{
        background-color: {COLORS['surface']};
        border: 1px solid {COLORS['border']};
        border-radius: 6px;
        padding: 10px 14px;
        font-size: 13px;
        min-height: 20px;
    }}
    QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {{
        border: 2px solid {COLORS['primary']};
        background-color: {COLORS['surface']};
    }}
    QLineEdit:disabled, QComboBox:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled {{
        background-color: {COLORS['surface_secondary']};
        color: {COLORS['text_disabled']};
    }}
"""
