"""
Script para generar presentación de ventas de TrafficLab Pro
Genera un archivo PowerPoint profesional con colores coherentes a Panorama Ingeniería
"""

from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.enum.text import PP_ALIGN
from pptx.dml.color import RGBColor
import os
from datetime import datetime

# Colores profesionales para ingeniería (azules y grises típicos)
# Basados en paletas comunes de empresas de ingeniería
COLORES = {
    'azul_oscuro': RGBColor(0, 51, 102),      # #003366 - Azul oscuro profesional
    'azul_medio': RGBColor(0, 102, 204),      # #0066CC - Azul medio
    'azul_claro': RGBColor(51, 153, 255),     # #3399FF - Azul claro
    'gris_oscuro': RGBColor(51, 51, 51),      # #333333 - Gris oscuro
    'gris_medio': RGBColor(128, 128, 128),    # #808080 - Gris medio
    'gris_claro': RGBColor(230, 230, 230),   # #E6E6E6 - Gris claro
    'blanco': RGBColor(255, 255, 255),        # #FFFFFF - Blanco
    'naranja': RGBColor(255, 140, 0),         # #FF8C00 - Naranja para acentos
    'verde': RGBColor(34, 139, 34),           # #228B22 - Verde para éxito
}

def crear_presentacion():
    """Crea una presentación profesional de TrafficLab Pro"""
    
    # Crear presentación
    prs = Presentation()
    prs.slide_width = Inches(10)
    prs.slide_height = Inches(7.5)
    
    # Slide 1: Portada
    slide_portada = prs.slides.add_slide(prs.slide_layouts[6])  # Layout en blanco
    
    # Fondo azul oscuro
    background = slide_portada.background
    fill = background.fill
    fill.solid()
    fill.fore_color.rgb = COLORES['azul_oscuro']
    
    # Título principal
    left = Inches(1)
    top = Inches(2.5)
    width = Inches(8)
    height = Inches(1.5)
    
    txBox = slide_portada.shapes.add_textbox(left, top, width, height)
    tf = txBox.text_frame
    tf.text = "TrafficLab Pro"
    p = tf.paragraphs[0]
    p.font.size = Pt(72)
    p.font.bold = True
    p.font.color.rgb = COLORES['blanco']
    p.alignment = PP_ALIGN.CENTER
    
    # Subtítulo
    txBox2 = slide_portada.shapes.add_textbox(left, top + Inches(1.8), width, height)
    tf2 = txBox2.text_frame
    tf2.text = "Suite Completa de Ingeniería de Tráfico con Inteligencia Artificial"
    p2 = tf2.paragraphs[0]
    p2.font.size = Pt(28)
    p2.font.color.rgb = COLORES['azul_claro']
    p2.alignment = PP_ALIGN.CENTER
    
    # Fecha
    txBox3 = slide_portada.shapes.add_textbox(left, top + Inches(3.5), width, Inches(0.5))
    tf3 = txBox3.text_frame
    tf3.text = datetime.now().strftime("%B %Y")
    p3 = tf3.paragraphs[0]
    p3.font.size = Pt(18)
    p3.font.color.rgb = COLORES['gris_claro']
    p3.alignment = PP_ALIGN.CENTER
    
    # Slide 2: El Problema
    slide_problema = prs.slides.add_slide(prs.slide_layouts[1])
    slide_problema.shapes.title.text = "El Desafío"
    
    content = slide_problema.placeholders[1]
    tf = content.text_frame
    tf.text = "Análisis de tráfico tradicional:"
    
    p = tf.add_paragraph()
    p.text = "• Procesamiento manual y lento"
    p.level = 1
    p.space_after = Pt(12)
    
    p = tf.add_paragraph()
    p.text = "• Errores humanos en conteo y clasificación"
    p.level = 1
    p.space_after = Pt(12)
    
    p = tf.add_paragraph()
    p.text = "• Falta de precisión en movimientos RILSA"
    p.level = 1
    p.space_after = Pt(12)
    
    p = tf.add_paragraph()
    p.text = "• Dificultad para escalar a múltiples intersecciones"
    p.level = 1
    p.space_after = Pt(12)
    
    p = tf.add_paragraph()
    p.text = "• Costos elevados en tiempo y recursos"
    p.level = 1
    
    # Aplicar colores
    for paragraph in tf.paragraphs:
        paragraph.font.size = Pt(24)
        paragraph.font.color.rgb = COLORES['gris_oscuro']
    
    # Slide 3: La Solución
    slide_solucion = prs.slides.add_slide(prs.slide_layouts[1])
    slide_solucion.shapes.title.text = "TrafficLab Pro: La Solución"
    
    content = slide_solucion.placeholders[1]
    tf = content.text_frame
    tf.text = "Sistema completo de análisis de tráfico con IA:"
    
    p = tf.add_paragraph()
    p.text = "🤖 Detección automática con YOLO11"
    p.level = 1
    p.space_after = Pt(12)
    
    p = tf.add_paragraph()
    p.text = "📊 Tracking preciso de vehículos"
    p.level = 1
    p.space_after = Pt(12)
    
    p = tf.add_paragraph()
    p.text = "🔄 Análisis RILSA automatizado"
    p.level = 1
    p.space_after = Pt(12)
    
    p = tf.add_paragraph()
    p.text = "📈 Cálculo de Factor K"
    p.level = 1
    p.space_after = Pt(12)
    
    p = tf.add_paragraph()
    p.text = "⚡ Procesamiento acelerado con GPU"
    p.level = 1
    
    for paragraph in tf.paragraphs:
        paragraph.font.size = Pt(24)
        paragraph.font.color.rgb = COLORES['gris_oscuro']
    
    # Slide 4: Características Principales
    slide_caracteristicas = prs.slides.add_slide(prs.slide_layouts[1])
    slide_caracteristicas.shapes.title.text = "Características Principales"
    
    content = slide_caracteristicas.placeholders[1]
    tf = content.text_frame
    tf.text = "1. Extracción Inteligente de Frames"
    
    p = tf.add_paragraph()
    p.text = "   • Modo PROBLEMATIC: Detecta frames con baja confianza"
    p.level = 1
    p.space_after = Pt(8)
    
    p = tf.add_paragraph()
    p.text = "   • Auto-labeling con anotaciones YOLO automáticas"
    p.level = 1
    p.space_after = Pt(12)
    
    p = tf.add_paragraph()
    p.text = "2. Análisis de Tráfico RILSA"
    p.level = 0
    p.space_after = Pt(8)
    
    p = tf.add_paragraph()
    p.text = "   • Detección de movimientos Origen-Destino"
    p.level = 1
    p.space_after = Pt(8)
    
    p = tf.add_paragraph()
    p.text = "   • Conteo por gates y zonas"
    p.level = 1
    p.space_after = Pt(12)
    
    p = tf.add_paragraph()
    p.text = "3. Factor K y Calibración"
    p.level = 0
    p.space_after = Pt(8)
    
    p = tf.add_paragraph()
    p.text = "   • Cálculo automático de Factor K"
    p.level = 1
    p.space_after = Pt(8)
    
    p = tf.add_paragraph()
    p.text = "   • Validación y calibración de modelos"
    p.level = 1
    
    for paragraph in tf.paragraphs:
        paragraph.font.size = Pt(20)
        paragraph.font.color.rgb = COLORES['gris_oscuro']
    
    # Slide 5: Tecnología
    slide_tech = prs.slides.add_slide(prs.slide_layouts[1])
    slide_tech.shapes.title.text = "Tecnología de Vanguardia"
    
    content = slide_tech.placeholders[1]
    tf = content.text_frame
    tf.text = "Stack Tecnológico:"
    
    p = tf.add_paragraph()
    p.text = "• YOLO11 - Detección de objetos en tiempo real"
    p.level = 1
    p.space_after = Pt(12)
    
    p = tf.add_paragraph()
    p.text = "• PyTorch + CUDA - Aceleración GPU"
    p.level = 1
    p.space_after = Pt(12)
    
    p = tf.add_paragraph()
    p.text = "• Supervision - Tracking y análisis avanzado"
    p.level = 1
    p.space_after = Pt(12)
    
    p = tf.add_paragraph()
    p.text = "• PyQt6 - Interfaz moderna y profesional"
    p.level = 1
    p.space_after = Pt(12)
    
    p = tf.add_paragraph()
    p.text = "• Google Drive API - Sincronización colaborativa"
    p.level = 1
    
    for paragraph in tf.paragraphs:
        paragraph.font.size = Pt(24)
        paragraph.font.color.rgb = COLORES['gris_oscuro']
    
    # Slide 6: Beneficios
    slide_beneficios = prs.slides.add_slide(prs.slide_layouts[1])
    slide_beneficios.shapes.title.text = "Beneficios Clave"
    
    content = slide_beneficios.placeholders[1]
    tf = content.text_frame
    tf.text = "Para su organización:"
    
    p = tf.add_paragraph()
    p.text = "⚡ Reducción del 80% en tiempo de análisis"
    p.level = 1
    p.space_after = Pt(12)
    
    p = tf.add_paragraph()
    p.text = "🎯 Precisión mejorada en conteos y clasificaciones"
    p.level = 1
    p.space_after = Pt(12)
    
    p = tf.add_paragraph()
    p.text = "💰 Ahorro significativo en costos operativos"
    p.level = 1
    p.space_after = Pt(12)
    
    p = tf.add_paragraph()
    p.text = "📊 Reportes automáticos y exportables"
    p.level = 1
    p.space_after = Pt(12)
    
    p = tf.add_paragraph()
    p.text = "🤝 Trabajo colaborativo en tiempo real"
    p.level = 1
    
    for paragraph in tf.paragraphs:
        paragraph.font.size = Pt(24)
        paragraph.font.color.rgb = COLORES['gris_oscuro']
    
    # Slide 7: Casos de Uso
    slide_casos = prs.slides.add_slide(prs.slide_layouts[1])
    slide_casos.shapes.title.text = "Casos de Uso"
    
    content = slide_casos.placeholders[1]
    tf = content.text_frame
    tf.text = "Aplicaciones:"
    
    p = tf.add_paragraph()
    p.text = "🚦 Estudios de tránsito e intersecciones"
    p.level = 1
    p.space_after = Pt(12)
    
    p = tf.add_paragraph()
    p.text = "📋 Planes de manejo de tránsito"
    p.level = 1
    p.space_after = Pt(12)
    
    p = tf.add_paragraph()
    p.text = "🛣️ Análisis de movimientos RILSA"
    p.level = 1
    p.space_after = Pt(12)
    
    p = tf.add_paragraph()
    p.text = "📈 Cálculo de Factor K y volúmenes"
    p.level = 1
    p.space_after = Pt(12)
    
    p = tf.add_paragraph()
    p.text = "🔍 Validación y calibración de modelos"
    p.level = 1
    
    for paragraph in tf.paragraphs:
        paragraph.font.size = Pt(24)
        paragraph.font.color.rgb = COLORES['gris_oscuro']
    
    # Slide 8: Demostración Visual
    slide_demo = prs.slides.add_slide(prs.slide_layouts[5])  # Layout con título y contenido
    slide_demo.shapes.title.text = "Demostración Visual"
    
    # Nota: Aquí se pueden agregar imágenes cuando se descarguen
    left = Inches(1)
    top = Inches(2)
    width = Inches(8)
    height = Inches(4.5)
    
    txBox = slide_demo.shapes.add_textbox(left, top, width, height)
    tf = txBox.text_frame
    tf.text = "[Imágenes y GIFs de Roboflow se insertarán aquí]"
    p = tf.paragraphs[0]
    p.font.size = Pt(20)
    p.font.color.rgb = COLORES['gris_medio']
    p.alignment = PP_ALIGN.CENTER
    
    # Slide 9: Próximos Pasos
    slide_pasos = prs.slides.add_slide(prs.slide_layouts[1])
    slide_pasos.shapes.title.text = "Próximos Pasos"
    
    content = slide_pasos.placeholders[1]
    tf = content.text_frame
    tf.text = "Implementación:"
    
    p = tf.add_paragraph()
    p.text = "1. Demostración en vivo del sistema"
    p.level = 1
    p.space_after = Pt(12)
    
    p = tf.add_paragraph()
    p.text = "2. Análisis de sus necesidades específicas"
    p.level = 1
    p.space_after = Pt(12)
    
    p = tf.add_paragraph()
    p.text = "3. Propuesta personalizada"
    p.level = 1
    p.space_after = Pt(12)
    
    p = tf.add_paragraph()
    p.text = "4. Implementación y capacitación"
    p.level = 1
    
    for paragraph in tf.paragraphs:
        paragraph.font.size = Pt(24)
        paragraph.font.color.rgb = COLORES['gris_oscuro']
    
    # Slide 10: Contacto
    slide_contacto = prs.slides.add_slide(prs.slide_layouts[6])
    
    # Fondo azul oscuro
    background = slide_contacto.background
    fill = background.fill
    fill.solid()
    fill.fore_color.rgb = COLORES['azul_oscuro']
    
    left = Inches(1)
    top = Inches(2)
    width = Inches(8)
    height = Inches(1)
    
    txBox = slide_contacto.shapes.add_textbox(left, top, width, height)
    tf = txBox.text_frame
    tf.text = "¿Listo para transformar su análisis de tráfico?"
    p = tf.paragraphs[0]
    p.font.size = Pt(36)
    p.font.bold = True
    p.font.color.rgb = COLORES['blanco']
    p.alignment = PP_ALIGN.CENTER
    
    txBox2 = slide_contacto.shapes.add_textbox(left, top + Inches(2), width, height)
    tf2 = txBox2.text_frame
    tf2.text = "Contacte con nosotros para una demostración"
    p2 = tf2.paragraphs[0]
    p2.font.size = Pt(24)
    p2.font.color.rgb = COLORES['azul_claro']
    p2.alignment = PP_ALIGN.CENTER
    
    # Guardar presentación
    output_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'presentacion_trafficlab_pro.pptx')
    prs.save(output_path)
    print(f"✅ Presentación creada exitosamente: {output_path}")
    return output_path

if __name__ == "__main__":
    try:
        crear_presentacion()
    except ImportError:
        print("❌ Error: python-pptx no está instalado.")
        print("   Instale con: pip install python-pptx")
    except Exception as e:
        print(f"❌ Error al crear presentación: {e}")
