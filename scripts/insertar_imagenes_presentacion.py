"""
Script para insertar imágenes descargadas en la presentación
"""

from pptx import Presentation
from pptx.util import Inches
import os
from pathlib import Path

def insertar_imagenes_en_presentacion(presentacion_path: str, recursos_dir: str = None):
    """Inserta imágenes de la carpeta de recursos en la presentación"""
    
    if recursos_dir is None:
        base_dir = Path(__file__).parent.parent
        recursos_dir = base_dir / 'presentacion_recursos'
    else:
        recursos_dir = Path(recursos_dir)
    
    if not os.path.exists(presentacion_path):
        print(f"❌ Error: No se encontró la presentación: {presentacion_path}")
        return False
    
    if not recursos_dir.exists():
        print(f"⚠️  Advertencia: No se encontró el directorio de recursos: {recursos_dir}")
        print("   Ejecute primero: python scripts/descargar_recursos_roboflow.py")
        return False
    
    # Abrir presentación
    prs = Presentation(presentacion_path)
    
    # Buscar slide de demostración visual (slide 8, índice 7)
    if len(prs.slides) > 7:
        slide_demo = prs.slides[7]  # Slide de demostración visual
        
        # Buscar imágenes en el directorio
        imagenes = list(recursos_dir.glob('*.png')) + list(recursos_dir.glob('*.jpg')) + list(recursos_dir.glob('*.jpeg'))
        
        if imagenes:
            # Eliminar el placeholder de texto si existe
            for shape in slide_demo.shapes:
                if hasattr(shape, 'text') and '[Imágenes' in shape.text:
                    sp = shape.element
                    sp.getparent().remove(sp)
                    break
            
            # Insertar primera imagen (centrada)
            img_path = str(imagenes[0])
            left = Inches(1)
            top = Inches(2)
            width = Inches(8)
            height = Inches(4.5)
            
            try:
                slide_demo.shapes.add_picture(img_path, left, top, width, height)
                print(f"✅ Imagen insertada: {imagenes[0].name}")
            except Exception as e:
                print(f"❌ Error al insertar imagen: {e}")
            
            # Si hay más imágenes, crear slides adicionales
            for img in imagenes[1:]:
                slide_nuevo = prs.slides.add_slide(prs.slide_layouts[5])
                slide_nuevo.shapes.title.text = "Demostración Visual"
                
                try:
                    slide_nuevo.shapes.add_picture(str(img), left, top, width, height)
                    print(f"✅ Imagen insertada en slide adicional: {img.name}")
                except Exception as e:
                    print(f"❌ Error al insertar imagen: {e}")
        else:
            print("⚠️  No se encontraron imágenes en el directorio de recursos")
    
    # Guardar presentación
    prs.save(presentacion_path)
    print(f"\n✅ Presentación actualizada: {presentacion_path}")
    return True

if __name__ == "__main__":
    import sys
    
    base_dir = Path(__file__).parent.parent
    presentacion_path = base_dir / 'presentacion_trafficlab_pro.pptx'
    
    if len(sys.argv) > 1:
        presentacion_path = Path(sys.argv[1])
    
    if len(sys.argv) > 2:
        recursos_dir = Path(sys.argv[2])
    else:
        recursos_dir = None
    
    insertar_imagenes_en_presentacion(str(presentacion_path), recursos_dir)
