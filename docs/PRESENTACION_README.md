# Presentación de Ventas - TrafficLab Pro

## ✅ Presentación Generada

La presentación base ha sido creada exitosamente en:
**`presentacion_trafficlab_pro.pptx`**

## 🎨 Colores Utilizados

La presentación usa una paleta de colores profesional coherente con empresas de ingeniería:

- **Azul Oscuro** (#003366): Fondo de portada y slides finales
- **Azul Medio** (#0066CC): Acentos y subtítulos
- **Azul Claro** (#3399FF): Textos destacados
- **Grises** (#333333, #808080, #E6E6E6): Textos principales y fondos
- **Blanco** (#FFFFFF): Textos sobre fondos oscuros

Estos colores son típicos de empresas de ingeniería y consultoría, similares a los usados en sitios como Panorama Ingeniería.

## 📋 Contenido de la Presentación

La presentación incluye 10 slides:

1. **Portada** - Título y subtítulo del proyecto
2. **El Desafío** - Problemas del análisis tradicional
3. **La Solución** - TrafficLab Pro
4. **Características Principales** - Funcionalidades clave
5. **Tecnología de Vanguardia** - Stack tecnológico
6. **Beneficios Clave** - Ventajas para la organización
7. **Casos de Uso** - Aplicaciones prácticas
8. **Demostración Visual** - Lugar para imágenes/GIFs
9. **Próximos Pasos** - Proceso de implementación
10. **Contacto** - Cierre y llamada a la acción

## 🖼️ Agregar Imágenes de Roboflow

### Opción 1: Descarga Manual (Recomendado)

1. Visite https://roboflow.com/
2. Navegue a las secciones:
   - **Detection** - Para GIFs de detección
   - **Tracking** - Para GIFs de seguimiento
   - **Counting** - Para GIFs de conteo
   - **Analysis** - Para GIFs de análisis

3. Descargue o capture:
   - GIFs animados mostrando detección en tiempo real
   - Screenshots de la interfaz
   - Ejemplos de tracking de vehículos
   - Visualizaciones de análisis de tráfico

4. Guarde los archivos en: `presentacion_recursos/`

5. Ejecute el script para insertarlas:
   ```bash
   python scripts\insertar_imagenes_presentacion.py
   ```

### Opción 2: Usar Capturas de su Aplicación

Puede usar capturas de pantalla de su propia aplicación TrafficLab Pro:
- Interfaz de análisis de tráfico
- Visualizaciones de tracking
- Gráficos de resultados
- Reportes generados

Guarde las imágenes en `presentacion_recursos/` y ejecute el script de inserción.

## 📝 Personalización

### Editar Contenido

Puede editar la presentación directamente en PowerPoint o modificar el script:
- Archivo: `scripts\generar_presentacion.py`
- Ejecutar: `python scripts\generar_presentacion.py`

### Cambiar Colores

Para ajustar los colores, edite el diccionario `COLORES` en `scripts\generar_presentacion.py`:

```python
COLORES = {
    'azul_oscuro': RGBColor(0, 51, 102),    # Cambiar valores RGB aquí
    'azul_medio': RGBColor(0, 102, 204),
    # ...
}
```

## 🚀 Scripts Disponibles

### 1. Generar Presentación Completa
```bash
python scripts\crear_presentacion_completa.py
```
Ejecuta todos los pasos: genera presentación, intenta descargar recursos, e inserta imágenes.

### 2. Solo Generar Presentación
```bash
python scripts\generar_presentacion.py
```
Crea solo la presentación base sin descargar recursos.

### 3. Descargar Recursos de Roboflow
```bash
python scripts\descargar_recursos_roboflow.py
```
Intenta descargar recursos automáticamente (puede fallar si las URLs no están disponibles).

### 4. Insertar Imágenes
```bash
python scripts\insertar_imagenes_presentacion.py
```
Inserta imágenes de `presentacion_recursos/` en la presentación.

## 📦 Dependencias

Las siguientes dependencias fueron agregadas a `requirements.txt`:
- `python-pptx>=0.6.21` - Para generar presentaciones PowerPoint
- `requests>=2.31.0` - Para descargar recursos (ya estaba instalado)

## 💡 Consejos para la Presentación

1. **Imágenes**: Use GIFs animados para mostrar el sistema en acción
2. **Datos Reales**: Incluya métricas reales de su proyecto si las tiene
3. **Casos de Estudio**: Agregue slides con casos de éxito específicos
4. **Demo en Vivo**: Prepare una demostración en vivo del sistema
5. **Preguntas Frecuentes**: Considere agregar un slide con FAQs

## 📞 Próximos Pasos

1. ✅ Presentación base creada
2. ⏳ Descargar/agregar imágenes de Roboflow
3. ⏳ Personalizar contenido según audiencia
4. ⏳ Revisar y ajustar diseño
5. ⏳ Preparar demostración en vivo

---

**Nota**: Los recursos de Roboflow no se pudieron descargar automáticamente porque las URLs específicas no están disponibles públicamente. Se recomienda descargarlos manualmente desde el sitio web de Roboflow.
