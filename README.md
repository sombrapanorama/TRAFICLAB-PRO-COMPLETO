# TrafficLab Pro - Suite Completa de Ingeniería de Tránsito AI

Aplicación de escritorio completa para entrenamiento colaborativo de modelos YOLO para detección de tráfico.

## Características Principales

### 1. Extracción Inteligente de Frames
- **Modo RANDOM**: Extrae frames aleatorios cada X segundos
- **Modo PROBLEMATIC**: Detecta frames con baja confianza, superposiciones o muchas detecciones
- **Modo ÉNFASIS**: Filtra frames que contienen clases específicas (Bus, Camion, etc.)
- **Auto-labeling**: Genera anotaciones YOLO automáticamente
- **Optimizado para RTX 4060 Ti**: Inferencia FP16, procesamiento eficiente

### 2. Interfaz de Etiquetado
- Panel izquierdo: Configuración de extracción
- Panel central: Visualización y edición de frames con bounding boxes
- Panel derecho: Lista de frames extraídos con filtros
- Sistema tray: Procesamiento en segundo plano
- Edición de anotaciones: Arrastrar, redimensionar, añadir/eliminar cajas

### 3. Gestión de Modelos
- Detección automática de modelos antiguos (>90 días)
- Sistema de favoritos
- Historial de uso (último usado)
- Validación de modelos (mAP50 mínimo, estructura)
- Bloqueo de modelos inválidos

### 4. Entrenamiento
- Distribución automática de dataset (80% train / 20% val)
- Entrenamiento local con YOLO11
- Monitoreo en tiempo real de métricas
- Comparación automática y upload a Drive si mejora

### 5. Trabajo Colaborativo
- Envío de modelos al sistema compartido
- Combinación de modelos:
  - **Weighted Average**: Promedio ponderado por mAP50
  - **Sequential**: Fine-tuning secuencial
  - **Ensemble**: Configuración para ensemble en inferencia
- Tracking de versiones y metadata

### 6. Sincronización Google Drive
- Autenticación con Service Account
- Descarga automática del mejor modelo
- Upload automático si el modelo mejora
- Nomenclatura estándar: `yolo11l_v{version}_mAP{score}_{usuario}.pt`

## Instalación

### 1. Instalar Dependencias

```bash
cd trafficlab_pro
pip install -r requirements.txt
```

### 2. Configurar Google Drive (Opcional)

1. Crear proyecto en [Google Cloud Console](https://console.cloud.google.com/)
2. Habilitar Google Drive API
3. Crear Service Account
4. Descargar credenciales JSON como `credentials.json`
5. Compartir carpeta de Drive con el email de la Service Account
6. Copiar el ID de la carpeta (está en la URL)

### 3. Configurar Aplicación

La primera vez que ejecutes la aplicación, se creará `trafficlab_config.json` con valores por defecto. Edítalo para configurar:

- `google_drive.folder_id`: ID de la carpeta de Drive
- `google_drive.credentials_file`: Ruta al credentials.json
- `paths.*`: Rutas a carpetas del proyecto

## Uso

### Ejecutar Aplicación

```bash
cd trafficlab_pro
python main.py
```

### Flujo de Trabajo Completo

#### 1. Selección de Video
- **Drag & Drop**: Arrastra un video directamente al área de selección
- **Buscar en carpeta**: Usa el botón "📂 Buscar en 'Videos sin procesar'" para listar videos
- **Buscador de archivos**: Selecciona cualquier video desde tu sistema

#### 2. Extracción de Frames
- Selecciona modelo base YOLO
- Configura modo de extracción:
  - **RANDOM**: Extrae frames cada X segundos
  - **PROBLEMATIC**: Detecta frames con baja confianza o problemas (recomendado)
  - **EMPHASIS**: Filtra por clases específicas (Bus, Camion, etc.)
- Activa clases de énfasis si usas modo EMPHASIS
- Inicia extracción
- **Resultado**: Frames guardados en `frames_por_asignar/` (sin labels)

#### 3. Auto-Asignación de Labels
- Se ejecuta automáticamente en segundo plano después de la extracción
- Procesa todos los frames de `frames_por_asignar/`
- Genera archivos `.txt` con anotaciones YOLO usando el modelo
- Mueve frames + labels a `frames_por_revision/`
- **Notificación**: Se muestra cuando termina el proceso

#### 4. Revisión y Validación
- Los frames aparecen automáticamente en la lista de "Frames por Revisión"
- **Visualizar**: Click en un frame para verlo con sus bounding boxes
- **Editar**: Modo edición para corregir, añadir o eliminar anotaciones
- **Acciones**:
  - **✅ Aceptar**: Mueve frame + label a `datasets_anotaciones/` (listo para entrenar)
  - **❌ Rechazar**: Elimina frame y label (no se usará)
  - **✏️ Editar**: Corrige anotaciones y guarda en `frames_por_revision/`

#### 5. Entrenamiento
- Ve a la pestaña "🚀 Entrenamiento"
- Click en "🚀 Iniciar Entrenamiento"
- El sistema:
  - Busca frames aceptados en `datasets_anotaciones/`
  - Distribuye automáticamente 80% train / 20% val
  - Crea `data.yaml` con las clases
  - Inicia entrenamiento con YOLO11
- **Monitoreo**: Observa métricas en tiempo real (mAP50, mAP50-95, etc.)
- **Auto-upload**: Si el modelo mejora, se sube automáticamente a Google Drive

#### 6. Colaboración
- **Enviar modelo**: Comparte tu modelo entrenado con el equipo
- **Ver modelos recibidos**: Lista modelos de otros miembros
- **Combinar modelos**: Crea modelo maestro usando:
  - Promedio ponderado (basado en mAP50)
  - Fine-tuning secuencial
  - Configuración de ensemble

## Compilación a .exe

```bash
pyinstaller TrafficLab.spec
```

El ejecutable se generará en `dist/TrafficLab_Pro.exe`

## Estructura del Proyecto

```
trafficlab_pro/
├── core/              # Módulos principales
│   ├── cloud_sync.py
│   ├── smart_extractor.py
│   ├── trainer_manager.py
│   ├── model_manager.py
│   └── collaborative_manager.py
├── gui/               # Componentes de UI
│   ├── main_window.py
│   ├── labeling_ui.py
│   ├── frame_viewer.py
│   ├── annotation_editor.py
│   └── training_monitor.py
├── utils/             # Utilidades
│   ├── config_manager.py
│   ├── video_utils.py
│   └── yolo_utils.py
├── integrations/       # Wrappers para scripts legacy
├── main.py            # Punto de entrada
└── requirements.txt   # Dependencias
```

## Estructura de Carpetas

La aplicación organiza el trabajo en carpetas por etapas:

```
Proyecto/
├── Videos sin procesar/          # Videos fuente
├── frames_por_asignar/           # Frames extraídos (sin labels)
├── frames_por_revision/          # Frames con labels (pendientes de revisión)
├── datasets_anotaciones/          # Frames aceptados (listos para entrenar)
├── roboflow_dataset/             # Datasets distribuidos (train/val)
├── runs/detect/                  # Modelos entrenados
└── modelos_compartidos/          # Modelos del equipo
```

### Flujo de Carpetas

```
Video → frames_por_asignar/ → frames_por_revision/ → datasets_anotaciones/ → Entrenamiento
         (sin labels)          (con labels)          (aceptados)
```

## Compatibilidad

- Compatible con estructura de carpetas existente:
  - `Videos sin procesar/` - Videos fuente
  - `datasets_anotaciones/` - Frames aceptados para entrenar
  - `runs/detect/` - Modelos entrenados
  - `roboflow_dataset/` - Datasets distribuidos

- Integra funcionalidad de scripts existentes:
  - `extract_problematic_frames.py` - Lógica integrada en `smart_extractor.py`
  - `train.py`, `train_resume.py`, `train_v2_optimized.py` - Wrappers disponibles
  - `revisar_anotaciones_corregidas.py` - Funcionalidad en `labeling_ui.py`

## Requisitos del Sistema

- **GPU**: RTX 4060 Ti (8GB VRAM) recomendado
- **RAM**: 16GB+ recomendado
- **Python**: 3.8+
- **CUDA**: Para aceleración GPU (opcional pero recomendado)

## Características del Nuevo Flujo

### Ventajas del Sistema por Etapas

1. **Separación clara**: Cada etapa tiene su carpeta, fácil de entender
2. **Auto-asignación**: Labels generados automáticamente en segundo plano
3. **Revisión controlada**: Solo frames revisados van a entrenamiento
4. **Trabajo en equipo**: Múltiples personas pueden trabajar sin conflictos
5. **Recuperación fácil**: Frames organizados por estado

### Tips de Uso

- **Extracción**: Usa modo PROBLEMATIC para obtener frames más relevantes
- **Revisión**: Revisa frames en orden, acepta los buenos, descarta los malos
- **Edición**: Corrige labels antes de aceptar para mejor calidad
- **Entrenamiento**: Asegúrate de tener suficientes frames aceptados (mínimo 100 recomendado)
- **Colaboración**: Sincroniza modelos regularmente con Google Drive

## Notas

- La aplicación usa logging. Los logs se guardan en `trafficlab_pro.log`
- La configuración se guarda en `trafficlab_config.json`
- Los modelos compartidos se guardan en `modelos_compartidos/`
- Los frames se organizan automáticamente en las carpetas correspondientes

## Soporte

Para problemas o preguntas, revisa los logs en `trafficlab_pro.log`


