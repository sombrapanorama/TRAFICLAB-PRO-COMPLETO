# Arquitectura de Módulos - TrafficLab Pro

## Visión General

TrafficLab Pro es una plataforma de análisis de video con arquitectura en capas bien separadas. Esta separación garantiza escalabilidad, confiabilidad y mantenibilidad.

**Flujo de entrenamiento y fases (índice, auditoría, estado, comportamiento, aforos al final):** ver [docs/PIPELINE_ENTRENAMIENTO.md](PIPELINE_ENTRENAMIENTO.md) como referencia única para el orden de fases y comandos.

## Arquitectura en Capas

### 1️⃣ Capa de DATOS (Dataset Maestro)

**Propósito**: Fuente única de verdad para datos de entrenamiento YOLO.

**Módulos**:
- `core/dataset_maestro.py`: Gestor centralizado del Dataset Maestro
- `core/dataset_validator.py`: Validador de calidad de frames y anotaciones
- `core/external_dataset_integrator.py`: Integrador de datasets externos (COCO, BDD100K, OpenDD, SDD)

**Funcionalidades**:
- Agregar fuentes de datos (internas y externas)
- Normalizar formatos a YOLO
- Filtrar por calidad (resolución, blur, contraste)
- Detectar duplicados (hash MD5)
- Validar balance de clases
- Controlar licencias y metadatos
- Generar Dataset Maestro unificado
- Versionado con `DatasetBackupManager`

**Estructura**:
```
data/dataset_maestro/
├── current/          # Versión actual
│   ├── images/
│   └── labels/
├── versions/         # Versiones históricas
└── metadata.json     # Metadatos y estadísticas
```

### 2️⃣ Capa de ENTRENAMIENTO

**Propósito**: Entrenar YOLO usando el Dataset Maestro.

**Módulos**:
- `core/trainer_manager.py`: Orquestador de entrenamiento
- `core/training_feedback_manager.py`: Gestor de feedback loop
- `core/dataset_backup_manager.py`: Gestión de versiones y respaldos

**Funcionalidades**:
- Distribuir dataset (train/val/test)
- Entrenar YOLO localmente
- Monitorear métricas en tiempo real
- Evaluar resultados (positivo/negativo)
- Feedback automático para mejoras
- Feedback con confirmación para empeoramientos
- Regresar frames problemáticos

**Feedback Loop**:
1. Entrenar modelo → Obtener métricas
2. Comparar con modelo anterior
3. Si mejora (positivo): Aceptar automáticamente
4. Si empeora (negativo): Solicitar confirmación del usuario
5. Si usuario confirma: Regresar frames problemáticos al Dataset Interno

### 3️⃣ Capa de INFERENCIA

**Propósito**: Procesar videos reales y generar trayectorias.

**Módulos**:
- `core/object_tracker.py`: Tracker de objetos con ByteTrack
- `core/gates_counter.py`: Contador con gates
- `core/traffic_analyser.py`: Analizador de tráfico

**Funcionalidades**:
- Detectar objetos con YOLO
- Asignar IDs con ByteTrack
- Generar trayectorias (objeto + tiempo)
- Integración opcional con Behavior Validator

### 4️⃣ Capa de COMPORTAMIENTO

**Propósito**: Validar y corregir clasificaciones usando características de movimiento.

**Módulos**:
- `core/behavior_feature_extractor.py`: Extracción de 24 features de trayectorias
- `core/behavior_validator.py`: Validador y corrector de clasificaciones
- `core/behavior_learner.py`: Aprendizaje continuo de patrones
- `utils/behavior_database_manager.py`: Gestión de base de datos de comportamiento

**Features Extraídas (24)**:
- **Velocidad** (4): v_mean, v_max, v_std, v_percentile_75
- **Aceleración** (4): a_mean, a_max, a_min, a_std
- **Heading** (3): turn_rate_mean, turn_rate_max, heading_std
- **Curvatura** (2): curvature_mean, curvature_std
- **Rectitud** (1): straightness_ratio
- **Stop-and-go** (2): stop_count, stop_time_ratio
- **Suavidad** (1): jerk_mean
- **BBox** (4): bbox_area_mean, bbox_area_std, aspect_ratio_mean, bbox_variation
- **Duración** (2): track_length_frames, time_visible_seconds
- **Interacciones** (2): min_distance_to_others, density_around

**Reglas de Corrección Conservadoras**:
1. No corregir si YOLO muy seguro (conf > 0.90) y track estable (>30 frames)
2. Solo corregir si contradicción fuerte: p_behavior(yolo_class) < 0.20 y p_behavior(best) > 0.70
3. Peso dinámico: w_behavior crece con longitud del track
4. Score combinado: score_behavior > score_yolo * 1.2
5. Anti-flip-flop: Requerir M ventanas consecutivas (default: 3)

**Estructura**:
```
data/behavior_database/
├── datasets/
│   └── behavior_samples.parquet
├── models/
│   └── v001/
│       ├── behavior_model_v001.joblib
│       ├── scaler_v001.joblib
│       └── feature_schema_v001.json
└── stats/
    └── behavior_statistics_v001.json
```

### 5️⃣ Capa de AFORO

**Propósito**: Conteo confiable usando trayectorias y gates.

**Módulos**:
- `core/gates_counter.py`: Contador con gates
- `core/traffic_analyser.py`: Analizador de tráfico

**Funcionalidades**:
- Usar trayectorias (IDs) para evitar doble conteo
- Usar líneas y zonas definidas por cámara
- Contar solo cuando un ID cruza correctamente
- Evitar contar el mismo objeto varias veces

### 6️⃣ Behavior Validator (Control de Calidad)

**Propósito**: Validar que eventos tengan sentido y filtrar falsos positivos.

**Integración**:
- Se integra en `object_tracker.py` durante el tracking
- Buffer de ventanas por track_id (últimos 60 frames)
- Validación conservadora según reglas
- Logging de correcciones

### 7️⃣ Feedback Loop (Aprendizaje Controlado)

**Propósito**: Mejora continua del modelo YOLO.

**Flujo**:
1. Entrenar modelo → Obtener métricas
2. Comparar con modelo anterior
3. Si mejora: Aceptar automáticamente
4. Si empeora: Solicitar confirmación
5. Si usuario confirma: Regresar frames problemáticos
6. Frames regresados → Dataset Interno → Dataset Maestro → Nuevo entrenamiento

## Flujo de conteo por video y verificación

Este flujo conecta las capas de **Inferencia** (gates_counter), **Aforo** y **Comportamiento** cuando se procesan videos desde línea de comandos.

### Script: `scripts/contar_vehiculos_video.py`

- **Uso**: Procesa un video con YOLO + ByteTrack, cuenta vehículos únicos por clase (trayectorias con stitching opcional).
- **Opciones relevantes**:
  - `--video`, `--modelo`: video y modelo .pt (por defecto el best.pt más reciente).
  - `--export-pkl`: guarda trayectorias en un PKL en `data/resultados_conteo/<video_stem>_trayectorias.pkl` para verificación posterior.
  - `--behavior-learning`: activa el aprendizaje de trayectorias/comportamiento; al terminar el conteo se ejecuta `_analyze_behavior_and_learn()` en gates_counter y se guardan patrones en `data/behavior_patterns.json`.
- **Salidas**: JSON de resultado en `data/resultados_conteo/`, archivo de progreso, y opcionalmente el PKL y los patrones de comportamiento.

### Script: `scripts/visualizar_trayectorias.py`

- **Uso**: Lee un PKL de trayectorias (generado con `--export-pkl`) y las dibuja para verificación.
- **Funcionalidad**:
  - Gráfico 2D: todas las trayectorias en el plano (x, y), colores por clase. Por defecto muestra el **track_id** en cada trayectoria (anotación "ID {tid}").
  - Selección por click: al hacer click en una trayectoria se muestra "ID: X, Clase: Y" en la ventana para verificar que el ID y la clase son correctos.
  - Opcional `--overlay`: superpone trayectorias sobre un frame del video (imagen estática).
- **Ejemplo**: `python scripts/visualizar_trayectorias.py "data/resultados_conteo/GX010326_trayectorias.pkl"`

### Patrones de comportamiento

- **Dónde se guardan**: `data/behavior_patterns.json` (configurable vía `behavior_patterns_path` en GatesCounter).
- **Cuándo se generan**: al ejecutar el conteo con `--behavior-learning`; el mismo flujo de conteo (capas Inferencia + Aforo) alimenta la capa de Comportamiento (BehaviorPatternLearner) y persiste los patrones para uso posterior (p. ej. clasificador de comportamiento en siguientes ejecuciones).

## Módulos Detallados

### `core/dataset_maestro.py`

**Clase**: `DatasetMaestro`

**Métodos principales**:
- `add_source()`: Agrega fuente de datos (interna o externa)
- `generate_distribution()`: Genera distribución train/val/test
- `get_statistics()`: Obtiene estadísticas del Dataset Maestro
- `create_version()`: Crea versión del Dataset Maestro

**Uso**:
```python
from core.dataset_maestro import DatasetMaestro

maestro = DatasetMaestro()
stats = maestro.add_source(
    source_path=Path("datasets_anotaciones"),
    source_type="internal",
    source_name="mi_dataset"
)
```

### `core/dataset_validator.py`

**Clase**: `DatasetValidator`

**Validaciones**:
- Formato de imágenes (resolución mínima, formato válido)
- Anotaciones YOLO (coordenadas válidas, clases válidas)
- Duplicados (hash MD5)
- Balance de clases
- Calidad visual (blur, contraste) - solo en modo estricto

**Uso**:
```python
from core.dataset_validator import DatasetValidator

validator = DatasetValidator(strict_mode=False, min_resolution=(640, 480))
results = validator.validate_dataset(images_dir, labels_dir)
```

### `core/external_dataset_integrator.py`

**Clase**: `ExternalDatasetIntegrator`

**Datasets soportados**:
- COCO: Conversión desde formato COCO JSON
- BDD100K: Conversión desde formato BDD100K JSON
- OpenDD: Placeholder (requiere implementación específica)
- SDD: Placeholder (requiere implementación específica)

**Uso**:
```python
from core.external_dataset_integrator import ExternalDatasetIntegrator

integrator = ExternalDatasetIntegrator()
stats = integrator.integrate_coco(coco_path=Path("coco_dataset"))
```

### `core/training_feedback_manager.py`

**Clase**: `TrainingFeedbackManager`

**Métodos principales**:
- `evaluate_training_result()`: Evalúa resultado (positivo/negativo)
- `process_positive_result()`: Procesa resultado positivo automáticamente
- `process_negative_result()`: Procesa resultado negativo con confirmación
- `return_frames_to_internal()`: Regresa frames problemáticos

**Configuración**:
```json
{
  "training": {
    "feedback_loop": {
      "enabled": true,
      "auto_positive": true,
      "confirm_negative": true,
      "threshold_improvement": 0.01
    }
  }
}
```

### `core/behavior_feature_extractor.py`

**Clase**: `BehaviorFeatureExtractor`

**Métodos principales**:
- `extract_features()`: Extrae 24 features de una ventana de trayectoria
- `get_feature_names()`: Retorna lista de nombres de features en orden
- `extract_features_batch()`: Extrae features de múltiples trayectorias

**Uso**:
```python
from core.behavior_feature_extractor import BehaviorFeatureExtractor

extractor = BehaviorFeatureExtractor(fps=30.0)
features = extractor.extract_features(trajectory_window)
```

### `core/behavior_validator.py`

**Clase**: `BehaviorValidator`

**Métodos principales**:
- `load_model()`: Carga modelo versionado
- `predict()`: Predice probabilidades por clase
- `validate_and_correct()`: Valida y corrige clasificación
- `get_correction_statistics()`: Obtiene estadísticas de correcciones

**Uso**:
```python
from core.behavior_validator import BehaviorValidator

validator = BehaviorValidator(fps=30.0, model_version="v001")
corrected_class, was_corrected, reason = validator.validate_and_correct(
    track_id=123,
    yolo_class=0,
    yolo_confidence=0.85,
    trajectory_window=window,
    track_length=45
)
```

### `core/behavior_learner.py`

**Clase**: `BehaviorLearner`

**Métodos principales**:
- `collect_reliable_trajectories()`: Recolecta trayectorias confiables
- `add_samples_to_database()`: Agrega muestras a la base de datos
- `should_retrain()`: Decide si debe reentrenar
- `validate_new_model()`: Valida nuevo modelo vs anterior

**Criterios de reentrenamiento**:
- Mínimo de videos procesados (default: 5)
- Mínimo de días desde último entrenamiento (default: 7)

### `utils/behavior_database_manager.py`

**Clase**: `BehaviorDatabaseManager`

**Métodos principales**:
- `save_dataset()`: Guarda dataset en Parquet
- `load_dataset()`: Carga dataset desde Parquet
- `save_model()`: Guarda modelo versionado
- `load_model()`: Carga modelo versionado
- `validate_feature_compatibility()`: Valida compatibilidad de features
- `features_to_array()`: Convierte features dict a array ordenado

## Flujos de Trabajo

### Flujo 1: Agregar Datos al Dataset Maestro

```
1. Usuario tiene frames en "datasets_anotaciones/"
2. DatasetMaestro.add_source() → Normaliza y valida
3. DatasetValidator valida calidad
4. Frames agregados a Dataset Maestro
5. Estadísticas actualizadas
```

### Flujo 2: Entrenar Modelo con Feedback Loop

```
1. TrainerManager.train_model() → Entrena YOLO
2. Obtiene métricas (mAP50, precision, recall)
3. TrainingFeedbackManager.evaluate_training_result()
4. Si mejora: Aceptar automáticamente
5. Si empeora: Mostrar diálogo de confirmación
6. Si usuario confirma: Regresar frames problemáticos
```

### Flujo 3: Validación por Comportamiento

```
1. ObjectTracker procesa frame
2. YOLO detecta objetos y asigna IDs
3. Buffer de ventanas actualizado
4. Si hay suficientes frames: BehaviorValidator valida
5. Si contradicción fuerte: Aplicar corrección conservadora
6. Anti-flip-flop: Requerir M ventanas consecutivas
7. Clasificación corregida aplicada
```

### Flujo 4: Aprendizaje Continuo

```
1. BehaviorLearner recolecta trayectorias confiables
2. Genera ventanas deslizantes (2s con step 1s)
3. Extrae features y agrega a base de datos
4. Verifica criterios de reentrenamiento
5. Si cumple: Ejecutar train_behavior_model.py
6. Validar nuevo modelo vs anterior
7. Si mejora: Aceptar, si no: Rollback
```

## Configuración

### Dataset Maestro

```json
{
  "dataset_maestro": {
    "path": "data/dataset_maestro",
    "external_datasets": {
      "enabled": false,
      "coco": {"enabled": true},
      "bdd100k": {"enabled": true},
      "opendd": {"enabled": true},
      "sdd": {"enabled": true}
    },
    "validation": {
      "enabled": true,
      "strict_mode": false,
      "min_resolution": [640, 480],
      "check_duplicates": true,
      "check_balance": true
    }
  }
}
```

### Behavior Validation

```json
{
  "behavior_validation": {
    "enabled": false,
    "model_version": "v001",
    "min_frames_for_validation": 20,
    "window_size_frames": 60,
    "yolo_confidence_threshold": 0.90,
    "behavior_contradiction_threshold": 0.20,
    "behavior_alternative_threshold": 0.70,
    "min_consecutive_windows": 3
  }
}
```

### Feedback Loop

```json
{
  "training": {
    "feedback_loop": {
      "enabled": false,
      "auto_positive": true,
      "confirm_negative": true,
      "threshold_improvement": 0.01
    }
  }
}
```

## Dependencias Nuevas

```txt
pandas>=1.5.0          # Para Parquet y manipulación de datos
scikit-learn>=1.0.0    # Para modelos de clasificación
joblib>=1.0.0          # Para serialización de modelos
pyarrow>=10.0.0        # Para lectura/escritura de Parquet
numpy>=1.21.0          # Operaciones numéricas (ya incluido)
scipy>=1.9.0           # Análisis estadístico (ya incluido)
```

## Decisiones de Diseño

### 1. Separación de Responsabilidades

- **Dataset Maestro**: Gestiona datos de entrenamiento (frames, labels)
- **Behavior Validator**: Gestiona validación en tiempo real (trayectorias, correcciones)
- **Feedback Loop**: Gestiona mejora continua (evaluación de resultados)

### 2. Compatibilidad y Robustez

- Todos los sistemas son opcionales (pueden deshabilitarse)
- Graceful degradation: Si falla, continúa con flujo básico
- No rompe código existente

### 3. Versionado Unificado

- Dataset Maestro: Usa `DatasetBackupManager` existente
- Behavior Models: Versionado propio (v001, v002, ...)
- Feature Schema: Versionado explícito para compatibilidad

### 4. Conservador por Defecto

- Behavior Validator: Solo corrige si contradicción fuerte
- Feedback Loop: Automático para positivo, confirmación para negativo
- Validación: Modo permisivo por defecto, estricto opcional

## Métricas de Éxito

### Dataset Maestro
- Unificación exitosa de todas las fuentes
- Reducción de duplicados >90%
- Mejora en balance de clases

### Behavior Validator
- Mejora del 5-10% en accuracy por clase problemática
- Reducción del 20-30% en clasificaciones incorrectas
- Aumento <5% en tiempo de procesamiento
- Latencia <10ms por track

### Feedback Loop
- Automatización del 80% de mejoras positivas
- Reducción del 50% en tiempo de revisión manual

## Consideraciones de Producción

1. **Performance**: Validación y normalización optimizadas
2. **Escalabilidad**: Soporta miles de frames y tracks
3. **Manejo de Errores**: Robusto en todos los módulos
4. **Logging**: Detallado para debugging
5. **Seguridad**: Validación de rutas y permisos
6. **Testing**: Tests unitarios e integración (pendiente)

## Próximos Pasos

1. Implementar UI para Dataset Maestro
2. Implementar UI para datasets externos
3. Implementar UI para behavior validation
4. Agregar tests unitarios
5. Optimizar performance de validación
6. Completar conversión de OpenDD y SDD
