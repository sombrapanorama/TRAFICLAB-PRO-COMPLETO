# Pipeline de entrenamiento (runbook)

Flujo de trabajo para mantener el índice, la auditoría, el estado del sistema y el modelo de comportamiento al día. Los **aforos manuales** y la validación Factor K quedan para la **última fase**, cuando estén organizados.

## Diagrama de flujo

```mermaid
flowchart LR
    subgraph fases_core [Fases principales]
        F1[Fase 1: Indice]
        F2[Fase 2: Auditoria]
        F3[Fase 3: Estado]
        F4[Fase 4: Entrenar comportamiento]
    end
    subgraph fase_aforos [Al final cuando corresponda]
        F5[Fase 5: Aforos y validacion Factor K]
    end
    F1 --> F2 --> F3 --> F4
    F4 -.->|"opcional"| F5
```

## Estructura de datos

| Ruta | Contenido |
|------|-----------|
| `data/resultados_conteo` | `*_resultado_*.json`, `*_trayectorias.pkl`, `procesar_lote_log.txt`, `procesar_lote_errores.txt` |
| `data/unified_database/links` | `videos_indice.json`, `videos_procesados_lote.json` |
| `data/unified_database` | `auditoria_entrenamiento.json`, `estado_sistema_entrenamiento.json` |
| `data/unified_database/behavior_training/datasets` | `behavior_samples.parquet` |
| `data/validation` | Aforos manuales (opcional hasta Fase 5): `aforos_manuales_simples.json`, `aforos_manuales_referencia.json`, etc. |

El origen de verdad del conteo y de las trayectorias es `data/resultados_conteo`. El índice (`videos_indice.json`) consolida esa información con el registro de lote, el parquet de comportamiento y (opcionalmente) los aforos.

## Tabla de fases

| Fase | Descripción | Script | Entradas | Salidas |
|------|-------------|--------|----------|---------|
| 1 | Actualizar índice | `scripts/actualizar_indice_videos.py` | resultados_conteo, lote, behavior parquet, (opcional) aforos | `data/unified_database/links/videos_indice.json` |
| 2 | Auditar datos | `scripts/auditar_datos_entrenamiento.py` | índice | `data/unified_database/auditoria_entrenamiento.json` |
| 3 | Estado del sistema | `scripts/estado_sistema_entrenamiento.py` | índice, auditoría | Consola y opcionalmente `estado_sistema_entrenamiento.json` |
| 4 | Entrenar modelo de comportamiento | `scripts/train_behavior_model.py` o `scripts/train_behavior_lstm.py` | `behavior_samples.parquet` | Modelo versionado en `data/unified_database/behavior_training/` |
| 5 | Aforos y validación (última) | Re-ejecutar índice y auditoría; luego `scripts/validar_modelo_factor_k.py` | Aforos organizados, resultados de conteo | Reportes Factor K |

**Fase 5** es opcional hasta que los aforos manuales y la validación estén listos. Requiere: `data/validation/videos_validacion.json` (videos a validar), `data/validation/config_validacion.json` (modelo_path, etc.) y `data/validation/aforos_manuales_simples.json`. Con `--usar-conteos-existentes` usa los conteos ya guardados en `data/resultados_conteo` y no ejecuta el modelo. Reportes en `results/validation/ejecucion_<timestamp>/`.

## Orden de ejecución recomendado

Para seguir con las nuevas fases (sin aforos):

1. **Fase 1** → **Fase 2** → **Fase 3** → **Fase 4**

Cuando los aforos estén listos:

5. Re-ejecutar **Fase 1** y **Fase 2**, luego ejecutar **Fase 5** (`validar_modelo_factor_k.py`).

## Comandos por fase

```bash
# Fase 1
python scripts/actualizar_indice_videos.py

# Fase 2
python scripts/auditar_datos_entrenamiento.py

# Fase 3
python scripts/estado_sistema_entrenamiento.py
# Con salida JSON: python scripts/estado_sistema_entrenamiento.py --json

# Fase 4 (elegir uno)
python scripts/train_behavior_model.py
# Con opciones: --max-depth 20 --min-samples-leaf 5 --outlier-method remove|cap --no-stratify
# o
python scripts/train_behavior_lstm.py

# Fase 5 (cuando los aforos estén organizados)
python scripts/actualizar_indice_videos.py
python scripts/auditar_datos_entrenamiento.py
python scripts/validar_modelo_factor_k.py
# Opción para usar conteos ya guardados: python scripts/validar_modelo_factor_k.py --usar-conteos-existentes
```

## Ejecutar fases 1–5 en una sola invocación

Para dejar índice, auditoría, estado, (opcionalmente) modelo de comportamiento y (opcionalmente) validación Factor K al día:

```bash
python scripts/ejecutar_fases_entrenamiento.py
# Incluir Fase 5 (Factor K):
python scripts/ejecutar_fases_entrenamiento.py --fases 1,2,3,4,5
# Fase 5 usando conteos ya guardados (no ejecutar modelo):
python scripts/ejecutar_fases_entrenamiento.py --fases 1,2,3,4,5 --usar-conteos-existentes
# Solo índice, auditoría, estado y Factor K:
python scripts/ejecutar_fases_entrenamiento.py --fases 1,2,3,5 --usar-conteos-existentes
```

Opciones: ver ayuda con `--help` (por ejemplo elegir solo algunas fases, el tipo de entrenamiento en Fase 4, o `--usar-conteos-existentes` para Fase 5).

## Mejora del modelo (Fase 4)

### Recomendaciones para RandomForest (`train_behavior_model.py`)

- **Regularización**: Por defecto se usa `max_depth=20` y `min_samples_leaf=5` para reducir overfitting. Si el gap val/test es grande, mantener o bajar `max_depth`; si el modelo se queda corto, subir (p. ej. 25–30) o usar `--max-depth 0` para sin límite.
- **Desbalance de clases**: El script usa `class_weight='balanced'` en el RandomForest. Revisar al inicio el log "Conteo por clase_id"; si alguna clase tiene muy pocas muestras, valorar más datos o técnicas adicionales (p. ej. submuestreo/SMOTE en el futuro).
- **Estratificación**: Por defecto el split train/val/test se hace por video y se estratifica por la clase predominante de cada video, para que la proporción de clases sea similar en los tres conjuntos. Si falla (p. ej. pocos videos o clases raras), se usa split aleatorio por video; se puede forzar sin estratificar con `--no-stratify`.
- **Outliers**: Por defecto se eliminan filas fuera de 3×IQR (`--outlier-method remove`). Para no perder muestras, usar `--outlier-method cap` (winsorizar al rango IQR).

### Dónde ver métricas por versión

- **Estadísticas**: `data/unified_database/behavior_training/stats/behavior_statistics_<version>.json` incluye `val_metrics`, `test_metrics`, `per_class_metrics`, `confusion_matrix`, `confusion_matrix_labels` y `feature_importances`.
- **Metadata del modelo**: En `data/unified_database/behavior_training/models/<version>/metadata_<version>.json` están las mismas métricas y los hiperparámetros usados.

### Cuándo usar RF vs LSTM

- **RandomForest** (`train_behavior_model.py`): Más rápido y estable con pocos datos; no requiere GPU. Recomendado como primera opción y para iterar rápido. Usa un vector de features por ventana (sin secuencia temporal).
- **LSTM** (`train_behavior_lstm.py`): Aprovecha secuencias temporales (ventanas de varios timesteps). Útil si se prioriza el orden en el tiempo y hay suficientes datos; requiere PyTorch y más tiempo de entrenamiento. Las métricas se guardan en el mismo directorio `stats/` con el mismo esquema de nombres para comparar versiones.

## Referencias

- Estructura de `data/unified_database`: [data/unified_database/README.md](../data/unified_database/README.md)
- Arquitectura de módulos: [docs/ARQUITECTURA_MODULOS.md](ARQUITECTURA_MODULOS.md)
