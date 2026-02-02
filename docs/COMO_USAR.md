# Cómo usar TrafficLab Pro

Punto de entrada único para arrancar el proyecto y saber qué hacer desde la **web** o desde la **escritorio**.

## Cómo arrancar

| Modo | Comando | Uso recomendado |
|------|---------|------------------|
| **Web** (recomendado) | `pip install -r requirements-web.txt` y luego `uvicorn web.main:app --reload --host 0.0.0.0 --port 8000` | Pipeline, estado, modelos, conteo y entrenamiento desde el navegador. |
| **Escritorio** | `python main.py` | Etiquetado, Drive, análisis de tráfico, benchmark y flujos que requieren GUI. |

Abre **http://localhost:8000** cuando uses la web.

## Qué puedes hacer desde la web

- **Pipeline**: Ejecutar fases 1–4 (índice, auditoría, estado, entrenar modelo de comportamiento) en segundo plano.
- **Estado**: Ver y actualizar el estado del sistema (índice de videos, auditoría, resúmenes).
- **Modelos**: Listar modelos YOLO (`runs/**/weights/best.pt`) y modelos de comportamiento (versiones en `data/unified_database/behavior_training/`).
- **Conteo**: Elegir video y modelo, lanzar conteo en segundo plano y ver progreso/resultado (requiere script headless).
- **Entrenamiento** (opcional): Lanzar entrenamiento YOLO y ver estado.

## Qué puedes hacer desde la escritorio (GUI)

- **Etiquetado**: Extracción de frames, auto-labeling, edición de anotaciones.
- **Entrenamiento YOLO**: Distribuir dataset, entrenar, monitorear métricas, comparar con modelo anterior.
- **Colaborativo**: Enviar modelos al sistema compartido, combinar modelos (Weighted Average, Sequential, Ensemble).
- **Modelos**: Favoritos, historial, validación.
- **Drive**: Sincronización con Google Drive.
- **Conteo**: Procesar video con YOLO + ByteTrack desde la GUI o desde `scripts/contar_vehiculos_video.py`.
- **Análisis de tráfico** y **Benchmark**.

## Runbook y arquitectura

- **Runbook de fases** (índice → auditoría → estado → entrenamiento comportamiento → aforos): [docs/PIPELINE_ENTRENAMIENTO.md](PIPELINE_ENTRENAMIENTO.md).
- **Arquitectura de módulos** (capas de datos, entrenamiento, inferencia, comportamiento): [docs/ARQUITECTURA_MODULOS.md](ARQUITECTURA_MODULOS.md).
- **Web** (rutas, API, estructura): [docs/WEB.md](WEB.md).

## Dónde está cada cosa (datos)

| Ruta | Contenido |
|------|-----------|
| `data/resultados_conteo` | Resultados de conteo (JSON), trayectorias (PKL), logs de lote. |
| `data/unified_database/links` | `videos_indice.json`, `videos_procesados_lote.json`. |
| `data/unified_database` | `auditoria_entrenamiento.json`, `estado_sistema_entrenamiento.json`. |
| `data/unified_database/behavior_training` | Datasets (parquet), modelos versionados, estadísticas. |
| `data/dataset_maestro` | Dataset maestro YOLO (current, versions, metadata). |
| `data/validation` | Aforos manuales (opcional). |
| `runs/` | Resultados de entrenamiento YOLO (weights, métricas). |

Más detalle en [data/unified_database/README.md](../data/unified_database/README.md).

## Configuración

- **Web y scripts**: Usan la raíz del proyecto (`PROJECT_ROOT`) y las rutas anteriores; no requieren config extra para lo básico.
- **GUI y Drive**: La primera vez que ejecutes `python main.py` se crea `trafficlab_config.json`. Ahí se configuran:
  - `google_drive.folder_id`, `google_drive.credentials_file`
  - `paths.*` (carpetas del proyecto)
  - Opciones de tracking, etc.

Variables de entorno (opcional): se puede usar `.env` para rutas o secretos; ver `.env.example` si existe.
