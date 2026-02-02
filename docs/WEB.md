# TrafficLab Pro - Capa web

El proyecto se puede levantar como aplicación web (FastAPI + Jinja2) además de la GUI de escritorio (PyQt6).

## Instalación de dependencias web

```bash
pip install -r requirements-web.txt
```

(O incluir en `requirements.txt`: `fastapi`, `uvicorn[standard]`, `jinja2`, `python-multipart`.)

## Arrancar el servidor

Desde la **raíz del proyecto** (importante para que se resuelvan bien las rutas):

```bash
uvicorn web.main:app --reload --host 0.0.0.0 --port 8000
```

En **PowerShell** (si `cd` y `&&` no funcionan):

```powershell
Set-Location C:\PANORAMA\TraficLabPro
uvicorn web.main:app --reload --port 8000
```

(Ajusta la ruta si tu proyecto está en otra carpeta.)

- **Sin recarga**: `uvicorn web.main:app --host 0.0.0.0 --port 8000`
- **Solo local**: `uvicorn web.main:app --reload --port 8000`

Abre en el navegador: **http://localhost:8000**

Si ves **Internal Server Error (500)**, la respuesta en texto plano incluye el traceback completo. Copia ese texto para depurar. También puedes comprobar la app con:

```bash
python scripts/verificar_web.py
```

## Rutas

| Ruta | Descripción |
|------|-------------|
| `/` | Inicio (enlaces a Pipeline, Estado, Modelos, Conteo, Entrenamiento, Trayectorias; últimos trabajos) |
| `/pipeline` | Ejecutar pipeline de entrenamiento (fases 1–4) en segundo plano |
| `/estado` | Ver estado del sistema (índice, auditoría, resúmenes) |
| `/modelos` | Listar modelos YOLO (runs) y de comportamiento (behavior_training) |
| `/conteo` | Elegir video y modelo, lanzar conteo headless y ver estado/resultado |
| `/entrenamiento` | Lanzar entrenamiento YOLO desde checkpoint y ver estado |
| `/trayectorias` | Explorador de videos indexados (lista desde índice, enlace a viewer) |
| `/trayectorias/viewer` | Viewer de trayectorias (metadata, tracks, canvas 2D); requiere `?video_id=` |
| `/aforos` | Comparación de aforos (conteo IA vs manual); tabla y exportar CSV/JSON |
| `/api/estado` | API: estado en JSON (`?refresh=true` para actualizar) |
| `/api/aforos/comparacion` | API: lista comparación aforos (video_id, total_conteo, aforo_manual, diferencia, %) |
| `/api/aforos/comparacion/export` | API: exportar informe (`?format=csv` o `?format=json`) |
| `/api/videos` | API: listar videos desde índice (`?limit`, `offset`, `tiene_pkl`) |
| `/api/videos/{video_id}` | API: metadata de un video (incluye `aggregate_source`) |
| `/api/videos/{video_id}/tracks` | API: lista de tracks (sin puntos; `?limit`, `offset`, `order`, `class_id`) |
| `/api/videos/{video_id}/tracks/points` | API: puntos de varios tracks (`?tracks=1,2,3`, `resolution=preview|full`) |
| `/api/videos/{video_id}/tracks/{track_id}/points` | API: puntos de un track (`?resolution=preview|full`) |
| `/api/pipeline/run` | API: POST para lanzar pipeline (query: `fases`, `entrenamiento`, `sin_entrenamiento`) |
| `/api/modelos` | API: listar modelos YOLO y de comportamiento |
| `/api/conteo/videos` | API: listar videos en data/videos_entrenamiento |
| `/api/conteo/run` | API: POST body `{ video_path, modelo }` para lanzar conteo headless |
| `/api/conteo/status/{job_id}` | API: progreso y resultado del job de conteo |
| `/api/entrenamiento/status` | API: estado del último entrenamiento |
| `/api/entrenamiento/run` | API: POST body `{ checkpoint, epochs }` para lanzar entrenamiento |
| `/api/jobs` | API: últimos jobs (pipeline, conteo, entrenamiento) desde jobs.json |
| `/health` | Health check |
| `/docs` | Documentación Swagger (FastAPI) |

## Estructura

```
web/
├── main.py           # App FastAPI, montaje estático, routers
├── jobs_store.py     # Persistencia opcional de jobs en data/unified_database/jobs.json
├── routers/
│   ├── pages.py      # Páginas HTML (índice, pipeline, estado, modelos, conteo, entrenamiento)
│   ├── pipeline.py   # API pipeline, estado y jobs
│   ├── modelos.py    # API modelos YOLO y comportamiento
│   ├── conteo.py     # API conteo (videos, run, status)
│   ├── entrenamiento.py  # API entrenamiento YOLO (status, run)
│   └── trayectorias.py   # API exploración (videos, metadata, tracks, points)
├── templates/        # Jinja2
│   ├── base.html
│   ├── index.html
│   ├── pipeline.html
│   ├── estado.html
│   ├── modelos.html
│   ├── conteo.html
│   ├── entrenamiento.html
│   ├── trayectorias.html
│   └── trayectorias_viewer.html
└── static/
    └── style.css
```

La lógica de negocio sigue en `core/` y `scripts/`; la web invoca scripts (p. ej. `ejecutar_fases_entrenamiento.py`, `estado_sistema_entrenamiento.py`, `contar_vehiculos_video.py --headless`, `continuar_entrenamiento.py`) vía subprocess. Los jobs se registran opcionalmente en `data/unified_database/jobs.json`.

## Conteo headless

El script `scripts/contar_vehiculos_video.py` admite `--headless` para ejecución sin GUI (QCoreApplication). En servidores sin display puede ser necesario `QT_QPA_PLATFORM=offscreen` (Linux).

## Opcional

- Autenticación y permisos si se expone en red.
