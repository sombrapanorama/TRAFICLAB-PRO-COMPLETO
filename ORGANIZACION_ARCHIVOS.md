# 📁 Organización de Archivos - TrafficLab Pro

## ✅ Archivos Movidos y Ajustados

### Archivos de Configuración
- ✅ `collaborative_config.json` → Movido a `trafficlab_pro/`
- ✅ Todas las rutas ajustadas para ser relativas a `trafficlab_pro/`

### Rutas Ajustadas
- ✅ `credentials.json` → Relativo a `trafficlab_pro/`
- ✅ `token.json` → Relativo a `trafficlab_pro/`
- ✅ `collaborative_config.json` → Relativo a `trafficlab_pro/`
- ✅ Todas las referencias de `parent.parent.parent` cambiadas a `parent.parent`

## 📂 Estructura de Carpetas dentro de trafficlab_pro/

```
trafficlab_pro/
├── collaborative_config.json    # Configuración de usuarios del equipo
├── credentials.json             # Credenciales OAuth (NO subir a Git)
├── token.json                   # Token OAuth (NO subir a Git)
├── client_secret.json           # Cliente secreto OAuth (NO subir a Git)
├── trafficlab_config.json       # Configuración principal
├── trafficlab_pro.log           # Logs de la aplicación
├── main.py                      # Punto de entrada
├── core/                        # Módulos principales
├── gui/                         # Interfaz gráfica
├── utils/                       # Utilidades
├── models/                      # Modelos YOLO
├── runs/                        # Resultados de entrenamiento
├── roboflow_dataset/            # Datasets distribuidos
├── modelos_compartidos/         # Modelos compartidos entre equipo
├── datasets_anotaciones/        # Frames anotados
├── Frames por validar/          # Frames pendientes de revisión
└── Videos sin procesar/         # Videos a procesar
```

## 🔧 Cambios Realizados

### 1. Rutas Relativas
Todas las rutas ahora son relativas a `trafficlab_pro/`:
- Antes: `trafficlab_pro/credentials.json`
- Ahora: `credentials.json` (relativo a `trafficlab_pro/`)

### 2. Referencias de Directorio
- Antes: `Path(__file__).parent.parent.parent` (subía hasta raíz)
- Ahora: `Path(__file__).parent.parent` (solo hasta `trafficlab_pro/`)

### 3. Archivos de Configuración
- `collaborative_config.json` ahora está en `trafficlab_pro/`
- Todas las referencias actualizadas para buscarlo ahí primero

## 📝 Notas Importantes

### Para Compartir la Aplicación
1. **Comparte solo la carpeta `trafficlab_pro/`**
2. **NO incluyas**:
   - `credentials.json`
   - `token.json`
   - `client_secret.json`
   - `.env` (si existe)
   - Archivos `.pt` grandes
   - `trafficlab_pro.log`

### Para Usar la Aplicación
1. Copia `trafficlab_pro/` a donde quieras
2. Configura tus credenciales OAuth (si usas Google Drive)
3. Ejecuta `python main.py` desde dentro de `trafficlab_pro/`

## ✅ Verificación

Para verificar que todo está correcto:
1. Ejecuta la aplicación desde `trafficlab_pro/`
2. Verifica que se cargue `collaborative_config.json` correctamente
3. Verifica que las rutas de modelos, datasets, etc. funcionen
