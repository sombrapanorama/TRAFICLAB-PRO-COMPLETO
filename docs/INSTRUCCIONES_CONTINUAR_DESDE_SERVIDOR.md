# Instrucciones para Continuar Entrenamiento desde el Servidor

Este documento explica cómo descargar el proyecto desde el servidor y continuar con el entrenamiento desde donde se quedó.

## Prerrequisitos

1. **Git instalado** en el servidor
2. **Python 3.8+** instalado
3. **CUDA/GPU** disponible (opcional pero recomendado)
4. **Cursor IDE** instalado

## Paso 1: Clonar/Actualizar el Repositorio

```bash
# Si es la primera vez, clonar el repositorio
git clone <URL_DEL_REPOSITORIO> TraficLabPro
cd TraficLabPro

# Si ya existe, actualizar
cd TraficLabPro
git pull origin main
```

## Paso 2: Instalar Dependencias

```bash
# Crear entorno virtual (recomendado)
python -m venv venv

# Activar entorno virtual
# En Windows:
venv\Scripts\activate
# En Linux/Mac:
source venv/bin/activate

# Instalar dependencias
pip install -r requirements.txt
```

## Paso 3: Verificar Dataset de Entrenamiento

El dataset de entrenamiento (`data/training_dataset`) es grande (~127,000 imágenes) y normalmente NO se sube a Git.

**Opciones:**

### Opción A: Si el dataset ya está en el servidor
```bash
# Verificar que existe
python scripts/verificar_entrenamiento.py
```

### Opción B: Si necesitas regenerar el dataset
```bash
# Esto regenera train/val/test desde Dataset Maestro
python scripts/entrenar_con_coco.py
# (Se detendrá después de generar el dataset si ya existe)
```

### Opción C: Si necesitas descargar el dataset completo
El dataset está en `data/training_dataset/` y contiene:
- `train/images/` - ~89,000 imágenes
- `val/images/` - ~25,000 imágenes  
- `test/images/` - ~12,000 imágenes
- `data.yaml` - Configuración YOLO

**Nota:** Este dataset es muy grande (~50-100 GB). Si no está en el servidor, puedes:
1. Copiarlo manualmente desde otra máquina
2. Regenerarlo desde Dataset Maestro (ver Opción B)
3. Usar un servicio de sincronización (rsync, scp, etc.)

## Paso 4: Verificar Checkpoints Disponibles

```bash
# Ver qué experimentos hay disponibles
ls runs/detect/

# Ver checkpoints de un experimento específico
ls runs/detect/trafficlab_coco_*/weights/
```

Los checkpoints importantes son:
- `last.pt` - Última época entrenada (usar para continuar)
- `best.pt` - Mejor modelo según métricas de validación

## Paso 5: Continuar Entrenamiento

### Si tienes un checkpoint específico:

```bash
python scripts/continuar_entrenamiento.py \
    --checkpoint runs/detect/trafficlab_coco_YYYYMMDD_HHMMSS/weights/last.pt \
    --epochs 100
```

### Si quieres empezar desde cero:

```bash
python scripts/entrenar_con_coco.py
```

## Paso 6: Monitorear el Entrenamiento

### Ver progreso en tiempo real:

```bash
# Los logs se guardan en runs/detect/experimento/
tail -f runs/detect/trafficlab_coco_*/results.csv
```

### Verificar estado:

```bash
python scripts/verificar_entrenamiento.py
```

## Información Importante sobre Checkpoints

- **YOLO guarda automáticamente:**
  - `best.pt` - Mejor modelo según mAP@0.5
  - `last.pt` - Última época entrenada
  - Checkpoints cada 10 épocas (configurable)

- **Puedes interrumpir el entrenamiento:**
  - Presiona `Ctrl+C` para detener
  - El último checkpoint se guarda automáticamente
  - Continúa mañana con `continuar_entrenamiento.py`

- **Estructura de directorios:**
```
runs/
└── detect/
    └── trafficlab_coco_YYYYMMDD_HHMMSS/
        ├── weights/
        │   ├── best.pt      # Mejor modelo
        │   ├── last.pt      # Última época (usar para continuar)
        │   └── epoch*.pt    # Checkpoints periódicos
        ├── results.csv      # Métricas por época
        └── args.yaml        # Configuración del experimento
```

## Solución de Problemas

### Error: "Checkpoint no encontrado"
- Verifica la ruta del checkpoint
- Asegúrate de que el experimento existe en `runs/detect/`

### Error: "data.yaml no encontrado"
- Regenera el dataset: `python scripts/entrenar_con_coco.py`
- O especifica la ruta: `--data-yaml ruta/al/data.yaml`

### Error: "Dataset no encontrado"
- Regenera desde Dataset Maestro (ver Paso 3, Opción B)
- O copia manualmente desde otra máquina

### El entrenamiento es muy lento
- Verifica que estás usando GPU: `nvidia-smi`
- Reduce batch_size en la configuración
- Reduce workers si hay problemas de memoria

## Comandos Útiles

```bash
# Ver estado del entrenamiento
python scripts/verificar_entrenamiento.py

# Ver GPU disponible
nvidia-smi

# Ver procesos Python ejecutándose
ps aux | grep python

# Ver espacio en disco
df -h

# Ver tamaño del dataset
du -sh data/training_dataset/
```

## Notas Adicionales

- El entrenamiento puede tomar horas o días dependiendo del hardware
- Se recomienda usar `screen` o `tmux` para mantener la sesión activa
- Los checkpoints se guardan automáticamente, puedes interrumpir y continuar cuando quieras
- El modelo mejor (`best.pt`) se actualiza automáticamente cuando mejora

## Contacto

Si tienes problemas, revisa los logs en `runs/detect/experimento/` o contacta al equipo.
