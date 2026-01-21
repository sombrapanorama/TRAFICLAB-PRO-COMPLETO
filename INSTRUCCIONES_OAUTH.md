# Instrucciones de Configuración OAuth 2.0 para Google Drive

## ¿Por qué OAuth 2.0?

Las Service Accounts de Google Drive creadas después del 15 de abril de 2025 **no tienen cuota de almacenamiento propia**. Esto significa que aunque pueden crear carpetas, no pueden subir archivos.

**OAuth 2.0** permite usar tu cuenta personal de Google, que sí tiene cuota de almacenamiento, evitando este problema.

---

## Paso 1: Configurar en Google Cloud Console

### 1.1. Crear o seleccionar proyecto

1. Ve a [Google Cloud Console](https://console.cloud.google.com/)
2. Selecciona un proyecto existente o crea uno nuevo:
   - Click en el selector de proyectos (arriba)
   - "Nuevo proyecto"
   - Nombre: "TrafficLab Pro"
   - Crear

### 1.2. Habilitar Google Drive API

1. En el menú lateral, ve a **"APIs & Services"** → **"Library"**
2. Busca "Google Drive API"
3. Click en "Google Drive API"
4. Click en **"Enable"** (Habilitar)

### 1.3. Configurar pantalla de consentimiento OAuth

1. Ve a **"APIs & Services"** → **"OAuth consent screen"**
2. Selecciona **"External"** (para cuentas personales de Google)
3. Click en **"Create"**
4. Completa el formulario:
   - **App name**: "TrafficLab Pro"
   - **User support email**: Tu email
   - **Developer contact information**: Tu email
5. Click en **"Save and Continue"**
6. En "Scopes", click en **"Add or Remove Scopes"**
   - Busca y selecciona: `https://www.googleapis.com/auth/drive`
   - Click en **"Update"** → **"Save and Continue"**
7. En "Test users" (opcional para desarrollo):
   - Click en **"Add Users"**
   - Agrega tu email de Google
   - Click en **"Save and Continue"**
8. Click en **"Back to Dashboard"**

### 1.4. Crear credenciales OAuth

1. Ve a **"APIs & Services"** → **"Credentials"**
2. Click en **"Create Credentials"** → **"OAuth client ID"**
3. Si es la primera vez, te pedirá configurar la pantalla de consentimiento (ya lo hiciste)
4. Selecciona **"Application type"**: **"Desktop app"**
5. **Name**: "TrafficLab Pro Desktop"
6. Click en **"Create"**
7. Se mostrará un diálogo con el **Client ID** y **Client Secret**
8. Click en **"Download JSON"**
9. El archivo se descargará con un nombre como `client_secret_XXXXX.json`

### 1.5. Preparar el archivo de credenciales

1. Renombra el archivo descargado a: `client_secret.json`
2. Muévelo a la carpeta del proyecto: `C:\Entrenamiento Yolo\trafficlab_pro\client_secret.json`

---

## Paso 2: Configurar en la aplicación

### 2.1. Abrir diálogo de configuración

1. Abre TrafficLab Pro
2. Ve a **"Configuración"** → **"Google Drive"**

### 2.2. Seleccionar tipo de autenticación

1. En **"Tipo de autenticación"**, selecciona: **"OAuth 2.0 (Recomendado)"**

### 2.3. Seleccionar archivo de credenciales

1. Click en **"📂 Buscar"** junto a "Archivo de credenciales"
2. Navega a `trafficlab_pro\client_secret.json`
3. Selecciona el archivo

### 2.4. Ingresar Folder ID

1. En **"Folder ID"**, ingresa el ID de tu carpeta en Google Drive:
   - Abre Google Drive en el navegador
   - Abre la carpeta que quieres usar (o crea una nueva)
   - Copia el ID de la URL: `https://drive.google.com/drive/folders/XXXXX`
   - El `XXXXX` es el Folder ID
   - Pégalo en el campo "Folder ID"

### 2.5. Autenticar con OAuth

1. Click en el botón **"🔐 Autenticar con OAuth"**
2. Se abrirá un diálogo de autenticación
3. Click en **"🌐 Abrir Navegador"**
4. Se abrirá tu navegador predeterminado
5. Inicia sesión con tu cuenta de Google
6. Revisa los permisos solicitados
7. Click en **"Permitir"** o **"Allow"**
8. Serás redirigido a una página de confirmación
9. Cierra el navegador y vuelve a la aplicación
10. El diálogo mostrará "✅ Autorización exitosa!"
11. Click en **"OK"**

### 2.6. Probar conexión

1. Click en **"🔍 Probar Conexión"**
2. Deberías ver: "Conexión exitosa! Acceso verificado a la carpeta."

### 2.7. Guardar configuración

1. Click en **"💾 Guardar"**
2. La configuración se guardará y podrás usar Google Drive

---

## Paso 3: Verificar funcionamiento

1. Ve a la pestaña **"☁️ Drive"** en la aplicación
2. Deberías ver el estado: **"✅ Conectado"**
3. Intenta subir un video o dataset desde la pestaña Drive
4. Debería funcionar sin errores de cuota

---

## Solución de problemas

### Error: "No se pudo generar la URL de autorización"

- Verifica que el archivo `client_secret.json` esté en la ubicación correcta
- Verifica que el archivo no esté corrupto (debe ser JSON válido)
- Asegúrate de haber habilitado la Google Drive API en Cloud Console

### Error: "No hay token OAuth válido"

- Vuelve a hacer clic en "🔐 Autenticar con OAuth"
- Asegúrate de completar todo el flujo de autorización en el navegador

### Error: "Error al procesar autorización"

- Verifica que el puerto 8080 no esté en uso por otra aplicación
- Cierra otras aplicaciones que puedan estar usando ese puerto
- Intenta nuevamente

### El token expira

- Los tokens OAuth pueden expirar después de un tiempo
- Si esto sucede, simplemente vuelve a hacer clic en "🔐 Autenticar con OAuth"
- El token se renovará automáticamente

---

## Notas importantes

- **Seguridad**: El archivo `token.json` contiene credenciales de acceso. No lo compartas ni lo subas a repositorios públicos.
- **Cuota**: Con OAuth 2.0, usas la cuota de tu cuenta personal de Google (15 GB gratis, más si tienes Google One).
- **Múltiples usuarios**: Cada usuario debe autenticarse con su propia cuenta de Google.
- **Backup**: Guarda una copia de `client_secret.json` en un lugar seguro.

---

## Comparación: Service Account vs OAuth 2.0

| Característica | Service Account | OAuth 2.0 |
|---------------|-----------------|-----------|
| Cuota de almacenamiento | ❌ No (requiere Shared Drive) | ✅ Sí (usa tu cuenta) |
| Requiere Google Workspace | ✅ Para Shared Drives | ❌ No |
| Configuración inicial | Simple | Más pasos |
| Renovación de tokens | Automática | Automática |
| Recomendado para | Equipos con Workspace | Usuarios individuales |

---

¡Listo! Ya puedes usar Google Drive con OAuth 2.0 sin problemas de cuota.
