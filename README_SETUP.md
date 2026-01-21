# 🚀 Guía de Configuración para Desarrolladores

## Instalación Inicial

### 1. Clonar el repositorio
```bash
git clone https://github.com/TU_USUARIO/trafficlab-pro.git
cd trafficlab-pro
```

### 2. Instalar dependencias
```bash
cd trafficlab_pro
pip install -r requirements.txt
```

### 3. Configurar variables de entorno

**IMPORTANTE**: Las credenciales NO están en el repositorio por seguridad.

1. Copia el template:
```bash
cp .env.example .env
```

2. Edita `.env` con tus credenciales:
```env
GOOGLE_DRIVE_CREDENTIALS_FILE=trafficlab_pro/client_secret.json
GOOGLE_DRIVE_TOKEN_FILE=trafficlab_pro/token.json
GOOGLE_DRIVE_AUTH_TYPE=oauth
GOOGLE_DRIVE_FOLDER_ID=tu_folder_id_aqui
```

3. Obtén tus credenciales:
   - Para OAuth: Descarga `client_secret.json` desde Google Cloud Console
   - Colócalo en `trafficlab_pro/client_secret.json`
   - Ejecuta la app y autentica con OAuth (se generará `token.json` automáticamente)

### 4. Ejecutar la aplicación
```bash
python main.py
```

## 🔒 Seguridad

- **NUNCA** subas `.env`, `client_secret.json`, `token.json` o `credentials.json` a Git
- Si accidentalmente subiste credenciales, revócalas inmediatamente en Google Cloud Console
- Comparte credenciales solo por canales seguros (nunca por Git/email)

## 📝 Notas

- El archivo `trafficlab_config.json` se genera automáticamente al ejecutar
- Las rutas a credenciales se leen desde `.env` (variables de entorno)
- Si no existe `.env`, el sistema usa valores por defecto (pero necesitarás configurar las credenciales)

## 🔧 Configuración de Google Drive

### OAuth 2.0 (Recomendado)

1. Ve a [Google Cloud Console](https://console.cloud.google.com/)
2. Crea un proyecto o selecciona uno existente
3. Habilita la **Google Drive API**
4. Ve a "Credenciales" → "Crear credenciales" → "ID de cliente OAuth 2.0"
5. Configura la pantalla de consentimiento OAuth
6. Descarga el JSON como `client_secret.json`
7. Colócalo en `trafficlab_pro/client_secret.json`
8. Ejecuta la app y autentica con OAuth desde la UI

### Service Account (Alternativa)

1. Ve a [Google Cloud Console](https://console.cloud.google.com/)
2. Crea un proyecto o selecciona uno existente
3. Habilita la **Google Drive API**
4. Ve a "IAM & Admin" → "Service Accounts"
5. Crea una Service Account
6. Descarga el JSON como `credentials.json`
7. Colócalo en `trafficlab_pro/credentials.json`
8. Comparte tu carpeta de Drive con el email de la Service Account

## 📚 Documentación Adicional

- Ver `INSTRUCCIONES_OAUTH.md` para más detalles sobre OAuth 2.0
- Ver `README.md` para documentación general de la aplicación
