# Guía de instalación — AI Transcriber

Esta guía es para alguien **sin experiencia técnica**. Sigue los pasos en orden.
Todo funciona **en tu propio ordenador y sin conexión**: tus vídeos y transcripciones
**nunca salen de tu equipo**.

## Qué necesitas
- Un ordenador con **Windows 10/11** (también sirve Mac o Linux).
- Para que vaya rápido, una **tarjeta gráfica NVIDIA**. Si no tienes, funciona igual pero
  más lento (mira *“Si va lento”* al final).
- Unos **8 GB** de espacio libre en disco (para los modelos que se descargan una sola vez).

## Paso 1 — Instalar “uv”
`uv` es lo que prepara el programa por ti. **No necesitas instalar Python** ni nada más:
`uv` descarga e instala automáticamente la versión correcta de Python la primera vez.
1. Abre esta página: <https://docs.astral.sh/uv/getting-started/installation/>
2. Sigue la indicación para **Windows**: copia la línea que aparece y pégala en *PowerShell*.
   - Para abrir PowerShell: pulsa **Inicio**, escribe `PowerShell`, ábrelo, pega la línea y
     pulsa **Enter**. Cuando termine, cierra esa ventana.

## Paso 2 — Instalar Ollama (opcional: solo para la “revisión con IA”)
La transcripción funciona **sin** esto. Hazlo solo si quieres que una IA sugiera correcciones.
1. Descarga e instala Ollama desde <https://ollama.com/download> (siguiente, siguiente).
2. Abre PowerShell y escribe: `ollama pull qwen2.5:7b-instruct`
   (descarga unos 4,7 GB, una sola vez).

## Paso 3 — Copiar la carpeta del programa
Copia a tu ordenador la carpeta del proyecto que te pasaron (por ejemplo, al **Escritorio**).

## Paso 4 — Arrancar el programa
- **Windows:** entra en la carpeta y haz **doble clic en `run.bat`**.
- **Mac/Linux:** abre una terminal en la carpeta y escribe `./run.sh` (o `bash run.sh`).

La **primera vez tarda varios minutos** (prepara el programa y, al transcribir el primer
vídeo, descarga el modelo de voz, ~3 GB). Ten paciencia; las siguientes veces es rápido.
Cuando esté listo, se abre tu navegador en **http://127.0.0.1:8000**.

## Paso 5 — Usarlo
1. Pulsa **“Seleccionar archivo”**, elige un vídeo en español y pulsa **“Upload & transcribe”**.
2. Espera a que aparezca la transcripción (lo indica la barra de estado).
3. Reproduce el vídeo: la palabra actual se resalta. Haz **clic** en una palabra para saltar ahí.
4. Haz **doble clic** en una palabra para corregirla (se guarda sola).
5. Botón **“Audit (LLM review)”**: la IA propone correcciones; acéptalas (✓) o recházalas (✗).
6. **“Download dataset (JSONL)”** (abajo a la izquierda): descarga tus correcciones.

Para **parar** el programa, cierra la ventana negra (PowerShell o la terminal).

## Privacidad y datos sensibles (importante)
- Todo es **local y sin conexión**: nada se sube a internet.
- **No lo compartas en la red**: úsalo solo en este ordenador (la dirección `127.0.0.1`
  significa “solo este equipo”).
- Tus archivos quedan **sin cifrar** en la carpeta `data/`. Si los datos son delicados:
  activa el **cifrado del disco** (BitLocker en Windows) y **borra la carpeta `data/`**
  cuando termines.

## Si va lento (ordenador sin tarjeta NVIDIA)
El modelo por defecto es grande. Para que vaya más rápido, en PowerShell escribe una vez:

```
setx AIT_WHISPER_MODEL small
```

Cierra esa ventana, vuelve a abrirla y arranca con `run.bat`. Pierde algo de precisión
pero es mucho más rápido.

## Si algo falla
Al arrancar, `run.bat` hace una **comprobación** y te muestra en verde / amarillo / rojo
qué hay en el equipo (Python, GPU, ffmpeg, Ollama). El **amarillo** es solo un aviso
(funciona igual); el **rojo** es algo que hay que instalar (vuelve al paso correspondiente).
