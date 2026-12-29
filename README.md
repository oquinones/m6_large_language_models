# Hybrid RAG Tenerife

- **Autor:** Orlando Quiñones

## 🌋 Descripción del proyecto

Hybrid RAG Tenerife es un asistente turístico conversacional desarrollado como proyecto final del módulo de grandes modelos de lenguaje (*Large Language Models*). Responde a preguntas en lenguaje natural a partir de la guía turística `data/raw/TENERIFE.pdf`. Cita los fragmentos que utiliza e indica en qué páginas aparecen. También mantiene el contexto de la conversación y, cuando le preguntas por el tiempo, consulta el pronóstico en tiempo real.

Se puede usar el asistente desde el [notebook de Jupyter](notebooks/rag_tenerife.ipynb), la terminal o la interfaz web. El notebook es la entrega principal del proyecto. El [informe final](docs/informe_final.md) explica las decisiones de diseño, los resultados y las limitaciones.

## 📦 Tecnologías utilizadas

| Componente | Tecnología |
|---|---|
| Lenguaje | Python (3.12 o posterior) |
| API REST | FastAPI (prevista, sin implementar) |
| Interfaz web | Streamlit |
| Orquestación del sistema RAG | LangChain |
| Extracción de documentos | PyMuPDF |
| Generación de *embeddings* | OpenAI `text-embedding-3-small` |
| Base de datos vectorial | Qdrant |
| Procesamiento de datos | Pandas |
| Búsqueda semántica | Similitud del coseno |
| Búsqueda léxica | BM25 |
| Búsqueda híbrida | Fusión RRF (*Reciprocal Rank Fusion*) |
| Generación de respuestas | GPT-4.1 mini (`gpt-4.1-mini`) |
| Pronóstico del tiempo | API de Open-Meteo |
| Evaluación del sistema RAG | Métricas propias y un modelo de lenguaje como evaluador |
| Pruebas | pytest (pruebas locales, fuera del repositorio) |
| Despliegue | Docker Compose (previsto, sin implementar) |

## 🗂️ Estructura del proyecto

El paquete `src/rag_tenerife` contiene la lógica que comparten el notebook, la terminal y la interfaz web.

```text
.
├── data/
│   ├── raw/                     # guía en PDF, estructura esperada e imágenes excluidas
│   ├── processed/               # fragmentos e imágenes que se generan durante la ingesta
│   └── qdrant/                  # índice local generado durante la indexación
├── docs/
│   ├── Enunciado Entrega Final.pdf
│   └── informe_final.md         # informe final
├── logs/                        # registro de ejecución
├── notebooks/
│   └── rag_tenerife.ipynb       # entregable principal
├── scripts/                     # tareas de setup.ps1 y comprobación del entorno
├── src/rag_tenerife/
│   ├── core/                    # base común
│   ├── ingestion/               # del PDF a los fragmentos
│   ├── retrieval/               # índice y búsqueda
│   ├── chat/                    # conversación
│   ├── tools/                   # herramientas del modelo
│   ├── evaluation/              # evaluación del RAG
│   │   └── questions.yaml       # preguntas de evaluación
│   ├── ui/                      # interfaz web
│   └── api/                     # API (sin implementar)
├── .env.example                 # plantilla de configuración
├── environment.json             # versión de Python y comprobaciones del entorno
├── pyproject.toml               # dependencias
├── ruff.toml                    # reglas de estilo
├── setup.ps1                    # instalación rápida en Windows
└── uv.lock                      # versiones fijadas
```

### Módulos de `src/rag_tenerife`

| Módulo | Función | Puntos de entrada |
|---|---|---|
| [`core`](src/rag_tenerife/core/) | Configuración, rutas, registro y excepciones | `get_settings()` |
| [`ingestion`](src/rag_tenerife/ingestion/) | Lee el PDF y divide el texto según los lugares descritos | `python -m rag_tenerife.ingestion` |
| [`retrieval`](src/rag_tenerife/retrieval/) | Indexa los fragmentos en Qdrant y permite realizar búsquedas densas, léxicas (BM25) e híbridas | `python -m rag_tenerife.retrieval` |
| [`chat`](src/rag_tenerife/chat/) | Gestiona la conversación, el historial y las citas | `ChatService.ask()`, `ChatService.ask_stream()`, `python -m rag_tenerife.chat` |
| [`tools`](src/rag_tenerife/tools/) | Consulta el pronóstico de Open-Meteo mediante `get_weather` | `run_tool_call()` |
| [`evaluation`](src/rag_tenerife/evaluation/) | Evalúa la recuperación y la fidelidad de las respuestas, ejecuta experimentos y genera gráficos | `evaluate_retrieval()`, `evaluate_faithfulness()` |
| [`ui`](src/rag_tenerife/ui/) | Muestra las respuestas en Streamlit a medida que se generan | `rag-tenerife` |
| [`api`](src/rag_tenerife/api/) | API REST (sin implementar) | — |

## 🛠️ Instalación

Necesitas [uv](https://docs.astral.sh/uv/), conexión a internet y una clave de la API de OpenAI.

### Instalación rápida en Windows

Ejecuta `setup.ps1` desde PowerShell. El script utiliza la versión de `uv` instalada en el equipo. Si no la encuentra, descarga `uv` en `.tools/`.

```powershell
.\setup.ps1            # instala las dependencias, crea .env si falta y comprueba el entorno
.\setup.ps1 index      # ingesta e indexación (después de guardar la clave en .env)
.\setup.ps1 app        # interfaz web
.\setup.ps1 notebook   # ejecuta el notebook con jupyter lab
```

| Acción | Función | ¿Usa la API de OpenAI? |
|---|---|---|
| `setup` (por defecto) | Instala las dependencias, crea `.env` solo si aún no existe y ejecuta `check` | No |
| `check` | Comprueba las dependencias, los archivos del proyecto y la configuración | No |
| `index` | Procesa el PDF y crea el índice | Sí, al generar los *embeddings* |
| `notebook` | Abre el notebook en JupyterLab sin ejecutarlo | Solo al ejecutar celdas que consultan la API |
| `app` | Inicia la interfaz web | Sí, en cada pregunta |

Puedes agregar opciones de Streamlit después de `app`, por ejemplo, `.\setup.ps1 app --server.port=8502`.

Si el equipo bloquea la ejecución de scripts, usa el siguiente comando.

```powershell
powershell -ExecutionPolicy Bypass -File .\setup.ps1
```

### Instalación manual con uv

```bash
uv sync --all-groups
```

La opción `--all-groups` también instala los grupos de dependencias `dev` y `eval`, necesarios para ejecutar el notebook.

### Configuración

Si aún no tienes un archivo `.env`, créalo a partir de la plantilla `.env.example`.

```bash
cp .env.example .env
```

Abre `.env` y asigna tu clave de OpenAI a `OPENAI_API_KEY`. Puedes conservar los valores predeterminados de las demás variables.

| Variable | Valor predeterminado | Descripción |
|---|---|---|
| `OPENAI_API_KEY` | (vacía) | Clave de la API de OpenAI |
| `LLM_MODEL` | `gpt-4.1-mini` | Modelo de chat |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | Modelo de *embeddings*. Si lo cambias, vuelve a indexar los fragmentos |
| `LLM_TEMPERATURE` | `0.2` | Temperatura (0 a 2) |
| `LLM_TOP_P` | `0.8` | Muestreo *nucleus* (0 a 1) |
| `LLM_MAX_TOKENS` | `800` | Máximo de tokens de la respuesta |
| `HISTORY_MAX_TOKENS` | `2000` | Máximo de tokens de historial (0 = sin historial) |
| `CHUNK_SIZE` | `800` | Caracteres por fragmento |
| `CHUNK_OVERLAP` | `120` | Número de caracteres que comparten dos fragmentos consecutivos. Debe ser menor que `CHUNK_SIZE` |
| `RETRIEVAL_TOP_K` | `5` | Fragmentos que devuelve cada búsqueda |
| `QDRANT_URL` | (sin definir) | URL del servidor de Qdrant. Si la omites, se usa el índice local de `QDRANT_DIR` |
| `LOG_LEVEL` | `INFO` | Nivel del registro |

Si cambias `CHUNK_SIZE` o `CHUNK_OVERLAP`, repite la ingesta y la indexación. La plantilla [`.env.example`](.env.example) contiene la lista completa de variables, incluidas las de `get_weather` y las que definen las rutas.

Las variables `API_*` y el comando `python -m rag_tenerife.api` que aparecen en la plantilla corresponden a la API REST, cuya implementación está pendiente.

El repositorio no incluye el índice. Después de clonarlo, necesitarás la clave de OpenAI para crear el índice.

## 🚀 Uso paso a paso

En la primera ejecución también se descargan los archivos del modelo BM25 y la codificación de tokens de `tiktoken`.

### 1. Ingesta

```bash
uv run python -m rag_tenerife.ingestion
```

El comando lee el PDF y guarda los fragmentos en `data/processed/chunks.jsonl` y las imágenes en `data/processed/images/`. Las zonas y los lugares detectados deben coincidir con los que figuran en `data/raw/TENERIFE.sections.yaml`.

### 2. Indexación

```bash
uv run python -m rag_tenerife.retrieval index
```

### 3. Búsqueda

```bash
uv run python -m rag_tenerife.retrieval search "playa nudista" --mode hybrid --k 1
```

La opción `--mode` permite elegir entre `hybrid` (predeterminado), `dense` y `sparse`. Con `--k` puedes indicar cuántos resultados quieres obtener. Las puntuaciones solo se pueden comparar dentro de un mismo modo de búsqueda.

### 4. Chat en la terminal

```bash
uv run python -m rag_tenerife.chat
```

Escribe `/reiniciar` para iniciar una nueva conversación o `/salir` para terminar. Debajo de cada respuesta aparecen las fuentes con el lugar, las páginas y las rutas de las imágenes. Si el asistente consultó el pronóstico, también se muestra el resultado de la consulta.

### 5. Interfaz web

```bash
uv run rag-tenerife
```

Para usar la interfaz web, necesitas la clave de OpenAI y el índice del paso 2.

- Desde el panel lateral puedes iniciar una conversación o retomar una anterior. El historial se borra al recargar la página.
- En ese mismo panel puedes elegir el modelo y ajustar la temperatura, el parámetro *top-p* y el límite de tokens. Los cambios solo se aplican a la sesión actual.
- Al iniciar una conversación, verás algunas preguntas sugeridas.
- Las respuestas aparecen a medida que el asistente las genera.
- Cada respuesta incluye las fuentes con sus páginas e imágenes y, si corresponde, el resultado de la consulta meteorológica.

Mientras el asistente responde, la interfaz desactiva el campo de texto y los controles del panel lateral.

El comando `rag-tenerife` oculta la barra superior de Streamlit (`--ui.hideTopBar=true`), incluidos el menú y el botón «Stop». Al pulsar ese botón, la respuesta quedaba incompleta y los controles permanecían desactivados.

De forma predeterminada, la aplicación solo acepta conexiones en `127.0.0.1`. Evita iniciarla directamente con `streamlit run`, ya que podría quedar accesible desde la red y cada pregunta genera una solicitud a la API de OpenAI con tu clave.

Puedes agregar opciones de Streamlit al final del comando. Por ejemplo, para usar el puerto 8502, ejecuta lo siguiente.

```bash
uv run rag-tenerife --server.port=8502
```

La primera vez que inicies Streamlit, es posible que te pida una dirección de correo electrónico en la terminal. Puedes omitir este paso con la tecla Intro.

### 6. notebook de Jupyter

Abre `notebooks/rag_tenerife.ipynb`, selecciona el intérprete de `.venv` y elige **Ejecutar todo**. También puedes ejecutar el notebook desde la terminal con el siguiente comando.

```bash
python -m ipykernel install --user --name rag-tenerife --display-name "Python (rag-tenerife)" 
uv run --with jupyterlab jupyter lab notebooks/rag_tenerife.ipynb
```

Al ejecutar el notebook, se realizan solicitudes a la API de OpenAI y se vuelven a generar el contenido de `data/processed` y el índice.

## 💬 Ejemplos de preguntas

### Conversación con preguntas de seguimiento

1. «¿Qué puedo ver en La Orotava?»
2. «¿Y qué playas tiene?»
3. «¿Dónde puedo comer allí?»

### Preguntas independientes

- «¿Dónde puedo comer arepas?»
- «La playa de Benijo es de arena blanca, ¿verdad?»
- «¿Cuánto cuesta alquilar un coche en Tenerife?» (La guía no incluye este dato).

### Preguntas sobre el tiempo

- «¿Qué tiempo hará mañana en Santa Cruz de Tenerife?»
- «¿Y pasado mañana en el sur?»
- «Mañana voy a La Orotava. ¿Qué tiempo hará y qué puedo ver allí?»

## 📊 Resultados

### Recuperación de información

La evaluación se realizó con 40 preguntas. La tabla muestra los resultados de la ejecución guardada en el notebook.
El listados de las preguntas de evaluación se puede encontrar en: `src\rag_tenerife\evaluation\questions.yaml`

| Modo | Acierto@1 | Acierto@3 | Acierto@5 | MRR@5 | Recall@5 |
|---|---|---|---|---|---|
| Denso | 0,800 | 0,925 | 0,950 | 0,869 | 0,950 |
| BM25 | 0,650 | 0,825 | 0,850 | 0,735 | 0,850 |
| Híbrido | 0,800 | 0,975 | 1,000 | 0,894 | 1,000 |

Los modos híbrido y denso obtuvieron la misma tasa de aciertos en la primera posición. Al considerar los cinco primeros resultados, el modo híbrido acertó en 40 de 40 preguntas y el denso, en 38. **La diferencia de dos preguntas no es concluyente.** Las etiquetas se ajustaron después de analizar los resultados.

### Fidelidad de las respuestas

La evaluación abarcó 13 preguntas. El número de afirmaciones evaluadas varió según el método.

- **Evaluación automática.** El mismo modelo que generó las respuestas consideró que la guía respaldaba las 39 afirmaciones evaluadas.
- **Revisión manual.** Una sola persona revisó 35 afirmaciones. Como máximo, 33 contaban con respaldo en la guía (94 %). Si se excluyen del recuento de aciertos las afirmaciones dudosas, la cifra baja a 26 de 35 (74 %).

El [informe final](docs/informe_final.md) detalla los resultados y las limitaciones de la evaluación.

## ⚠️ Limitaciones

- Las citas suelen aparecer al final de la oración o del párrafo, lo que dificulta identificar qué fuente respalda cada dato.
- Algunas respuestas quedan incompletas porque, de forma predeterminada, el sistema solo recupera cinco fragmentos.
- Al reformular el texto, el modelo puede alterar algunos matices de la guía aunque la cita sea correcta.
- El pronóstico solo cubre cuatro puntos de la isla y un número limitado de días.
- El índice local de Qdrant solo admite un proceso a la vez.
- La implementación de la API REST y el despliegue con Docker Compose están pendientes.

## 🩺 Problemas frecuentes

| Mensaje | Qué hacer |
|---|---|
| `Falta la clave de OpenAI` | Define `OPENAI_API_KEY` en `.env` o en el entorno |
| `No existe .../chunks.jsonl` | Ejecuta la ingesta antes de indexar |
| `No existe el índice 'tenerife_guide'` | Ejecuta `uv run python -m rag_tenerife.retrieval index` |
| `El índice ... se creó con otro modelo de embeddings` | Vuelve a indexar |
| `El índice de ... está en uso por otro proceso` | Espera a que termine el otro proceso o configura `QDRANT_URL` para usar un servidor de Qdrant |
| `No se puede cargar el contador de tokens` o `No se puede cargar el modelo Qdrant/bm25` | Comprueba la conexión a internet para que el sistema pueda descargar los archivos en la primera ejecución |
| `No se ha podido obtener respuesta del modelo` | Revisa la clave, `LLM_MODEL`, la conexión y la cuota de OpenAI |
| `La estructura detectada en el PDF no coincide` | Si la guía ha cambiado, actualiza `data/raw/TENERIFE.sections.yaml` |
| `la respuesta se ha cortado por el máximo de tokens` | Aumenta `LLM_MAX_TOKENS` |

El registro de ejecución se guarda en `logs/rag_tenerife.log`. Si usas una instalación no editable, por ejemplo, dentro de un contenedor, define la variable de entorno `RAG_TENERIFE_ROOT` para que la aplicación pueda localizar `.env` y `data/`.
