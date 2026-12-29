# Hybrid RAG Tenerife

## 🌋 Descripción del proyecto

Asistente turístico conversacional sobre Tenerife, construido como entrega final del módulo de Large Language Models. Responde preguntas en lenguaje natural a partir de la guía turística `data/raw/TENERIFE.pdf`, citando los fragmentos de la guía que usa, con sus páginas, mantiene el contexto de la conversación y consulta el pronóstico del tiempo en tiempo real cuando se le pregunta por él.

Se usa desde un notebook ([`notebooks/rag_tenerife.ipynb`](notebooks/rag_tenerife.ipynb), entregable principal), desde la terminal y desde una interfaz web. El diseño, las decisiones, los resultados y las limitaciones se explican en el [informe final](docs/informe_final.md).

## 📦 Stack tecnológico

| Componente | Tecnología |
|---|---|
| Lenguaje | Python (3.12 o posterior) |
| API REST | FastAPI (prevista, sin implementar) |
| Interfaz web | Streamlit |
| Orquestación RAG | langchain |
| Extracción de documentos | PyMuPDF |
| Generación de embeddings | OpenAI `text-embedding-3-small` |
| Base de datos vectorial | Qdrant |
| Procesamiento de datos | Pandas |
| Búsqueda semántica | Similitud coseno |
| Búsqueda léxica | BM25 |
| Búsqueda híbrida | Fusión RRF (*Reciprocal Rank Fusion*) |
| Generación de respuestas | GPT-4.1 mini (`gpt-4.1-mini`) |
| Pronóstico del tiempo | API de Open-Meteo |
| Evaluación del RAG | Métricas propias y un juez LLM |
| Pruebas | Pytest (locales, no versionadas) |
| Despliegue | Docker Compose (previsto, sin implementar) |

La API y el despliegue siguen sin implementar.

## 🗂️ Estructura del proyecto

La lógica está en el paquete `src/rag_tenerife`; el notebook y las demás interfaces solo la llaman.

```text
.
├── data/
│   ├── raw/                     # guía en PDF, estructura esperada e imágenes excluidas
│   ├── processed/               # se genera: fragmentos e imágenes (ingesta)
│   └── qdrant/                  # se genera: índice local (indexación)
├── docs/
│   ├── Enunciado Entrega Final.pdf
│   └── informe_final.md         # informe final
├── logs/                        # se genera: registro de ejecución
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
├── environment.json             # versión de Python y qué comprobar del entorno
├── pyproject.toml               # dependencias
├── ruff.toml                    # reglas de estilo
├── setup.ps1                    # vía rápida para Windows
└── uv.lock                      # versiones fijadas
```

### Módulos de `src/rag_tenerife`

| Módulo | Qué hace | Punto de entrada |
|---|---|---|
| [`core`](src/rag_tenerife/core/) | Configuración, rutas, registro y excepciones | `get_settings()` |
| [`ingestion`](src/rag_tenerife/ingestion/) | Lee el PDF y lo fragmenta por lugares | `python -m rag_tenerife.ingestion` |
| [`retrieval`](src/rag_tenerife/retrieval/) | Indexa en Qdrant y busca en modo denso, BM25 o híbrido | `python -m rag_tenerife.retrieval` |
| [`chat`](src/rag_tenerife/chat/) | Diálogo multiturno con historial y citas | `ChatService.ask()`, `ChatService.ask_stream()`; `python -m rag_tenerife.chat` |
| [`tools`](src/rag_tenerife/tools/) | `get_weather` sobre Open-Meteo | `run_tool_call()` |
| [`evaluation`](src/rag_tenerife/evaluation/) | Métricas de recuperación, juez de fidelidad, experimentos y gráficos | `evaluate_retrieval()`, `evaluate_faithfulness()` |
| [`ui`](src/rag_tenerife/ui/) | Interfaz web en Streamlit con respuestas en *streaming* | `rag-tenerife` |
| [`api`](src/rag_tenerife/api/) | API REST (sin implementar) | — |

## 🛠️ Instalación

Hace falta [uv](https://docs.astral.sh/uv/), conexión a Internet y una clave de la API de OpenAI.

### Vía rápida en Windows

Desde PowerShell, `setup.ps1` usa el `uv` del equipo y, si no lo hay, lo descarga en `.tools/`:

```powershell
.\setup.ps1            # instala las dependencias, crea .env si falta y comprueba
.\setup.ps1 index      # ingesta e indexación (después de poner la clave en .env)
.\setup.ps1 app        # interfaz web
```

| Acción | Qué hace | ¿Gasta la clave? |
|---|---|---|
| `setup` (por defecto) | Instala las dependencias, crea `.env` si no existe (nunca lo sobrescribe) y ejecuta `check` | No |
| `check` | Comprueba las dependencias, los ficheros del proyecto y la configuración | No |
| `index` | Ingesta del PDF y creación del índice | Sí, en los embeddings |
| `notebook` | Abre el notebook en JupyterLab, sin ejecutarlo | Abrirlo no; ejecutar sus celdas sí |
| `app` | Inicia la interfaz web | Sí, en cada pregunta |

Las opciones de Streamlit se añaden detrás de `app`: `.\setup.ps1 app --server.port=8502`.

Si el equipo bloquea la ejecución de scripts:

```powershell
powershell -ExecutionPolicy Bypass -File .\setup.ps1
```

### Instalación manual con uv

```bash
uv sync --all-groups
```

`--all-groups` instala también los grupos `dev` y `eval`, que el notebook necesita.

### Configuración

Copia la plantilla de variables de entorno y rellena los valores (el fichero
`.env` está en `.gitignore`; nunca se sube al repositorio):

```bash
cp .env.example .env
```

Salvo `OPENAI_API_KEY`, no hace falta cambiar nada: el resto tiene valores por defecto. Las principales:

| Variable | Por defecto | Para qué sirve |
|---|---|---|
| `OPENAI_API_KEY` | (vacía) | Clave de la API de OpenAI |
| `LLM_MODEL` | `gpt-4.1-mini` | Modelo de chat |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | Modelo de embeddings (al cambiarlo hay que volver a indexar) |
| `LLM_TEMPERATURE` | `0.2` | Temperatura (0 a 2) |
| `LLM_TOP_P` | `0.8` | Muestreo *nucleus* (0 a 1) |
| `LLM_MAX_TOKENS` | `800` | Máximo de tokens de la respuesta |
| `HISTORY_MAX_TOKENS` | `2000` | Máximo de tokens de historial (0 = sin historial) |
| `CHUNK_SIZE` | `800` | Caracteres por fragmento |
| `CHUNK_OVERLAP` | `120` | Solapamiento; menor que `CHUNK_SIZE` |
| `RETRIEVAL_TOP_K` | `5` | Fragmentos que devuelve cada búsqueda |
| `QDRANT_URL` | (sin definir) | Servidor Qdrant; sin ella se usa Qdrant local en `QDRANT_DIR` |
| `LOG_LEVEL` | `INFO` | Nivel del registro |

Después de cambiar `CHUNK_SIZE` o `CHUNK_OVERLAP` hay que repetir la ingesta y la indexación. La lista completa, con las variables de `get_weather` y las rutas, está en [`.env.example`](.env.example). Las variables `API_*` están reservadas para la API, que aún no existe; lo mismo ocurre con la orden `python -m rag_tenerife.api` que menciona esa plantilla.

El índice no se incluye en el repositorio, así que en una copia recién clonada hace falta la clave para crearlo.

## 🚀 Uso paso a paso

La primera vez se descargan además los ficheros del modelo BM25 y la codificación de tokens de `tiktoken`.

### 1. Ingesta

```bash
uv run python -m rag_tenerife.ingestion
```

Lee el PDF y escribe `chunks.jsonl` e `images/` en `data/processed`. Las zonas y lugares detectados deben coincidir con `data/raw/TENERIFE.sections.yaml`.

### 2. Indexación

```bash
uv run python -m rag_tenerife.retrieval index
```

### 3. Búsqueda

```bash
uv run python -m rag_tenerife.retrieval search "playa nudista" --mode hybrid --k 1
```

`--mode` admite `hybrid` (por defecto), `dense` y `sparse`; `--k` cambia el número de resultados. Las puntuaciones de un modo no son comparables con las de otro.

### 4. Chat por terminal

```bash

```

Escribe `/reiniciar` para empezar una conversación nueva y `/salir` para terminar. Bajo cada respuesta se listan las fuentes (lugar, páginas y rutas de las imágenes) y, si se ha consultado el tiempo, el resultado de la llamada.

### 5. Interfaz web

```bash
uv run rag-tenerife
```

Requiere el índice creado (paso 2) y la clave de OpenAI. Ofrece:

- Un panel lateral para empezar un chat nuevo, elegir el modelo y cambiar la temperatura, el *top-p* y el máximo de tokens (solo para la sesión).
- En el mismo panel, la lista de conversaciones anteriores, para volver a una y seguirla. Solo dura lo que la sesión: se pierde al recargar la página.
- Sugerencias de preguntas en el chat al empezar una conversación.
- Respuestas en *streaming*.
- Las fuentes de cada respuesta, con sus páginas e imágenes, y el resultado de la consulta del tiempo si la ha habido.

Mientras responde, el campo de entrada y los controles del panel se desactivan.

La página no muestra el menú de Streamlit ni su botón «Stop»: detenía la respuesta a medias y dejaba los controles desactivados. Para quitar el botón, `rag-tenerife` oculta la barra superior (`--ui.hideTopBar=true`), y con ella desaparece también el menú.

Por defecto solo escucha en `127.0.0.1`, porque cada pregunta gasta la clave. Por eso no conviene ejecutar `streamlit run` directamente: abriría la aplicación a la red. Las opciones de Streamlit se añaden detrás de la orden:

```bash
uv run rag-tenerife --server.port=8502
```

La primera vez, Streamlit puede pedir un correo en la consola; se omite pulsando Intro.

### 6. Notebook

Abre `notebooks/rag_tenerife.ipynb`, elige el intérprete de `.venv` y pulsa **Ejecutar todo**. Desde la terminal:

```bash
uv run jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=900 notebooks/rag_tenerife.ipynb
```

Al ejecutarlo se consume la API de OpenAI, se regeneran `data/processed` y el índice y, con `--inplace`, se sustituyen los resultados guardados, que son los que cita el informe.

## 💬 Ejemplos de preguntas

Una conversación con preguntas de seguimiento:

1. «¿Qué puedo ver en La Orotava?»
2. «¿Y qué playas tiene?»
3. «¿Dónde puedo comer por allí?»

Preguntas sueltas:

- «¿Dónde puedo comer arepas?»
- «La playa de Benijo es de arena blanca, ¿verdad?»
- «¿Cuánto cuesta alquilar un coche en Tenerife?» (la guía no lo dice)

Sobre el tiempo:

- «¿Qué tiempo hará mañana en Santa Cruz de Tenerife?»
- «¿Y pasado mañana en el sur?»
- «Mañana voy a La Orotava: ¿qué tiempo hará y qué puedo ver allí?»

## 📊 Resultados

Cifras de la ejecución guardada en el notebook. La recuperación se mide con 40 preguntas:

| Modo | Acierto@1 | Acierto@3 | Acierto@5 | MRR@5 | Recall@5 |
|---|---|---|---|---|---|
| Denso | 0,800 | 0,925 | 0,950 | 0,869 | 0,950 |
| BM25 | 0,650 | 0,825 | 0,850 | 0,735 | 0,850 |
| Híbrido | 0,800 | 0,975 | 1,000 | 0,894 | 1,000 |

- La ventaja del híbrido sobre el denso son 2 preguntas y **no es concluyente**; en el primer puesto empatan. Las etiquetas se ajustaron después de ver resultados.
- **Fidelidad** (13 preguntas): el juez, que es el mismo modelo que responde, da por respaldadas 39 de 39 afirmaciones, pero la revisión a mano deja la cifra en como mucho 33 de 35 (94 %), que son 26 de 35 (74 %) si las discutibles se dan por no respaldadas; la revisión es de una sola persona.

El detalle y sus límites están en el [informe final](docs/informe_final.md).

## ⚠️ Limitaciones

- Las citas suelen agruparse al final de la frase o del párrafo, no junto a cada dato.
- Algunas respuestas quedan incompletas porque solo se recuperan 5 fragmentos.
- La redacción del modelo puede cambiar el matiz de la guía aunque la cita sea correcta.
- El pronóstico solo cubre cuatro puntos de la isla y un número limitado de días.
- El índice local de Qdrant solo admite un proceso a la vez.
- La API y el despliegue siguen sin implementar.

## 🩺 Problemas frecuentes

| Mensaje | Qué hacer |
|---|---|
| `Falta la clave de OpenAI` | Define `OPENAI_API_KEY` en `.env` o en el entorno |
| `No existe .../chunks.jsonl` | Ejecuta la ingesta antes de indexar |
| `No existe el índice 'tenerife_guide'` | Ejecuta `uv run python -m rag_tenerife.retrieval index` |
| `El índice ... se creó con otro modelo de embeddings` | Vuelve a indexar |
| `El índice de ... está en uso por otro proceso` | Espera a que termine el otro proceso (por ejemplo, el notebook en ejecución) o usa un servidor con `QDRANT_URL` |
| `No se puede cargar el contador de tokens` o `No se puede cargar el modelo Qdrant/bm25` | La primera vez hace falta conexión para descargarlos |
| `No se ha podido obtener respuesta del modelo` | Revisa la clave, `LLM_MODEL`, la conexión y la cuota de OpenAI |
| `La estructura detectada en el PDF no coincide` | Si la guía ha cambiado, actualiza `data/raw/TENERIFE.sections.yaml` |
| `la respuesta se ha cortado por el máximo de tokens` | Aumenta `LLM_MAX_TOKENS` |

El registro queda en `logs/rag_tenerife.log`. En una instalación no editable (por ejemplo, dentro de un contenedor) hay que definir `RAG_TENERIFE_ROOT` en el entorno para que se encuentren `.env` y `data/`.
