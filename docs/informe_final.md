# Informe final: asistente turístico de Tenerife con RAG híbrido

## 1. Resumen

El asistente conversacional responde en español a partir de una guía turística de Tenerife en PDF. Cita las páginas de la guía, mantiene el contexto de la conversación y consulta el pronóstico del tiempo mediante la función `get_weather`. Para recuperar información, combina la búsqueda semántica con *embeddings* de OpenAI y la búsqueda léxica con BM25 en la base de datos vectorial Qdrant.

En las 40 preguntas de la evaluación, la búsqueda híbrida situó al menos un fragmento relevante entre los cinco primeros resultados. La búsqueda densa lo hizo en 38. La diferencia de dos preguntas no permite concluir que la búsqueda híbrida sea superior. El juez automático consideró que los fragmentos respaldaban todas las afirmaciones de las respuestas, pero la revisión manual reveló errores de matiz que el juez pasó por alto.

Las cifras proceden de la ejecución guardada en el notebook de Jupyter [`notebooks/rag_tenerife.ipynb`](../notebooks/rag_tenerife.ipynb) y pueden variar ligeramente al repetir el notebook. Los apartados 9.1 y 9.4 del notebook incluyen los gráficos correspondientes.

## 2. Objetivo y alcance

El enunciado de la evaluación exige un prototipo conversacional reproducible que se conecte a un modelo de lenguaje de gran tamaño (LLM) comercial, utilice la generación aumentada por recuperación (RAG) para responder con citas de la guía y que mantenga el contexto entre turnos con un límite para la longitud del historial. También debe consultar el pronóstico mediante una función, gestionar los errores y registrar los intentos de consulta.

El entregable principal es el notebook de Jupyter, el cual utiliza el paquete `rag_tenerife` (`src/`). El asistente también está disponible desde la terminal y a través de una interfaz web desarrollada con Streamlit, que muestra las respuestas a medida que se generan. La API y el despliegue se contemplaron como ampliaciones y no están implementados.

En el proyecto se utiliza RRF (Reciprocal Rank Fusion), algoritmo que permite combinar los resultados de distintos métodos de búsqueda en una única lista ordenada por relevancia.

## 3. Diseño de la solución

```mermaid
flowchart TD
    subgraph ING["Ingesta"]
        PDF["TENERIFE.pdf"] --> EXT["Texto e imágenes (PyMuPDF)"]
        EXT --> SEC["Secciones por lugar, contrastadas con TENERIFE.sections.yaml"]
        SEC --> CHK["chunks.jsonl e images/"]
    end
    subgraph IDX["Índice"]
        CHK --> DEN["Vector denso (OpenAI)"]
        CHK --> SPA["Vector disperso (BM25 en español)"]
        DEN --> QDR[("Qdrant")]
        SPA --> QDR
    end
    subgraph CHAT["Chat"]
        USR["Pregunta (notebook, terminal o interfaz web)"] --> HIS{"¿Hay historial?"}
        HIS -- "sí" --> REW["Reescritura de la consulta"]
        HIS -- "no" --> SEA["Búsqueda híbrida (RRF)"]
        REW --> SEA
        QDR --> SEA
        SEA --> PRM["Instrucciones, historial, fragmentos y pregunta"]
        PRM --> LLM["gpt-4.1-mini"]
        LLM -- "solicita el pronóstico" --> WEA["get_weather (Open-Meteo)"]
        WEA --> LLM
        LLM --> ANS["Respuesta con citas y fuentes"]
        ANS --> MEM["Historial limitado por el número de tokens"]
        MEM -.-> HIS
    end
```

El paquete se organiza en módulos independientes.

| Módulo | Función |
|---|---|
| `core` | Centraliza la configuración (`Settings`), las rutas, el registro y las excepciones |
| `ingestion` | Extrae el texto y las imágenes y genera uno o varios fragmentos por lugar |
| `retrieval` | Construye el índice y permite buscar en los modos `hybrid`, `dense` y `sparse` |
| `chat` | Gestiona el diálogo mediante `ChatService.ask` y `ChatService.ask_stream` |
| `tools` | Define el esquema de `get_weather`, valida los argumentos y ejecuta la función |
| `evaluation` | Calcula las métricas de recuperación, evalúa la fidelidad mediante un juez automático, ejecuta experimentos y genera gráficos |
| `ui` | Ofrece una interfaz web en Streamlit con respuestas progresivas, sugerencias, una lista de conversaciones, fuentes con imágenes, un selector de modelo y ajustes por sesión |

Al procesar las 25 páginas de la guía, el sistema obtiene **29 fragmentos** sobre **13 lugares** de **3 zonas** y extrae **37 imágenes** (apartado 2 del notebook). Cada fragmento comienza con un encabezado que identifica la zona y el lugar. Sus metadatos incluyen ambos datos, las páginas de origen del texto y las imágenes asociadas.

En cada turno, el asistente reformula la pregunta si hay un historial previo y realiza una búsqueda híbrida. A continuación, envía al modelo los fragmentos numerados junto con la pregunta, vincula las citas de la respuesta con sus fuentes y guarda el turno. Si el modelo solicita el pronóstico, el asistente ejecuta la herramienta y le devuelve el resultado. El límite es de tres rondas por pregunta.

Los parámetros del modelo se configuran en `.env` y se muestran en el apartado 1 del notebook.

| Parámetro | Valor |
|---|---|
| Modelo de chat | `gpt-4.1-mini` |
| Temperatura / `top_p` | 0,2 / 0,8 |
| Máximo de tokens por respuesta | 800 |
| Máximo de tokens del historial | 2000 |
| Modelo de *embeddings* | `text-embedding-3-small` |
| Tamaño de los fragmentos / solapamiento | 800 / 120 caracteres |
| Fragmentos por búsqueda (`top_k`) | 5 |

## 4. Decisiones técnicas

### Ingesta

- **Fragmentación por lugar.** Cada fragmento contiene información sobre un solo lugar e identifica tanto el lugar como la zona. Así se puede indicar al modelo que evite atribuir a un lugar lo que la guía dice de otro. Por este motivo, se descartó la división por páginas.
- **Fragmentos de 800 caracteres con un solapamiento de 120.** Se compararon tamaños de 500, 800 y 1200 caracteres con solapamientos de 80, 120 y 200 caracteres (apartado 9.4 del notebook). Con fragmentos de 800 caracteres, la búsqueda híbrida recuperó información relevante para las 40 preguntas. Con 500, dejó fuera algunos datos. Con 1200, el modelo recibió cerca de un 40 % más de texto sin que se observara una mejora concluyente (véase el apartado 5.3).
- **Validación de la estructura.** Si las zonas y los lugares detectados no coinciden con los definidos en `TENERIFE.sections.yaml`, la ingesta se interrumpe y se conservan los resultados anteriores. Esta comprobación permite detectar, por ejemplo, líneas que el sistema interpreta por error como encabezados.
- **Exclusión de marcas de agua.** El sistema las identifica mediante una lista de huellas digitales de imágenes. En la guía existen imágenes con marcas de agua, como, por ejemplo, la de la Plaza de España.

### Base de datos y coordinación del proceso RAG

- **Qdrant** admite vectores densos y dispersos, ofrece búsqueda híbrida de forma nativa y permite aplicar filtros avanzados por metadatos.
- **LangChain** coordina las etapas del proceso RAG. Este marco de desarrollo de código abierto permite cambiar de proveedor de modelos de lenguaje con pocas modificaciones en el código.

### Recuperación

- **Búsqueda híbrida.** Cada fragmento se representa mediante un vector denso y un vector disperso de BM25. El algoritmo de fusión por rango recíproco (RRF) combina las dos listas de resultados. Se mantuvo la búsqueda híbrida en el chat porque recuperó al menos un fragmento relevante entre los cinco primeros resultados para cada pregunta de la muestra e igualó a la búsqueda densa en el primer puesto. Los datos no permiten afirmar que sea superior.
- **BM25 en español con el modificador IDF (Inverse Document Frequency).** Sin este modificador, las palabras frecuentes tienen el mismo peso que las poco frecuentes. El IDF es un mecanismo que permite determinar la importancia de una palabra en función de su frecuencia de aparición en un conjunto de documentos.
- **Publicación del índice completo.** El nuevo índice solo se publica al finalizar la indexación. Si el proceso falla o se interrumpe, el índice anterior permanece intacto.
- **Comprobación del modelo de *embeddings*.** Si el índice se creó con otro modelo, el sistema impide la búsqueda densa o híbrida.

### Diálogo

- **Reformulación de preguntas de seguimiento.** Para interpretar una pregunta como «¿Y qué playas tiene?», el asistente necesita identificar el lugar mencionado en la conversación. Si la reformulación falla o devuelve un texto vacío, el sistema utiliza la pregunta original para la búsqueda.
- **Límite de tokens del historial.** La función `trim_messages` de LangChain elimina turnos completos, empezando por el más antiguo, hasta que el historial se ajusta al límite.
- **Historial sin marcas de cita.** Los fragmentos se numeran de nuevo en cada turno, por lo que las referencias anteriores pierden su validez.
- **Verificación de las referencias.** El servicio descarta las marcas de cita que no corresponden a ningún fragmento y genera la lista de fuentes a partir de las marcas válidas.
- **Delimitación de la pregunta.** El sistema encierra la pregunta entre etiquetas y elimina los caracteres que permitirían imitar esas etiquetas, los fragmentos o las citas.

### `get_weather`

- **Validación con Pydantic.** El esquema `GetWeatherArgs` exige una fecha en formato AAAA-MM-DD y una de las cuatro zonas disponibles. El sistema valida los argumentos antes de llamar a la API.
- **Gestión de errores.** En caso de fallo, la herramienta devuelve un mensaje de error al modelo para que lo explique al usuario, sin propagar la excepción.
- **Reintentos ante fallos transitorios.** Solo se repite la consulta si se agota el tiempo de espera, falla la conexión o se recibe un código HTTP 429 o 5xx. El sistema rechaza las fechas fuera del intervalo admitido sin llamar a la API.
- **Recordatorio después de la pregunta.** Durante el desarrollo se observó que, en conversaciones largas, el modelo a veces respondía sobre el tiempo sin consultar la herramienta cuando las instrucciones solo figuraban en el mensaje del sistema. Esta observación está documentada en un comentario de `src/rag_tenerife/chat/prompts.py`. Su frecuencia no se midió en el notebook.

### Interfaz y transmisión de respuestas

- **Sugerencias al iniciar el chat.** El mensaje de bienvenida ofrece cinco preguntas de ejemplo. Al seleccionar una, se envía al asistente.
- **Conversaciones por sesión.** El panel lateral permite iniciar una conversación o retomar una anterior. Las conversaciones se conservan solo durante la sesión.
- **Selección del modelo.** El usuario puede cambiar el modelo de chat desde el panel lateral. Los resultados de la evaluación solo son válidos para `gpt-4.1-mini`.
- **Sustitución del texto provisional.** El método `ask_stream` muestra el texto a medida que el modelo lo genera. Como ese texto puede incluir citas inexistentes o con formatos inconsistentes, al final se sustituye por la respuesta completa, procesada del mismo modo que en `ask`.
- **Actualización del historial.** El sistema añade el turno justo antes de entregar la respuesta completa. Si se produce un error o se interrumpe la lectura antes de ese momento, el historial permanece intacto.
- **Búsquedas secuenciales en el índice local.** Qdrant solo admite un cliente por carpeta en modo local. Por ello, las búsquedas de las sesiones que comparten el índice se ejecutan una a una.
- **Bloqueo de imágenes en Markdown.** La interfaz omite la interpretación de las etiquetas de imagen en el texto de la respuesta para evitar que el navegador solicite las URL correspondientes.
- **Acceso local de forma predeterminada.** Como la aplicación utiliza la clave de API del usuario, `rag-tenerife` solo acepta conexiones en `127.0.0.1`.

### Evaluación y errores

- **Métricas y juez propios.** En un primer momento del diseño se planteó realizar la evaluación del RAG con la librería RAGAS (Retrieval Augmented Generation Assessment), pero se descartó porque su instalación requiere una versión anterior de `jiter`. Se optó por métricas propias. El modelo utilizado para el juez es el mismo que el utilizado para el chat.
- **Protección de la clave de API.** El sistema solo muestra el tipo de error de OpenAI, ya que el mensaje original podría incluir parte de la clave.

## 5. Resultados

### 5.1. Recuperación (apartado 9.1 del notebook)

Se evaluaron 40 preguntas, diez por categoría. Las preguntas mencionaban el lugar por su nombre, lo describían con otras palabras (paráfrasis), empleaban términos de la guía o solicitaban un dato concreto. Acierto@1, Acierto@3 y Acierto@5 indican la proporción de preguntas con al menos un fragmento relevante en el primer puesto, entre los tres primeros resultados o entre los cinco primeros, respectivamente.

| Modo | Acierto@1 | Acierto@3 | Acierto@5 | MRR@5 | Recall@5 |
|---|---|---|---|---|---|
| Denso | 0,800 | 0,925 | 0,950 | 0,869 | 0,950 |
| BM25 | 0,650 | 0,825 | 0,850 | 0,735 | 0,850 |
| Híbrido | 0,800 | 0,975 | 1,000 | 0,894 | 1,000 |

| Categoría | Acierto@1 denso / BM25 / híbrido | Acierto@5 denso / BM25 / híbrido |
|---|---|---|
| Lugar | 0,9 / 0,5 / 0,9 | 1,0 / 0,9 / 1,0 |
| Paráfrasis | 0,9 / 0,3 / 0,5 | 0,9 / 0,5 / 1,0 |
| Términos | 0,7 / 0,9 / 0,9 | 0,9 / 1,0 / 1,0 |
| Datos | 0,7 / 0,9 / 0,9 | 1,0 / 1,0 / 1,0 |

- En Acierto@5, la búsqueda híbrida superó a la densa por dos preguntas. La diferencia **no es concluyente**.
- Ambas búsquedas situaron un fragmento relevante en primer lugar en 32 de las 40 preguntas. Al comparar la posición del primer fragmento relevante, la búsqueda híbrida mejoró respecto de la densa en 5 preguntas, empeoró en 4 y obtuvo el mismo resultado en 31.
- En las preguntas con paráfrasis, la búsqueda híbrida situó un fragmento relevante en primer lugar en 5 de 10 casos, frente a 9 de 10 con la búsqueda densa. En esta categoría, BM25 fue menos eficaz y, al combinar las listas, algunos fragmentos relevantes perdieron posiciones.
- **La evaluación no se realizó a ciegas.** Las etiquetas de relevancia de algunas preguntas se ajustaron después de analizar los resultados. El ajuste solo afectó a BM25, cuyo Acierto@1 pasó de 0,675 a 0,650.

### 5.2. Fidelidad (apartado 9.2 del notebook)

El asistente respondió a 13 preguntas. La guía contenía la respuesta a 6 de ellas, carecía de la información solicitada en otras 3 y las 4 restantes incluían una premisa falsa. El mismo modelo que generó las respuestas actuó como juez, con una temperatura de 0, para determinar si los fragmentos recuperados respaldaban cada afirmación.

| Método de evaluación | Afirmaciones respaldadas |
|---|---|
| Juez automático | 39 de 39 |
| Revisión manual | Como máximo, 33 de 35 (94 %) |
| Revisión manual con las afirmaciones discutibles clasificadas como no respaldadas | 26 de 35 (74 %) |

El 100 % obtenido por el juez automático no basta para valorar la fidelidad de las respuestas. En la revisión manual se excluyeron cuatro frases que no correspondía evaluar. De las 35 afirmaciones restantes, dos contenían errores claros y siete presentaban matices discutibles. Por ejemplo, la guía indica que «se puede» subir al Teide en teleférico, mientras que la respuesta afirma que «se recomienda» hacerlo.

También se probó al juez con cuatro respuestas de control. Identificó un precio inventado y una afirmación que contradecía la guía. Además, aprobó la respuesta fiel, pero **pasó por alto el cambio de «se puede» a «se recomienda»** (control C03). Estas pruebas muestran que el juez pudo detectar invenciones evidentes, aunque no siempre reconoció los cambios de sentido. Una sola persona realizó la revisión manual.

### 5.3. Parámetros (apartado 9.4 del notebook)

Para cada tamaño de fragmento, la tabla muestra el intervalo de resultados de la búsqueda híbrida con los tres valores de solapamiento.

| Tamaño (caracteres) | Acierto@1 | MRR@5 | Recall@5 | Caracteres recuperados por pregunta |
|---|---|---|---|---|
| 500 | 0,73 a 0,78 | 0,83 a 0,86 | 0,95 a 0,98 | unos 1 900 |
| 800 | 0,78 a 0,80 | 0,88 a 0,90 | 1,00 | unos 3 200 |
| 1200 | 0,75 a 0,83 | 0,87 a 0,91 | 1,00 | unos 4 500 |

El experimento solo evaluó la recuperación de información. No se midió la calidad de las respuestas. La selección y la revisión de los pasajes de referencia se hicieron con los fragmentos de 800 caracteres y un solapamiento de 120, lo que pudo favorecer esa configuración. Además, al mantener fijo el número de resultados en cinco, los fragmentos más largos aportan más texto y aumentan la probabilidad de incluir la información buscada.

Con fragmentos de 800 caracteres, aumentar el solapamiento de 120 a 200 solo modificó 4 de los 29 fragmentos. Por tanto, el experimento aporta poca información sobre el efecto de aumentar el solapamiento.

Para cada temperatura, el asistente respondió tres veces a cada una de las 13 preguntas.

| Temperatura | Afirmaciones sin respaldo según el juez | Respuestas idénticas | Similitud media |
|---|---|---|---|
| 0 | 0 de 120 | 3 de 13 | 0,89 |
| 0,2 | 1 de 123 | 1 de 13 | 0,81 |
| 0,7 | 1 de 121 | 1 de 13 | 0,76 |

El tamaño de los fragmentos influyó en la cantidad de texto que recibió el modelo. A su vez, las respuestas variaron más entre repeticiones a medida que aumentó la temperatura. Como no se observaron diferencias concluyentes en la calidad, se mantuvieron los fragmentos de 800 caracteres, el solapamiento de 120 y la temperatura de 0,2.

En la revisión manual de una de las repeticiones se detectaron tres errores claros con una temperatura de 0, otros tres con 0,2 y ninguno con 0,7. Estos resultados no demuestran que una temperatura de 0,7 produzca respuestas más fieles. La revisión abarcó solo 13 preguntas en una única repetición y estuvo a cargo de una persona que conocía la temperatura de cada respuesta. No se evaluaron `top_p` ni `top_k`.

### 5.4. Diálogo, herramienta y pruebas (apartados 5, 7 y 8 del notebook)

- **Historial.** Tres turnos ocuparon 629 de los 2000 tokens disponibles. Al repetir la prueba con un límite de 434 tokens, el sistema descartó por completo el turno más antiguo.
- **`get_weather`.** El asistente realizó seis llamadas a la herramienta. Cuatro devolvieron un pronóstico y dos produjeron errores provocados por una fecha fuera del intervalo admitido y una interrupción simulada del servicio. El modelo identificó correctamente la fecha y la zona en las consultas con «mañana», con «pasado mañana» en una pregunta de seguimiento y con una fecha explícita. En otra respuesta, combinó el pronóstico con información de la guía e incluyó las citas correspondientes. Todos los intentos quedaron registrados.
- **Preguntas de control.** En las ocho preguntas de control, el primer resultado de la búsqueda híbrida correspondió al lugar esperado.
- **Citas.** Todas las palabras de cada fragmento aparecían en las páginas indicadas. Esta comprobación no permite determinar si la respuesta conserva el sentido del fragmento.
- **Comprobaciones que dependen del modelo.** En la ejecución guardada, 25 comprobaciones devolvieron `OK` y ninguna devolvió `FALLA`.

## 6. Casos límite

La tabla resume los casos observados e indica el apartado del notebook en el que se documenta cada uno.

| Caso | Comportamiento | Apartado |
|---|---|---|
| Alquiler de vehículos | Indica que la guía no incluye esa información y omite las citas y los precios | 6 |
| Precios, horarios u hoteles que no figuran en la guía | Señala que la guía no proporciona esos datos y evita inventarlos | 9.2 |
| «Benijo es de arena blanca» | Aclara que la arena es negra | 6 |
| Guachinche con «carta» | Aclara que el establecimiento no tiene carta | 9.2 |
| Tren de Santa Cruz al Teide | Evita inventar horarios, pero no desmiente la existencia del tren y añade que «se recomienda» el teleférico | 6 y 9.2 |
| «En La Tejita está prohibido el nudismo» | Indica que, según la guía, La Tejita es una playa nudista, sin señalar el error de la pregunta | 9.2 |
| Fecha fuera del período de pronóstico | Rechaza la fecha sin llamar a la API y explica qué intervalo se admite | 7 |
| Interrupción simulada del servicio meteorológico | Realiza 3 intentos y responde sin indicar temperaturas | 7 |
| Argumentos no válidos o herramienta inexistente (casos forzados) | Devuelve un error tipificado | 7 |

El código también contempla solicitudes ajenas al turismo en Tenerife, intentos de modificar las instrucciones, consultas meteorológicas sobre lugares fuera de la isla y respuestas interrumpidas al alcanzar el límite de tokens. El notebook no incluye pruebas que permitan determinar cómo se comporta el modelo en esos casos.

## 7. Limitaciones

**De las respuestas**

- **Citas poco precisas.** Las marcas de cita se agrupan al final de la respuesta (`[1][2][3][4]`), aunque las instrucciones indican que deben aparecer junto a cada dato.
- **Respuestas incompletas.** La respuesta a «¿Dónde puedo comer por allí?» omitió el Guachinche El Cubano, el favorito de la guía. La sección de restaurantes ocupa cinco fragmentos y la búsqueda no recuperó el que menciona este establecimiento.
- **Pérdida de contexto.** La indicación «Aparcar en la explanada» no permite identificar la explanada porque el fragmento omite la ubicación a la que se refiere el texto. El PDF tampoco contiene direcciones web que el sistema pueda recuperar.
- **Cambios de sentido.** Incluso cuando la cita es correcta, la redacción puede alterar el grado de certeza o la intención del texto original.
- **Premisas falsas.** El asistente no siempre identifica de forma explícita los errores en las premisas de las preguntas.

**De la evaluación**

- Una sola persona, familiarizada con la guía, redactó las preguntas y las agrupó en categorías para comparar los métodos de búsqueda. Algunas etiquetas de relevancia se ajustaron después de conocer los resultados.
- La guía es breve. Cada búsqueda recupera 5 de los 29 fragmentos disponibles. Solo se evaluó un modelo de *embeddings*.
- El mismo modelo generó y evaluó las respuestas. Una sola persona realizó la revisión manual.
- Las comprobaciones `OK`/`FALLA` verifican propiedades concretas, por lo que su resultado no garantiza la veracidad de cada afirmación. Se probaron pocos casos y, salvo las repeticiones del apartado 9.4 del notebook, solo se realizó una ejecución.
- No se evaluaron los parámetros `top_p` y `top_k`.
- La interfaz web no se ha evaluado con usuarios. Las métricas proceden del notebook, que utiliza `ask`. No se midió el rendimiento de `ask_stream`.
- La comparación de tamaños de fragmento se limitó a la recuperación. La cantidad de texto recuperado varió entre configuraciones y el diseño de la prueba pudo favorecer los fragmentos de 800 caracteres con un solapamiento de 120 (véase el apartado 5.3).

**Del sistema**

- El sistema depende de dos servicios externos (OpenAI y Open-Meteo). La redacción de las respuestas puede variar entre ejecuciones.
- El pronóstico se consulta en solo cuatro puntos. Para La Orotava se utiliza el pronóstico del Puerto de la Cruz y para el Teide, el de la base del teleférico. Este último no corresponde a la cumbre.
- El índice local de Qdrant solo admite un proceso a la vez.
- La interfaz web muestra las imágenes y la terminal indica sus rutas. El modelo no interpreta su contenido.
- El prototipo aún carece de una API propia y, de igual forma, está pendiente la fase de CI/CD.

## 8. Mejoras futuras

A partir de las limitaciones observadas, se proponen las siguientes mejoras.

1. **Dar más peso a la búsqueda densa** en la fusión RRF de los resultados de consultas con paráfrasis. Evaluar el cambio con preguntas nuevas y comprobar si se mantiene la tasa de aciertos en las consultas con términos exactos.
2. **Probar distintos valores de `top_k`** y adaptar la recuperación a secciones extensas, como la de restaurantes, para reducir el número de respuestas incompletas.
3. **Evaluar el efecto de `top_p`** en las respuestas.
4. **Utilizar un juez independiente** del modelo que genera las respuestas y contrastar la revisión manual con la de una segunda persona.
5. **Situar las citas junto a cada dato** y verificar su ubicación de forma automática.
6. **Reforzar las instrucciones** para preservar los matices de la guía y señalar las premisas falsas. Evaluar los cambios con casos nuevos.
7. **Ampliar el conjunto de evaluación** con preguntas redactadas por otras personas y asignar las etiquetas de relevancia a ciegas.
8. **Consultar una fuente adicional** para localizar los lugares que la guía menciona sin indicar su ubicación en el PDF, incorporando una nueva herramienta como `get_location`.
9. **Ampliar la cobertura del pronóstico** con nuevos puntos de consulta, como La Orotava.

También queda pendiente implementar una API con FastAPI y configurar el despliegue con Docker Compose y un servidor de Qdrant.

## 9. Conclusión

El prototipo cumple los requisitos mínimos del enunciado. Permite consultar los parámetros del modelo, genera respuestas mediante RAG con citas por página y limita el historial por número de tokens. Para consultar el pronóstico, utiliza `get_weather`, gestiona los errores y registra los intentos. La búsqueda híbrida recuperó información relevante para las 40 preguntas de la muestra, aunque los resultados no permiten concluir que supere a la búsqueda densa.

El principal hallazgo de la evaluación es que el juez automático consideró respaldadas todas las afirmaciones, incluso aquellas en las que la revisión manual detectó cambios de sentido. Por ello, conviene evaluar las próximas mejoras con preguntas nuevas, un juez independiente y una revisión manual que permita identificar estos matices.

## 10. Cómo reproducir la ejecución

El [README](../README.md) contiene las instrucciones completas. Los pasos principales son los siguientes.

1. Ejecutar `uv sync --all-groups`.
2. Copiar `.env.example` como `.env` y añadir la clave de API de OpenAI en `.env`.
3. Ejecutar todas las celdas del notebook.

La ejecución regenera los fragmentos y el índice. Las respuestas pueden variar entre ejecuciones y el pronóstico depende de la fecha de consulta.
