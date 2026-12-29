# Informe final: asistente turístico de Tenerife con RAG híbrido

## 1. Resumen

El asistente responde en español a partir de una guía turística de Tenerife en formato PDF. Cita las páginas consultadas, mantiene el contexto de la conversación y obtiene el pronóstico del tiempo mediante la función `get_weather`. Para recuperar información, combina la búsqueda semántica y la léxica en la base de datos vectorial Qdrant. La primera utiliza representaciones vectoriales (*embeddings*) de OpenAI y la segunda, BM25.

La búsqueda híbrida situó al menos un fragmento relevante entre los cinco primeros resultados en las 40 preguntas de la evaluación. La búsqueda densa lo hizo en 38. Esta diferencia de dos preguntas no basta para concluir que la búsqueda híbrida sea superior. En la evaluación de la fidelidad, el juez automático consideró que los fragmentos respaldaban todas las afirmaciones del asistente. Sin embargo, la revisión manual reveló cambios de sentido que el juez pasó por alto.

Las cifras proceden de la ejecución guardada en el notebook de Jupyter [`notebooks/rag_tenerife.ipynb`](../notebooks/rag_tenerife.ipynb) y pueden variar ligeramente en otras ejecuciones. Los gráficos correspondientes se encuentran en los apartados 9.1 y 9.4 del notebook.

## 2. Objetivo y alcance

El enunciado de la evaluación pide desarrollar un prototipo conversacional reproducible que se conecte a un modelo de lenguaje de gran tamaño (LLM) comercial. El prototipo debe utilizar la generación aumentada por recuperación (RAG) para responder con citas de la guía y mantener el contexto entre turnos sin superar el límite de tokens del historial. También debe consultar el pronóstico del tiempo mediante una función, gestionar los errores y registrar los intentos de consulta.

El entregable principal es el notebook de Jupyter, que utiliza el paquete `rag_tenerife`, ubicado en `src/`. El asistente también se puede utilizar desde la terminal o desde una interfaz web desarrollada con Streamlit. Esta última muestra las respuestas a medida que se generan. La implementación de una API propia y el despliegue se contemplaron como ampliaciones y siguen pendientes.

Para combinar los resultados de ambos métodos de búsqueda en una sola lista ordenada por relevancia, el sistema utiliza el algoritmo de fusión por rango recíproco (*Reciprocal Rank Fusion*, RRF).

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

El paquete `rag_tenerife` se organiza en módulos independientes. La tabla resume la función de cada uno.

| Módulo | Función |
|---|---|
| `core` | Centraliza la configuración (`Settings`), las rutas, el registro y las excepciones |
| `ingestion` | Extrae el texto y las imágenes y genera uno o varios fragmentos por lugar |
| `retrieval` | Construye el índice y permite buscar en los modos `hybrid`, `dense` y `sparse` |
| `chat` | Gestiona el diálogo mediante `ChatService.ask` y `ChatService.ask_stream` |
| `tools` | Define el esquema de `get_weather`, valida los argumentos y ejecuta la función |
| `evaluation` | Calcula las métricas de recuperación, evalúa la fidelidad mediante un juez automático, ejecuta experimentos y genera gráficos |
| `ui` | Ofrece una interfaz web en Streamlit con respuestas progresivas, sugerencias, una lista de conversaciones, fuentes con imágenes, un selector de modelo y ajustes por sesión |

Al procesar las 25 páginas de la guía, el sistema obtuvo **29 fragmentos** sobre **13 lugares** distribuidos en **3 zonas** y extrajo **37 imágenes** (apartado 2 del notebook). Cada fragmento comienza con un encabezado que identifica la zona y el lugar. Los metadatos incluyen ambos datos, las páginas de origen del texto y las imágenes asociadas.

En cada turno, el asistente reformula la pregunta si hay mensajes anteriores en el historial. Después realiza una búsqueda híbrida y envía al modelo la pregunta y los fragmentos numerados. Si el modelo solicita el pronóstico, el asistente ejecuta la herramienta y le devuelve el resultado. Se permiten hasta tres rondas de llamadas por pregunta. Por último, el asistente vincula las citas de la respuesta con sus fuentes y guarda el turno en el historial.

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

- **Fragmentación por lugar.** Se descartó la división por páginas para que cada fragmento contuviera información sobre un solo lugar. El encabezado identifica tanto el lugar como la zona. Así se puede indicar al modelo que evite atribuir a un lugar lo que la guía dice de otro.
- **Fragmentos de 800 caracteres con un solapamiento de 120.** Se compararon fragmentos de 500, 800 y 1200 caracteres con solapamientos de 80, 120 y 200 caracteres (apartado 9.4 del notebook). Con fragmentos de 800 caracteres, la búsqueda híbrida recuperó información relevante para las 40 preguntas. Con los de 500, dejó fuera algunos datos. Con los de 1200, el modelo recibió cerca de un 40 % más de texto sin que se observara una mejora concluyente (véase el apartado 5.3).
- **Validación de la estructura.** Si las zonas y los lugares detectados no coinciden con los definidos en `TENERIFE.sections.yaml`, el sistema interrumpe la ingesta y conserva los resultados anteriores. Así se detectan, por ejemplo, líneas que el sistema interpreta por error como encabezados.
- **Exclusión de marcas de agua.** El sistema utiliza una lista de huellas digitales de imágenes para identificar y descartar las marcas de agua. Algunas imágenes de la guía, como la de la plaza de España, contienen estas marcas.

### Base de datos y coordinación del proceso de RAG

- **Qdrant** admite vectores densos y dispersos, ofrece funciones nativas de búsqueda híbrida y permite aplicar filtros avanzados por metadatos.
- **LangChain** coordina las etapas del proceso de RAG. Este marco de desarrollo de código abierto permite cambiar de proveedor de modelos de lenguaje con pocas modificaciones en el código.

### Recuperación

- **Búsqueda híbrida.** Cada fragmento se representa mediante un vector denso y un vector disperso generado con BM25. El algoritmo de fusión por rango recíproco (RRF) combina las dos listas de resultados. Se mantuvo la búsqueda híbrida en el chat porque situó al menos un fragmento relevante entre los cinco primeros resultados en todas las preguntas de la muestra. Además, obtuvo tantos aciertos en el primer puesto como la búsqueda densa. Los datos no permiten afirmar que la búsqueda híbrida sea superior.
- **BM25 en español con el modificador IDF (*Inverse Document Frequency*).** El modificador IDF asigna más peso a los términos que aparecen en pocos documentos de la colección. Sin este modificador, los términos frecuentes y los poco frecuentes reciben el mismo peso.
- **Publicación del índice completo.** El sistema publica el nuevo índice una vez que termina la indexación. Si el proceso falla o se interrumpe, el índice anterior permanece intacto.
- **Comprobación del modelo de *embeddings*.** Si el índice se creó con un modelo distinto del que está en uso, el sistema impide las búsquedas densas e híbridas.

### Diálogo

- **Reformulación de preguntas de seguimiento.** Para interpretar una pregunta como «¿Y qué playas tiene?», el asistente necesita identificar el lugar mencionado en los turnos anteriores. Si la reformulación falla o produce un texto vacío, el sistema realiza la búsqueda con la pregunta original.
- **Límite de tokens del historial.** La función `trim_messages` de LangChain elimina turnos completos, empezando por el más antiguo, hasta que el historial se ajusta al límite.
- **Historial sin marcas de cita.** El sistema vuelve a numerar los fragmentos en cada turno, por lo que las referencias anteriores pierden su validez.
- **Verificación de las referencias.** El servicio descarta las marcas de cita que no corresponden a ningún fragmento y genera la lista de fuentes a partir de las marcas válidas.
- **Delimitación de la pregunta.** El sistema encierra la pregunta entre etiquetas y elimina los caracteres que permitirían imitar esas etiquetas, los fragmentos o las citas.

### `get_weather`

- **Validación con Pydantic.** El esquema `GetWeatherArgs` exige una fecha en formato AAAA-MM-DD y una de las cuatro zonas disponibles. El sistema valida los argumentos antes de llamar a la API.
- **Gestión de errores.** Si se produce un fallo, la herramienta captura la excepción y devuelve un mensaje de error al modelo para que este explique al usuario lo ocurrido.
- **Reintentos ante fallos transitorios.** El sistema solo repite la consulta si se agota el tiempo de espera, falla la conexión o recibe un código HTTP 429 o 5xx. Si la fecha queda fuera del intervalo admitido, rechaza la consulta sin llamar a la API.
- **Recordatorio después de la pregunta.** Durante el desarrollo se observó que, en conversaciones largas, el modelo a veces respondía sobre el tiempo sin consultar la herramienta. Esto ocurría cuando las instrucciones solo figuraban en el mensaje del sistema. La observación se documentó en un comentario de `src/rag_tenerife/chat/prompts.py`. En el notebook no se midió la frecuencia de este comportamiento.

### Interfaz y transmisión de respuestas

- **Sugerencias al iniciar el chat.** El mensaje de bienvenida ofrece cinco preguntas de ejemplo. Cuando el usuario selecciona una, la interfaz la envía al asistente.
- **Conversaciones por sesión.** El panel lateral permite iniciar una conversación o retomar una anterior. Las conversaciones se conservan solo durante la sesión.
- **Selección del modelo.** El usuario puede cambiar el modelo de chat desde el panel lateral. Los resultados de la evaluación solo son válidos para `gpt-4.1-mini`.
- **Sustitución del texto provisional.** El método `ask_stream` muestra el texto a medida que el modelo lo genera. Ese texto puede incluir citas que no correspondan a ningún fragmento o cuyo formato sea irregular. Al terminar la generación, la interfaz sustituye el texto provisional por la respuesta completa, procesada del mismo modo que en `ask`.
- **Actualización del historial.** El sistema guarda el turno justo antes de entregar la respuesta completa. Si se produce un error o se interrumpe la lectura antes de ese momento, el historial permanece intacto.
- **Búsquedas secuenciales en el índice local.** En modo local, Qdrant solo admite un cliente por carpeta. Por ello, las búsquedas de las sesiones que comparten el índice se ejecutan una a una.
- **Bloqueo de imágenes en Markdown.** La interfaz ignora las etiquetas de imagen en el texto de la respuesta para evitar que el navegador solicite las URL correspondientes.
- **Acceso local.** Como la aplicación utiliza la clave de API del usuario, la configuración predeterminada de `rag-tenerife` solo admite conexiones en `127.0.0.1`.

### Evaluación y errores

- **Métricas y juez propios.** Durante el diseño se consideró utilizar la biblioteca RAGAS (*Retrieval Augmented Generation Assessment*) para evaluar el sistema de RAG. Se descartó porque su instalación requiere una versión anterior de `jiter`. Se optó por desarrollar métricas propias y utilizar como juez el mismo modelo que genera las respuestas del chat.
- **Protección de la clave de API.** Cuando se produce un error de OpenAI, el sistema solo muestra el tipo de error porque el mensaje original podría incluir parte de la clave.

## 5. Resultados

### 5.1. Recuperación (apartado 9.1 del notebook)

Se evaluaron 40 preguntas, diez por categoría. Según la categoría, las preguntas mencionaban el lugar por su nombre, lo describían con otras palabras (paráfrasis), empleaban términos de la guía o solicitaban un dato concreto. Las métricas Acierto@1, Acierto@3 y Acierto@5 indican la proporción de preguntas en las que se recuperó al menos un fragmento relevante en el primer puesto, entre los tres primeros resultados o entre los cinco primeros, respectivamente.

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
- Ambas búsquedas situaron un fragmento relevante en primer lugar en 32 de las 40 preguntas. En comparación con la búsqueda densa, la híbrida mejoró la posición del primer fragmento relevante en 5 preguntas, la empeoró en 4 y la mantuvo en 31.
- En la categoría de paráfrasis, la búsqueda híbrida situó un fragmento relevante en primer lugar en 5 de 10 casos, frente a 9 de 10 con la búsqueda densa. BM25 fue menos eficaz en esta categoría y, al combinar las listas, algunos fragmentos relevantes perdieron posiciones.
- **La evaluación no se realizó a ciegas.** Las etiquetas de relevancia de algunas preguntas se ajustaron después de analizar los resultados. El ajuste solo afectó a BM25, cuyo valor de Acierto@1 pasó de 0,675 a 0,650.

### 5.2. Fidelidad (apartado 9.2 del notebook)

El asistente respondió a 13 preguntas. La guía contenía la información necesaria para responder a 6 de ellas. Otras 3 solicitaban datos que no figuraban en la guía y las 4 restantes partían de premisas falsas.
Las 13 preguntas se agrupan según este criterio en la sección `faithfulness` de `questions.yaml`.
El mismo modelo que generó las respuestas actuó como juez. Con una temperatura de 0, evaluó si los fragmentos recuperados respaldaban cada afirmación.

| Método de evaluación | Afirmaciones respaldadas |
|---|---|
| Juez automático | 39 de 39 |
| Revisión manual | Como máximo, 33 de 35 (94 %) |
| Revisión manual con las afirmaciones discutibles clasificadas como no respaldadas | 26 de 35 (74 %) |

El juez automático consideró que los fragmentos respaldaban el 100 % de las afirmaciones. Esta cifra por sí sola no basta para valorar la fidelidad de las respuestas. En la revisión manual se excluyeron cuatro frases que se limitaban a señalar la ausencia de información en la guía. De las 35 afirmaciones restantes, dos contenían errores claros y siete presentaban matices discutibles. Por ejemplo, la guía indica que «se puede» subir al Teide en teleférico, mientras que la respuesta afirma que «se recomienda» hacerlo.

También se evaluó al juez con cuatro respuestas de control. Detectó un precio inventado y una afirmación que contradecía la guía. Aceptó la respuesta fiel a la guía, pero **pasó por alto el cambio de «se puede» a «se recomienda»** (control C03). En estas pruebas, el juez identificó las invenciones evidentes, aunque no siempre reconoció los cambios de sentido. Una sola persona realizó la revisión manual.

### 5.3. Parámetros (apartado 9.4 del notebook)

Para cada tamaño de fragmento, la tabla muestra el intervalo de resultados que obtuvo la búsqueda híbrida al probar los tres valores de solapamiento.

| Tamaño (caracteres) | Acierto@1 | MRR@5 | Recall@5 | Caracteres recuperados por pregunta |
|---|---|---|---|---|
| 500 | 0,73 a 0,78 | 0,83 a 0,86 | 0,95 a 0,98 | unos 1 900 |
| 800 | 0,78 a 0,80 | 0,88 a 0,90 | 1,00 | unos 3 200 |
| 1200 | 0,75 a 0,83 | 0,87 a 0,91 | 1,00 | unos 4 500 |

La comparación de tamaños y solapamientos se limitó a la recuperación de información. En este experimento no se midió la calidad de las respuestas. Los pasajes de referencia se seleccionaron y revisaron con fragmentos de 800 caracteres y un solapamiento de 120, lo que pudo favorecer esa configuración. Además, como en todos los casos se recuperaron cinco fragmentos, los de mayor tamaño aportaron más texto y aumentaron la probabilidad de incluir la información buscada.

Con un tamaño de 800 caracteres, solo cambiaron 4 de los 29 fragmentos al aumentar el solapamiento de 120 a 200 caracteres. Por tanto, el experimento aporta poca información sobre el efecto de ese aumento.

Con cada valor de temperatura, el asistente respondió tres veces a cada una de las 13 preguntas.

| Temperatura | Afirmaciones sin respaldo según el juez | Respuestas idénticas | Similitud media |
|---|---|---|---|
| 0 | 0 de 120 | 3 de 13 | 0,89 |
| 0,2 | 1 de 123 | 1 de 13 | 0,81 |
| 0,7 | 1 de 121 | 1 de 13 | 0,76 |

El tamaño de los fragmentos influyó en la cantidad de texto que recibió el modelo. La variación entre las respuestas a una misma pregunta aumentó con la temperatura. Como no se observaron diferencias concluyentes en la calidad, se mantuvieron los fragmentos de 800 caracteres, el solapamiento de 120 caracteres y la temperatura de 0,2.

En la revisión manual se detectaron tres errores claros con una temperatura de 0, otros tres con 0,2 y ninguno con 0,7. Estos resultados no demuestran que una temperatura de 0,7 produzca respuestas más fieles. Una sola persona revisó una repetición de las 13 preguntas por cada valor de temperatura y sabía qué valor se había utilizado en cada caso. No se evaluaron `top_p` ni `top_k`.

### 5.4. Diálogo, herramienta y pruebas (apartados 5, 7 y 8 del notebook)

- **Historial.** Los tres turnos de la conversación ocuparon 629 de los 2000 tokens disponibles. Al repetir la prueba con un límite de 434 tokens, el sistema descartó por completo el turno más antiguo.
- **`get_weather`.** El asistente realizó seis llamadas a la herramienta. Cuatro devolvieron un pronóstico. Las otras dos fallaron, una porque la fecha quedaba fuera del intervalo admitido y la otra por una interrupción simulada del servicio. El modelo identificó correctamente la fecha y la zona en las consultas que incluían «mañana» o una fecha explícita, así como en la pregunta de seguimiento con «pasado mañana». En otra respuesta, combinó el pronóstico con información de la guía e incluyó las citas correspondientes. Todos los intentos quedaron registrados.
- **Preguntas de control.** En los ocho casos, el primer resultado de la búsqueda híbrida correspondió al lugar esperado.
- **Citas.** Todas las palabras de cada fragmento aparecían en las páginas citadas. Esta comprobación no permite determinar si la respuesta conserva el sentido del fragmento.
- **Comprobaciones que dependen del modelo.** En la ejecución guardada, 25 comprobaciones devolvieron `OK` y ninguna devolvió `FALLA`.

## 6. Casos límite

La tabla resume los casos observados e indica en qué apartado del notebook se documenta cada uno.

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

El código también contempla las solicitudes ajenas al turismo en Tenerife, los intentos de modificar las instrucciones, las consultas meteorológicas sobre lugares fuera de la isla y las respuestas que se interrumpen al alcanzar el límite de tokens. El notebook no incluye pruebas que permitan determinar cómo se comporta el modelo en esos casos.

## 7. Limitaciones

### Limitaciones de las respuestas

- **Citas poco precisas.** Las citas se agrupan al final de la respuesta (`[1][2][3][4]`), aunque las instrucciones indican que deben aparecer junto a cada dato.
- **Respuestas incompletas.** Al responder a «¿Dónde puedo comer por allí?», el asistente omitió el Guachinche El Cubano, que la guía destaca como su favorito. La sección de restaurantes se divide en cinco fragmentos y la búsqueda no recuperó el que menciona este establecimiento.
- **Pérdida de contexto.** La indicación «Aparcar en la explanada» no permite saber dónde estacionar porque el fragmento omite la ubicación. El PDF tampoco contiene direcciones web que el sistema pueda recuperar.
- **Cambios de sentido.** Incluso cuando la cita es correcta, la redacción puede alterar el grado de certeza o la intención del texto original.
- **Premisas falsas.** El asistente no siempre señala de forma explícita las premisas falsas de las preguntas.

### Limitaciones de la evaluación

- Una sola persona, familiarizada con la guía, redactó las preguntas y las agrupó en categorías para comparar los métodos de búsqueda. Algunas etiquetas de relevancia se ajustaron después de conocer los resultados.
- La guía es breve y cada búsqueda recupera 5 de los 29 fragmentos disponibles. Solo se evaluó un modelo de *embeddings*.
- El mismo modelo generó y evaluó las respuestas. Una sola persona realizó la revisión manual.
- Las comprobaciones `OK`/`FALLA` verifican aspectos concretos. Superarlas no garantiza la veracidad de cada afirmación. Se probaron pocos casos y, salvo las repeticiones del apartado 9.4 del notebook, solo se realizó una ejecución.
- No se evaluaron los parámetros `top_p` ni `top_k`.
- La interfaz web no se ha evaluado con usuarios. Las métricas proceden del notebook, que utiliza el método `ask`. No se midió el rendimiento de `ask_stream`.
- La comparación de los tamaños de los fragmentos se limitó a la recuperación de información. La cantidad de texto recuperado varió entre configuraciones y el diseño de la prueba pudo favorecer la configuración de 800 caracteres con un solapamiento de 120 (véase el apartado 5.3).

### Limitaciones del sistema

- El sistema depende de dos servicios externos (OpenAI y Open-Meteo). La redacción de las respuestas puede variar entre ejecuciones.
- El sistema consulta el pronóstico para solo cuatro puntos de la isla. Para La Orotava utiliza el del Puerto de la Cruz y para el Teide, el de la base del teleférico. Este último no corresponde a la cumbre.
- El índice local de Qdrant solo admite un proceso a la vez.
- La interfaz web muestra las imágenes y la terminal indica las rutas de los archivos. El modelo no interpreta el contenido de las imágenes.
- El prototipo aún carece de una API propia. También está pendiente la configuración del proceso de CI/CD.

## 8. Mejoras futuras

Las siguientes propuestas abordan las limitaciones observadas durante la evaluación.

1. **Dar más peso a la búsqueda densa** al combinar los resultados mediante RRF en las consultas con paráfrasis. Evaluar el cambio con preguntas nuevas y comprobar si se mantiene la tasa de aciertos en las consultas con términos exactos.
2. **Probar distintos valores de `top_k`** y adaptar la recuperación a secciones extensas, como la de restaurantes, para reducir el número de respuestas incompletas.
3. **Evaluar el efecto de `top_p`** en las respuestas.
4. **Utilizar un juez independiente** del modelo que genera las respuestas y comparar los resultados de la revisión manual con los de una segunda persona.
5. **Situar las citas junto a cada dato** y comprobar su ubicación de forma automática.
6. **Reforzar las instrucciones** para que el asistente conserve los matices de la guía y señale las premisas falsas. Evaluar los cambios con casos nuevos.
7. **Ampliar el conjunto de evaluación** con preguntas redactadas por otras personas y asignar las etiquetas de relevancia sin conocer los resultados de las búsquedas.
8. **Consultar una fuente adicional** mediante una herramienta como `get_location` para determinar la ubicación de los lugares que la guía menciona sin precisar dónde se encuentran.
9. **Ampliar la cobertura del pronóstico** con nuevos puntos de consulta, como La Orotava.

También se propone implementar una API con FastAPI y configurar el despliegue con Docker Compose y un servidor de Qdrant.

## 9. Conclusión

El prototipo cumple los requisitos mínimos del enunciado. Permite consultar los parámetros del modelo, utiliza RAG para generar respuestas con citas que identifican las páginas de la guía y limita el historial según el número de tokens. Para obtener el pronóstico del tiempo, utiliza `get_weather`, gestiona los errores y registra los intentos de consulta. La búsqueda híbrida recuperó información relevante para las 40 preguntas de la muestra, aunque los resultados no permiten concluir que supere a la búsqueda densa.

El principal hallazgo de la evaluación fue la discrepancia entre el juicio automático y la revisión manual. El juez consideró que los fragmentos respaldaban todas las afirmaciones, incluso aquellas en las que la revisión manual detectó cambios de sentido. Por ello, conviene evaluar las próximas mejoras con preguntas nuevas, un juez independiente y una revisión manual que permita identificar estas observaciones, es probable que en dicho resultado haya influenciado que el modelo del juez es el mismo que del que se utiliza para responder las pregruntas (el modelo es, a la vez, testigo, fiscal y juez).

## 10. Cómo reproducir la ejecución

El archivo [README](../README.md) contiene las instrucciones completas para reproducir la ejecución. Los pasos principales son los siguientes.

1. Ejecute `uv sync --all-groups` desde la raíz del proyecto.
2. Cree una copia de `.env.example` con el nombre `.env` y añada la clave de API de OpenAI en el archivo `.env`.
3. Ejecute todas las celdas del notebook.

Cada ejecución vuelve a generar los fragmentos y el índice. Las respuestas pueden variar entre ejecuciones y el pronóstico depende de la fecha de consulta.
