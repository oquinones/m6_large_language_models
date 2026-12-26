# Hybrid RAG Tenerife

## 🌋 Descripción del proyecto

Asistente turístico conversacional sobre Tenerife, construido como entrega final del módulo de Large Language Models. Responde preguntas en lenguaje natural a partir de la guía turística `data/raw/TENERIFE.pdf`, citando la página de la que sale cada dato, mantiene el contexto de la conversación y consulta el pronóstico del tiempo en tiempo real cuando se le pregunta por él.

## Requisitos mínimos

1. Conexión con un LLM comercial
   - Usa variables de entorno o un gestor seguro para la API key.
   - Expón de forma clara los parámetros del modelo (temperatura, top‑p, número máximo de tokens, etc.).
  
2. Implementación RAG
   - Divide la guía en chunks y genera embeddings.
   - Guarda el índice en un vector store (FAISS, Chroma u otro).
   - Devuelve respuestas citando la fuente.

3. Diálogo multiturno
   - Usa una memoria/contenedor de historial.
   - Controla la longitud para no sobrepasar el límite de tokens.

4. Function call obligatoria
   - Define un JSON Schema o usa Pydantic para definir, al menos, una función `get_weather`.
   - Ejecuta la llamada (real o simulada) y maneja errores sencillos.
   - Registra los intentos en un log.


## 📦 Stack tecnológico

| Componente | Tecnología |
|---|---|
| Lenguaje | Python |
| API REST | FastAPI |
| Interfaz web | Streamlit |
| Orquestación RAG | langchain |
| Extracción de documentos | PyMuPDF |
| Generación de embeddings | OpenAI `text-embedding-3-small` |
| Base de datos vectorial | Qdrant |
| Procesamiento de datos | Pandas |
| Búsqueda semántica | Similitud coseno |
| Búsqueda léxica | BM25 |
| Generación de respuestas | GPT-4.1 mini (`gpt-4.1-mini`) |
| Evaluación del RAG | RAGAS |
| Pruebas | Pytest|
| Despliegue | Docker Compose |