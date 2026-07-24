- retrieval augmented generation (RAG) is a technique to improve llms with external knowledge instead of the llm only relying on the data it was trained on
- This helps improve hallucinations, allowing for the llm to, for example, review a pdf and use that to provide more informed answers

Rag Process
- load and split documents into chunks
- turn chunks to numerical representations with embedding model
- place embeddings in vector db
- queries get embedded, and the db get searched for most similar chunk
- the relevent chunks & original query passed back to llm for the generation of an informed answer

## Install Ollama

- windows: https://ollama.com/download
- Linux/macOS: curl -fsSL https://ollama.com/install.sh | sh

- get a model
    - `ollama pull qwen3:8b`
- get embedding model
    - `ollama pull nomic-embed-text`
- run model
    - `ollama run qwen3:8b`
- exit
    - `>>> /bye`

## Create virtual python environment

- python -m venv venv
- Activate environment:
    - macOS / Linux: `source venv/bin/activate`
    - Windows: `venv\Scripts\activate`

- Install libraries
    - `pip install langchain langchain-community langchain-core langchain-ollama chromadb sentence-transformers pypdf python-dotenv unstructured[pdf] tiktoken`

## Data

- get a document, place it in data/, set `DATA_PATH` and `PDF_FILENAME` variables

## Before running program
- configure document specific questions on lines `171` and `174`
- Can add more questions and pass to `query_rag(rag_chain, query_question_#)`
- May need to increase `context_window`, currently set to ~8g ram

## Run
- `.venv/bin/python /ai/local_ai_rag/rag_local.py`
