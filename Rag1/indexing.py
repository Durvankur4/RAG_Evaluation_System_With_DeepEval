from .file_reader import extractor_path
import os
from dotenv import load_dotenv
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_openai import OpenAIEmbeddings
from pathlib import Path
from langchain_openrouter import ChatOpenRouter 
from langchain_ollama import OllamaEmbeddings

load_dotenv()

embedding = OllamaEmbeddings(model="nomic-embed-text")

project_root = Path(__file__).resolve().parents[1]
pdf_path = project_root / "pdfs" / "Arctic fox - Wikipedia.pdf"
index_path = project_root / ".cache" / "arctic_fox_index.json"

if index_path.is_file():
    vector_store = InMemoryVectorStore.load(
        str(index_path),
        embedding=embedding,
    )
    print("Loaded the saved Arctic fox index.")
else:
    chunks = extractor_path(pdf_path)
    vector_store = InMemoryVectorStore(embedding)
    vector_store.add_texts(texts=chunks)
    vector_store.dump(str(index_path))
    print(f"Indexed {len(chunks)} chunks and saved the index.")