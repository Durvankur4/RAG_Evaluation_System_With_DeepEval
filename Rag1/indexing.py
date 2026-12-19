from file_reader import extractor_path
import os
from dotenv import load_dotenv
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_openai import OpenAIEmbeddings
from langchain_openrouter import ChatOpenRouter 

load_dotenv()

embedding = OpenAIEmbeddings(
    model = 'nvidia/nemotron-3.5-embed-8b:free',
    api_key = os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1",
    check_embedding_ctx_length=False,

    
)
vector_store = InMemoryVectorStore(embedding)

chunks = extractor_path("pdfs/Arctic fox - Wikipedia.pdf")
vector_store.add_texts(texts=chunks)
print(f'indexed {len(chunks)} chunks.')