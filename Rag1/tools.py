from langchain.tools import tool
from .indexing import vector_store

last_retrieved_context = []

@tool
def collecting_info(querry:str):
    """Search the PDF for necessary context for answering the question"""

    global last_retrieved_context

    docs = vector_store.similarity_search(querry, k=2)

    last_retrieved_context = [doc.page_content for doc in docs]

    return '\n\n'.join(last_retrieved_context)