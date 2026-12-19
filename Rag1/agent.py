import Rag1.tools as tl
from .prompt import System_agent_prompt
from langchain_openai import ChatOpenAI
from .tools import collecting_info
from langchain.agents import create_agent
from langchain.messages import HumanMessage
from .objects import Answer
from dotenv import load_dotenv
import os
from langchain_ollama import ChatOllama
from langchain_ollama import OllamaEmbeddings
load_dotenv()


llm = ChatOllama(model="qwen3:8b", temperature=0)


# llm = ChatOpenAI(
#     model = "nvidia/nemotron-3.5-super-vl:free",
#     base_url="https://openrouter.ai/api/v1",
#     api_key = os.getenv("OPENROUTER_API_KEY"),
#     temperature = 0
# )

agent = create_agent(
    model= llm,
    system_prompt= System_agent_prompt,
    tools= [collecting_info],
    response_format= Answer
)

def ask(questions)-> dict:
    tl.last_retrieved_context = []
    context = collecting_info.invoke(questions)

    if not context.strip():
        return {
            "answer": "The PDF does not provide enough information to answer.",
            "context": "",
        }

    result = agent.invoke(
        {"messages" : [HumanMessage(content=questions)]}
    )

    # if not tl.last_retrieved_context:
    #     raise RuntimeError("The agent returned without retrieving PDF context.")

    return {
        "answer": result["messages"][-1].content,
        "context": "\n\n".join(tl.last_retrieved_context),
    }

    # structured_response =  result["structured_response"]

    # return {
    #     "answer" : structured_response.answer,
    #     "context" : structured_response.context 
    # }

# print(ask("What do Arctic foxes prey upon? "))