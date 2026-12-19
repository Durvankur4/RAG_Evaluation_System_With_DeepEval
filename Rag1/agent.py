import tools as tl
from prompt import System_agent_prompt
from langchain_openai import ChatOpenAI
from tools import collecting_info
from langchain.agents import create_agent
from langchain.messages import HumanMessage
from objects import Answer
from dotenv import load_dotenv
import os

load_dotenv()


llm = ChatOpenAI(
    model = "nvidia/nemotron-3.5-super-vl:free",
    base_url="https://openrouter.ai/api/v1",
    api_key = os.getenv("OPENROUTER_API_KEY"),
    temperature = 0
)

agent = create_agent(
    model= llm,
    system_prompt= System_agent_prompt,
    tools= [collecting_info],
    response_format= Answer
)

def ask(questions)-> dict:
    tl.last_retrieved_context = []

    result = agent.invoke(
        {message : [HumanMessage(content=questions)]}
    )

    structured_response =  result["structured_response"]

    return {
        "answer" : structured_response.answer,
        "context" : structured_response.context 
    }

print(ask("Where do Arctic foxes live? "))