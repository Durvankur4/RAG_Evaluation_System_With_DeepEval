from pydantic import BaseModel,Field

class Answer(BaseModel):
    answer:str = Field(description="This is the answer that the model provides for the question")
    context:str = Field(description="This is the context The agent uses to answer the question")
    