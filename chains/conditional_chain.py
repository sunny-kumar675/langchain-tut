from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.runnables import RunnableBranch, RunnableLambda, RunnablePassthrough
from pydantic import BaseModel, Field
from typing import Literal
from dotenv import load_dotenv
import os

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.1-8B-Instruct",
    task="text-generation",
    huggingfacehub_api_token=os.getenv("HUGGINGFACEHUB_ACCESS_TOKEN")
)

model = ChatHuggingFace(llm=llm)

strParser = StrOutputParser()

class Feedback(BaseModel):
    sentiment: Literal['Positive', 'Negative'] = Field(description='Give the sentiment of the feedback.')


pydanticParser = PydanticOutputParser(pydantic_object=Feedback)

prompt = PromptTemplate(
    template='Classify the sentiment of the following feedback text into positive or negative \n {feedback} \n {format_instruction}',
    input_variables=['feedback'],
    partial_variables={'format_instruction': pydanticParser.get_format_instructions()}
)

# classifier_chain = prompt | model | pydanticParser

classifier_chain = (
    RunnablePassthrough.assign(
        sentiment = prompt | model | pydanticParser | RunnableLambda(lambda x: x.sentiment)
    )
)

# sentiment_of_product = classifier_chain.invoke({'feedback': 'The quality of product is very good.'}).sentiment

prompt_for_positive_feedback = PromptTemplate(
    template='Write an appropriate response to this positive feedback \n {feedback}',
    input_variables=['feedback']
)

prompt_for_negative_feedback = PromptTemplate(
    template='Write an appropriate response to this negative feedback \n {feedback}',
    input_variables=['feedback']
)



branch_chain = RunnableBranch(
    (lambda x:x["sentiment"] == 'Positive', prompt_for_positive_feedback | model | strParser),
    (lambda x:x["sentiment"] == 'Negative', prompt_for_negative_feedback | model | strParser),
    RunnableLambda(lambda x:"could not find sentiment")
)


final_chain = classifier_chain | branch_chain

result = final_chain.invoke({'feedback': 'This is a wonderful phone.'})

print(result)

# final_chain.get_graph().print_ascii()