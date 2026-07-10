from dotenv import load_dotenv
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_community.document_loaders import TextLoader
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
import os

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.1-8B-Instruct",
    huggingfacehub_api_token=os.getenv("HUGGINGFACEHUB_ACCESS_TOKEN")
)

model = ChatHuggingFace(llm=llm)

strPars = StrOutputParser()

prompt = PromptTemplate(
    template='Write a summary of the following story - \n {story}',
    input_variables=['story']
)

textFile = TextLoader('story.txt', encoding='utf-8')

document = textFile.load()

chain = prompt | model | strPars

result = chain.invoke({ 'story': document[0].page_content })

print(result)