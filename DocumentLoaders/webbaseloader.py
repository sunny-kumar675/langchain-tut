from langchain_community.document_loaders import WebBaseLoader
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
import os

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id='meta-llama/Llama-3.1-8B-Instruct',
    huggingfacehub_api_token=os.getenv('HUGGINGFACEHUB_ACCESS_TOKEN')
)

model = ChatHuggingFace(llm=llm)

parser = StrOutputParser()

prompt = PromptTemplate(
    template='Answer the following question - \n {question} from the following {text}',
    input_variables=['question', 'text']  
)

loader = WebBaseLoader('https://fairgauge.com')

docs = loader.load()


chain = prompt | model | parser

question = 'What is this website about?'

result = chain.invoke({ 'question': question, 'text': docs[0].page_content })

print(result)



 