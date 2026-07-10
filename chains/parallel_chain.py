from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel
import os

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.1-8B-Instruct",
    task="text-generation",
    huggingfacehub_api_token=os.getenv("HUGGINGFACEHUB_ACCESS_TOKEN")
)

model = ChatHuggingFace(llm=llm)

prompt1 = PromptTemplate(
    template="Generate short and simple notes from the following text \n {text}",
    input_variables=["text"]
)

prompt2 = PromptTemplate(
    template="Generate 5 short question answers from the following text \n{text}",
    input_variables=["text"]
)

prompt3 = PromptTemplate(
    template="Merge the provided notes and quiz into a single document \n notes -> {notes}, quiz -> {quiz}",
    input_variables=['notes', 'quiz']
)

parser = StrOutputParser()

parallel_chain = RunnableParallel({
    'notes': prompt1 | model | parser,
    'quiz': prompt2 | model | parser
})


merge_chain = prompt3 | model | parser

chain = parallel_chain | merge_chain


text = """
Artificial Intelligence (AI) is the simulation of human intelligence in machines.
AI systems can learn from data, recognize patterns, make decisions, and solve
problems. Machine learning is a subset of AI that enables computers to improve
their performance through experience without being explicitly programmed.
Deep learning is a specialized branch of machine learning that uses neural
networks with multiple layers to process complex data such as images, speech,
and text. AI is widely used in healthcare, finance, education, transportation,
and customer service.
"""

result = chain.invoke({"text": text})

print(result)