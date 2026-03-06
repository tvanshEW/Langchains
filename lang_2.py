import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate,MessagesPlaceholder,HumanMessagePromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import HumanMessage, AIMessage
load_dotenv()
groq_api_key=os.getenv('groq_api_key')
llm=ChatGroq(model='openai/gpt-oss-120b',temperature=0.9,api_key=groq_api_key)

parser=StrOutputParser()

prompt=ChatPromptTemplate.from_messages([
    ("system","Just provide a detailed answer to user's question and nothing else"),
    MessagesPlaceholder(variable_name="history", required=True),
    HumanMessagePromptTemplate.from_template("{input}")
])
chain=prompt | llm | parser

history=[]

while True:
    user_input=input("You: ")
    if user_input.lower() in ['exit', 'quit', 'bye']:
        print("Goodbye!")
        break
    result=chain.invoke({"input": user_input, "history": history})
    print("AI:",result)
    history.append(HumanMessage(content=user_input))
    history.append(AIMessage(content=result))

