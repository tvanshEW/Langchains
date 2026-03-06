import os
import json
from langchain_core.messages import HumanMessage,AIMessage,messages_to_dict,messages_from_dict
from langchain_core.prompts import ChatPromptTemplate,MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq
from dotenv import load_dotenv
load_dotenv()

groq_api_key=os.getenv("groq_api_key")
llm=ChatGroq(model="openai/gpt-oss-120b",temperature=0.9,api_key=groq_api_key)

parser= StrOutputParser()

prompt=ChatPromptTemplate.from_messages([
    ("system","""
    You are a helpful, friendly, and intelligent AI assistant.
        - You remember everything from the current conversation
        - You give clear and detailed answers
        - You refer back to earlier parts of the conversation naturally when relevant
        - Keep your tone warm and conversational
    """),
    MessagesPlaceholder(variable_name="history",required=True),
    ("human","{input}")
])

chain = prompt | llm | parser

history_file="history.json"

def load_history():
    """Load chat history from JSON file.
    Returns a list of HumanMessage / AIMessage objects.
    Returns empty list if file doesn't exist yet.
    """

    if os.path.exists(history_file):
        try:
            with open(history_file,"r") as f:
                data=json.load(f)
                messages=messages_from_dict(data)
                return messages
        except Exception as e:
            print(f"Error loading history: {e}")
            return []
    return []

def save_history(history):
    """Saves chat history
    - Converts HumanMessage / AIMessage objects to dictionaries
    - Saves to JSON file
    """
    try:
        with open(history_file,"w") as f:
            json.dump(messages_to_dict(history),f,indent=2,ensure_ascii=False)
            # print(f"History saved to {history_file}")
    except Exception as e:
        print(f"Error saving history: {e}")

def clear_history():
    """Clears chat history"""
    try:
        if os.path.exists(history_file):
            os.remove(history_file)
            print(f"History cleared: {history_file}")
        else:
            print(f"No history file found: {history_file}")
    except Exception as e:
        print(f"Error clearing history: {e}")


def main():
    print("Chatbot initialised. Type 'exit' to end the conversation.")
    history=load_history()

    if history:
        print("\n[Loaded previous conversation history]")
    else: 
        print("No history found.")

    while True:
        try:
            user_input=input("You: ").strip().lower()
        except KeyboardInterrupt:
            print("\n\nInterruption. Saving history...")
            save_history(history)
            print("History saved. Exiting...")
            break

        if not user_input:
            print("You need to type something...")
            continue   

        if user_input in ['exit', 'quit', 'bye']:
            save_history(history)
            print("History saved. Exiting...")
            break
        
        if user_input in ['clear', 'reset', 'clear history']:
            clear_history()
            continue
            
        try:
            result=chain.invoke({"input": user_input,"history":history})
            print("AI:",result,"\n\n")

            history.append(HumanMessage(content=user_input))
            history.append(AIMessage(content=result))
            save_history(history)
        except Exception as e:
            print(f"Error: {e}")
            print("Please try again.")

if __name__ == "__main__":
    main()