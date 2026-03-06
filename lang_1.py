import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from langchain.agents import create_agent
from ddgs import DDGS
from bs4 import BeautifulSoup
import wikipedia
import requests


load_dotenv()
groq_api_key = os.getenv("groq_api_key")
weather_api_key = os.getenv("weather_api_key")
# Use a model that outputs structured tool_calls; llama-3.3-70b can emit text-style
# tool syntax which Groq rejects. gpt-oss-120b has reliable tool-calling format.
llm = ChatGroq(
    temperature=0.9,
    api_key=groq_api_key,
    model="openai/gpt-oss-120b",
)
# result=llm.invoke("Help me create a simple express server code in javascript")
question=input("Enter your question: ")

# @tool
# def create_info(info: str) -> str:
    # """Use this tool whenever the user asks for facts, explanations, definitions, or simple information (e.g. 'what is X', 'give me facts about Y', 'explain Z'). Call this first to get a short 2-line answer, then present it to the user."""
    # print("[Tool used] create_info", flush=True)
    # myResult = llm.invoke(info)
    # return myResult.content if isinstance(myResult.content, str) else str(myResult.content)

@tool
def create_code(code: str) -> str:
    """Use this tool whenever the user asks for code, a code snippet, or implementation (e.g. 'write code', 'create a server', 'show me how to'). Call this and generate only code"""
    print("[Tool used] create_code", flush=True)
    myResult = llm.invoke(code)
    return myResult.content if isinstance(myResult.content, str) else str(myResult.content)

# @tool
# def create_DDG_search(query: str) -> str:
#     """Use this tool whenever the user asks for a search query, a search result, or a search query result (e.g. 'search for X', 'give me a search result for Y', 'search Z'). Call this to get a search result, then present it to the user."""
#     print("[Tool used] create_DDG_search", flush=True)
#     with DDGS() as ddgs:
#         results = ddgs.text(query,max_results=5)
#         results = list(results)
#         return "\n".join(results)

@tool
def create_DDG_search(query: str) -> str:
    """Use this tool whenever the user asks for a search query, a search result, or a search query result (e.g. 'search for X', 'give me a search result for Y', 'search Z'). Call this to get a search result, then present it to the user."""
    print("[Tool used] create_DDG_search", flush=True)
    try:
        from ddgs import DDGS as NewDDGS        # ← new package
        with NewDDGS() as ddgs:
            results = ddgs.text(query, max_results=5)
            if not results:
                return "No results found."
            formatted = []
            for r in results:
                formatted.append(
                    f"Title: {r['title']}\n"
                    f"URL: {r['href']}\n"
                    f"Summary: {r['body']}"
                )
            return "\n\n".join(formatted)        # ← joining strings not dicts
    except Exception as e:
        return f"Search error: {str(e)}"

@tool
def create_scrape_search(url:str)->str:
    """Use this tool whenever the user provides any URL and asks a question or information retlated to any page of the URL. You should scrape the page and return the information to the user."""
    print("[Tool used] create_scrape_search",flush=True)
    try:
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
        }
        response = requests.get(url, headers=headers)
        soup = BeautifulSoup(response.text, "html.parser")

        for tag in soup(['script', 'style','header','footer','nav','aside']):
            tag.decompose()

        text = soup.get_text(separator="\n")
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        return "\n".join(lines[:150])
    except Exception as e:
        return f"Error scraping {url}: {str(e)}"

@tool
def calculator(expression:str)->str:
    """Use this tool whenever the user asks for a calculation, a math problem, or a math calculation (e.g. 'calculate 10 + 20', 'solve the equation 2x + 3 = 15', 'what is the square root of 16'). Call this to get a calculation result, then present it to the user."""
    print("[Tool used] calculator",flush=True)
    try:
        result = eval(expression)
        return str(result)
    except Exception as e:
        return f"Error calculating {expression}: {str(e)}"

@tool
def get_weather(city:str)->str:
    """Use this tool to give short summary of the weather of a city, the weather of a location, or the weather of a place (e.g. 'what is the weather in Tokyo', 'give me the weather of London', 'weather in Paris'). Call this to get the weather of the city, then present it to the user."""
    print("[Tool used] get_weather",flush=True)
    try:
        response = requests.get(f"https://api.openweathermap.org/data/2.5/weather?q={city}&appid={weather_api_key}")
        data=response.json()
        temp        = data["main"]["temp"]
        feels_like  = data["main"]["feels_like"]
        humidity    = data["main"]["humidity"]
        description = data["weather"][0]["description"]
        wind        = data["wind"]["speed"]    
        return (
            f"Weather in {city}:\n"
            f"  condition : {description}\n"
            f"  Temp      : {temp}°C (feels like {feels_like}°C)\n"
            f"  Humidity  : {humidity}%\n"
            f"  Wind Speed: {wind} m/s"
        )
        
    except Exception as e:
        return f"Error getting weather for {city}: {str(e)}"

tools = [create_code, create_DDG_search, create_scrape_search, calculator, get_weather]


system_prompt = """You are a helpful assistant. You MUST use the provided tools to answer the user.
- When the user asks for code, use create_code tool and return ONLY the code block. No explanation.
- When the user asks to search, use create_DDG_search tool.
- When the user asks for weather, use get_weather tool.
- When the user asks for a calculation, use calculator tool.
- When the user provides any URL and asks a question or information retlated to any page of the URL, use create_scrape_search tool.
- Do not answer from memory alone — call the tools first, then respond using their results.
"""


agent = create_agent(
    model=llm,
    tools=tools,
    system_prompt=system_prompt,
    debug=False,
)

result = agent.invoke({"messages": [HumanMessage(content=question)]})

# Summarise which tools were used (from ToolMessages in the conversation)
tools_used = set()
for msg in result["messages"]:
    if isinstance(msg, ToolMessage):
        tools_used.add(msg.name)
    if isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None):
        for tc in msg.tool_calls:
            name = tc.get("name") if isinstance(tc, dict) else getattr(tc, "name", None)
            if name:
                tools_used.add(name)
if tools_used:
    print("\n[Tools used in this run:]", ", ".join(sorted(tools_used)))
else:
    print("\n[Tools used in this run:] none")

last_message = result["messages"][-1]
myResponse = last_message.content if hasattr(last_message, "content") else last_message
print(myResponse)
