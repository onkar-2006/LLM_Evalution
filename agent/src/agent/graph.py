from __future__ import annotations
from langgraph.checkpoint.memory import MemorySaver
from typing import Annotated, Literal, TypedDict, cast
from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain_core.messages import BaseMessage
from langgraph.graph import StateGraph, START, END, add_messages
from langgraph.prebuilt import ToolNode
from dotenv import load_dotenv
load_dotenv()

GROQ_API_KEY = ""

@tool
def get_temperature(city: str):
    """Get the current temperature for a specific city."""
    # Mock data - in production, you'd call an API here
    return f"The temperature in {city} is 28°C."

@tool
def get_weather_condition(city: str):
    """Get the weather conditions (sunny, rainy, etc.) for a city."""
    return f"The weather in {city} is currently Sunny with clear skies."

@tool
def calculator(expression: str):
    """Evaluate a mathematical expression. Input should be a string like '2 + 2'."""
    try:
        # Using eval safely for simple math; in production use a math library
        return str(eval(expression))
    except Exception:
        return "Error: Invalid math expression."

tools = [get_temperature, get_weather_condition, calculator]
tool_node = ToolNode(tools)

class State(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

def call_model(state: State):
    """Initialize Groq and bind tools."""
    model = ChatGroq(model="openai/gpt-oss-120b" , api_key = GROQ_API_KEY ,temperature=0)
    model_with_tools = model.bind_tools(tools)
    
    response = model_with_tools.invoke(state["messages"])
    return {"messages": [response]}

def should_continue(state: State) -> Literal["tools", END]:
    """Check if the model wants to call a tool or finish."""
    last_message = state["messages"][-1]
    if last_message.tool_calls:
        return "tools"
    return END

# --- 4. Build the Graph ---
workflow = StateGraph(State)

workflow.add_node("agent", call_model)
workflow.add_node("tools", tool_node)

workflow.add_edge(START, "agent")

# Logic: After agent speaks, check if it needs tools
workflow.add_conditional_edges(
    "agent",
    should_continue,
)

# Logic: After tools finish, go back to agent to explain the result
workflow.add_edge("tools", "agent")


graph = workflow.compile()