"""
Agent definitions with streaming enabled.
"""

from agents import Agent
from agents.items import MessageOutputItem, ReasoningItem, ToolCallOutputItem, ItemHelpers
from tools import faq_search


# Initialize your agent with the FAQ search tool
print("**********")
triage_agent = Agent(
    name="Snowflare RAG Assistant",
    model="gpt-4.1-mini",
    instructions=(
        "You are an assistant specialized in answering questions about our FAQ knowledge base. "
        "Provide clear answers in markdown and, when possible, include source file and page information "
        "from the documents."
    ),
    tools=[faq_search],
    # handoffs=[],
)

initial_agent = triage_agent # This is the entry point for the flow



