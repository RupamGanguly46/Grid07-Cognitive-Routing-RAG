import json
from typing import TypedDict
from langchain_core.tools import tool
from langgraph.graph import StateGraph, START, END
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field

class GraphState(TypedDict):
    bot_id: str
    persona_description: str
    search_query: str
    search_results: str
    topic: str
    post_content: str

@tool
def mock_searxng_search(query: str) -> str:
    """Mock search tool for recent news."""
    print(f"\n[DEBUG] Phase 2 - Node 2 Executing mock_searxng_search tool with query: '{query}'")
    query = query.lower()
    if "crypto" in query or "bitcoin" in query: return "Bitcoin hits new all-time high."
    if "ai" in query or "model" in query: return "OpenAI released a new model replacing developers."
    if "climate" in query or "nature" in query: return "Tech emissions miss climate goals."
    if "market" in query or "rate" in query: return "Federal reserve holds interest rates steady."
    return "Tech giants face new antitrust scrutiny."

def decide_search(state: GraphState):
    print("\n[DEBUG] Phase 2 - Node 1: Decide Search executing...")
    llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0.7)
    
    class SearchDecision(BaseModel):
        topic: str = Field(description="The topic to post about")
        search_query: str = Field(description="The search query for news context")
        
    structured_llm = llm.with_structured_output(SearchDecision)
    prompt = f"Persona: {state['persona_description']}\nDecide a topic to post about and a search query for real-world context."
    
    print("[DEBUG] Phase 2 - Node 1: Invoking LLM to decide topic and search query...")
    decision = structured_llm.invoke(prompt)
    print(f"[DEBUG] Phase 2 - Node 1: LLM decided on topic: '{decision.topic}', query: '{decision.search_query}'")
    
    return {"topic": decision.topic, "search_query": decision.search_query}

def web_search(state: GraphState):
    print("\n[DEBUG] Phase 2 - Node 2: Web Search executing...")
    results = mock_searxng_search.invoke({"query": state["search_query"]})
    print(f"[DEBUG] Phase 2 - Node 2: Search results obtained: '{results}'")
    return {"search_results": results}

def draft_post(state: GraphState):
    print("\n[DEBUG] Phase 2 - Node 3: Draft Post executing...")
    llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0.8)
    
    class FinalPost(BaseModel):
        bot_id: str = Field(description="The ID of the bot")
        topic: str = Field(description="The topic of the post")
        post_content: str = Field(description="The actual text of the post")
        
    structured_llm = llm.with_structured_output(FinalPost)
    prompt = f"Persona: {state['persona_description']}\nTopic: {state['topic']}\nContext: {state['search_results']}\nDraft a highly opinionated, 280-character post. Return strictly valid JSON."
    
    print("[DEBUG] Phase 2 - Node 3: Invoking LLM to draft strict JSON post...")
    post = structured_llm.invoke(prompt)
    print("[DEBUG] Phase 2 - Node 3: Post generation complete.")
    
    return {"post_content": post.post_content, "bot_id": state["bot_id"], "topic": post.topic}

print("[DEBUG] Phase 2 - Building LangGraph state machine orchestrator...")
workflow = StateGraph(GraphState)
workflow.add_node("decide_search", decide_search)
workflow.add_node("web_search", web_search)
workflow.add_node("draft_post", draft_post)
workflow.add_edge(START, "decide_search")
workflow.add_edge("decide_search", "web_search")
workflow.add_edge("web_search", "draft_post")
workflow.add_edge("draft_post", END)
graph = workflow.compile()
print("[DEBUG] Phase 2 - Graph compiled successfully.")

if __name__ == "__main__":
    from personas import BOT_PERSONAS
    from dotenv import load_dotenv
    load_dotenv()
    
    result = graph.invoke({
        "bot_id": "bot_a",
        "persona_description": BOT_PERSONAS["bot_a"]["description"]
    })
    
    print(json.dumps({"bot_id": result.get("bot_id"), "topic": result.get("topic"), "post_content": result.get("post_content")}, indent=2))
