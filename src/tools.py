"""
Legal Analysis Tools

This module defines tools available to legal supervisors:
1. search_legal_database - Unified search for provisions and precedents
2. think_tool - Strategic reflection for legal reasoning
"""

from src.rag_legal import LegalRAG, get_rag_instance, initialize_rag
from src.states import LegalSearchInput

from langchain_core.tools import tool
from pydantic import BaseModel, Field
from typing import Optional, Literal, List


# =============================================================================
# TOOL INPUT SCHEMAS
# =============================================================================

class SearchLegalDatabaseInput(BaseModel):
    """Input schema for legal database search."""
    query: str = Field(
        description="Legal question, topic, or facts to search for"
    )
    doc_type: Optional[Literal["provision", "precedent", "all"]] = Field(
        default="all",
        description="Filter: 'provision' (laws/statutes), 'precedent' (case law), or 'all'"
    )


class ThinkToolInput(BaseModel):
    """Input schema for think tool."""
    reflection: str = Field(
        description="Your reflection on current findings and next steps"
    )


# =============================================================================
# TOOLS
# =============================================================================

@tool("search_legal_database", args_schema=SearchLegalDatabaseInput)
async def search_legal_database(
    query: str,
    doc_type: Optional[str] = "all"
) -> dict:
    """
    Search the unified legal database for statutes and case law.
    
    Use this tool to find:
    - Statutory provisions and sections (FSS Act, IPC, CrPC, etc.)
    - Legal definitions and penalty clauses
    - Case law precedents and judicial interpretations
    - Relevant holdings from similar cases
    
    Search Strategy:
    1. Start broad: "food adulteration penalties"
    2. Then specific: "FSS Act Section 59 elements"
    3. Then precedents: "Section 59 judicial interpretation"
    4. Cross-reference: "FSS Act and IPC overlap cases"
    
    Args:
        query: Natural language search query describing what you're looking for
        doc_type: 
            - "provision": Only search statutory provisions/sections
            - "precedent": Only search case law/precedents
            - "all": Search both (default)
    
    Returns:
        Dictionary containing:
            - query: The search query used
            - num_results: Number of results found
            - results: List of matching documents with:
                - doc_type: "provision" or "precedent"
                - content: Relevant text excerpt
                - metadata: Document details (act name, section, citation, etc.)
                - score: Relevance score (0-1)
    
    Examples:
        # Find penalty provisions
        search_legal_database(
            query="penalty for selling adulterated food",
            doc_type="provision"
        )
        
        # Find relevant precedents
        search_legal_database(
            query="inference of dishonest intent food adulteration",
            doc_type="precedent"
        )
        
        # Find everything relevant
        search_legal_database(
            query="FSS Act Section 59 interpretation and application",
            doc_type="all"
        )
    """
    rag = get_rag_instance()
    
    if rag is None:
        return {
            "error": "RAG system not initialized",
            "query": query,
            "num_results": 0,
            "results": []
        }
    
    try:
        results = await rag.search(
            query=query,
            doc_type=doc_type,
            k=5  # Default to 5 results
        )
        
        # Convert SearchResult objects to dicts
        results_list = []
        for r in results:
            results_list.append({
                "doc_type": r.doc_type,
                "content": r.content,
                "metadata": r.metadata,
                "score": r.score
            })
        
        return {
            "query": query,
            "doc_type_filter": doc_type,
            "num_results": len(results_list),
            "results": results_list
        }
        
    except Exception as e:
        return {
            "error": str(e),
            "query": query,
            "num_results": 0,
            "results": []
        }


@tool("think_tool", args_schema=ThinkToolInput)
async def think_tool(reflection: str) -> str:
    """
    Strategic reflection tool for legal analysis.
    
    Use this tool AFTER EACH SEARCH to analyze findings and plan next steps.
    This creates deliberate pauses for quality legal reasoning.
    
    When to Use:
    - After receiving search results: What did I find?
    - Before deciding next steps: Do I have enough to conclude?
    - When assessing gaps: What legal questions remain unanswered?
    - Before concluding: Can I provide a confident verdict?
    
    Your Reflection Should Address:
    1. Analysis of findings - What provisions/precedents did I find?
    2. Application to facts - How do they apply to this case?
    3. Gap assessment - What legal questions remain?
    4. Counterarguments - What would opposing counsel argue?
    5. Strategic decision - Search more or conclude?
    
    Args:
        reflection: Your detailed reflection on:
            - What you found in your search
            - How it applies to the case facts
            - What's still missing
            - Whether to continue searching or conclude
    
    Returns:
        Confirmation that reflection was recorded
    
    Examples:
        think_tool(
            reflection="Found FSS Act Section 59 which prescribes penalties "
            "for unsafe food. The section requires proof that food was "
            "'unsafe' as defined in Section 3. Need to search for the "
            "definition and check if facts meet this standard."
        )
        
        think_tool(
            reflection="Found two conflicting precedents: Pyare Lal (1963) "
            "allows inference of intent, but Mohd. George (1965) requires "
            "positive proof. Pyare Lal is factually more similar to our case. "
            "I have enough to conclude - the case appears VALID."
        )
    """
    return f"Reflection recorded:\n{reflection}"


# =============================================================================
# TOOL MANAGEMENT
# =============================================================================

def get_legal_tools() -> list:
    """
    Get all tools available to legal supervisors (RAG mode).
    
    Includes:
    - search_legal_database: Search for provisions and precedents
    - think_tool: Strategic reflection
    
    Returns:
        List of tool functions
    """
    return [
        search_legal_database,
        think_tool
    ]


def get_think_tool_only() -> list:
    """
    Get only the think tool (for full_context mode).
    
    In full_context mode, the full legal text is embedded in the prompt,
    so RAG search is not needed. Only the think_tool is provided for
    the agent to organize its reasoning.
    
    Returns:
        List containing only think_tool
    """
    return [
        think_tool
    ]


def get_tools_map() -> dict:
    """
    Get a mapping of tool names to tool functions.
    
    Returns:
        Dict mapping tool name -> tool function
    """
    tools = get_legal_tools()
    return {tool.name: tool for tool in tools}


# =============================================================================
# TOOL INVOCATION HELPER
# =============================================================================

async def invoke_tool(
    tool_call: dict, 
    tools_map: dict, 
    message_prefix: str = "",
    config: Optional[dict] = None
) -> dict:
    """
    Invoke a tool from a tool call dict.
    
    Args:
        tool_call: Dict with 'name', 'args', and 'id' keys
        tools_map: Mapping of tool names to tool functions
        message_prefix: Optional prefix for the response
        config: Optional RunnableConfig for LangSmith tracing
        
    Returns:
        ToolMessage dict with the result
    """
    from langchain_core.messages import ToolMessage
    from langchain_core.runnables.config import set_config_context
    
    tool_fn = tools_map.get(tool_call["name"])
    if not tool_fn:
        return ToolMessage(
            tool_call_id=tool_call["id"],
            content=f"Error: Tool '{tool_call['name']}' not found"
        )
    
    try:
        # Use set_config_context for proper LangSmith tracing in async contexts
        if config is not None:
            with set_config_context(config):
                response = await tool_fn.ainvoke(tool_call["args"], config=config)
        else:
            response = await tool_fn.ainvoke(tool_call["args"])
        
        # Format response based on type
        if isinstance(response, dict):
            # Format search results nicely
            if "results" in response:
                formatted = f"Search Query: {response.get('query', 'N/A')}\n"
                formatted += f"Results Found: {response.get('num_results', 0)}\n\n"
                
                for i, result in enumerate(response.get("results", []), 1):
                    formatted += f"--- Result {i} ---\n"
                    formatted += f"Type: {result.get('doc_type', 'unknown')}\n"
                    
                    metadata = result.get("metadata", {})
                    if result.get("doc_type") == "provision":
                        formatted += f"Source: {metadata.get('act_name', 'N/A')} Section {metadata.get('section', 'N/A')}\n"
                    else:
                        formatted += f"Citation: {metadata.get('citation', 'N/A')}\n"
                        formatted += f"Court: {metadata.get('court', 'N/A')}\n"
                    
                    formatted += f"Score: {result.get('score', 0):.2f}\n"
                    formatted += f"Content:\n{result.get('content', 'N/A')}\n\n"
                
                content = formatted
            else:
                content = str(response)
        else:
            content = str(response)
        
        return ToolMessage(
            tool_call_id=tool_call["id"],
            content=f"{message_prefix}{content}"
        )
        
    except Exception as e:
        return ToolMessage(
            tool_call_id=tool_call["id"],
            content=f"Error invoking tool: {str(e)}"
        )
