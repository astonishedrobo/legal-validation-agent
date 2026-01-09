"""
Utility Functions for Legal Validation Agent

This module contains helper functions used across the agent.
"""

from src.tools import get_legal_tools, get_tools_map

from langchain_core.runnables import RunnableConfig
from langchain_core.messages import MessageLikeRepresentation, filter_messages, ToolMessage

from typing import List, Optional
import os


# =============================================================================
# TOOL UTILITIES
# =============================================================================

async def get_tools(filter_tools: Optional[List[str]] = None) -> list:
    """
    Get tools optionally filtered by name.
    
    Args:
        filter_tools: List of tool names to include. If None, return all.
        
    Returns:
        List of tool functions
    """
    all_tools = get_tools_map()
    
    if filter_tools is not None:
        return [all_tools[name] for name in filter_tools if name in all_tools]
    else:
        return list(all_tools.values())


async def invoke_tool(
    tool_call: dict,
    tools_map: dict,
    config: RunnableConfig,
    message_prefix: str = ""
) -> ToolMessage:
    """
    Invoke a tool from a tool call dict.
    
    Args:
        tool_call: Dict with 'name', 'args', and 'id' keys
        tools_map: Mapping of tool names to tool functions
        config: Runtime configuration
        message_prefix: Optional prefix for the response
        
    Returns:
        ToolMessage with the result
    """
    tool_fn = tools_map.get(tool_call["name"])
    
    if not tool_fn:
        return ToolMessage(
            tool_call_id=tool_call["id"],
            content=f"Error: Tool '{tool_call['name']}' not found"
        )
    
    try:
        response = await tool_fn.ainvoke(tool_call["args"])
        
        # Format response
        if isinstance(response, dict):
            content = format_search_results(response)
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


def format_search_results(response: dict) -> str:
    """
    Format search results for display.
    
    Args:
        response: Search response dict
        
    Returns:
        Formatted string
    """
    if "results" not in response:
        return str(response)
    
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
    
    return formatted


# =============================================================================
# API KEY UTILITIES
# =============================================================================

def get_api_key_for_model(model_name: str, config: RunnableConfig) -> Optional[str]:
    """
    Get API key for a specific model from environment or config.
    
    Supports:
    - OpenAI (openai:gpt-4, etc.)
    - Anthropic (anthropic:claude-3, etc.)
    - Google (google:gemini-pro, etc.)
    
    Args:
        model_name: Model identifier string
        config: Runtime configuration
        
    Returns:
        API key if found, None otherwise
    """
    if not model_name:
        return None
    
    model_name_lower = model_name.lower()
    
    # Check if we should get from config
    should_get_from_config = os.getenv("GET_API_KEYS_FROM_CONFIG", "false")
    
    if should_get_from_config.lower() == "true":
        api_keys = config.get("configurable", {}).get("apiKeys", {})
        if not api_keys:
            return None
        
        if model_name_lower.startswith("openai:"):
            return api_keys.get("OPENAI_API_KEY")
        elif model_name_lower.startswith("anthropic:"):
            return api_keys.get("ANTHROPIC_API_KEY")
        elif model_name_lower.startswith("google") or "gemini" in model_name_lower:
            return api_keys.get("GOOGLE_API_KEY")
        
        return None
    else:
        # Get from environment
        if model_name_lower.startswith("openai:") or "gpt" in model_name_lower:
            return os.getenv("OPENAI_API_KEY")
        elif model_name_lower.startswith("anthropic:") or "claude" in model_name_lower:
            return os.getenv("ANTHROPIC_API_KEY")
        elif model_name_lower.startswith("google") or "gemini" in model_name_lower:
            return os.getenv("GOOGLE_API_KEY")
        
        return None


# =============================================================================
# MESSAGE UTILITIES
# =============================================================================

def get_notes_from_tool_calls(messages: List[MessageLikeRepresentation]) -> List[str]:
    """
    Extract content from tool messages.
    
    Args:
        messages: List of messages
        
    Returns:
        List of tool message contents
    """
    return [
        tool_msg.content 
        for tool_msg in filter_messages(messages, include_types="tool")
    ]


def get_last_human_message(messages: list) -> Optional[str]:
    """
    Get the content of the last human message.
    
    Args:
        messages: List of messages
        
    Returns:
        Content of last human message or None
    """
    from langchain_core.messages import HumanMessage
    
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            return msg.content
    
    return None


def count_tool_calls(messages: list) -> int:
    """
    Count total tool calls in message history.
    
    Args:
        messages: List of messages
        
    Returns:
        Number of tool calls
    """
    count = 0
    for msg in messages:
        if hasattr(msg, "tool_calls"):
            count += len(msg.tool_calls)
    
    return count
