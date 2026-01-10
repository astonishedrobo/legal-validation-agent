"""
Legal Supervisor - Individual Legal Analyst Workflow

This module implements the individual legal supervisor that analyzes
a case using IRAC methodology and produces a LegalOpinion.
"""

from src.states import (
    LegalSupervisorState,
    LegalSupervisorOutput,
    LegalOpinion,
    LegalOpinionLLMOutput,
    CaseFilingGuidance,
    CaseFilingGuidanceLLMOutput,
    ToolTrace
)
from src.prompts import (
    LEGAL_ANALYST_PROMPT, 
    LEGAL_ANALYST_FULL_CONTEXT_PROMPT,
    CASE_FILING_GUIDANCE_PROMPT,
    CASE_FILING_GUIDANCE_FULL_CONTEXT_PROMPT
)
from src.configs import LegalAnalysisConfig
from src.tools import get_legal_tools, get_tools_map, invoke_tool, get_think_tool_only

from langchain_core.runnables import RunnableConfig
from langgraph.types import Command
from langgraph.graph import StateGraph, END
from langchain.chat_models import init_chat_model
from langchain_core.messages import SystemMessage, HumanMessage
from pathlib import Path

from typing import Literal, Optional
import asyncio
import os


# =============================================================================
# LEGAL TEXT LOADER (for full_context mode)
# =============================================================================

_legal_text_cache: dict[str, str] = {}

def load_legal_text(path: str) -> str:
    """
    Load legal text from file, with caching.
    
    Args:
        path: Path to legal text file (relative to project root or absolute)
        
    Returns:
        Contents of legal text file
    """
    if path in _legal_text_cache:
        return _legal_text_cache[path]
    
    # Try relative path first (from src directory)
    file_path = Path(__file__).parent.parent / path
    if not file_path.exists():
        # Try absolute path
        file_path = Path(path)
    
    if not file_path.exists():
        raise FileNotFoundError(f"Legal text file not found: {path}")
    
    text = file_path.read_text(encoding="utf-8")
    _legal_text_cache[path] = text
    return text


# Initialize configurable model
configurable_model = init_chat_model(
    configurable_fields=("model", "temperature", "max_tokens", "api_key"),
)


def get_api_key_for_model(model_name: Optional[str], config: RunnableConfig) -> Optional[str]:
    """Get API key for the specified model provider."""
    if not model_name:
        return None
    
    configurable = config.get("configurable", {})
    
    if "openai" in model_name.lower():
        return configurable.get("openai_api_key", os.environ.get("OPENAI_API_KEY"))
    elif "anthropic" in model_name.lower():
        return configurable.get("anthropic_api_key", os.environ.get("ANTHROPIC_API_KEY"))
    elif "google" in model_name.lower() or "gemini" in model_name.lower():
        return configurable.get("google_api_key", os.environ.get("GOOGLE_API_KEY"))
    
    return None


# =============================================================================
# LEGAL ANALYST NODE
# =============================================================================

async def legal_analyst(
    state: LegalSupervisorState, 
    config: RunnableConfig
) -> Command[Literal["legal_analyst_tools"]]:
    """
    The legal analyst node - performs reasoning and decides on tool calls.
    
    This node:
    1. Takes the case facts and message history
    2. Reasons about the case using IRAC methodology
    3. Decides whether to search for more legal information or conclude
    4. Returns tool calls or final opinion
    
    Supports two modes:
    - 'rag': Uses search_legal_database tool to find relevant law (default)
    - 'full_context': Full legal text is embedded in the prompt (no RAG)
    """
    configurable = LegalAnalysisConfig.from_runnable_config(config)
    
    # Determine context mode
    context_mode = configurable.legal_context_mode
    
    # Get appropriate tools based on mode
    if context_mode == "full_context":
        # In full_context mode, only provide think_tool (no RAG search needed)
        tools = get_think_tool_only()
    else:
        # In RAG mode, provide all legal tools including search
        tools = get_legal_tools()
    
    # Configure model
    analyst_model_config = {
        **configurable.legal_supervisor_llm,
        "api_key": get_api_key_for_model(
            configurable.legal_supervisor_llm.get("model"), 
            config
        ),
    }
    
    analyst_model = (
        configurable_model
        .bind_tools(tools)
        .with_config(analyst_model_config)
    )
    
    # Build messages based on context mode AND analysis mode
    case_facts = state.get("case_facts", "No case facts provided.")
    analysis_mode = configurable.analysis_mode
    
    if analysis_mode == "case_filing_guidance":
        # Case Filing Guidance Mode
        if context_mode == "full_context":
            legal_text = load_legal_text(configurable.legal_text_path)
            system_prompt = CASE_FILING_GUIDANCE_FULL_CONTEXT_PROMPT.format(
                case_facts=case_facts,
                legal_text=legal_text
            )
        else:
            system_prompt = CASE_FILING_GUIDANCE_PROMPT.format(
                case_facts=case_facts
            )
    else:
        # Decision Prediction Mode (default)
        if context_mode == "full_context":
            legal_text = load_legal_text(configurable.legal_text_path)
            system_prompt = LEGAL_ANALYST_FULL_CONTEXT_PROMPT.format(
                case_facts=case_facts,
                legal_text=legal_text
            )
        else:
            system_prompt = LEGAL_ANALYST_PROMPT.format(
                case_facts=case_facts
            )
    
    messages = [
        SystemMessage(content=system_prompt)
    ] + state.get("legal_analyst_messages", [])
    
    # Generate response (pass config for LangSmith tracing)
    response = await analyst_model.ainvoke(messages, config=config)
    
    return Command(
        goto="legal_analyst_tools",
        update={
            "legal_analyst_messages": [response],
            "tool_call_iterations": state.get("tool_call_iterations", 0) + 1
        }
    )


# =============================================================================
# LEGAL ANALYST TOOLS NODE
# =============================================================================

async def legal_analyst_tools(
    state: LegalSupervisorState, 
    config: RunnableConfig
) -> Command[Literal["legal_analyst", "extract_opinion"]]:
    """
    Process tool calls from the legal analyst.
    
    This node:
    1. Checks if there are tool calls to process
    2. Executes the tools (search_legal_database, think_tool)
    3. Returns results to the analyst for further reasoning
    4. Transitions to extract_opinion when done
    """
    configurable = LegalAnalysisConfig.from_runnable_config(config)
    
    # Get the last message
    messages = state.get("legal_analyst_messages", [])
    if not messages:
        return Command(goto="extract_opinion")
    
    last_message = messages[-1]
    tool_calls = getattr(last_message, "tool_calls", [])
    has_tools = len(tool_calls) > 0
    
    # Check iteration limit
    current_iterations = state.get("tool_call_iterations", 0)
    max_iterations = configurable.effective_max_iterations
    exceeds_limit = current_iterations >= max_iterations
    
    # If no tools or exceeded limit, extract opinion
    if not has_tools or exceeds_limit:
        return Command(goto="extract_opinion")
    
    # Execute tools - pass config for proper LangSmith tracing
    tools_map = get_tools_map()
    
    coros = [invoke_tool(tc, tools_map, config=config) for tc in tool_calls]
    tool_responses = await asyncio.gather(*coros)
    
    return Command(
        goto="legal_analyst",
        update={
            "legal_analyst_messages": list(tool_responses)
        }
    )


# =============================================================================
# EXTRACT OPINION NODE
# =============================================================================

async def extract_opinion(
    state: LegalSupervisorState, 
    config: RunnableConfig
) -> dict:
    """
    Extract the final legal opinion from the analyst's messages.
    
    This node:
    1. Takes the full conversation history
    2. Extracts a structured LegalOpinion or CaseFilingGuidance based on mode
    3. Records tool traces for transparency
    """
    configurable = LegalAnalysisConfig.from_runnable_config(config)
    analysis_mode = configurable.analysis_mode
    
    # Configure model for structured output
    analyst_model_config = {
        **configurable.legal_supervisor_llm,
        "api_key": get_api_key_for_model(
            configurable.legal_supervisor_llm.get("model"), 
            config
        ),
    }
    
    # Build extraction prompt based on mode
    messages = state.get("legal_analyst_messages", [])
    supervisor_id = state.get("supervisor_id", "supervisor_unknown")
    
    # Filter out any messages with orphaned tool calls (tool_calls without responses)
    # This can happen when we exit the loop early due to iteration limits
    filtered_messages = []
    tool_call_ids_seen = set()
    tool_response_ids_seen = set()
    
    # First pass: collect all tool_call_ids and tool_response_ids
    for msg in messages:
        if hasattr(msg, "tool_calls") and msg.tool_calls:
            for tc in msg.tool_calls:
                tool_call_ids_seen.add(tc.get("id"))
        if hasattr(msg, "tool_call_id") and msg.tool_call_id:
            tool_response_ids_seen.add(msg.tool_call_id)
    
    # Second pass: filter out messages with unanswered tool calls
    for msg in messages:
        if hasattr(msg, "tool_calls") and msg.tool_calls:
            # Check if all tool calls have responses
            all_answered = all(
                tc.get("id") in tool_response_ids_seen 
                for tc in msg.tool_calls
            )
            if all_answered:
                filtered_messages.append(msg)
            # else: skip this message with orphaned tool calls
        else:
            filtered_messages.append(msg)
    
    # Collect tool traces from message history (used by both modes)
    tool_traces = []
    for msg in messages:
        if hasattr(msg, "tool_calls"):
            for tc in msg.tool_calls:
                args = tc.get("args", {})
                tool_traces.append(ToolTrace(
                    tool=tc.get("name", "unknown"),
                    query=args.get("query", ""),
                    doc_type=args.get("doc_type", "all")
                ))
    
    if analysis_mode == "case_filing_guidance":
        # Case Filing Guidance Mode
        structured_model = (
            configurable_model
            .with_structured_output(CaseFilingGuidanceLLMOutput)
            .with_retry(stop_after_attempt=configurable.max_structured_output_retries)
            .with_config(analyst_model_config)
        )
        
        extraction_prompt = f"""Based on your complete analysis, provide your final case filing guidance.

Summarize your findings into the structured format with:
- supervisor_id: "{supervisor_id}"
- case_strength: "strong", "moderate", "weak", or "insufficient"
- strength_confidence: 0.0 to 1.0
- strength_reasoning: Why you gave this rating
- applicable_sections: List of relevant FSS Act sections with reasons
- identified_gaps: List of gaps (type, description, severity, recommendation)
- evidence_present: What evidence exists in the case
- evidence_missing: What evidence is needed but missing
- procedures_followed: Proper procedures that were followed
- procedural_violations: Procedures that were violated
- priority_actions: Most urgent recommendations (ordered by priority)
- additional_recommendations: Other suggestions
- defense_vulnerabilities: Points defense will exploit
- executive_summary: Brief 2-3 sentence summary

Be thorough and actionable. This guidance will help food safety officers strengthen their case filing."""
        
        full_messages = filtered_messages + [HumanMessage(content=extraction_prompt)]
        
        # Extract structured guidance - pass config for tracing
        llm_guidance = await structured_model.ainvoke(full_messages, config=config)
        
        # Convert LLM output to full CaseFilingGuidance with traces
        guidance = CaseFilingGuidance.from_llm_output(llm_guidance, tool_traces)
        guidance.supervisor_id = supervisor_id
        
        return {
            "legal_opinion": guidance  # Store in same field for compatibility
        }
    
    else:
        # Decision Prediction Mode (default)
        structured_model = (
            configurable_model
            .with_structured_output(LegalOpinionLLMOutput)
            .with_retry(stop_after_attempt=configurable.max_structured_output_retries)
            .with_config(analyst_model_config)
        )
        
        extraction_prompt = f"""Based on your complete analysis, provide your final legal opinion.

Summarize your findings into the structured format with:
- supervisor_id: "{supervisor_id}"
- verdict: "valid", "invalid", or "unclear"
- confidence: 0.0 to 1.0
- reasoning: Your IRAC analysis (be thorough)
- cited_sections: List all statutory provisions you relied on
- cited_precedents: List all case law you cited
- key_arguments: Your main arguments for the verdict
- concerns: Any weaknesses or uncertainties in your analysis

Important: Be honest about your confidence level. If the case is genuinely unclear,
say so. Don't force a verdict you're not confident about."""
        
        full_messages = filtered_messages + [HumanMessage(content=extraction_prompt)]
        
        # Extract structured opinion (LLM output format) - pass config for tracing
        llm_opinion = await structured_model.ainvoke(full_messages, config=config)
        
        # Convert LLM output to full LegalOpinion with traces
        opinion = LegalOpinion.from_llm_output(llm_opinion, tool_traces)
        opinion.supervisor_id = supervisor_id
        
        return {
            "legal_opinion": opinion
        }


# =============================================================================
# BUILD LEGAL SUPERVISOR SUBGRAPH
# =============================================================================

def build_legal_supervisor() -> StateGraph:
    """
    Build the legal supervisor subgraph.
    
    Graph structure:
        legal_analyst -> legal_analyst_tools -> legal_analyst (loop)
                                             -> extract_opinion -> END
    
    Returns:
        Compiled StateGraph for legal supervisor
    """
    builder = StateGraph(
        LegalSupervisorState, 
        output_schema=LegalSupervisorOutput,
        config_schema=LegalAnalysisConfig
    )
    
    # Add nodes
    builder.add_node("legal_analyst", legal_analyst)
    builder.add_node("legal_analyst_tools", legal_analyst_tools)
    builder.add_node("extract_opinion", extract_opinion)
    
    # Set entry point
    builder.set_entry_point("legal_analyst")
    
    # Add edges
    builder.add_edge("extract_opinion", END)
    
    return builder.compile()


# Export compiled subgraph
legal_supervisor_subgraph = build_legal_supervisor()

