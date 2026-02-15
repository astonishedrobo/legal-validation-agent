"""
Legal Validation Agent - Main Orchestrator

This module implements the top-level agent that orchestrates the
entire legal case validation workflow.

Graph Structure:
    clarify_with_user -> extract_case_facts -> meta_supervisor -> generate_report -> END
"""

from src.states import (
    AgentState,
    AgentInputState,
    ClarificationOutput,
    CaseFactsOutput,
    FinalDecision,
    CaseFilingFinalDecision,
    CaseFilingGuidance,
    LegalOpinion
)
from src.prompts import (
    CLARIFICATION_PROMPT,
    CASE_EXTRACTION_PROMPT,
    FINAL_REPORT_PROMPT,
    CASE_FILING_REPORT_PROMPT
)
from src.configs import LegalAnalysisConfig
from src.meta_supervisor import meta_supervisor_subgraph
from src.rag_legal import initialize_rag

from langchain_core.runnables import RunnableConfig
from langgraph.types import Command
from langgraph.graph import StateGraph, END
from langchain.chat_models import init_chat_model
from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
    AIMessage,
    get_buffer_string
)

from typing import Literal, Optional
import os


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
# CLARIFY WITH USER NODE
# =============================================================================

async def clarify_with_user(
    state: AgentState,
    config: RunnableConfig
) -> Command[Literal["extract_case_facts", "__end__"]]:
    """
    First step: Optionally clarify with user before analysis.
    
    If clarification is disabled in config, skip to extraction.
    Otherwise, check if we have enough information to proceed.
    """
    configurable = LegalAnalysisConfig.from_runnable_config(config)
    
    # Skip clarification if disabled
    if not configurable.allow_clarification:
        # Get the last user message as raw case summary
        messages = state.get("messages", [])
        raw_summary = ""
        for msg in reversed(messages):
            if isinstance(msg, HumanMessage):
                raw_summary = msg.content
                break
        
        return Command(
            goto="extract_case_facts",
            update={
                "raw_case_summary": raw_summary,
                "num_supervisors": configurable.num_supervisors,
                "aggregation_strategy": configurable.aggregation_strategy
            }
        )
    
    # Configure model for clarification
    conv_model_config = {
        **configurable.conversation_llm,
        "api_key": get_api_key_for_model(
            configurable.conversation_llm.get("model"),
            config
        ),
    }
    
    clarification_model = (
        configurable_model
        .with_structured_output(ClarificationOutput)
        .with_retry(stop_after_attempt=configurable.max_structured_output_retries)
        .with_config(conv_model_config)
    )
    
    # Build clarification prompt
    messages = state.get("messages", [])
    message_text = get_buffer_string(messages)
    
    prompt = CLARIFICATION_PROMPT.format(user_message=message_text)
    
    response = await clarification_model.ainvoke([HumanMessage(content=prompt)], config=config)
    
    if response.need_clarification:
        # Need more info - return to user
        return Command(
            goto=END,
            update={
                "messages": [AIMessage(content=response.question)]
            }
        )
    else:
        # Have enough info - proceed
        # Get the last user message as raw case summary
        raw_summary = ""
        for msg in reversed(messages):
            if isinstance(msg, HumanMessage):
                raw_summary = msg.content
                break
        
        return Command(
            goto="extract_case_facts",
            update={
                "messages": [AIMessage(content=response.confirmation)],
                "raw_case_summary": raw_summary,
                "num_supervisors": configurable.num_supervisors,
                "aggregation_strategy": configurable.aggregation_strategy
            }
        )


# =============================================================================
# EXTRACT CASE FACTS NODE
# =============================================================================

async def extract_case_facts(
    state: AgentState,
    config: RunnableConfig
) -> Command[Literal["meta_supervisor"]]:
    """
    Extract only Overview and Key Facts from the case summary.
    
    This step removes court reasoning and decision to prevent bias.
    """
    configurable = LegalAnalysisConfig.from_runnable_config(config)
    
    raw_summary = state.get("raw_case_summary", "")
    
    if not raw_summary:
        # If no summary, use empty string
        return Command(
            goto="meta_supervisor",
            update={
                "case_facts": "No case summary provided."
            }
        )
    
    # Configure extraction model
    extraction_model_config = {
        **configurable.conversation_llm,
        "api_key": get_api_key_for_model(
            configurable.conversation_llm.get("model"),
            config
        ),
    }
    
    extraction_model = (
        configurable_model
        .with_structured_output(CaseFactsOutput)
        .with_retry(stop_after_attempt=configurable.max_structured_output_retries)
        .with_config(extraction_model_config)
    )
    
    # Build extraction prompt
    prompt = CASE_EXTRACTION_PROMPT.format(raw_case_summary=raw_summary)
    
    response = await extraction_model.ainvoke([HumanMessage(content=prompt)], config=config)
    
    # Initialize RAG system
    initialize_rag(configurable.legal_rag_config)
    
    return Command(
        goto="meta_supervisor",
        update={
            "case_facts": response.extracted_facts
        }
    )


# =============================================================================
# META SUPERVISOR NODE
# =============================================================================

async def run_meta_supervisor(
    state: AgentState,
    config: RunnableConfig
) -> Command[Literal["generate_report"]]:
    """
    Run the meta-supervisor to coordinate the council of agents.
    
    This node:
    1. Spawns N identical supervisors
    2. Collects their opinions
    3. Runs debate if needed
    4. Aggregates into final decision
    """
    configurable = LegalAnalysisConfig.from_runnable_config(config)
    
    # Build initial state for meta-supervisor
    meta_state = {
        "case_facts": state.get("case_facts", ""),
        "num_supervisors": state.get("num_supervisors", configurable.num_supervisors),
        "individual_opinions": [],
        "debate_transcript": [],
        "debate_round": 0,
        "final_decision": None
    }
    
    # Run meta-supervisor subgraph
    result = await meta_supervisor_subgraph.ainvoke(meta_state, config=config)
    
    return Command(
        goto="generate_report",
        update={
            "individual_opinions": {"type": "override", "value": result.get("individual_opinions", [])},
            "debate_transcript": {"type": "override", "value": result.get("debate_transcript", [])},
            "final_decision": result.get("final_decision")
        }
    )


# =============================================================================
# GENERATE REPORT NODE
# =============================================================================

async def generate_report(
    state: AgentState,
    config: RunnableConfig
) -> dict:
    """
    Generate the final human-readable report.
    
    Handles both:
    - Decision Prediction Mode (FinalDecision)
    - Case Filing Guidance Mode (CaseFilingFinalDecision)
    """
    configurable = LegalAnalysisConfig.from_runnable_config(config)
    
    final_decision = state.get("final_decision")
    opinions = state.get("individual_opinions", [])
    case_facts = state.get("case_facts", "")
    
    # Detect mode based on final_decision type
    is_case_filing_mode = isinstance(final_decision, CaseFilingFinalDecision)
    
    # Configure report model
    report_model_config = {
        **configurable.report_llm,
        "api_key": get_api_key_for_model(
            configurable.report_llm.get("model"),
            config
        ),
    }
    
    report_model = configurable_model.with_config(report_model_config)
    
    if is_case_filing_mode:
        # Case Filing Guidance Mode
        if final_decision:
            # Format sections
            sections_text = ""
            for section in final_decision.all_applicable_sections[:10]:
                sections_text += f"- {section.section_number} ({section.relevance}): {section.applicability_reason[:100]}...\n"
            
            # Format gaps
            gaps_text = ""
            for gap in final_decision.all_identified_gaps:
                gaps_text += f"- [{gap.severity.upper()}] {gap.gap_type}: {gap.description}\n  Recommendation: {gap.recommendation}\n"
            
            # Format priority actions
            actions_text = "\n".join([f"{i+1}. {a}" for i, a in enumerate(final_decision.consensus_priority_actions[:10])])
            
            aggregated_analysis = f"""
Case Strength: {final_decision.consensus_strength_rating.upper()}
Confidence: {final_decision.confidence:.1%}

Summary: {final_decision.synthesized_summary}

APPLICABLE SECTIONS:
{sections_text or "None identified"}

IDENTIFIED GAPS:
{gaps_text or "None identified"}

PRIORITY ACTIONS:
{actions_text or "None"}
"""
        else:
            aggregated_analysis = "No analysis completed."
        
        # Format individual analyses
        analyses_summary = ""
        for analysis in opinions:
            if isinstance(analysis, CaseFilingGuidance):
                analyses_summary += f"""
### {analysis.supervisor_id}
- Case Strength: {analysis.case_strength} (conf: {analysis.strength_confidence:.1%})
- Sections cited: {len(analysis.applicable_sections)}
- Gaps found: {len(analysis.identified_gaps)}
- Priority actions: {len(analysis.priority_actions)}
- Tool calls: {len(analysis.tool_traces)}
"""
        
        prompt = CASE_FILING_REPORT_PROMPT.format(
            case_facts=case_facts,
            aggregated_analysis=aggregated_analysis,
            analyses_summary=analyses_summary or "No individual analyses available."
        )
    else:
        # Decision Prediction Mode (default)
        if final_decision:
            # Format the verdict for display
            verdict_display = final_decision.final_verdict.upper()
            if verdict_display == "APPELLANT":
                verdict_display = "IN FAVOR OF APPELLANT"
            else:
                verdict_display = "IN FAVOR OF RESPONDENT"
            
            decision_text = f"""
Verdict: {verdict_display}
Consensus Strength: {final_decision.consensus_strength:.1%}
Debate Occurred: {final_decision.debate_occurred}
Aggregation Method: {final_decision.aggregation_method}

Arguments for Appellant:
{final_decision.appellant_case_summary or "None identified"}

Arguments for Respondent:
{final_decision.respondent_case_summary or "None identified"}

Identified Gaps:
{chr(10).join(['- ' + gap for gap in final_decision.identified_gaps]) if final_decision.identified_gaps else "None identified"}

Majority Reasoning:
{final_decision.majority_reasoning}

Dissenting Opinion:
{final_decision.dissenting_opinion or "None - unanimous decision"}
"""
        else:
            decision_text = "No final decision reached."
        
        # Format opinions summary
        opinions_summary = ""
        for op in opinions:
            if isinstance(op, LegalOpinion):
                verdict_label = "Favors " + op.verdict.upper()
                opinions_summary += f"""
### {op.supervisor_id}
- Verdict: {verdict_label}
- Confidence: {op.confidence:.2f}
- Appellant Arguments: {', '.join(op.appellant_arguments[:3]) if op.appellant_arguments else 'None'}
- Respondent Arguments: {', '.join(op.respondent_arguments[:3]) if op.respondent_arguments else 'None'}
- Key Arguments: {', '.join(op.key_arguments[:5])}
- Cited Sections: {', '.join(op.cited_sections[:5])}
- Cited Precedents: {', '.join(op.cited_precedents[:5])}
- Gaps Identified: {', '.join(op.gaps_in_case[:3]) if op.gaps_in_case else 'None'}
- Tool Calls: {len(op.tool_traces)}
"""
        
        prompt = FINAL_REPORT_PROMPT.format(
            case_facts=case_facts,
            final_decision=decision_text,
            opinions_summary=opinions_summary or "No opinions available."
        )
    
    response = await report_model.ainvoke([HumanMessage(content=prompt)], config=config)
    
    return {
        "final_report": response.content,
        "messages": [AIMessage(content=response.content)]
    }


# =============================================================================
# BUILD AGENT GRAPH
# =============================================================================

def build_agent() -> StateGraph:
    """
    Build the main agent graph.
    
    Graph Structure:
        clarify_with_user -> extract_case_facts -> meta_supervisor -> generate_report -> END
                         |
                         v (if needs clarification)
                        END
    
    Returns:
        Compiled StateGraph
    """
    builder = StateGraph(
        AgentState,
        input=AgentInputState,
        config_schema=LegalAnalysisConfig
    )
    
    # Add nodes
    builder.add_node("clarify_with_user", clarify_with_user)
    builder.add_node("extract_case_facts", extract_case_facts)
    builder.add_node("meta_supervisor", run_meta_supervisor)
    builder.add_node("generate_report", generate_report)
    
    # Set entry point
    builder.set_entry_point("clarify_with_user")
    
    # Add edges (Command returns handle routing)
    builder.add_edge("generate_report", END)
    
    return builder.compile()


# Export compiled agent graph
agent_graph = build_agent()


# =============================================================================
# CONVENIENCE FUNCTIONS
# =============================================================================

async def analyze_case(
    case_summary: str,
    config: Optional[dict] = None
) -> str:
    """
    Convenience function to analyze a case.
    
    Args:
        case_summary: The full case summary text
        config: Optional configuration overrides
        
    Returns:
        The final analysis report
        
    Example:
        report = await analyze_case(
            case_summary="Overview: This case involves...",
            config={"num_supervisors": 3, "aggregation_strategy": "debate"}
        )
    """
    # Build runnable config
    runnable_config = {
        "configurable": config or {}
    }
    
    # Run agent
    result = await agent_graph.ainvoke(
        {"messages": [HumanMessage(content=case_summary)]},
        config=runnable_config
    )
    
    return result.get("final_report", "No report generated.")
