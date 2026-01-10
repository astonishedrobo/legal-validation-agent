"""
Meta Supervisor - Council Coordinator

This module implements the meta-supervisor that:
1. Spawns N identical legal supervisors in parallel
2. Collects their independent opinions
3. Coordinates the aggregation/debate process
"""

from src.states import (
    MetaSupervisorState,
    LegalOpinion,
    CaseFilingGuidance,
    DebateMessage,
    FinalDecision
)
from src.configs import LegalAnalysisConfig
from src.legal_supervisor import legal_supervisor_subgraph
from src.aggregator import (
    aggregate_opinions,
    run_debate_round,
    check_consensus,
    check_case_filing_consensus
)

from langchain_core.runnables import RunnableConfig
from langchain_core.runnables.config import set_config_context
from langgraph.types import Command
from langgraph.graph import StateGraph, END
from langchain_core.messages import HumanMessage

from typing import Literal, List
import asyncio


# =============================================================================
# SPAWN SUPERVISORS NODE
# =============================================================================

async def spawn_supervisors(
    state: MetaSupervisorState,
    config: RunnableConfig
) -> Command[Literal["collect_opinions"]]:
    """
    Spawn N identical legal supervisors to analyze the case in parallel.
    
    Each supervisor:
    - Receives the same case facts
    - Uses identical configuration (same model, temperature, tools)
    - Works independently without seeing other supervisors
    - Produces its own LegalOpinion
    
    Variation comes from LLM stochasticity, not different capabilities.
    """
    configurable = LegalAnalysisConfig.from_runnable_config(config)
    
    num_supervisors = state.get("num_supervisors", configurable.num_supervisors)
    case_facts = state.get("case_facts", "")
    
    # Create supervisor tasks with proper config context for LangSmith tracing
    async def run_supervisor(supervisor_id: str, case_facts: str, config: RunnableConfig):
        """Run a single supervisor with config context for proper tracing."""
        initial_state = {
            "supervisor_id": supervisor_id,
            "case_facts": case_facts,
            "legal_analyst_messages": [
                HumanMessage(content=f"Analyze this case. You are {supervisor_id}.")
            ],
            "tool_call_iterations": 0,
            "legal_opinion": None
        }
        # Use set_config_context to propagate tracing context in async gather
        with set_config_context(config):
            return await legal_supervisor_subgraph.ainvoke(initial_state, config=config)
    
    # Create supervisor coroutines
    supervisor_coros = [
        run_supervisor(f"supervisor_{i + 1}", case_facts, config)
        for i in range(num_supervisors)
    ]
    
    # Run all supervisors in parallel
    supervisor_results = await asyncio.gather(*supervisor_coros)
    
    # Extract opinions from results
    opinions: List[LegalOpinion] = []
    for result in supervisor_results:
        if result.get("legal_opinion"):
            opinions.append(result["legal_opinion"])
    
    return Command(
        goto="collect_opinions",
        update={
            "individual_opinions": {"type": "override", "value": opinions}
        }
    )


# =============================================================================
# COLLECT OPINIONS NODE
# =============================================================================

async def collect_opinions(
    state: MetaSupervisorState,
    config: RunnableConfig
) -> Command[Literal["check_consensus"]]:
    """
    Collect and validate opinions from all supervisors.
    
    This is a passthrough node that ensures opinions are properly collected
    before consensus checking.
    """
    opinions = state.get("individual_opinions", [])
    
    if not opinions:
        # No opinions collected - this shouldn't happen
        default_opinion = LegalOpinion(
            supervisor_id="error",
            verdict="unclear",
            confidence=0.0,
            reasoning="Error: No opinions were collected from supervisors.",
            cited_sections=[],
            cited_precedents=[],
            key_arguments=[],
            concerns=["System error - no supervisor output"],
            tool_traces=[]
        )
        opinions = [default_opinion]
    
    return Command(
        goto="check_consensus",
        update={
            "individual_opinions": {"type": "override", "value": opinions}
        }
    )


# =============================================================================
# CHECK CONSENSUS NODE
# =============================================================================

async def check_consensus_node(
    state: MetaSupervisorState,
    config: RunnableConfig
) -> Command[Literal["aggregate", "debate"]]:
    """
    Check if supervisors reached strong consensus.
    
    If strong consensus exists (all agree with high confidence),
    skip debate and go directly to aggregation.
    
    Otherwise, trigger debate if configured to do so.
    
    Handles both decision prediction mode (LegalOpinion) and
    case filing guidance mode (CaseFilingGuidance).
    """
    configurable = LegalAnalysisConfig.from_runnable_config(config)
    
    opinions = state.get("individual_opinions", [])
    
    if not opinions:
        return Command(goto="aggregate")
    
    # Detect mode based on opinion type
    first_opinion = opinions[0]
    is_case_filing_mode = isinstance(first_opinion, CaseFilingGuidance)
    
    # Check for consensus based on mode
    if is_case_filing_mode:
        # Case Filing Guidance Mode - skip debate, go straight to aggregation
        # (debate is less meaningful for case filing analysis)
        return Command(goto="aggregate")
    else:
        # Decision Prediction Mode
        has_strong_consensus = check_consensus(
            opinions,
            threshold=configurable.strong_consensus_threshold
        )
        
        # Decide next step based on strategy and consensus
        if has_strong_consensus:
            # Skip debate if strong consensus
            return Command(goto="aggregate")
        
        if configurable.aggregation_strategy == "debate" and configurable.debate_if_split:
            # No strong consensus and debate is configured - go to debate
            return Command(goto="debate")
        else:
            # Simple majority or weighted - skip debate
            return Command(goto="aggregate")


# =============================================================================
# DEBATE NODE
# =============================================================================

async def debate(
    state: MetaSupervisorState,
    config: RunnableConfig
) -> Command[Literal["aggregate", "debate"]]:
    """
    Run a debate round where supervisors critique each other's opinions.
    
    In each round:
    1. Each supervisor sees the opposing opinions
    2. They can critique and provide counter-evidence
    3. They may revise their verdict if persuaded
    
    Debate continues until max rounds or opinions stabilize.
    """
    configurable = LegalAnalysisConfig.from_runnable_config(config)
    
    opinions = state.get("individual_opinions", [])
    current_round = state.get("debate_round", 0)
    max_rounds = configurable.max_debate_rounds
    
    # Check if we've reached max rounds
    if current_round >= max_rounds:
        return Command(goto="aggregate")
    
    # Run debate round
    debate_messages, updated_opinions = await run_debate_round(
        opinions=opinions,
        round_number=current_round + 1,
        config=config
    )
    
    # Update state with debate results
    existing_transcript = state.get("debate_transcript", [])
    
    return Command(
        goto="aggregate",  # After one debate round, aggregate
        update={
            "individual_opinions": {"type": "override", "value": updated_opinions},
            "debate_transcript": {"type": "override", "value": existing_transcript + debate_messages},
            "debate_round": current_round + 1
        }
    )


# =============================================================================
# AGGREGATE NODE
# =============================================================================

async def aggregate(
    state: MetaSupervisorState,
    config: RunnableConfig
) -> dict:
    """
    Aggregate individual opinions into a final decision.
    
    Uses the configured aggregation strategy:
    - simple_majority: Count votes
    - weighted_confidence: Weight by confidence scores
    - debate: Synthesize after debate (if debate occurred)
    """
    configurable = LegalAnalysisConfig.from_runnable_config(config)
    
    opinions = state.get("individual_opinions", [])
    debate_transcript = state.get("debate_transcript", [])
    
    # Determine strategy
    strategy = configurable.aggregation_strategy
    debate_occurred = len(debate_transcript) > 0
    
    # Aggregate opinions
    final_decision = await aggregate_opinions(
        opinions=opinions,
        strategy=strategy,
        debate_transcript=debate_transcript,
        config=config
    )
    
    return {
        "final_decision": final_decision
    }


# =============================================================================
# BUILD META SUPERVISOR GRAPH
# =============================================================================

def build_meta_supervisor() -> StateGraph:
    """
    Build the meta-supervisor graph.
    
    Graph structure:
        spawn_supervisors -> collect_opinions -> check_consensus
                                                         |
                                            +------------+------------+
                                            |                         |
                                            v                         v
                                         debate  <----------------> aggregate
                                                                      |
                                                                      v
                                                                     END
    
    Returns:
        Compiled StateGraph for meta-supervisor
    """
    builder = StateGraph(
        MetaSupervisorState,
        config_schema=LegalAnalysisConfig
    )
    
    # Add nodes
    builder.add_node("spawn_supervisors", spawn_supervisors)
    builder.add_node("collect_opinions", collect_opinions)
    builder.add_node("check_consensus", check_consensus_node)
    builder.add_node("debate", debate)
    builder.add_node("aggregate", aggregate)
    
    # Set entry point
    builder.set_entry_point("spawn_supervisors")
    
    # Add edges
    builder.add_edge("aggregate", END)
    
    return builder.compile()


# Export compiled subgraph
meta_supervisor_subgraph = build_meta_supervisor()


