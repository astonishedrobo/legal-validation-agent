"""
State Definitions for Legal Validation Agent

This module defines all state classes and output schemas used by the
legal case validation system.
"""

from typing import List, Optional, Literal
from typing_extensions import Annotated, TypedDict
import operator
from pydantic import BaseModel, Field, field_validator

from langchain_core.messages import AnyMessage
from langgraph.graph import MessagesState


# =============================================================================
# REDUCER FUNCTIONS
# =============================================================================

def override_reducer(current_value, new_value):
    """
    Reducer function that allows overriding values in state.
    
    If new_value is a dict with {"type": "override", "value": ...},
    the value is replaced entirely. Otherwise, values are appended.
    """
    if isinstance(new_value, dict) and new_value.get("type") == "override":
        return new_value.get("value", new_value)
    else:
        return operator.add(current_value, new_value)


# =============================================================================
# OUTPUT SCHEMAS (Pydantic models for structured outputs)
# =============================================================================

class ToolTrace(BaseModel):
    """Record of a tool call made during analysis."""
    tool: str = Field(description="Name of the tool called")
    query: str = Field(default="", description="Query or input to the tool")
    doc_type: str = Field(default="all", description="Document type filter if applicable")


class LegalOpinionLLMOutput(BaseModel):
    """
    LLM-compatible output schema for legal opinion.
    
    This schema is used for structured output from OpenAI.
    Does NOT include tool_traces (added manually after).
    """
    supervisor_id: str = Field(
        description="Unique identifier for this supervisor (e.g., 'supervisor_1')"
    )
    verdict: Literal["valid", "invalid", "unclear"] = Field(
        description="The supervisor's determination: valid, invalid, or unclear"
    )
    confidence: float = Field(
        ge=0.0, le=1.0,
        description="Confidence in the verdict (0.0 to 1.0)"
    )
    reasoning: str = Field(
        description="Full IRAC reasoning supporting the verdict"
    )
    cited_sections: List[str] = Field(
        default_factory=list,
        description="List of statutory sections cited (e.g., 'FSS Act Section 59')"
    )
    cited_precedents: List[str] = Field(
        default_factory=list,
        description="List of case precedents cited (e.g., 'Pyare Lal v. State (1963)')"
    )
    key_arguments: List[str] = Field(
        default_factory=list,
        description="Main arguments supporting the verdict"
    )
    concerns: List[str] = Field(
        default_factory=list,
        description="Weaknesses or uncertainties in the analysis"
    )


class LegalOpinion(BaseModel):
    """
    Individual supervisor's legal opinion on a case.
    
    This is the full model including tool_traces for internal use.
    """
    supervisor_id: str = Field(
        description="Unique identifier for this supervisor (e.g., 'supervisor_1')"
    )
    verdict: Literal["valid", "invalid", "unclear"] = Field(
        description="The supervisor's determination: valid, invalid, or unclear"
    )
    confidence: float = Field(
        ge=0.0, le=1.0,
        description="Confidence in the verdict (0.0 to 1.0)"
    )
    reasoning: str = Field(
        description="Full IRAC reasoning supporting the verdict"
    )
    cited_sections: List[str] = Field(
        default_factory=list,
        description="List of statutory sections cited (e.g., 'FSS Act Section 59')"
    )
    cited_precedents: List[str] = Field(
        default_factory=list,
        description="List of case precedents cited (e.g., 'Pyare Lal v. State (1963)')"
    )
    key_arguments: List[str] = Field(
        default_factory=list,
        description="Main arguments supporting the verdict"
    )
    concerns: List[str] = Field(
        default_factory=list,
        description="Weaknesses or uncertainties in the analysis"
    )
    tool_traces: List[ToolTrace] = Field(
        default_factory=list,
        description="Record of all RAG searches performed"
    )
    
    @classmethod
    def from_llm_output(cls, llm_output: LegalOpinionLLMOutput, tool_traces: List[ToolTrace] = None) -> "LegalOpinion":
        """Create a LegalOpinion from LLM output, adding tool traces."""
        return cls(
            supervisor_id=llm_output.supervisor_id,
            verdict=llm_output.verdict,
            confidence=llm_output.confidence,
            reasoning=llm_output.reasoning,
            cited_sections=llm_output.cited_sections,
            cited_precedents=llm_output.cited_precedents,
            key_arguments=llm_output.key_arguments,
            concerns=llm_output.concerns,
            tool_traces=tool_traces or []
        )


class DebateMessage(BaseModel):
    """
    A message exchanged during the debate round.
    """
    from_supervisor: str = Field(
        description="ID of the supervisor sending the message"
    )
    to_supervisor: str = Field(
        description="ID of the supervisor receiving the critique (or 'all')"
    )
    critique: str = Field(
        description="The critique or response content"
    )
    evidence_cited: List[str] = Field(
        default_factory=list,
        description="Any new evidence cited in this message"
    )
    revised_verdict: Optional[Literal["valid", "invalid", "unclear"]] = Field(
        default=None,
        description="If supervisor revised their verdict, the new verdict"
    )
    revised_confidence: Optional[float] = Field(
        default=None,
        description="If supervisor revised confidence, the new score"
    )
    
    @field_validator('revised_verdict', mode='before')
    @classmethod
    def handle_null_string(cls, v):
        """Convert string 'null' or 'None' to actual None."""
        if isinstance(v, str) and v.lower() in ('null', 'none', ''):
            return None
        return v
    
    @field_validator('revised_confidence', mode='before')
    @classmethod
    def handle_null_confidence(cls, v):
        """Convert string 'null' or 'None' to actual None."""
        if isinstance(v, str) and v.lower() in ('null', 'none', ''):
            return None
        return v


class FinalDecision(BaseModel):
    """
    The final aggregated decision from the council of agents.
    """
    final_verdict: Literal["valid", "invalid", "uncertain"] = Field(
        description="The final verdict: valid, invalid, or uncertain (no consensus)"
    )
    consensus_strength: float = Field(
        ge=0.0, le=1.0,
        description="Strength of consensus (1.0 = unanimous, 0.33 = 1/3 majority)"
    )
    majority_reasoning: str = Field(
        description="Synthesized reasoning from the majority"
    )
    dissenting_opinion: Optional[str] = Field(
        default=None,
        description="Summary of dissenting view if not unanimous"
    )
    all_opinions: List[LegalOpinion] = Field(
        default_factory=list,
        description="All individual opinions from supervisors"
    )
    debate_occurred: bool = Field(
        default=False,
        description="Whether a debate round was conducted"
    )
    debate_transcript: List[DebateMessage] = Field(
        default_factory=list,
        description="Full transcript of debate if it occurred"
    )
    aggregation_method: str = Field(
        default="simple_majority",
        description="Method used for aggregation"
    )


class VoteDistribution(BaseModel):
    """Vote counts for each verdict."""
    valid: int = Field(default=0, description="Number of valid votes")
    invalid: int = Field(default=0, description="Number of invalid votes")
    unclear: int = Field(default=0, description="Number of unclear votes")


class NoConsensusReport(BaseModel):
    """
    Detailed report when agents cannot reach consensus.
    """
    verdict: str = Field(
        default="UNCERTAIN - No Consensus Reached"
    )
    vote_distribution: VoteDistribution = Field(
        description="How each agent voted"
    )
    disputed_issues: List[str] = Field(
        description="Specific legal issues causing disagreement"
    )
    points_of_agreement: List[str] = Field(
        default_factory=list,
        description="What agents did agree on"
    )
    complexity_factors: List[str] = Field(
        description="What makes this case complex"
    )
    review_guidance: str = Field(
        description="Guidance for human reviewer on what to focus on"
    )
    all_opinions: List[LegalOpinion] = Field(
        default_factory=list,
        description="All individual opinions"
    )


# =============================================================================
# I/O SCHEMAS (for LLM structured outputs)
# =============================================================================

class ClarificationOutput(BaseModel):
    """Output from clarification step."""
    need_clarification: bool = Field(
        description="Whether user needs to be asked for clarification"
    )
    question: str = Field(
        default="",
        description="Question to ask user if clarification needed"
    )
    confirmation: str = Field(
        default="",
        description="Confirmation message if no clarification needed"
    )


class CaseFactsOutput(BaseModel):
    """Output from case facts extraction."""
    case_overview: str = Field(
        description="Brief overview: parties, court, case type"
    )
    key_facts: str = Field(
        description="Key facts extracted from the case"
    )
    extracted_facts: str = Field(
        description="Combined overview and facts for agent analysis"
    )


class LegalSearchInput(BaseModel):
    """Input schema for legal database search."""
    query: str = Field(
        description="Search query for legal database"
    )
    doc_type: Optional[Literal["provision", "precedent", "all"]] = Field(
        default="all",
        description="Type of documents to search"
    )


# =============================================================================
# STATE CLASSES (TypedDict for LangGraph states)
# =============================================================================

class LegalSupervisorState(TypedDict):
    """
    State for an individual legal supervisor.
    
    Each supervisor maintains its own message history and produces
    an independent legal opinion.
    """
    supervisor_id: str
    case_facts: str
    legal_analyst_messages: Annotated[List[AnyMessage], operator.add]
    tool_call_iterations: int
    legal_opinion: Optional[LegalOpinion]


class LegalSupervisorOutput(BaseModel):
    """Output schema for legal supervisor subgraph."""
    legal_opinion: LegalOpinion


class MetaSupervisorState(TypedDict):
    """
    State for the meta-supervisor that coordinates the council.
    
    This state tracks all individual opinions and manages the
    aggregation/debate process.
    """
    case_facts: str
    num_supervisors: int
    individual_opinions: Annotated[List[LegalOpinion], override_reducer]
    debate_transcript: Annotated[List[DebateMessage], override_reducer]
    debate_round: int
    final_decision: Optional[FinalDecision]


class AgentState(MessagesState):
    """
    Top-level agent state.
    
    This is the main state passed through the entire agent graph.
    It inherits from MessagesState which provides the 'messages' field.
    """
    # Raw case input
    raw_case_summary: str
    
    # Extracted facts (no court reasoning/decision)
    case_facts: str
    
    # Configuration
    num_supervisors: int
    aggregation_strategy: str
    
    # Results from council
    individual_opinions: Annotated[List[LegalOpinion], override_reducer]
    debate_transcript: Annotated[List[DebateMessage], override_reducer]
    final_decision: Optional[FinalDecision]
    
    # Final output
    final_report: str


class AgentInputState(MessagesState):
    """
    Input state for the agent.
    
    The user provides the case summary via messages.
    """
    pass
