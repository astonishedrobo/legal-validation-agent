"""
State Definitions for Legal Validation Agent

This module defines all state classes and output schemas used by the
legal case validation system.
"""

from typing import List, Optional, Literal, Union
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
    verdict: Literal["appellant", "respondent"] = Field(
        description="Who has the stronger case: appellant or respondent (must choose one)"
    )
    confidence: float = Field(
        ge=0.0, le=1.0,
        description="Confidence in the verdict (0.0 to 1.0)"
    )
    reasoning: str = Field(
        description="Full IRAC reasoning supporting the verdict"
    )
    appellant_arguments: List[str] = Field(
        default_factory=list,
        description="Arguments favoring the appellant's position"
    )
    respondent_arguments: List[str] = Field(
        default_factory=list,
        description="Arguments favoring the respondent's position"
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
    gaps_in_case: List[str] = Field(
        default_factory=list,
        description="Gaps or weaknesses identified in the case (evidence, procedural, etc.)"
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
    verdict: Literal["appellant", "respondent"] = Field(
        description="Who has the stronger case: appellant or respondent (must choose one)"
    )
    confidence: float = Field(
        ge=0.0, le=1.0,
        description="Confidence in the verdict (0.0 to 1.0)"
    )
    reasoning: str = Field(
        description="Full IRAC reasoning supporting the verdict"
    )
    appellant_arguments: List[str] = Field(
        default_factory=list,
        description="Arguments favoring the appellant's position"
    )
    respondent_arguments: List[str] = Field(
        default_factory=list,
        description="Arguments favoring the respondent's position"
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
    gaps_in_case: List[str] = Field(
        default_factory=list,
        description="Gaps or weaknesses identified in the case (evidence, procedural, etc.)"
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
            appellant_arguments=llm_output.appellant_arguments,
            respondent_arguments=llm_output.respondent_arguments,
            cited_sections=llm_output.cited_sections,
            cited_precedents=llm_output.cited_precedents,
            key_arguments=llm_output.key_arguments,
            gaps_in_case=llm_output.gaps_in_case,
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
    revised_verdict: Optional[Literal["appellant", "respondent"]] = Field(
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
    final_verdict: Literal["appellant", "respondent"] = Field(
        description="Who the council believes has the stronger case: appellant or respondent (must choose one)"
    )
    consensus_strength: float = Field(
        ge=0.0, le=1.0,
        description="Strength of consensus (1.0 = unanimous, 0.33 = 1/3 majority)"
    )
    majority_reasoning: str = Field(
        description="Synthesized reasoning from the majority"
    )
    appellant_case_summary: str = Field(
        default="",
        description="Summary of arguments supporting the appellant"
    )
    respondent_case_summary: str = Field(
        default="",
        description="Summary of arguments supporting the respondent"
    )
    identified_gaps: List[str] = Field(
        default_factory=list,
        description="Gaps and weaknesses identified in the case"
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
    appellant: int = Field(default=0, description="Number of votes favoring appellant")
    respondent: int = Field(default=0, description="Number of votes favoring respondent")


# =============================================================================
# CASE FILING GUIDANCE MODE - Enhanced Output Schemas
# =============================================================================

class SectionCitation(BaseModel):
    """
    A citation to a specific section of the Food Safety and Standards Act.
    """
    section_number: str = Field(
        description="Section number (e.g., 'Section 51', 'Section 59', 'Regulation 2.1.1')"
    )
    section_title: str = Field(
        default="",
        description="Title or brief description of the section"
    )
    relevance: Literal["primary", "secondary", "supporting"] = Field(
        description="How relevant this section is to the case"
    )
    applicability_reason: str = Field(
        description="Why this section applies to the facts of this case"
    )
    confidence: float = Field(
        ge=0.0, le=1.0,
        description="Confidence that this section applies (0.0 to 1.0)"
    )


class CaseGap(BaseModel):
    """
    An identified gap or deficiency in a case filing.
    """
    gap_type: Literal["evidence", "procedural", "documentation", "factual", "legal"] = Field(
        description="Type of gap identified"
    )
    description: str = Field(
        description="Description of what is missing or incomplete"
    )
    severity: Literal["critical", "major", "minor"] = Field(
        description="How serious this gap is for the case"
    )
    recommendation: str = Field(
        description="What action should be taken to address this gap"
    )
    legal_basis: str = Field(
        default="",
        description="Legal requirement or standard that mandates this"
    )


class CaseFilingGuidanceLLMOutput(BaseModel):
    """
    LLM-compatible output for case filing guidance mode.
    
    This schema is used for structured output from OpenAI.
    Does NOT include tool_traces (added manually after).
    """
    supervisor_id: str = Field(
        description="Unique identifier for this supervisor"
    )
    
    # Case Strength Assessment
    case_strength: Literal["strong", "moderate", "weak", "insufficient"] = Field(
        description="Overall strength of the case as filed"
    )
    strength_confidence: float = Field(
        ge=0.0, le=1.0,
        description="Confidence in the strength assessment"
    )
    strength_reasoning: str = Field(
        description="Reasoning behind the strength assessment"
    )
    
    # Applicable Sections
    applicable_sections: List[SectionCitation] = Field(
        default_factory=list,
        description="Sections of FSS Act that apply to this case"
    )
    
    # Case Gaps
    identified_gaps: List[CaseGap] = Field(
        default_factory=list,
        description="Gaps and deficiencies identified in the case filing"
    )
    
    # Evidence Assessment
    evidence_present: List[str] = Field(
        default_factory=list,
        description="Evidence that IS present in the case"
    )
    evidence_missing: List[str] = Field(
        default_factory=list,
        description="Evidence that SHOULD be present but is missing"
    )
    
    # Procedural Compliance
    procedures_followed: List[str] = Field(
        default_factory=list,
        description="Proper procedures that were followed"
    )
    procedural_violations: List[str] = Field(
        default_factory=list,
        description="Procedural requirements that were violated"
    )
    
    # Recommendations
    priority_actions: List[str] = Field(
        default_factory=list,
        description="Most urgent actions to strengthen the case (ordered by priority)"
    )
    additional_recommendations: List[str] = Field(
        default_factory=list,
        description="Other recommendations for case improvement"
    )
    
    # Vulnerabilities
    defense_vulnerabilities: List[str] = Field(
        default_factory=list,
        description="Points that defense counsel might exploit"
    )
    
    # Summary
    executive_summary: str = Field(
        description="Brief executive summary of the case filing analysis"
    )


class CaseFilingGuidance(BaseModel):
    """
    Full case filing guidance including tool traces.
    """
    supervisor_id: str = Field(
        description="Unique identifier for this supervisor"
    )
    
    # Case Strength Assessment
    case_strength: Literal["strong", "moderate", "weak", "insufficient"] = Field(
        description="Overall strength of the case as filed"
    )
    strength_confidence: float = Field(
        ge=0.0, le=1.0,
        description="Confidence in the strength assessment"
    )
    strength_reasoning: str = Field(
        description="Reasoning behind the strength assessment"
    )
    
    # Applicable Sections
    applicable_sections: List[SectionCitation] = Field(
        default_factory=list,
        description="Sections of FSS Act that apply to this case"
    )
    
    # Case Gaps
    identified_gaps: List[CaseGap] = Field(
        default_factory=list,
        description="Gaps and deficiencies identified in the case filing"
    )
    
    # Evidence Assessment
    evidence_present: List[str] = Field(
        default_factory=list,
        description="Evidence that IS present in the case"
    )
    evidence_missing: List[str] = Field(
        default_factory=list,
        description="Evidence that SHOULD be present but is missing"
    )
    
    # Procedural Compliance
    procedures_followed: List[str] = Field(
        default_factory=list,
        description="Proper procedures that were followed"
    )
    procedural_violations: List[str] = Field(
        default_factory=list,
        description="Procedural requirements that were violated"
    )
    
    # Recommendations
    priority_actions: List[str] = Field(
        default_factory=list,
        description="Most urgent actions to strengthen the case (ordered by priority)"
    )
    additional_recommendations: List[str] = Field(
        default_factory=list,
        description="Other recommendations for case improvement"
    )
    
    # Vulnerabilities
    defense_vulnerabilities: List[str] = Field(
        default_factory=list,
        description="Points that defense counsel might exploit"
    )
    
    # Summary
    executive_summary: str = Field(
        description="Brief executive summary of the case filing analysis"
    )
    
    # Tool traces (not sent to LLM)
    tool_traces: List[ToolTrace] = Field(
        default_factory=list,
        description="Record of all RAG searches performed"
    )
    
    @classmethod
    def from_llm_output(cls, llm_output: CaseFilingGuidanceLLMOutput, tool_traces: List[ToolTrace] = None) -> "CaseFilingGuidance":
        """Create CaseFilingGuidance from LLM output, adding tool traces."""
        return cls(
            supervisor_id=llm_output.supervisor_id,
            case_strength=llm_output.case_strength,
            strength_confidence=llm_output.strength_confidence,
            strength_reasoning=llm_output.strength_reasoning,
            applicable_sections=llm_output.applicable_sections,
            identified_gaps=llm_output.identified_gaps,
            evidence_present=llm_output.evidence_present,
            evidence_missing=llm_output.evidence_missing,
            procedures_followed=llm_output.procedures_followed,
            procedural_violations=llm_output.procedural_violations,
            priority_actions=llm_output.priority_actions,
            additional_recommendations=llm_output.additional_recommendations,
            defense_vulnerabilities=llm_output.defense_vulnerabilities,
            executive_summary=llm_output.executive_summary,
            tool_traces=tool_traces or []
        )


class CaseFilingFinalDecision(BaseModel):
    """
    Aggregated case filing guidance from the council of agents.
    """
    # Consensus Assessment
    consensus_strength_rating: Literal["strong", "moderate", "weak", "insufficient"] = Field(
        description="Aggregated case strength rating"
    )
    confidence: float = Field(
        ge=0.0, le=1.0,
        description="Confidence in the aggregated assessment"
    )
    
    # Aggregated Sections (union of all cited sections, ranked by frequency)
    all_applicable_sections: List[SectionCitation] = Field(
        default_factory=list,
        description="All sections cited by supervisors, ranked by consensus"
    )
    
    # Aggregated Gaps (union of all identified gaps, ranked by severity and frequency)
    all_identified_gaps: List[CaseGap] = Field(
        default_factory=list,
        description="All gaps identified, ranked by severity"
    )
    
    # Consensus Recommendations
    consensus_priority_actions: List[str] = Field(
        default_factory=list,
        description="Priority actions agreed upon by majority"
    )
    
    # Individual Analyses
    all_analyses: List[CaseFilingGuidance] = Field(
        default_factory=list,
        description="All individual supervisor analyses"
    )
    
    # Synthesis
    synthesized_summary: str = Field(
        description="Synthesized executive summary from all supervisors"
    )
    
    # Metadata
    debate_occurred: bool = Field(
        default=False,
        description="Whether debate occurred"
    )
    aggregation_method: str = Field(
        default="consensus",
        description="Method used for aggregation"
    )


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
    appellant: str = Field(
        description="Name and description of the appellant (the party bringing the case/appeal)"
    )
    respondent: str = Field(
        description="Name and description of the respondent (the party defending/responding)"
    )
    appellant_concerns: str = Field(
        description="What the appellant is complaining about or seeking"
    )
    respondent_position: str = Field(
        description="The respondent's position or defense"
    )
    case_overview: str = Field(
        description="Brief overview: parties, court, case type"
    )
    key_facts: str = Field(
        description="Key facts extracted from the case"
    )
    extracted_facts: str = Field(
        description="Combined overview and facts for agent analysis (includes appellant/respondent info)"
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
# TYPE ALIASES FOR DUAL-MODE SUPPORT
# =============================================================================

# Either LegalOpinion (decision prediction) or CaseFilingGuidance (case filing mode)
SupervisorOutput = Union[LegalOpinion, CaseFilingGuidance]

# Either FinalDecision (decision prediction) or CaseFilingFinalDecision (case filing mode)
FinalOutput = Union[FinalDecision, CaseFilingFinalDecision]


# =============================================================================
# STATE CLASSES (TypedDict for LangGraph states)
# =============================================================================

class LegalSupervisorState(TypedDict):
    """
    State for an individual legal supervisor.
    
    Each supervisor maintains its own message history and produces
    an independent legal opinion (LegalOpinion or CaseFilingGuidance).
    """
    supervisor_id: str
    case_facts: str
    legal_analyst_messages: Annotated[List[AnyMessage], operator.add]
    tool_call_iterations: int
    legal_opinion: Optional[SupervisorOutput]  # Can be LegalOpinion or CaseFilingGuidance


class LegalSupervisorOutput(BaseModel):
    """Output schema for legal supervisor subgraph."""
    legal_opinion: SupervisorOutput  # Can be LegalOpinion or CaseFilingGuidance


class MetaSupervisorState(TypedDict):
    """
    State for the meta-supervisor that coordinates the council.
    
    This state tracks all individual opinions and manages the
    aggregation/debate process.
    """
    case_facts: str
    num_supervisors: int
    individual_opinions: Annotated[List[SupervisorOutput], override_reducer]
    debate_transcript: Annotated[List[DebateMessage], override_reducer]
    debate_round: int
    final_decision: Optional[FinalOutput]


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
    
    # Results from council (supports both modes)
    individual_opinions: Annotated[List[SupervisorOutput], override_reducer]
    debate_transcript: Annotated[List[DebateMessage], override_reducer]
    final_decision: Optional[FinalOutput]
    
    # Final output
    final_report: str


class AgentInputState(MessagesState):
    """
    Input state for the agent.
    
    The user provides the case summary via messages.
    """
    pass
