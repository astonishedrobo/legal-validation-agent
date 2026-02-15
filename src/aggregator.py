"""
Aggregator - Voting and Debate Logic

This module implements the aggregation strategies for combining
individual legal opinions into a final decision.
"""

from src.states import (
    LegalOpinion,
    DebateMessage,
    FinalDecision,
    CaseFilingGuidance,
    CaseFilingFinalDecision,
    SectionCitation,
    CaseGap,
    SupervisorOutput,
    FinalOutput
)
from src.prompts import (
    AGGREGATION_PROMPT, 
    DEBATE_PROMPT,
    CASE_FILING_AGGREGATION_PROMPT
)
from src.configs import LegalAnalysisConfig

from langchain_core.runnables import RunnableConfig
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage

from typing import List, Tuple, Literal, Optional
from collections import Counter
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
# CONSENSUS CHECKING
# =============================================================================

def check_consensus(
    opinions: List[LegalOpinion],
    threshold: float = 0.8
) -> bool:
    """
    Check if opinions have strong consensus.
    
    Strong consensus means:
    1. All supervisors agree on the verdict
    2. Average confidence is above threshold
    
    Args:
        opinions: List of LegalOpinion objects
        threshold: Minimum average confidence for strong consensus
        
    Returns:
        True if strong consensus exists
    """
    if not opinions:
        return False
    
    # Check if all verdicts agree
    verdicts = [op.verdict for op in opinions]
    all_agree = len(set(verdicts)) == 1
    
    if not all_agree:
        return False
    
    # Check if average confidence is above threshold
    avg_confidence = sum(op.confidence for op in opinions) / len(opinions)
    
    return avg_confidence >= threshold


def get_vote_distribution(opinions: List[LegalOpinion]) -> dict:
    """
    Count votes for each verdict.
    
    Returns:
        Dict like {"appellant": 2, "respondent": 1}
    """
    verdicts = [op.verdict for op in opinions]
    counts = Counter(verdicts)
    
    return {
        "appellant": counts.get("appellant", 0),
        "respondent": counts.get("respondent", 0)
    }


def get_majority_verdict(opinions: List[LegalOpinion]) -> Tuple[str, float]:
    """
    Get the majority verdict and consensus strength.
    
    Args:
        opinions: List of opinions
        
    Returns:
        Tuple of (verdict, consensus_strength)
        In case of tie, defaults to "respondent" (more conservative)
        
    Verdict options: "appellant", "respondent"
    """
    if not opinions:
        return ("respondent", 0.0)  # Default to respondent if no opinions
    
    vote_dist = get_vote_distribution(opinions)
    total_votes = len(opinions)
    
    # Find verdict with most votes
    max_votes = max(vote_dist.values())
    winning_verdicts = [v for v, c in vote_dist.items() if c == max_votes]
    
    # Check for tie - default to respondent (more conservative)
    if len(winning_verdicts) > 1:
        return ("respondent", max_votes / total_votes)
    
    winner = winning_verdicts[0]
    consensus_strength = max_votes / total_votes
    
    return (winner, consensus_strength)


# =============================================================================
# DEBATE ROUND
# =============================================================================

async def run_debate_round(
    opinions: List[LegalOpinion],
    round_number: int,
    config: RunnableConfig
) -> Tuple[List[DebateMessage], List[LegalOpinion]]:
    """
    Run a single debate round.
    
    Each supervisor:
    1. Sees the opinions of those who disagreed
    2. Can critique and provide counter-evidence
    3. May revise their verdict if persuaded
    
    Args:
        opinions: Current opinions from all supervisors
        round_number: Which debate round this is
        config: Runtime configuration
        
    Returns:
        Tuple of (debate_messages, updated_opinions)
    """
    configurable = LegalAnalysisConfig.from_runnable_config(config)
    
    # Configure debate model
    debate_model_config = {
        **configurable.aggregator_llm,
        "api_key": get_api_key_for_model(
            configurable.aggregator_llm.get("model"),
            config
        ),
    }
    
    debate_model = (
        configurable_model
        .with_structured_output(DebateMessage)
        .with_retry(stop_after_attempt=configurable.max_structured_output_retries)
        .with_config(debate_model_config)
    )
    
    debate_messages: List[DebateMessage] = []
    updated_opinions: List[LegalOpinion] = []
    
    for opinion in opinions:
        # Get opposing opinions
        opposing = [op for op in opinions if op.verdict != opinion.verdict]
        
        if not opposing:
            # Everyone agrees - no debate needed for this supervisor
            updated_opinions.append(opinion)
            continue
        
        # Format opposing opinions
        opposing_text = "\n\n".join([
            f"**{op.supervisor_id}** (verdict: {op.verdict}, confidence: {op.confidence}):\n"
            f"Reasoning: {op.reasoning[:500]}...\n"
            f"Key Arguments: {', '.join(op.key_arguments)}"
            for op in opposing
        ])
        
        # Build debate prompt
        debate_prompt = DEBATE_PROMPT.format(
            supervisor_id=opinion.supervisor_id,
            my_verdict=opinion.verdict,
            my_confidence=opinion.confidence,
            my_arguments=", ".join(opinion.key_arguments),
            opposing_opinions=opposing_text
        )
        
        # Get debate response
        try:
            response = await debate_model.ainvoke([
                HumanMessage(content=debate_prompt)
            ], config=config)
            
            # Record debate message
            response.from_supervisor = opinion.supervisor_id
            response.to_supervisor = "all"
            debate_messages.append(response)
            
            # Update opinion if revised
            if response.revised_verdict:
                updated_opinion = opinion.model_copy()
                updated_opinion.verdict = response.revised_verdict
                if response.revised_confidence:
                    updated_opinion.confidence = response.revised_confidence
                updated_opinion.reasoning += f"\n\n[Revised after debate round {round_number}]: {response.critique}"
                updated_opinions.append(updated_opinion)
            else:
                updated_opinions.append(opinion)
                
        except Exception as e:
            # If debate fails, keep original opinion
            updated_opinions.append(opinion)
    
    return debate_messages, updated_opinions


# =============================================================================
# AGGREGATION STRATEGIES
# =============================================================================

async def aggregate_simple_majority(
    opinions: List[LegalOpinion],
    debate_transcript: List[DebateMessage]
) -> FinalDecision:
    """
    Simple majority voting.
    
    The verdict with the most votes wins.
    Tie = uncertain.
    """
    verdict, consensus = get_majority_verdict(opinions)
    vote_dist = get_vote_distribution(opinions)
    
    # Aggregate appellant and respondent arguments
    all_appellant_args = []
    all_respondent_args = []
    all_gaps = []
    
    for op in opinions:
        all_appellant_args.extend(op.appellant_arguments)
        all_respondent_args.extend(op.respondent_arguments)
        all_gaps.extend(op.gaps_in_case)
    
    # Deduplicate
    appellant_case_summary = "\n".join(list(set(all_appellant_args))[:10])
    respondent_case_summary = "\n".join(list(set(all_respondent_args))[:10])
    identified_gaps = list(set(all_gaps))[:10]
    
    # Get majority opinions for reasoning
    majority_opinions = [op for op in opinions if op.verdict == verdict]
    majority_reasoning = "\n\n".join([
        f"**{op.supervisor_id}**: {op.reasoning[:500]}..."
        for op in majority_opinions
    ])
    
    dissenting_opinions = [op for op in opinions if op.verdict != verdict]
    dissenting_summary = None
    if dissenting_opinions:
        dissenting_summary = "\n".join([
            f"{op.supervisor_id} ({op.verdict}): {', '.join(op.key_arguments[:3])}"
            for op in dissenting_opinions
        ])
    
    return FinalDecision(
        final_verdict=verdict,
        consensus_strength=consensus,
        majority_reasoning=majority_reasoning,
        appellant_case_summary=appellant_case_summary,
        respondent_case_summary=respondent_case_summary,
        identified_gaps=identified_gaps,
        dissenting_opinion=dissenting_summary,
        all_opinions=opinions,
        debate_occurred=len(debate_transcript) > 0,
        debate_transcript=debate_transcript,
        aggregation_method="simple_majority"
    )


async def aggregate_weighted_confidence(
    opinions: List[LegalOpinion],
    debate_transcript: List[DebateMessage]
) -> FinalDecision:
    """
    Weight votes by confidence scores.
    
    Sum of confidences per verdict determines winner.
    """
    # Sum confidences by verdict
    confidence_sums = {"appellant": 0.0, "respondent": 0.0}
    
    for op in opinions:
        if op.verdict in confidence_sums:
            confidence_sums[op.verdict] += op.confidence
    
    # Find winner
    max_conf = max(confidence_sums.values())
    total_conf = sum(confidence_sums.values())
    
    winners = [v for v, c in confidence_sums.items() if c == max_conf]
    
    if len(winners) > 1 or total_conf == 0:
        # In case of tie, default to respondent (more conservative)
        verdict = "respondent"
        consensus = max_conf / total_conf if total_conf > 0 else 0.5
    else:
        verdict = winners[0]
        consensus = max_conf / total_conf if total_conf > 0 else 0.0
    
    # Aggregate appellant and respondent arguments
    all_appellant_args = []
    all_respondent_args = []
    all_gaps = []
    
    for op in opinions:
        all_appellant_args.extend(op.appellant_arguments)
        all_respondent_args.extend(op.respondent_arguments)
        all_gaps.extend(op.gaps_in_case)
    
    # Deduplicate
    appellant_case_summary = "\n".join(list(set(all_appellant_args))[:10])
    respondent_case_summary = "\n".join(list(set(all_respondent_args))[:10])
    identified_gaps = list(set(all_gaps))[:10]
    
    # Get majority reasoning
    majority_opinions = [op for op in opinions if op.verdict == verdict]
    majority_reasoning = "\n\n".join([
        f"**{op.supervisor_id}** (confidence: {op.confidence:.2f}): {op.reasoning[:500]}..."
        for op in majority_opinions
    ])
    
    dissenting_opinions = [op for op in opinions if op.verdict != verdict]
    dissenting_summary = None
    if dissenting_opinions:
        dissenting_summary = "\n".join([
            f"{op.supervisor_id} ({op.verdict}, conf: {op.confidence:.2f})"
            for op in dissenting_opinions
        ])
    
    return FinalDecision(
        final_verdict=verdict,
        consensus_strength=consensus,
        majority_reasoning=majority_reasoning,
        appellant_case_summary=appellant_case_summary,
        respondent_case_summary=respondent_case_summary,
        identified_gaps=identified_gaps,
        dissenting_opinion=dissenting_summary,
        all_opinions=opinions,
        debate_occurred=len(debate_transcript) > 0,
        debate_transcript=debate_transcript,
        aggregation_method="weighted_confidence"
    )


async def aggregate_after_debate(
    opinions: List[LegalOpinion],
    debate_transcript: List[DebateMessage],
    config: RunnableConfig
) -> FinalDecision:
    """
    LLM-synthesized aggregation after debate.
    
    Uses the aggregator LLM to synthesize opinions into a coherent decision.
    """
    configurable = LegalAnalysisConfig.from_runnable_config(config)
    
    # First, try simple majority on post-debate opinions
    verdict, consensus = get_majority_verdict(opinions)
    vote_dist = get_vote_distribution(opinions)
    
    # Format opinions for LLM
    opinions_summary = "\n\n".join([
        f"### {op.supervisor_id}\n"
        f"- Verdict: {op.verdict} (favors {op.verdict})\n"
        f"- Confidence: {op.confidence:.2f}\n"
        f"- Appellant Arguments: {', '.join(op.appellant_arguments[:3])}\n"
        f"- Respondent Arguments: {', '.join(op.respondent_arguments[:3])}\n"
        f"- Key Arguments: {', '.join(op.key_arguments)}\n"
        f"- Gaps Identified: {', '.join(op.gaps_in_case[:3])}\n"
        f"- Reasoning: {op.reasoning[:800]}..."
        for op in opinions
    ])
    
    # Configure aggregation model
    agg_model_config = {
        **configurable.aggregator_llm,
        "api_key": get_api_key_for_model(
            configurable.aggregator_llm.get("model"),
            config
        ),
    }
    
    agg_model = configurable_model.with_config(agg_model_config)
    
    # Build aggregation prompt
    prompt = AGGREGATION_PROMPT.format(
        num_supervisors=len(opinions),
        opinions_summary=opinions_summary,
        strategy="debate",
        appellant_count=vote_dist["appellant"],
        respondent_count=vote_dist["respondent"]
    )
    
    # Get synthesis
    response = await agg_model.ainvoke([HumanMessage(content=prompt)], config=config)
    
    # Aggregate appellant and respondent arguments
    all_appellant_args = []
    all_respondent_args = []
    all_gaps = []
    
    for op in opinions:
        all_appellant_args.extend(op.appellant_arguments)
        all_respondent_args.extend(op.respondent_arguments)
        all_gaps.extend(op.gaps_in_case)
    
    # Deduplicate
    appellant_case_summary = "\n".join(list(set(all_appellant_args))[:10])
    respondent_case_summary = "\n".join(list(set(all_respondent_args))[:10])
    identified_gaps = list(set(all_gaps))[:10]
    
    # Build final decision (using vote counts as base, LLM for reasoning)
    majority_opinions = [op for op in opinions if op.verdict == verdict]
    dissenting_opinions = [op for op in opinions if op.verdict != verdict]
    
    majority_reasoning = response.content
    dissenting_summary = None
    if dissenting_opinions:
        dissenting_summary = "\n".join([
            f"{op.supervisor_id} ({op.verdict}): {', '.join(op.key_arguments[:2])}"
            for op in dissenting_opinions
        ])
    
    return FinalDecision(
        final_verdict=verdict,
        consensus_strength=consensus,
        majority_reasoning=majority_reasoning,
        appellant_case_summary=appellant_case_summary,
        respondent_case_summary=respondent_case_summary,
        identified_gaps=identified_gaps,
        dissenting_opinion=dissenting_summary,
        all_opinions=opinions,
        debate_occurred=True,
        debate_transcript=debate_transcript,
        aggregation_method="debate"
    )


# =============================================================================
# CASE FILING GUIDANCE AGGREGATION
# =============================================================================

def check_case_filing_consensus(
    analyses: List[CaseFilingGuidance],
    threshold: float = 0.8
) -> bool:
    """
    Check if case filing analyses have strong consensus on case strength.
    
    Args:
        analyses: List of CaseFilingGuidance objects
        threshold: Minimum average confidence for strong consensus
        
    Returns:
        True if strong consensus exists
    """
    if not analyses:
        return False
    
    # Check if all case strengths agree
    strengths = [a.case_strength for a in analyses]
    all_agree = len(set(strengths)) == 1
    
    if not all_agree:
        return False
    
    # Check if average confidence is above threshold
    avg_confidence = sum(a.strength_confidence for a in analyses) / len(analyses)
    
    return avg_confidence >= threshold


def get_case_strength_distribution(analyses: List[CaseFilingGuidance]) -> dict:
    """
    Count votes for each case strength rating.
    
    Returns:
        Dict like {"strong": 2, "moderate": 1, "weak": 0, "insufficient": 0}
    """
    strengths = [a.case_strength for a in analyses]
    counts = Counter(strengths)
    
    return {
        "strong": counts.get("strong", 0),
        "moderate": counts.get("moderate", 0),
        "weak": counts.get("weak", 0),
        "insufficient": counts.get("insufficient", 0)
    }


def aggregate_sections(analyses: List[CaseFilingGuidance]) -> List[SectionCitation]:
    """
    Aggregate and rank sections cited across all analyses.
    
    Sections cited by more supervisors are ranked higher.
    """
    section_counts: dict[str, int] = {}
    section_map: dict[str, SectionCitation] = {}
    
    for analysis in analyses:
        for section in analysis.applicable_sections:
            key = section.section_number
            section_counts[key] = section_counts.get(key, 0) + 1
            # Keep the most detailed version
            if key not in section_map or len(section.applicability_reason) > len(section_map[key].applicability_reason):
                section_map[key] = section
    
    # Sort by count (descending), then by relevance
    relevance_order = {"primary": 0, "secondary": 1, "supporting": 2}
    sorted_sections = sorted(
        section_map.values(),
        key=lambda s: (-section_counts[s.section_number], relevance_order.get(s.relevance, 3))
    )
    
    return sorted_sections


def aggregate_gaps(analyses: List[CaseFilingGuidance]) -> List[CaseGap]:
    """
    Aggregate and rank gaps identified across all analyses.
    
    Gaps are sorted by severity (critical > major > minor) then by frequency.
    """
    gap_counts: dict[str, int] = {}
    gap_map: dict[str, CaseGap] = {}
    
    for analysis in analyses:
        for gap in analysis.identified_gaps:
            # Use description as key (simplified)
            key = gap.description[:100]  # First 100 chars as key
            gap_counts[key] = gap_counts.get(key, 0) + 1
            # Keep the most detailed version
            if key not in gap_map or len(gap.recommendation) > len(gap_map[key].recommendation):
                gap_map[key] = gap
    
    # Sort by severity (critical first), then by count
    severity_order = {"critical": 0, "major": 1, "minor": 2}
    sorted_gaps = sorted(
        gap_map.values(),
        key=lambda g: (severity_order.get(g.severity, 3), -gap_counts[g.description[:100]])
    )
    
    return sorted_gaps


def aggregate_priority_actions(analyses: List[CaseFilingGuidance]) -> List[str]:
    """
    Aggregate priority actions across all analyses.
    
    Actions mentioned by more supervisors are ranked higher.
    """
    action_counts: dict[str, int] = {}
    
    for analysis in analyses:
        for i, action in enumerate(analysis.priority_actions):
            # Normalize action text
            key = action.strip().lower()
            # Weight by position (earlier = more important)
            weight = len(analysis.priority_actions) - i
            action_counts[key] = action_counts.get(key, 0) + weight
    
    # Sort by weighted count
    sorted_actions = sorted(action_counts.keys(), key=lambda a: -action_counts[a])
    
    # Return original case versions (find first occurrence)
    result = []
    seen = set()
    for analysis in analyses:
        for action in analysis.priority_actions:
            key = action.strip().lower()
            if key in sorted_actions and key not in seen:
                result.append(action)
                seen.add(key)
    
    return result[:10]  # Top 10 actions


async def aggregate_case_filing_guidance(
    analyses: List[CaseFilingGuidance],
    config: RunnableConfig
) -> CaseFilingFinalDecision:
    """
    Aggregate case filing guidance from multiple supervisors.
    
    Args:
        analyses: List of CaseFilingGuidance from each supervisor
        config: Runtime configuration
        
    Returns:
        CaseFilingFinalDecision with aggregated guidance
    """
    configurable = LegalAnalysisConfig.from_runnable_config(config)
    
    if not analyses:
        return CaseFilingFinalDecision(
            consensus_strength_rating="insufficient",
            confidence=0.0,
            all_applicable_sections=[],
            all_identified_gaps=[],
            consensus_priority_actions=[],
            all_analyses=[],
            synthesized_summary="No analyses to aggregate.",
            debate_occurred=False,
            aggregation_method="consensus"
        )
    
    # Get consensus strength rating
    strength_dist = get_case_strength_distribution(analyses)
    total = len(analyses)
    
    # Find majority strength rating
    max_count = max(strength_dist.values())
    winners = [s for s, c in strength_dist.items() if c == max_count]
    
    if len(winners) > 1:
        # Tie - use more conservative rating
        severity_order = ["insufficient", "weak", "moderate", "strong"]
        consensus_rating = min(winners, key=lambda x: severity_order.index(x))
    else:
        consensus_rating = winners[0]
    
    consensus_confidence = max_count / total if total > 0 else 0.0
    
    # Aggregate sections, gaps, and actions
    all_sections = aggregate_sections(analyses)
    all_gaps = aggregate_gaps(analyses)
    priority_actions = aggregate_priority_actions(analyses)
    
    # Build synthesized summary
    summary_parts = []
    summary_parts.append(f"Case strength: {consensus_rating.upper()} ({consensus_confidence:.0%} consensus)")
    
    if all_sections:
        top_sections = [s.section_number for s in all_sections[:3]]
        summary_parts.append(f"Key sections: {', '.join(top_sections)}")
    
    critical_gaps = [g for g in all_gaps if g.severity == "critical"]
    if critical_gaps:
        summary_parts.append(f"Critical gaps: {len(critical_gaps)} identified")
    
    if priority_actions:
        summary_parts.append(f"Top priority: {priority_actions[0]}")
    
    synthesized_summary = ". ".join(summary_parts) + "."
    
    return CaseFilingFinalDecision(
        consensus_strength_rating=consensus_rating,
        confidence=consensus_confidence,
        all_applicable_sections=all_sections,
        all_identified_gaps=all_gaps,
        consensus_priority_actions=priority_actions,
        all_analyses=analyses,
        synthesized_summary=synthesized_summary,
        debate_occurred=False,  # No debate in case filing mode for now
        aggregation_method="consensus"
    )


# =============================================================================
# MAIN AGGREGATION FUNCTION
# =============================================================================

async def aggregate_opinions(
    opinions: List[SupervisorOutput],
    strategy: Literal["simple_majority", "weighted_confidence", "debate"],
    debate_transcript: List[DebateMessage],
    config: RunnableConfig
) -> FinalOutput:
    """
    Aggregate opinions using the specified strategy.
    
    Supports both decision prediction mode (LegalOpinion -> FinalDecision)
    and case filing guidance mode (CaseFilingGuidance -> CaseFilingFinalDecision).
    
    Args:
        opinions: List of individual opinions (LegalOpinion or CaseFilingGuidance)
        strategy: Aggregation strategy to use
        debate_transcript: Any debate messages (if debate occurred)
        config: Runtime configuration
        
    Returns:
        FinalDecision or CaseFilingFinalDecision depending on mode
    """
    if not opinions:
        return FinalDecision(
            final_verdict="respondent",  # Default to respondent if no opinions
            consensus_strength=0.0,
            majority_reasoning="No opinions to aggregate.",
            appellant_case_summary="",
            respondent_case_summary="",
            identified_gaps=[],
            dissenting_opinion=None,
            all_opinions=[],
            debate_occurred=False,
            debate_transcript=[],
            aggregation_method=strategy
        )
    
    # Detect mode based on opinion type
    first_opinion = opinions[0]
    is_case_filing_mode = isinstance(first_opinion, CaseFilingGuidance)
    
    if is_case_filing_mode:
        # Case Filing Guidance Mode
        analyses = [op for op in opinions if isinstance(op, CaseFilingGuidance)]
        return await aggregate_case_filing_guidance(analyses, config)
    else:
        # Decision Prediction Mode (default)
        legal_opinions = [op for op in opinions if isinstance(op, LegalOpinion)]
        
        if strategy == "simple_majority":
            return await aggregate_simple_majority(legal_opinions, debate_transcript)
        elif strategy == "weighted_confidence":
            return await aggregate_weighted_confidence(legal_opinions, debate_transcript)
        elif strategy == "debate":
            return await aggregate_after_debate(legal_opinions, debate_transcript, config)
        else:
            # Default to simple majority
            return await aggregate_simple_majority(legal_opinions, debate_transcript)

