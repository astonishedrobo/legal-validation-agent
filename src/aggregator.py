"""
Aggregator - Voting and Debate Logic

This module implements the aggregation strategies for combining
individual legal opinions into a final decision.
"""

from src.states import (
    LegalOpinion,
    DebateMessage,
    FinalDecision
)
from src.prompts import AGGREGATION_PROMPT, DEBATE_PROMPT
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
        Dict like {"valid": 2, "invalid": 1, "unclear": 0}
    """
    verdicts = [op.verdict for op in opinions]
    counts = Counter(verdicts)
    
    return {
        "valid": counts.get("valid", 0),
        "invalid": counts.get("invalid", 0),
        "unclear": counts.get("unclear", 0)
    }


def get_majority_verdict(opinions: List[LegalOpinion]) -> Tuple[str, float]:
    """
    Get the majority verdict and consensus strength.
    
    Args:
        opinions: List of opinions
        
    Returns:
        Tuple of (verdict, consensus_strength)
        verdict is "uncertain" if no majority or if majority is "unclear"
        
    Note:
        Individual opinions use "unclear" but FinalDecision uses "uncertain"
        This function maps "unclear" -> "uncertain" for compatibility
    """
    if not opinions:
        return ("uncertain", 0.0)
    
    vote_dist = get_vote_distribution(opinions)
    total_votes = len(opinions)
    
    # Find verdict with most votes
    max_votes = max(vote_dist.values())
    winning_verdicts = [v for v, c in vote_dist.items() if c == max_votes]
    
    # Check for tie
    if len(winning_verdicts) > 1:
        return ("uncertain", max_votes / total_votes)
    
    winner = winning_verdicts[0]
    consensus_strength = max_votes / total_votes
    
    # Map "unclear" from individual opinions to "uncertain" for FinalDecision
    if winner == "unclear":
        winner = "uncertain"
    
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
    
    # Get majority opinions for reasoning
    if verdict != "uncertain":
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
    else:
        majority_reasoning = "No majority reached. Votes were split."
        dissenting_summary = f"Vote distribution: {vote_dist}"
    
    return FinalDecision(
        final_verdict=verdict,
        consensus_strength=consensus,
        majority_reasoning=majority_reasoning,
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
    confidence_sums = {"valid": 0.0, "invalid": 0.0, "unclear": 0.0}
    
    for op in opinions:
        confidence_sums[op.verdict] += op.confidence
    
    # Find winner
    max_conf = max(confidence_sums.values())
    total_conf = sum(confidence_sums.values())
    
    winners = [v for v, c in confidence_sums.items() if c == max_conf]
    
    if len(winners) > 1 or total_conf == 0:
        verdict = "uncertain"
        consensus = 0.0
    else:
        verdict = winners[0]
        # Map "unclear" from individual opinions to "uncertain" for FinalDecision
        if verdict == "unclear":
            verdict = "uncertain"
        consensus = max_conf / total_conf if total_conf > 0 else 0.0
    
    # Get majority reasoning
    if verdict != "uncertain":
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
    else:
        majority_reasoning = f"Weighted scores: {confidence_sums}"
        dissenting_summary = None
    
    return FinalDecision(
        final_verdict=verdict,
        consensus_strength=consensus,
        majority_reasoning=majority_reasoning,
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
        f"- Verdict: {op.verdict}\n"
        f"- Confidence: {op.confidence:.2f}\n"
        f"- Key Arguments: {', '.join(op.key_arguments)}\n"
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
        valid_count=vote_dist["valid"],
        invalid_count=vote_dist["invalid"],
        unclear_count=vote_dist["unclear"]
    )
    
    # Get synthesis
    response = await agg_model.ainvoke([HumanMessage(content=prompt)], config=config)
    
    # Build final decision (using vote counts as base, LLM for reasoning)
    if verdict != "uncertain":
        majority_opinions = [op for op in opinions if op.verdict == verdict]
        dissenting_opinions = [op for op in opinions if op.verdict != verdict]
        
        majority_reasoning = response.content
        dissenting_summary = None
        if dissenting_opinions:
            dissenting_summary = "\n".join([
                f"{op.supervisor_id} ({op.verdict}): {', '.join(op.key_arguments[:2])}"
                for op in dissenting_opinions
            ])
    else:
        majority_reasoning = response.content
        dissenting_summary = f"No consensus. Votes: valid={vote_dist['valid']}, invalid={vote_dist['invalid']}, unclear={vote_dist['unclear']}"
    
    return FinalDecision(
        final_verdict=verdict,
        consensus_strength=consensus,
        majority_reasoning=majority_reasoning,
        dissenting_opinion=dissenting_summary,
        all_opinions=opinions,
        debate_occurred=True,
        debate_transcript=debate_transcript,
        aggregation_method="debate"
    )


# =============================================================================
# MAIN AGGREGATION FUNCTION
# =============================================================================

async def aggregate_opinions(
    opinions: List[LegalOpinion],
    strategy: Literal["simple_majority", "weighted_confidence", "debate"],
    debate_transcript: List[DebateMessage],
    config: RunnableConfig
) -> FinalDecision:
    """
    Aggregate opinions using the specified strategy.
    
    Args:
        opinions: List of individual opinions
        strategy: Aggregation strategy to use
        debate_transcript: Any debate messages (if debate occurred)
        config: Runtime configuration
        
    Returns:
        FinalDecision with aggregated verdict
    """
    if not opinions:
        return FinalDecision(
            final_verdict="uncertain",
            consensus_strength=0.0,
            majority_reasoning="No opinions to aggregate.",
            dissenting_opinion=None,
            all_opinions=[],
            debate_occurred=False,
            debate_transcript=[],
            aggregation_method=strategy
        )
    
    if strategy == "simple_majority":
        return await aggregate_simple_majority(opinions, debate_transcript)
    elif strategy == "weighted_confidence":
        return await aggregate_weighted_confidence(opinions, debate_transcript)
    elif strategy == "debate":
        return await aggregate_after_debate(opinions, debate_transcript, config)
    else:
        # Default to simple majority
        return await aggregate_simple_majority(opinions, debate_transcript)

