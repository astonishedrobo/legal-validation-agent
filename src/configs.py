"""
Configuration for Legal Validation Agent

This module defines all configurable parameters for the legal case
validation system.
"""

from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel, Field
from typing import Optional, Any, Literal
import os


class LegalAnalysisConfig(BaseModel):
    """
    Configuration for the legal case validation system.
    
    All supervisors use IDENTICAL configuration to ensure meaningful consensus.
    Variation comes from LLM stochasticity, not different capabilities.
    """
    
    # =========================================================================
    # ANALYSIS MODE
    # =========================================================================
    
    analysis_mode: Literal["decision_prediction", "case_filing_guidance"] = Field(
        default="decision_prediction",
        description="Mode of analysis: 'decision_prediction' (predict case outcome) or 'case_filing_guidance' (identify gaps and recommend improvements)"
    )
    
    # =========================================================================
    # COUNCIL SETUP
    # =========================================================================
    
    num_supervisors: int = Field(
        default=3,
        ge=1,
        le=5,
        description="Number of independent legal supervisors (1-5)"
    )
    
    # =========================================================================
    # LLM CONFIGURATIONS
    # All supervisors use the SAME config for meaningful consensus
    # =========================================================================
    
    legal_supervisor_llm: dict = Field(
        default_factory=lambda: {
            "model": "openai:gpt-4o",
            "temperature": 0.7,  # Moderate temperature for variation
            "max_tokens": 8192
        },
        description="LLM config for all legal supervisors (identical)"
    )
    
    aggregator_llm: dict = Field(
        default_factory=lambda: {
            "model": "openai:gpt-4o",
            "temperature": 0.3,  # Lower for consistent synthesis
            "max_tokens": 8192
        },
        description="LLM for aggregating opinions and debate"
    )
    
    conversation_llm: dict = Field(
        default_factory=lambda: {
            "model": "openai:gpt-4o",
            "temperature": 0.5
        },
        description="LLM for user clarification"
    )
    
    report_llm: dict = Field(
        default_factory=lambda: {
            "model": "openai:gpt-4o",
            "temperature": 0.3,
            "max_tokens": 8192
        },
        description="LLM for final report generation"
    )
    
    # =========================================================================
    # ANALYSIS DEPTH
    # =========================================================================
    
    supervisor_max_iterations: int = Field(
        default=10,
        description="Maximum tool calls per supervisor"
    )
    
    analysis_depth: Literal["quick", "standard", "thorough"] = Field(
        default="standard",
        description="Depth of analysis: quick (5 iters), standard (10), thorough (15)"
    )
    
    @property
    def effective_max_iterations(self) -> int:
        """Get iteration limit based on analysis depth."""
        depth_map = {
            "quick": 5,
            "standard": 10,
            "thorough": 15
        }
        return depth_map.get(self.analysis_depth, self.supervisor_max_iterations)
    
    # =========================================================================
    # AGGREGATION STRATEGY
    # =========================================================================
    
    aggregation_strategy: Literal[
        "simple_majority",
        "weighted_confidence",
        "debate"
    ] = Field(
        default="debate",
        description="How to aggregate opinions: simple_majority, weighted_confidence, or debate"
    )
    
    allow_revision: bool = Field(
        default=True,
        description="Can agents revise opinion after seeing peer reasoning?"
    )
    
    debate_if_split: bool = Field(
        default=True,
        description="Only trigger debate if no strong consensus?"
    )
    
    max_debate_rounds: int = Field(
        default=2,
        description="Maximum number of debate iterations"
    )
    
    # =========================================================================
    # THRESHOLDS
    # =========================================================================
    
    min_confidence_threshold: float = Field(
        default=0.6,
        ge=0.0, le=1.0,
        description="Minimum confidence to avoid 'uncertain' verdict"
    )
    
    strong_consensus_threshold: float = Field(
        default=0.8,
        ge=0.0, le=1.0,
        description="If all agents agree with >0.8 confidence, skip debate"
    )
    
    # =========================================================================
    # LEGAL CONTEXT CONFIGURATION
    # =========================================================================
    
    legal_context_mode: Literal["rag", "full_context"] = Field(
        default="rag",
        description="How to provide legal context: 'rag' (search database) or 'full_context' (append full legal text)"
    )
    
    legal_text_path: str = Field(
        default="docs/legal.txt",
        description="Path to legal text file (used when legal_context_mode='full_context')"
    )
    
    legal_rag_config: dict = Field(
        default_factory=lambda: {
            "vector_store": "qdrant",
            "collection_name": "legal_db",
            "embedding_model": "text-embedding-3-large",
            "hybrid_search": True,
            "max_results_per_search": 5,
            "qdrant_host": "localhost",
            "qdrant_port": 6333
        },
        description="Configuration for legal RAG system (used when legal_context_mode='rag')"
    )
    
    # =========================================================================
    # CLARIFICATION
    # =========================================================================
    
    allow_clarification: bool = Field(
        default=True,
        description="Ask user for config before analysis?"
    )
    
    max_structured_output_retries: int = Field(
        default=3,
        description="Max retries for structured output parsing"
    )
    
    # =========================================================================
    # METHODS
    # =========================================================================
    
    @classmethod
    def from_runnable_config(cls, config: Optional[RunnableConfig]) -> "LegalAnalysisConfig":
        """
        Create a Configuration instance from a RunnableConfig.
        
        Values can come from:
        1. Environment variables (uppercase field names)
        2. config["configurable"] dict
        3. Default values
        """
        configurable = config.get("configurable", {}) if config else {}
        field_names = list(cls.model_fields.keys())
        values: dict[str, Any] = {
            field_name: os.environ.get(field_name.upper(), configurable.get(field_name))
            for field_name in field_names
        }
        return cls(**{k: v for k, v in values.items() if v is not None})
    
    class Config:
        """Pydantic configuration."""
        arbitrary_types_allowed = True


# Preset configurations for common use cases
PRESETS = {
    # Decision Prediction Mode Presets
    "quick": {
        "analysis_mode": "decision_prediction",
        "num_supervisors": 1,
        "analysis_depth": "quick",
        "aggregation_strategy": "simple_majority",
        "allow_clarification": False
    },
    "standard": {
        "analysis_mode": "decision_prediction",
        "num_supervisors": 3,
        "analysis_depth": "standard",
        "aggregation_strategy": "debate",
        "allow_clarification": True
    },
    "thorough": {
        "analysis_mode": "decision_prediction",
        "num_supervisors": 3,
        "analysis_depth": "thorough",
        "aggregation_strategy": "debate",
        "allow_clarification": True,
        "max_debate_rounds": 2
    },
    "exhaustive": {
        "analysis_mode": "decision_prediction",
        "num_supervisors": 5,
        "analysis_depth": "thorough",
        "aggregation_strategy": "debate",
        "allow_clarification": True,
        "max_debate_rounds": 3
    },
    
    # Case Filing Guidance Mode Presets
    "case_filing_quick": {
        "analysis_mode": "case_filing_guidance",
        "num_supervisors": 1,
        "analysis_depth": "quick",
        "aggregation_strategy": "simple_majority",
        "allow_clarification": False,
        "legal_context_mode": "full_context"
    },
    "case_filing_standard": {
        "analysis_mode": "case_filing_guidance",
        "num_supervisors": 3,
        "analysis_depth": "standard",
        "aggregation_strategy": "debate",
        "allow_clarification": False,
        "legal_context_mode": "full_context"
    },
    "case_filing_thorough": {
        "analysis_mode": "case_filing_guidance",
        "num_supervisors": 3,
        "analysis_depth": "thorough",
        "aggregation_strategy": "debate",
        "allow_clarification": False,
        "legal_context_mode": "full_context",
        "max_debate_rounds": 2
    }
}


def get_preset_config(preset_name: str) -> LegalAnalysisConfig:
    """
    Get a preset configuration by name.
    
    Args:
        preset_name: One of 'quick', 'standard', 'thorough', 'exhaustive'
        
    Returns:
        LegalAnalysisConfig with preset values
    """
    if preset_name not in PRESETS:
        raise ValueError(f"Unknown preset: {preset_name}. Available: {list(PRESETS.keys())}")
    
    return LegalAnalysisConfig(**PRESETS[preset_name])
