"""
Legal Validation Agent - Multi-agent system for validating Indian legal cases.

Main exports:
- agent_graph: The compiled main agent graph
- analyze_case: Convenience function to analyze a case

Configuration:
- LegalAnalysisConfig: Configuration class for the agent
- get_preset_config: Get a preset configuration

States:
- LegalOpinion: Individual supervisor opinion
- FinalDecision: Aggregated final decision
"""

from src.agent import agent_graph, analyze_case
from src.configs import LegalAnalysisConfig, get_preset_config
from src.states import LegalOpinion, FinalDecision

__all__ = [
    "agent_graph",
    "analyze_case",
    "LegalAnalysisConfig",
    "get_preset_config",
    "LegalOpinion",
    "FinalDecision",
]






