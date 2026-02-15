# Legal Validation Agent

A multi-agent system for validating Indian legal cases using a council of identical agents.

## Architecture

```
User Input (Case Summary)
         │
         ▼
┌─────────────────────────┐
│   Clarify with User     │  ← Optional clarification step
└───────────┬─────────────┘
            │
            ▼
┌─────────────────────────┐
│   Extract Case Facts    │  ← Remove court reasoning/decision
└───────────┬─────────────┘
            │
            ▼
┌─────────────────────────────────────────────────────────────┐
│                     META SUPERVISOR                          │
│  ┌─────────────────────────────────────────────────────┐    │
│  │           Spawn N Identical Supervisors              │    │
│  │  ┌───────────┐ ┌───────────┐ ┌───────────┐          │    │
│  │  │ Supervisor│ │ Supervisor│ │ Supervisor│  ...     │    │
│  │  │     1     │ │     2     │ │     3     │          │    │
│  │  │ (IRAC)    │ │ (IRAC)    │ │ (IRAC)    │          │    │
│  │  └─────┬─────┘ └─────┬─────┘ └─────┬─────┘          │    │
│  │        │             │             │                 │    │
│  │        ▼             ▼             ▼                 │    │
│  │    Opinion 1     Opinion 2     Opinion 3             │    │
│  └─────────────────────────────────────────────────────┘    │
│                           │                                   │
│                           ▼                                   │
│  ┌─────────────────────────────────────────────────────┐    │
│  │              Check Consensus                         │    │
│  │         Strong consensus? → Aggregate                │    │
│  │         Split? → Debate → Aggregate                  │    │
│  └─────────────────────────────────────────────────────┘    │
│                           │                                   │
│                           ▼                                   │
│                    Final Decision                             │
└───────────────────────────┬─────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│                    Generate Report                           │
│     - Verdict (VALID / INVALID / UNCERTAIN)                 │
│     - Consensus strength                                     │
│     - Reasoning from majority                                │
│     - Dissenting opinions (if any)                          │
│     - Individual agent traces                                │
└─────────────────────────────────────────────────────────────┘
```

## Key Features

### Council of Identical Agents
- All supervisors have **identical configuration**: same model, temperature, prompts, and tools
- Variation comes from LLM stochasticity, not different capabilities
- Makes consensus meaningful as a robust indicator of validity

### IRAC Framework
Each supervisor analyzes cases using:
- **Issue**: Identify legal questions
- **Rule**: Find applicable statutes and precedents
- **Application**: Apply law to facts
- **Conclusion**: State verdict with confidence

### Aggregation Strategies
1. **Simple Majority**: Count votes
2. **Weighted Confidence**: Weight by confidence scores
3. **Debate**: Supervisors critique each other before final vote

## Configuration

```python
from src.configs import LegalAnalysisConfig, get_preset_config

# Use a preset
config = get_preset_config("standard")

# Or customize
config = LegalAnalysisConfig(
    num_supervisors=3,
    legal_supervisor_llm={
        "model": "openai:gpt-4o",
        "temperature": 0.7,
        "max_tokens": 8192
    },
    aggregation_strategy="debate",
    allow_revision=True,
    max_debate_rounds=2
)
```

### Presets
- `quick`: 1 supervisor, no debate, fast analysis
- `standard`: 3 supervisors, debate enabled (default)
- `thorough`: 3 supervisors, deeper analysis
- `exhaustive`: 5 supervisors, maximum analysis

## Usage

### As Python Module

```python
import asyncio
from src.agent import analyze_case

case_summary = """
Overview: This case involves XYZ v. State...
Key Facts:
1. ...
2. ...
"""

report = asyncio.run(analyze_case(
    case_summary=case_summary,
    config={"num_supervisors": 3, "aggregation_strategy": "debate"}
))
print(report)
```

### With LangGraph Studio

```bash
langgraph serve --port 8000
```

Then visit `http://localhost:8000` to interact with the agent.

## File Structure

```
legal_validation_agent/
├── src/
│   ├── agent.py              # Main orchestrator
│   ├── meta_supervisor.py    # Council coordinator
│   ├── legal_supervisor.py   # Individual supervisor workflow
│   ├── aggregator.py         # Voting and debate logic
│   ├── states.py             # State definitions
│   ├── configs.py            # Configuration
│   ├── prompts.py            # IRAC-based prompts
│   ├── tools.py              # Legal search tools
│   ├── rag_legal.py          # Legal RAG (dummy for now)
│   └── utils.py              # Utilities
├── pyproject.toml
├── langgraph.json
└── README.md
```

## Tools Available to Supervisors

### `search_legal_database`
Unified search for:
- Statutory provisions (FSS Act, IPC, CrPC, etc.)
- Case precedents and judicial interpretations

### `think_tool`
Strategic reflection for legal reasoning.

## Output Schema

### FinalDecision
```python
{
    "final_verdict": "valid" | "invalid" | "uncertain",
    "consensus_strength": 0.0 - 1.0,
    "majority_reasoning": "...",
    "dissenting_opinion": "..." | null,
    "all_opinions": [LegalOpinion, ...],
    "debate_occurred": true | false,
    "debate_transcript": [DebateMessage, ...],
    "aggregation_method": "simple_majority" | "weighted_confidence" | "debate"
}
```

## RAG Setup (TODO)

The `rag_legal.py` module provides a dummy interface for legal RAG.
To enable actual retrieval:

1. Index statutory provisions (bare acts)
2. Index case precedents
3. Configure Qdrant connection in `legal_rag_config`

```python
from src.rag_legal import LegalRAG, LegalDocument

rag = LegalRAG({
    "vector_store": "qdrant",
    "collection_name": "legal_db",
    "qdrant_host": "localhost",
    "qdrant_port": 6333
})

# Index documents
await rag.index_documents([
    LegalDocument(
        doc_type="provision",
        content="Section 59 - Punishment for unsafe food...",
        metadata={"act_name": "FSS Act 2006", "section": "59"}
    ),
    LegalDocument(
        doc_type="precedent", 
        content="In Pyare Lal v. State, the court held...",
        metadata={"citation": "Pyare Lal v. State (1963)", "court": "Supreme Court"}
    )
])
```

## License

MIT






