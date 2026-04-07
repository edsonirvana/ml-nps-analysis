# 💬 nps-analysis

> Automated NPS comment analysis using a LangGraph state machine with dynamic LLM routing — classifies free-text customer feedback by category and sentiment type at scale.

NPS surveys generate hundreds or thousands of open-ended comments per month. Reading and categorizing them manually is slow, inconsistent, and doesn't scale. This pipeline processes each comment through a stateful graph of LLM calls that identifies which business areas are mentioned and classifies the sentiment for each area — automatically, with retry logic and fallback handling.

---

## Why this exists

NPS scores tell you *how satisfied* customers are. Comments tell you *why*. But comments are unstructured, multilingual (in practice), ambiguous, and often touch multiple topics in a single sentence.

Manual categorization introduces human bias and inconsistency. Simple keyword matching misses context. A single LLM call per comment is brittle — it can fail, hallucinate, or return malformed output.

This pipeline was built to answer: **can we reliably categorize and classify the sentiment of every NPS comment, at volume, with consistent output structure?**

The answer is yes, using a stateful LangGraph pipeline with dynamic model selection, structured output validation, and automatic retry.

---

## What it solves

| Problem | How this pipeline addresses it |
|---|---|
| Comments touch multiple topics | Pipeline identifies all relevant categories, then classifies each one separately |
| Single LLM calls are brittle | StateGraph with retry edges — up to 3 attempts per node before fallback |
| Different comments need different model complexity | Dynamic router selects the most cost-effective model per comment |
| LLM output is unstructured | Regex-validated JSON extraction with schema enforcement |
| Invalid model names from router | Separate validation node before any analysis begins |
| Need to track per-comment state across multiple calls | TypedDict StateSchema maintains full context across all graph nodes |

---

## Use cases

- **Customer success teams** — automatically surface which areas (product, support, equipment) are generating the most criticism or praise each month
- **Product teams** — trend analysis: is "produto/sistema" criticism increasing after a new release?
- **Operations** — identify equipment complaints before they escalate to churn
- **Management reporting** — automated monthly NPS comment digest by category and sentiment type
- **CRM integration** — tag tickets or accounts with detected complaint categories for follow-up prioritization
- **Benchmarking** — track segment migration of comment categories over time

---

## Pipeline architecture

The pipeline is implemented as a LangGraph `StateGraph` with 7 nodes and conditional retry edges:

```
[START]
   │
   ▼
[router_llm]  ─────────────────────────────────────────────────────────┐
   │                                                                    │
   ▼                                                                    │
[validar_modelo]                                                        │
   │                                                                    │
   ├── invalid model ──────────────────────────────────────────────────┤ retry
   │                                                                    │
   ▼                                                                    │
[analisar_comentario]  ─────────────────────────────────────── retry ──┤
   │  identifies categories in the comment                             │
   │                                                                    │
   ▼                                                                    │
[preparar_primeira_categoria]                                           │
   │  initializes category loop                                        │
   │                                                                    │
   ▼                                                                    │
[classificar_categoria]  ─────────────────────────────────── retry ───┘
   │  classifies sentiment for current category
   │
   ▼
[verificar_proxima_categoria]
   │
   ├── more categories → back to [classificar_categoria]
   │
   └── done → [END]
```

Each retry loop has a maximum of 3 attempts. If all retries fail, the node falls back to `{"tipo": "irrelevante", "resumo": "Insufficient content for analysis"}`.

---

## Node descriptions

**`router_llm`**
Uses a fixed, lightweight model (Mistral 7B by default) to select the best model from the available pool for the given comment. Selection criteria: comment length, apparent complexity, language formality.

**`validar_modelo`**
Validates that the router's response is a recognized model name. If not, triggers a retry of the routing step. This prevents malformed model names from causing downstream failures.

**`analisar_comentario`**
Sends the comment to the selected LLM with detailed category definitions and inclusion/exclusion rules. Returns a JSON list of detected categories. Validates that all returned categories are in the allowed set.

**`preparar_primeira_categoria`**
Initializes the category loop state — sets the current category index to 0 and prepares the analyses accumulator.

**`classificar_categoria`**
Sends the comment and current category to the LLM for sentiment classification. Returns a validated JSON with `categoria`, `tipo`, and `resumo`. If validation fails, retries up to 3 times before falling back.

**`verificar_proxima_categoria`**
Increments the category index. If more categories remain, routes back to `classificar_categoria`. Otherwise, routes to END.

---

## Categories and types

### Categories
| Category | Description |
|---|---|
| `atendimento` | Customer service, support response, onboarding quality |
| `produto/sistema` | Software features, bugs, performance, UX |
| `equipamentos` | Physical hardware (POS terminals, printers, totems) |
| `processos internos` | Internal misalignment, unfulfilled promises, bureaucratic delays |
| `comunicação` | How the company informs customers about changes and updates |
| `indefinido` | Vague, off-topic, or insufficient content for classification |

### Types
| Type | Description |
|---|---|
| `elogio` | Praise — positive feedback about the category |
| `crítica` | Criticism — negative feedback |
| `sugestão` | Suggestion — constructive improvement request |
| `insatisfação` | Dissatisfaction — emotional expression of frustration |

---

## Available LLM models

The router selects from a configurable pool. Default pool:

```python
AVAILABLE_MODELS = {
    "claude-3-5-sonnet",   # Best quality, higher cost
    "llama3.1-70b",        # High quality, moderate cost
    "mixtral-8x7b",        # Good quality, lower cost
    "llama3.1-8b",         # Lightweight
    "llama3.2-1b",         # Minimal, very fast
    "mistral-7b",          # Default router model
    "snowflake-arctic"     # Platform-native option
}

ROUTER_MODEL = "mistral-7b"   # Model used for routing decisions
```

Models are called via `SNOWFLAKE.CORTEX.COMPLETE()` — no external API calls. Replace with your own LLM provider by updating the `call_llm()` utility function.

---

## Tunable parameters

```python
MAX_RETRIES = 3               # Max retry attempts per node
ROUTER_MODEL = "mistral-7b"   # Model used for routing
MAX_TOKENS_ROUTER = 50        # Router output token limit
MAX_TOKENS_ANALYSIS = 500     # Category detection token limit
MAX_TOKENS_CLASSIFICATION = 300  # Sentiment classification token limit
TEMPERATURE = 0               # Deterministic output (no sampling)
```

---

## Input schema

```
comment_id    string    Unique comment identifier
place_id      string    Venue/account identifier
place_name    string    Venue display name
comment       string    Raw NPS comment text
```

---

## Output schema

One row per detected category per comment:

```
result_id     string    Unique result identifier (UUID)
comment_id    string    Source comment identifier
place_id      string    Venue identifier
place_name    string    Venue name
comment       string    Original comment text
categoria     string    Detected category
tipo          string    Sentiment type (elogio/crítica/sugestão/insatisfação)
resumo        string    LLM-generated summary of this category in the comment
```

---

## Quick start

```python
from src.pipeline import analyze_nps_comments

comments = [
    {
        "comment_id": "001",
        "place_id": "venue_42",
        "place_name": "Bar Example",
        "comment": "O atendimento foi excelente mas o sistema travou duas vezes durante o pedido."
    }
]

results = analyze_nps_comments(comments)
# comment_id | categoria       | tipo     | resumo
# 001        | atendimento     | elogio   | Customer praised the service quality
# 001        | produto/sistema | crítica  | System froze twice during order processing
```

---

## Project structure

```
nps-analysis/
├── README.md
├── requirements.txt
├── src/
│   ├── pipeline.py        ← LangGraph StateGraph definition and compilation
│   ├── nodes.py           ← All 7 node functions (router, validator, analyzer, classifier)
│   ├── state.py           ← TypedDict StateSchema definition
│   ├── llm_client.py      ← LLM call abstraction (replace for non-Snowflake setups)
│   └── utils.py           ← JSON extraction, validation helpers
├── examples/
│   ├── example_usage.py
│   └── sample_comments.csv
└── docs/
    ├── category_definitions.md   ← Full inclusion/exclusion rules per category
    ├── prompt_guide.md           ← How to adapt prompts for your taxonomy
    └── llm_provider_guide.md     ← How to swap Snowflake Cortex for other providers
```

---

## Production-validated insights

- **Two-stage LLM approach (detect categories → classify per category) outperforms single-call** — a single prompt asking for all categories and types simultaneously produced inconsistent JSON structures and hallucinated categories; splitting the task into two calls improved output reliability significantly
- **Temperature=0 is mandatory for structured output** — any sampling introduced variability in JSON structure that broke the regex extraction
- **The retry graph is worth the complexity** — without retries, ~8% of comments failed silently; with 3-retry loops, failure rate dropped to < 0.5%
- **Validation node prevents cascading failures** — a malformed model name from the router would cause all downstream calls to fail; the validation node catches this in one hop instead of several
- **Category definitions with explicit exclusion rules are essential** — the `comunicação` vs `produto/sistema` boundary caused the most misclassification; adding explicit "do NOT use this category when..." rules to the prompt reduced confusion significantly
- **Fallback to `irrelevante` is preferable to no output** — downstream teams processing results need a complete record per comment; a structured fallback is better than a missing row

---

## Adapting to other LLM providers

Replace the `call_llm()` function in `src/llm_client.py` with your provider:

```python
# OpenAI
from openai import OpenAI
client = OpenAI()
response = client.chat.completions.create(model="gpt-4o", messages=messages)

# Anthropic
import anthropic
client = anthropic.Anthropic()
response = client.messages.create(model="claude-3-5-sonnet-20241022", messages=messages)

# AWS Bedrock, Azure OpenAI, etc. — same pattern
```

---

## Requirements

```
langgraph>=0.1
langchain-core>=0.1
pandas>=2.0
```

---

## License

MIT
