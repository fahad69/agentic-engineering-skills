---
name: llm-infrastructure
description: "Use this skill when selecting LLM models, managing token costs, implementing prompt caching, optimizing context windows, configuring max_tokens, designing token budgets, or when the user asks about Claude model tiers (Opus vs Sonnet vs Haiku), cache_control, prompt caching TTL, token pricing, rate limits, API configuration, streaming responses, or how to reduce LLM API costs at scale."
---

# LLM Infrastructure — Agentic Engineering

## The Model Tier Decision

Every LLM call is a cost and latency trade-off. Matching the right model to the task is the single highest-leverage optimization.

```
┌─────────────────────────────────────────────────────────────┐
│  claude-opus-4-6      → Complex reasoning, planning, coding │
│                         Highest capability, highest cost     │
├─────────────────────────────────────────────────────────────┤
│  claude-sonnet-4-6    → Balanced tasks, most agent work     │
│                         High capability, moderate cost       │
├─────────────────────────────────────────────────────────────┤
│  claude-haiku-4-5     → Classification, routing, extraction │
│                         Fast, low cost, high volume         │
└─────────────────────────────────────────────────────────────┘
```

### Model Selection Rules

```python
def select_model(task_type: str) -> str:
    model_map = {
        # Use Opus for: multi-step reasoning, architecture decisions,
        # complex code generation, agentic orchestration
        "orchestration":     "claude-opus-4-6",
        "complex_reasoning": "claude-opus-4-6",
        "code_generation":   "claude-opus-4-6",
        
        # Use Sonnet for: most agent tasks, document analysis,
        # long-form writing, data extraction with reasoning
        "agent_execution":   "claude-sonnet-4-6",
        "document_analysis": "claude-sonnet-4-6",
        "summarization":     "claude-sonnet-4-6",
        
        # Use Haiku for: routing, classification, simple extraction,
        # high-volume operations, semantic similarity judgments
        "routing":           "claude-haiku-4-5-20251001",
        "classification":    "claude-haiku-4-5-20251001",
        "extraction":        "claude-haiku-4-5-20251001",
        "intent_detection":  "claude-haiku-4-5-20251001",
    }
    return model_map.get(task_type, "claude-sonnet-4-6")

# In a multi-agent system: orchestrator uses Opus, workers use Sonnet/Haiku
orchestrator_model = "claude-opus-4-6"
worker_model       = "claude-sonnet-4-6"
classifier_model   = "claude-haiku-4-5-20251001"
```

---

## Prompt Caching — 90% Cost Reduction

Prompt caching lets you cache large, stable prompt sections. Cached tokens cost ~10% of normal input token price.

### How It Works

```
First request:  full prompt → processed, cached
Subsequent:     cache hit   → skip re-processing, pay 10% cost
Cache TTL:      5 minutes   (default)
                1 hour      (extended, higher cache write cost)
```

### Marking Content for Caching

Add `cache_control` to the end of content blocks you want cached.

```python
import anthropic

client = anthropic.Anthropic()

# Cache the system prompt (stable across all requests)
response = client.messages.create(
    model="claude-opus-4-6",
    max_tokens=4096,
    system=[
        {
            "type": "text",
            "text": LARGE_SYSTEM_PROMPT,  # 10K+ tokens, never changes
            "cache_control": {"type": "ephemeral"},  # Cache this block
        }
    ],
    messages=[
        {"role": "user", "content": user_message}  # Changes per request
    ],
)

# Check cache performance
usage = response.usage
print(f"Input tokens:         {usage.input_tokens}")
print(f"Cache read tokens:    {usage.cache_read_input_tokens}")
print(f"Cache write tokens:   {usage.cache_creation_input_tokens}")
```

### Caching Strategies

```python
# 1. Cache static system prompt (most common)
system = [
    {
        "type": "text",
        "text": f"""You are an expert AI assistant with deep knowledge of:
        {LARGE_KNOWLEDGE_BASE}  # 50K tokens of domain knowledge
        
        Your instructions: {DETAILED_INSTRUCTIONS}  # 5K tokens of instructions
        """,
        "cache_control": {"type": "ephemeral"},
    }
]

# 2. Cache tools definition (stable, often large)
tools_with_cache = [
    *tools[:-1],  # All tools without cache control
    {
        **tools[-1],
        "cache_control": {"type": "ephemeral"},  # Cache at the last tool
    }
]

# 3. Cache conversation history prefix (multi-turn)
messages = [
    # Stable historical context — mark last stable message for caching
    {"role": "user", "content": [
        {
            "type": "text", 
            "text": large_document_context,
            "cache_control": {"type": "ephemeral"},
        }
    ]},
    {"role": "assistant", "content": "I've read the document. What would you like to know?"},
    # Dynamic turns below — not cached
    {"role": "user", "content": current_question},
]
```

### When to Cache

| Content | Cache? | Why |
|---------|--------|-----|
| System prompt | Always | Stable, expensive, hits on every call |
| Tool definitions | Yes | Large, never changes per session |
| Large reference documents | Yes | Read once, queried many times |
| Conversation history (stable prefix) | Yes | Multi-turn — prefix stays fixed |
| User's current message | No | Changes every request |
| Tool results | No | Dynamic per execution |

**Cache ROI threshold:** Cache anything ≥ 1024 tokens that's reused across calls.

---

## Context Window Management

```python
# Claude context windows
CONTEXT_LIMITS = {
    "claude-opus-4-6":         200_000,  # tokens
    "claude-sonnet-4-6":       200_000,
    "claude-haiku-4-5-20251001": 200_000,
}

# Practical budget allocation for an agent (200K model)
CONTEXT_BUDGET = {
    "system_prompt":      5_000,   # agent identity + instructions
    "tool_definitions":   3_000,   # tool schemas
    "retrieved_docs":    20_000,   # RAG results
    "conversation":      50_000,   # recent history
    "working_space":    120_000,   # agent reasoning + tool outputs
    # reserve 2K for response
}

def count_tokens(text: str) -> int:
    # Rough estimate: 1 token ≈ 4 characters for English
    return len(text) // 4

def fits_in_context(content: str, budget: int) -> bool:
    return count_tokens(content) <= budget
```

### Conversation History Trimming

```python
def trim_conversation(messages: list, max_tokens: int) -> list:
    """Keep recent messages, summarize old ones to stay within budget."""
    total = sum(count_tokens(str(m)) for m in messages)
    
    if total <= max_tokens:
        return messages
    
    # Keep the last 30% of messages as-is (recent context is most important)
    keep_count = max(2, len(messages) // 3)
    recent = messages[-keep_count:]
    older = messages[:-keep_count]
    
    # Summarize older messages with a cheap model
    summary = client.messages.create(
        model="claude-haiku-4-5-20251001",  # Use cheap model for summarization
        max_tokens=500,
        messages=[
            {"role": "user", "content": f"Summarize this conversation in 3-5 bullet points:\n{older}"}
        ],
    )
    
    summary_message = {
        "role": "user",
        "content": f"[Previous conversation summary]\n{summary.content[0].text}"
    }
    
    return [summary_message] + recent
```

---

## Max Tokens Configuration

```python
# Set max_tokens based on expected output size
MAX_TOKENS_GUIDE = {
    "classification":    50,    # just a label
    "yes_no_answer":     10,
    "short_answer":     200,
    "structured_json":  500,
    "code_snippet":    1000,
    "analysis":        2000,
    "long_document":   4096,
    "agent_reasoning": 8192,   # agents need space to think + act
}

# Always set max_tokens explicitly — never use the default
response = client.messages.create(
    model="claude-sonnet-4-6",
    max_tokens=MAX_TOKENS_GUIDE["agent_reasoning"],
    messages=messages,
)

# Detect truncation
if response.stop_reason == "max_tokens":
    # Response was cut off — either increase max_tokens or break task into smaller steps
    handle_truncation(response)
```

---

## Streaming Responses

Use streaming for user-facing responses to eliminate perceived latency.

```python
import anthropic

client = anthropic.Anthropic()

# Streaming for real-time output
with client.messages.stream(
    model="claude-sonnet-4-6",
    max_tokens=2048,
    messages=messages,
) as stream:
    for text in stream.text_stream:
        print(text, end="", flush=True)  # Stream to user
    
    # Get final message with usage stats after stream completes
    final = stream.get_final_message()
    print(f"\nTotal tokens: {final.usage.input_tokens + final.usage.output_tokens}")

# Async streaming for server-sent events (SSE)
async def stream_to_client(messages, response_stream):
    async with client.messages.stream(
        model="claude-sonnet-4-6",
        max_tokens=2048,
        messages=messages,
    ) as stream:
        async for text in stream.text_stream:
            await response_stream.write(f"data: {text}\n\n")
```

---

## Rate Limits and Retry Logic

```python
import time
import anthropic
from anthropic import RateLimitError, APIStatusError

def call_with_retry(client, **kwargs, max_retries=5):
    for attempt in range(max_retries):
        try:
            return client.messages.create(**kwargs)
        
        except RateLimitError as e:
            # Exponential backoff with jitter
            wait = (2 ** attempt) + (random.random() * 0.5)
            print(f"Rate limited. Waiting {wait:.1f}s before retry {attempt + 1}/{max_retries}")
            time.sleep(wait)
        
        except APIStatusError as e:
            if e.status_code >= 500:
                # Server error — retry
                wait = (2 ** attempt)
                time.sleep(wait)
            else:
                # Client error (400, 401, 422) — don't retry
                raise
    
    raise Exception(f"Failed after {max_retries} retries")
```

---

## Cost Optimization Patterns

```python
# Pattern 1: Model cascade — use cheap model first, escalate if needed
def model_cascade(query: str) -> str:
    # Try cheap model first
    haiku_response = client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=500,
        messages=[{"role": "user", "content": query}],
    )
    
    confidence = extract_confidence(haiku_response)
    if confidence > 0.85:
        return haiku_response.content[0].text
    
    # Escalate to Sonnet for uncertain cases
    return client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=1000,
        messages=[{"role": "user", "content": query}],
    ).content[0].text

# Pattern 2: Batch similar requests (same system prompt → high cache hit rate)
def process_batch(items: list, system_prompt: str) -> list:
    # Process sequentially — each call hits the cache from the previous
    results = []
    for item in items:
        response = client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=500,
            system=[{
                "type": "text",
                "text": system_prompt,
                "cache_control": {"type": "ephemeral"},
            }],
            messages=[{"role": "user", "content": item}],
        )
        results.append(response.content[0].text)
    return results

# Pattern 3: Pre-compute expensive prompts
# Instead of building the same 50K-token prompt on every request,
# cache it once and reuse across all calls in the same batch window
```

---

## Token Cost Monitoring

```python
class TokenCostTracker:
    # Approximate costs (check Anthropic pricing for current rates)
    COSTS = {
        "claude-opus-4-6": {
            "input": 15.00 / 1_000_000,    # per token
            "output": 75.00 / 1_000_000,
            "cache_write": 18.75 / 1_000_000,
            "cache_read": 1.50 / 1_000_000,  # 90% savings
        },
        "claude-sonnet-4-6": {
            "input": 3.00 / 1_000_000,
            "output": 15.00 / 1_000_000,
            "cache_write": 3.75 / 1_000_000,
            "cache_read": 0.30 / 1_000_000,
        },
        "claude-haiku-4-5-20251001": {
            "input": 0.80 / 1_000_000,
            "output": 4.00 / 1_000_000,
            "cache_write": 1.00 / 1_000_000,
            "cache_read": 0.08 / 1_000_000,
        },
    }
    
    def __init__(self):
        self.total_cost = 0.0
        self.call_count = 0
    
    def track(self, model: str, usage):
        costs = self.COSTS[model]
        call_cost = (
            usage.input_tokens * costs["input"] +
            usage.output_tokens * costs["output"] +
            getattr(usage, "cache_creation_input_tokens", 0) * costs["cache_write"] +
            getattr(usage, "cache_read_input_tokens", 0) * costs["cache_read"]
        )
        self.total_cost += call_cost
        self.call_count += 1
        return call_cost
    
    def report(self):
        return {
            "total_cost_usd": round(self.total_cost, 4),
            "calls": self.call_count,
            "avg_cost_per_call": round(self.total_cost / max(1, self.call_count), 6),
        }
```

---

## LLM Infrastructure Checklist

- [ ] Model matched to task complexity (Haiku for routing/classification, Sonnet for most work, Opus for complex reasoning)
- [ ] Prompt caching enabled for system prompts ≥ 1024 tokens
- [ ] `max_tokens` set explicitly — never relying on defaults
- [ ] `stop_reason == "max_tokens"` handled — detect truncation
- [ ] Retry logic with exponential backoff for rate limits and 5xx errors
- [ ] Token usage tracked per call — cost monitored
- [ ] Streaming used for user-facing responses
- [ ] Context window budget allocated explicitly (system + tools + RAG + history + working space)
- [ ] Conversation history trimmed before hitting context limit
- [ ] Cheap model used for summarization during history compression
