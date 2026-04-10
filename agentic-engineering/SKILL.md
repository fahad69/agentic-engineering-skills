---
name: agentic-engineering
description: "Use this skill for any agentic AI engineering task — building AI agents, designing multi-agent systems, selecting LLM models, implementing RAG and agent memory, designing tools and function calling, writing system prompts, adding agent safety controls, making agents observable, or building AI-native backend infrastructure. This is the master skill covering all agentic engineering topics: agent architecture, tool design, memory systems, LLM infrastructure, multi-agent coordination, safety and guardrails, observability, prompt engineering, and AI-native backend design."
---

# Agentic Engineering — Complete Guide

> This skill is the master reference. For deep dives, see individual skills:
> `agent-architecture`, `tool-design`, `agent-memory`, `llm-infrastructure`,
> `multi-agent-systems`, `agent-safety`, `agent-observability`, `prompt-engineering`, `ai-native-backend`

---

## What Agentic Engineering Is

Agentic engineering is the discipline of building systems where AI models drive their own execution — deciding what to do next, calling tools, handling results, and looping until the task is done.

The shift from traditional software:

```
Traditional:   Code controls everything. LLM is a function (input → output).
Agentic:       LLM controls execution. Code provides tools and infrastructure.
```

---

## 1. Agent Architecture

An agent is a loop: observe → reason → act → observe → reason → act → until done.

```python
def run_agent(system, tools, task, max_iterations=20):
    messages = [{"role": "user", "content": task}]
    
    for _ in range(max_iterations):
        response = client.messages.create(
            model="claude-opus-4-6",
            system=system,
            tools=tools,
            messages=messages,
        )
        messages.append({"role": "assistant", "content": response.content})
        
        if response.stop_reason == "end_turn":
            return extract_text(response.content)
        
        if response.stop_reason == "tool_use":
            results = [execute_tool(b.name, b.input) for b in response.content if b.type == "tool_use"]
            messages.append({"role": "user", "content": results})
```

**Five patterns:** Prompt Chaining → Routing → Parallelization → Orchestrator-Workers → Evaluator-Optimizer

**Complexity budget:** Single LLM call → RAG → Tools → Workflow → Agent Loop → Multi-Agent. Start at the lowest level that works.

---

## 2. Tool Design

Tools are the bridge between LLM reasoning and real-world action.

```json
{
  "name": "search_knowledge_base",
  "description": "Search the internal knowledge base for relevant documents. Use when the user asks about company policies, product specs, or historical data. Returns top 5 matching documents with title and excerpt. Does NOT return full document text — use get_document for that.",
  "input_schema": {
    "type": "object",
    "properties": {
      "query": {"type": "string", "description": "Natural language search query"},
      "category": {"type": "string", "enum": ["policy", "product", "support", "other"]}
    },
    "required": ["query"]
  }
}
```

**Key rules:**
- Description answers: what, when, when NOT, what it returns
- Return only what the agent needs for the next decision
- Validate all tool inputs — never trust LLM-generated arguments
- Execute parallel tool calls concurrently — never sequentially
- Return instructive error messages (tell agent what to try next)

---

## 3. Agent Memory

Four memory types, each with different scope:

```
In-Context:     Current context window — everything the agent currently sees
External (RAG): Vector DB retrieval — unlimited, retrieved on demand
Episodic:       Logged past actions and outcomes — searchable history
Semantic:       Model training — baked-in knowledge, not editable
```

**RAG pipeline:**
```python
# Ingestion: docs → chunks → embeddings → vector DB
# Query: user query → embed → vector search → top-K → inject into context

def build_rag_context(query, vector_db, top_k=5):
    results = vector_db.search(embed(query), top_k=top_k)
    return "\n\n".join([f"[Source: {r.metadata['source']}]\n{r.text}" for r in results])
```

---

## 4. LLM Infrastructure

Match model to task. Manage tokens. Cache aggressively.

```python
# Model selection
MODELS = {
    "orchestration":     "claude-opus-4-6",       # planning, complex reasoning
    "agent_execution":   "claude-sonnet-4-6",      # most agent work
    "routing":           "claude-haiku-4-5-20251001",  # classification, extraction
}

# Prompt caching — 90% cost reduction on stable content
system = [{
    "type": "text",
    "text": LARGE_SYSTEM_PROMPT,
    "cache_control": {"type": "ephemeral"},  # Cache this block
}]

# Context budget allocation
BUDGET = {
    "system_prompt": 5_000,
    "tool_definitions": 3_000,
    "retrieved_docs": 20_000,
    "conversation": 50_000,
    "working_space": 120_000,
}
```

---

## 5. Multi-Agent Systems

When one agent isn't enough: context limits, parallelism needs, or task complexity.

```python
# Orchestrator-Workers: Opus plans, Sonnet/Haiku execute
async def orchestrate(task):
    plan = await orchestrator_llm(task)  # claude-opus-4-6
    subtasks = parse_subtasks(plan)
    
    # Execute independent tasks in parallel
    results = await asyncio.gather(*[
        execute_worker(subtask) for subtask in subtasks  # claude-sonnet-4-6
    ])
    
    return await synthesize(task, results)  # claude-opus-4-6
```

**State passing:** explicit — agents share no implicit memory. Pass outputs as inputs to the next agent.

**Failure handling:** timeout per agent, retry with modified context, orchestrator handles partial results.

---

## 6. Agent Safety

Agents act in the real world. Safety is not optional.

```python
# Minimal footprint: request minimum permissions for the task
# Reversibility check: safe → recoverable → risky → irreversible
# Human-in-the-loop: require approval for risky/irreversible actions
# Hard stopping conditions: max iterations, tokens, time, cost

budget = AgentBudget(
    max_iterations=20,
    max_tokens_total=500_000,
    max_wall_time_seconds=600,
    max_cost_usd=10.00,
)

# Sandbox: agents operate in designated workspace only
# Audit log: every tool call recorded with inputs and outputs
# Default to DENY on timeout in human approval flows
```

**Principle:** Prefer cautious actions. When in doubt, don't.

---

## 7. Agent Observability

You cannot debug what you cannot see.

```python
# Trace every LLM call: model, tokens, latency, cost, cache hit, stop_reason, tools called
# Trace every tool call: name, input, output, error, latency
# Session aggregation: total cost, iterations, success/failure, final output

# 4 golden metrics:
success_rate = successful_sessions / total_sessions  # target > 90%
avg_cost     = total_cost_usd / total_sessions       # alert > $1/task
avg_iters    = total_iterations / total_sessions     # alert > 15
p95_latency  = percentile(session_latencies, 95)     # alert > 30s
```

---

## 8. Prompt Engineering

The system prompt is the agent's constitution.

```python
SYSTEM_PROMPT = """
## Identity
{who_the_agent_is}

## Capabilities
{tools_and_when_to_use_them}

## Process
1. {step_one}
2. {step_two}
N. Verify: {quality_check}

## Hard Constraints
- NEVER {prohibited_action_1}
- NEVER {prohibited_action_2}

## Output Format
{exact_format_with_example}
"""
```

**Key techniques:**
- XML tags to delimit content sections
- Few-shot examples for consistent behavior
- Extended thinking for complex reasoning
- Prompt injection defense: external content tagged, system warns about manipulation
- Pre-fill assistant turn to force structured output format

---

## 9. AI-Native Backend

All backend engineering fundamentals apply — then agent-specific patterns are layered on top.

**Backend foundation (always required):**

```
Architecture:    Controller → Service → Repository (strict separation)
Auth:            JWT for user-authorized agents · API keys for service-to-service
Validation:      Pydantic schemas at every endpoint boundary
Security:        Parameterized SQL · Path validation · Security headers · Max body size
Database:        Proper schema with indexes on FKs, WHERE columns, vector columns (ivfflat)
Connection pools: DB pool + Redis pool — never new connection per request
Graceful shutdown: Drain workers → close pools → flush logs
```

**Database schema for agent state:**
```sql
-- Core tables every agent backend needs
CREATE TABLE agent_sessions (
    id UUID PRIMARY KEY, user_id UUID NOT NULL REFERENCES users(id),
    state VARCHAR(50) DEFAULT 'active', task TEXT,
    tool_call_count INTEGER DEFAULT 0, total_cost_usd NUMERIC(10,6) DEFAULT 0,
    expires_at TIMESTAMPTZ DEFAULT NOW() + INTERVAL '1 hour',
    created_at TIMESTAMPTZ DEFAULT NOW(), updated_at TIMESTAMPTZ DEFAULT NOW()
);
CREATE TABLE agent_tasks (
    id UUID PRIMARY KEY, session_id UUID REFERENCES agent_sessions(id),
    status VARCHAR(50) DEFAULT 'pending', input JSONB, result JSONB,
    attempt_count INTEGER DEFAULT 0, max_attempts INTEGER DEFAULT 3, callback_url TEXT,
    created_at TIMESTAMPTZ DEFAULT NOW()
);
CREATE TABLE idempotency_keys (key VARCHAR(255) PRIMARY KEY, response_body JSONB, expires_at TIMESTAMPTZ);
```

**Agent-specific additions:**

```
Idempotency:   Idempotency-Key header on all mutations — agents retry on network errors
Async tasks:   Submit → Poll → Webhook for operations > 5 seconds
Sessions:      Track budget: max tool calls, max cost, TTL expiry
Agent gateway: Auth · Authz · Rate limit · Circuit breaker — all centralized
Rate limits:   Per-agent-id (burst-aware) not just per-IP
Streaming:     Server-Sent Events for real-time agent output
Errors:        Include retry strategy + next-step hint in every error response
Background jobs: Expire stale sessions · Retry failed tasks · Cleanup idempotency keys
```

---

## The Agentic Engineering Principles

1. **Start simple.** A single LLM call with retrieval beats a complex agent system for most tasks.
2. **Tools are the interface to reality.** Design them for the agent, not for humans.
3. **Every action must be traceable.** If you can't replay it, you can't debug it.
4. **Safety is infrastructure.** Build guardrails into the platform, not per-agent.
5. **Minimal footprint.** Agents should do only what the task requires.
6. **Context is finite.** Manage it explicitly — don't assume it's unlimited.
7. **Cost is a first-class metric.** Track it per task from day one.
8. **Agents fail differently.** Instrument for reasoning failures, not just exceptions.
9. **Human oversight is not a weakness.** It's a feature for high-stakes tasks.
10. **Complexity budget.** Add agent complexity only when simpler approaches demonstrably fail.

---

## Quick Reference

| Concern | Solution |
|---------|----------|
| Which model? | Haiku: classify/route · Sonnet: most tasks · Opus: plan/reason |
| Reduce token cost | Prompt caching (`cache_control`) — 90% savings on cached tokens |
| Scale knowledge | RAG with vector DB (pgvector/Pinecone) |
| Handle long tasks | Async task queue + webhook callback |
| Multiple agents | Orchestrator-Workers pattern |
| Agent went rogue | Stopping conditions + human-in-the-loop |
| Debug agent failure | Trace replay (session → LLM calls → tool calls) |
| Consistent output | XML tags + few-shot examples + pre-fill assistant turn |
| Agent retries broke data | Idempotency keys on all mutations |
| Agent leaked user data | Session isolation + minimal permission grants |
| SQL injection via agent input | Parameterized queries — never string interpolation |
| Agent accessing wrong user data | Ownership check on every resource access |
| Backend can't scale | Stateless API + Redis sessions + read replicas |
| Jobs running twice (cron) | Distributed lock before executing background jobs |
