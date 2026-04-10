---
name: agent-architecture
description: "Use this skill when designing AI agent systems, choosing between workflows and autonomous agents, selecting the right agent pattern, or when the user asks about agent architectures, agentic loops, prompt chaining, routing agents, parallelization, orchestrator-worker patterns, evaluator-optimizer loops, or when to use agents vs simple LLM calls."
---

# Agent Architecture — Agentic Engineering

## The Core Mental Model

An AI agent is a system where an LLM **drives its own execution** — it decides what to do next, which tools to call, and when to stop. The LLM is not just generating text; it is the controller.

```
Environment
    ↓ observation
  Agent (LLM)
    ↓ action (tool call / message)
Environment
    ↓ observation (tool result)
  Agent (LLM)
    ↓ ... loops until done
```

The agent loop: observe → reason → act → observe → reason → act → ... until task complete.

## Workflows vs Agents — The Critical Distinction

**Workflow:** LLM called at fixed, predefined steps. Code controls the flow. LLM does one job per step.
```
Step 1 → LLM call → Step 2 → LLM call → Step 3 → Done
(code decides what happens at each step)
```

**Agent:** LLM dynamically decides what to do next — which tool to call, whether to loop, when to stop.
```
LLM decides → Tool call → LLM decides → Tool call → LLM decides → Done
(LLM controls the flow)
```

**Which to use:**
- Fixed, predictable tasks with known steps → **Workflow**
- Open-ended tasks where steps can't be pre-defined → **Agent**
- High-stakes, expensive operations → **Workflow** (predictable)
- Exploratory, research, coding tasks → **Agent** (autonomous)

**Start simple.** A well-prompted single LLM call with retrieval beats a complex agentic system for most tasks. Only add agent complexity when simpler approaches demonstrably fail.

## The Five Core Agent Patterns

### 1. Prompt Chaining (Sequential Pipeline)

Each LLM call processes the output of the previous. Deterministic. Linear.

```
Input → [LLM: Draft] → [Gate: Valid?] → [LLM: Translate] → [LLM: Format] → Output
```

```python
draft = llm("Write a product description for: " + product_data)

# Programmatic gate
if len(draft.split()) < 50:
    raise ValueError("Draft too short, retry")

translated = llm("Translate to Spanish: " + draft)
formatted = llm("Format as JSON: " + translated)
```

**Use when:** task decomposes into clear sequential subtasks. Trading latency for accuracy.
**Examples:** document generation → review → translate; data extraction → validation → formatting.

---

### 2. Routing

Classify input → route to specialized handler. Each handler has optimized prompt and possibly different model.

```
Input → [Router LLM] → billing query     → [Billing Agent]
                     → technical issue   → [Tech Support Agent]
                     → general question  → [General LLM (Haiku)]
                     → complex analysis  → [Analysis LLM (Opus)]
```

```python
def route(query):
    category = llm(f"Classify this query into one of [billing, technical, general, complex]: {query}")
    
    routes = {
        "billing": billing_agent,
        "technical": tech_agent,
        "general": lambda q: llm_haiku(q),   # cheap model for simple queries
        "complex": lambda q: llm_opus(q),     # powerful model for complex queries
    }
    return routes[category](query)
```

**Use when:** distinct input types requiring different handling. Cost optimization by routing simple queries to cheaper models.

---

### 3. Parallelization

Run multiple LLM calls simultaneously. Two variants:

**Sectioning** — divide task into independent subtasks, run in parallel, aggregate:
```python
# Process different sections simultaneously
intro, body, conclusion = await asyncio.gather(
    llm_async("Write introduction for: " + topic),
    llm_async("Write main body for: " + topic),
    llm_async("Write conclusion for: " + topic),
)
full_doc = intro + body + conclusion
```

**Voting / Consensus** — same task multiple times, take majority or best:
```python
# Run security check 5 times, flag if 3+ say unsafe
results = await asyncio.gather(*[
    llm_async("Is this content safe? Answer YES or NO: " + content)
    for _ in range(5)
])
votes_unsafe = sum(1 for r in results if "NO" in r)
is_flagged = votes_unsafe >= 3
```

**Use when:** independent subtasks that can run in parallel, or when confidence through multiple perspectives matters.

---

### 4. Orchestrator-Workers

Central orchestrator LLM breaks down complex tasks and dispatches to worker agents. Workers report back. Orchestrator synthesizes.

```
User Task
    ↓
[Orchestrator LLM]
    ├── "Search for X"  → [Worker: Search Agent] → results
    ├── "Analyze Y"     → [Worker: Analysis Agent] → findings
    └── "Write Z"       → [Worker: Writing Agent] → draft
    ↓
[Orchestrator: Synthesize] → Final Output
```

```python
def orchestrate(task):
    # Orchestrator plans
    plan = llm(f"Break this task into subtasks: {task}")
    subtasks = parse_subtasks(plan)
    
    # Dispatch workers
    results = {}
    for subtask in subtasks:
        worker = select_worker(subtask.type)
        results[subtask.id] = worker.execute(subtask)
    
    # Synthesize
    return llm(f"Combine these results into a final answer: {results}")
```

**Use when:** complex tasks where subtasks can't be pre-defined; multi-file code changes; multi-source research.

---

### 5. Evaluator-Optimizer Loop

One LLM generates, another evaluates. Loop until quality threshold met or max iterations reached.

```
[Generator LLM] → output
      ↑               ↓
[Evaluator LLM] ← feedback
      ↓
  Score >= threshold? → Done
  Score < threshold?  → Loop
```

```python
def generate_with_eval(task, max_iterations=5):
    output = llm_generator(task)
    
    for i in range(max_iterations):
        evaluation = llm_evaluator(f"""
            Task: {task}
            Output: {output}
            Score from 1-10 and explain what to improve:
        """)
        
        score = extract_score(evaluation)
        if score >= 8:
            return output  # Good enough
        
        feedback = extract_feedback(evaluation)
        output = llm_generator(f"Improve this based on feedback: {feedback}\n\nOriginal: {output}")
    
    return output  # Return best attempt after max iterations
```

**Use when:** clear evaluation criteria exist, iterative refinement demonstrably improves quality.
**Examples:** code generation with tests as evaluator; writing with quality rubric; translation with accuracy check.

---

## The Augmented LLM — Base Unit of Every Agent

Every agent is built on an **augmented LLM**: an LLM + memory + tools + retrieval.

```
┌─────────────────────────────────────┐
│          Augmented LLM              │
│                                     │
│  ┌─────────┐  ┌──────────────────┐  │
│  │  LLM    │  │ Memory           │  │
│  │ (brain) │  │ - In-context     │  │
│  │         │  │ - External (RAG) │  │
│  └─────────┘  │ - Episodic       │  │
│       ↕       └──────────────────┘  │
│  ┌──────────────────────────────┐   │
│  │ Tools                        │   │
│  │ - Search  - Code exec        │   │
│  │ - APIs    - File system      │   │
│  │ - DB      - External services│   │
│  └──────────────────────────────┘   │
└─────────────────────────────────────┘
```

## The Agentic Loop Implementation

```python
def run_agent(system_prompt, tools, user_message, max_iterations=10):
    messages = [{"role": "user", "content": user_message}]
    
    for iteration in range(max_iterations):
        response = llm.create(
            model="claude-opus-4-6",
            system=system_prompt,
            tools=tools,
            messages=messages,
        )
        
        # Add assistant response to history
        messages.append({"role": "assistant", "content": response.content})
        
        if response.stop_reason == "end_turn":
            # Agent decided it's done
            return extract_text(response.content)
        
        if response.stop_reason == "tool_use":
            # Execute all tool calls (may be parallel)
            tool_results = []
            for block in response.content:
                if block.type == "tool_use":
                    result = execute_tool(block.name, block.input)
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": result,
                    })
            
            # Feed results back
            messages.append({"role": "user", "content": tool_results})
            continue
        
        break  # stop_sequence, max_tokens, or refusal
    
    raise AgentMaxIterationsError(f"Agent did not complete in {max_iterations} iterations")
```

## Stopping Conditions — Always Required

Never let an agent loop forever.

```python
stopping_conditions = {
    "max_iterations": 10,           # hard cap on loop iterations
    "max_tokens_total": 100_000,    # total tokens across all calls
    "max_wall_time_seconds": 300,   # 5 minute timeout
    "cost_limit_usd": 5.00,        # spend limit
}
```

An agent without stopping conditions is a runaway process.

## When NOT to Use Agents

- Task has fixed, predictable steps → use workflow
- Low latency requirement → agents add round-trip overhead per step
- High-stakes irreversible actions → require human approval, not autonomous execution
- Simple retrieval + generation → single LLM call with RAG
- Cost-sensitive at scale → each agent step = API call = cost

## Complexity Budget

Add complexity only when it demonstrably improves outcomes. Measure before and after.

```
Level 1: Single LLM call                    → try this first
Level 2: LLM + retrieval (RAG)              → add when knowledge needed
Level 3: LLM + tools (function calling)     → add when actions needed
Level 4: Multi-step workflow                → add when task has clear steps
Level 5: Autonomous agent with loop         → add when steps are unpredictable
Level 6: Multi-agent system                 → add when parallelism/specialization needed
```
