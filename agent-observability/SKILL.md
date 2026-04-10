---
name: agent-observability
description: "Use this skill when adding observability to AI agents, tracing LLM calls and tool executions, monitoring token usage and costs, debugging agent reasoning failures, tracking agent performance metrics, building dashboards for agentic systems, or when the user asks about LLM tracing, agent spans, prompt logging, token metrics, latency per agent step, cost per task, agent debugging, or how to understand what an agent is doing in production."
---

# Agent Observability — Agentic Engineering

## Why Agent Observability Is Different

Standard application observability (logs, metrics, traces) is insufficient for agents. Agents have unique failure modes:

```
Standard app failures:    Agent failures:
- Null pointer exception  - Reasoning loop that never terminates
- Network timeout         - Tool called with wrong arguments (agent misunderstood)
- DB query slow           - Agent pursuing wrong subgoal
- OOM error               - Context window filling with irrelevant content
                          - Prompt injection from tool results
                          - Agent stuck in retry spiral
                          - Unexpectedly high token cost per task
```

You need to observe: every LLM call, every token, every tool invocation, every reasoning step, and the full decision chain.

---

## The Three Layers of Agent Observability

```
Layer 1 — LLM Calls
  What was the prompt? What was the response? How many tokens?
  How long did it take? Did it hit the cache? What model?

Layer 2 — Tool Executions
  Which tool? What arguments? What did it return?
  Did it error? How long did it take?

Layer 3 — Agent Sessions
  What was the task? How many iterations? Total cost?
  Did it succeed? What was the final output?
  What path did it take to get there?
```

---

## Structured Trace Schema

```python
from dataclasses import dataclass, field
from datetime import datetime
from uuid import uuid4

@dataclass
class LLMCallSpan:
    span_id: str          = field(default_factory=lambda: str(uuid4()))
    trace_id: str         = ""          # session trace
    parent_span_id: str   = ""          # which iteration this belongs to
    
    # Input
    model: str            = ""
    system_prompt_hash: str = ""        # hash, not full text — avoids log bloat
    messages_count: int   = 0
    input_tokens: int     = 0
    
    # Output
    stop_reason: str      = ""          # end_turn, tool_use, max_tokens
    output_tokens: int    = 0
    tool_calls: list      = field(default_factory=list)
    
    # Cache
    cache_read_tokens: int  = 0
    cache_write_tokens: int = 0
    
    # Performance
    latency_ms: int       = 0
    cost_usd: float       = 0.0
    
    # Time
    started_at: str       = ""
    ended_at: str         = ""

@dataclass
class ToolCallSpan:
    span_id: str          = field(default_factory=lambda: str(uuid4()))
    trace_id: str         = ""
    llm_call_span_id: str = ""          # which LLM call triggered this
    
    tool_name: str        = ""
    tool_input: dict      = field(default_factory=dict)
    tool_output: str      = ""          # truncated if too long
    is_error: bool        = False
    error_message: str    = ""
    
    latency_ms: int       = 0
    started_at: str       = ""
    ended_at: str         = ""

@dataclass
class AgentSessionTrace:
    trace_id: str         = field(default_factory=lambda: str(uuid4()))
    
    # Identity
    agent_id: str         = ""
    task: str             = ""
    user_id: str          = ""
    
    # Execution
    iterations: int       = 0
    llm_calls: list[LLMCallSpan] = field(default_factory=list)
    tool_calls: list[ToolCallSpan] = field(default_factory=list)
    
    # Outcome
    success: bool         = False
    final_output: str     = ""
    failure_reason: str   = ""
    
    # Totals
    total_input_tokens: int  = 0
    total_output_tokens: int = 0
    total_cost_usd: float    = 0.0
    total_latency_ms: int    = 0
    
    started_at: str       = ""
    ended_at: str         = ""
```

---

## Instrumented Agent Loop

Wrap your agent loop with complete observability.

```python
import time
import anthropic
from contextlib import contextmanager

client = anthropic.Anthropic()

class ObservableAgent:
    def __init__(self, trace_store, model="claude-sonnet-4-6"):
        self.model = model
        self.store = trace_store
    
    def run(self, task: str, system: str, tools: list, user_id: str = "") -> str:
        session = AgentSessionTrace(
            agent_id=self.__class__.__name__,
            task=task[:200],  # truncate for storage
            user_id=user_id,
            started_at=datetime.utcnow().isoformat(),
        )
        
        messages = [{"role": "user", "content": task}]
        
        try:
            result = self._run_loop(session, messages, system, tools)
            session.success = True
            session.final_output = result[:500]  # truncate
            return result
        
        except Exception as e:
            session.success = False
            session.failure_reason = str(e)
            raise
        
        finally:
            session.ended_at = datetime.utcnow().isoformat()
            session.total_input_tokens = sum(s.input_tokens for s in session.llm_calls)
            session.total_output_tokens = sum(s.output_tokens for s in session.llm_calls)
            session.total_cost_usd = sum(s.cost_usd for s in session.llm_calls)
            session.total_latency_ms = sum(s.latency_ms for s in session.llm_calls)
            
            # Persist complete trace
            self.store.save_session(session)
    
    def _run_loop(self, session: AgentSessionTrace, messages: list, system: str, tools: list) -> str:
        for iteration in range(20):
            session.iterations = iteration + 1
            
            # Trace the LLM call
            llm_span = LLMCallSpan(
                trace_id=session.trace_id,
                model=self.model,
                messages_count=len(messages),
                started_at=datetime.utcnow().isoformat(),
            )
            
            t0 = time.time()
            response = client.messages.create(
                model=self.model,
                max_tokens=8192,
                system=system,
                tools=tools,
                messages=messages,
            )
            elapsed = int((time.time() - t0) * 1000)
            
            # Fill span metrics
            llm_span.latency_ms = elapsed
            llm_span.ended_at = datetime.utcnow().isoformat()
            llm_span.stop_reason = response.stop_reason
            llm_span.input_tokens = response.usage.input_tokens
            llm_span.output_tokens = response.usage.output_tokens
            llm_span.cache_read_tokens = getattr(response.usage, "cache_read_input_tokens", 0)
            llm_span.cache_write_tokens = getattr(response.usage, "cache_creation_input_tokens", 0)
            llm_span.cost_usd = self._calculate_cost(response.usage)
            llm_span.tool_calls = [b.name for b in response.content if b.type == "tool_use"]
            
            session.llm_calls.append(llm_span)
            messages.append({"role": "assistant", "content": response.content})
            
            if response.stop_reason == "end_turn":
                return next(b.text for b in response.content if b.type == "text")
            
            if response.stop_reason == "tool_use":
                tool_results = self._execute_tools(session, response.content)
                messages.append({"role": "user", "content": tool_results})
                continue
            
            break
        
        raise Exception("Max iterations reached")
    
    def _execute_tools(self, session: AgentSessionTrace, content: list) -> list:
        tool_results = []
        
        for block in content:
            if block.type != "tool_use":
                continue
            
            tool_span = ToolCallSpan(
                trace_id=session.trace_id,
                tool_name=block.name,
                tool_input=block.input,
                started_at=datetime.utcnow().isoformat(),
            )
            
            t0 = time.time()
            try:
                result = execute_tool(block.name, block.input)
                tool_span.tool_output = str(result)[:1000]  # truncate
                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": str(result),
                })
            except Exception as e:
                tool_span.is_error = True
                tool_span.error_message = str(e)
                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": f"Error: {e}",
                    "is_error": True,
                })
            finally:
                tool_span.latency_ms = int((time.time() - t0) * 1000)
                tool_span.ended_at = datetime.utcnow().isoformat()
                session.tool_calls.append(tool_span)
        
        return tool_results
    
    def _calculate_cost(self, usage) -> float:
        # Sonnet pricing (check Anthropic for current rates)
        input_cost = usage.input_tokens * 3.00 / 1_000_000
        output_cost = usage.output_tokens * 15.00 / 1_000_000
        cache_read = getattr(usage, "cache_read_input_tokens", 0) * 0.30 / 1_000_000
        cache_write = getattr(usage, "cache_creation_input_tokens", 0) * 3.75 / 1_000_000
        return input_cost + output_cost + cache_read + cache_write
```

---

## The Four Golden Metrics for Agents

```python
# 1. Task Success Rate
success_rate = successful_sessions / total_sessions

# 2. Cost per Task
avg_cost = total_cost_usd / total_sessions

# 3. Iterations per Task (efficiency)
avg_iterations = total_iterations / total_sessions

# 4. P95 Task Latency
import numpy as np
p95_latency = np.percentile([s.total_latency_ms for s in sessions], 95)
```

### Alerting Thresholds

```python
ALERT_THRESHOLDS = {
    "success_rate_below":   0.90,   # Alert if < 90% tasks succeed
    "cost_per_task_above":  1.00,   # Alert if avg cost > $1 per task
    "iterations_above":     15,     # Alert if avg > 15 iterations
    "p95_latency_ms_above": 30_000, # Alert if p95 > 30 seconds
    "tool_error_rate_above": 0.05,  # Alert if > 5% tool calls fail
}
```

---

## Debugging Agent Failures

### Trace Replay

```python
def replay_trace(trace_id: str, store):
    """Reconstruct exactly what the agent did, step by step."""
    session = store.get_session(trace_id)
    
    print(f"Task: {session.task}")
    print(f"Outcome: {'SUCCESS' if session.success else 'FAILED: ' + session.failure_reason}")
    print(f"Iterations: {session.iterations}, Cost: ${session.total_cost_usd:.4f}")
    print("=" * 60)
    
    for i, llm_call in enumerate(session.llm_calls):
        print(f"\nIteration {i+1}:")
        print(f"  Model: {llm_call.model}")
        print(f"  Tokens: {llm_call.input_tokens} in / {llm_call.output_tokens} out")
        print(f"  Cache: {llm_call.cache_read_tokens} read / {llm_call.cache_write_tokens} write")
        print(f"  Latency: {llm_call.latency_ms}ms")
        print(f"  Stop reason: {llm_call.stop_reason}")
        print(f"  Tools called: {llm_call.tool_calls}")
    
    for tool_call in session.tool_calls:
        status = "ERROR" if tool_call.is_error else "OK"
        print(f"\nTool [{status}]: {tool_call.tool_name} ({tool_call.latency_ms}ms)")
        print(f"  Input: {json.dumps(tool_call.tool_input)[:200]}")
        if tool_call.is_error:
            print(f"  Error: {tool_call.error_message}")
        else:
            print(f"  Output: {tool_call.tool_output[:200]}")
```

### Common Failure Patterns

```python
FAILURE_PATTERNS = {
    "stuck_in_loop": {
        "signal": "same tool called 3+ times with same arguments",
        "check": lambda session: detect_repeated_tool_calls(session, threshold=3),
        "fix": "Add 'do not retry the same tool with the same arguments' to system prompt",
    },
    "context_overflow": {
        "signal": "input_tokens growing every iteration, stop_reason=max_tokens",
        "check": lambda session: any(s.stop_reason == "max_tokens" for s in session.llm_calls),
        "fix": "Add conversation trimming, reduce tool response sizes",
    },
    "tool_error_spiral": {
        "signal": "consecutive tool errors, agent not adapting",
        "check": lambda session: consecutive_errors(session) >= 3,
        "fix": "Add error context to tool results, improve error messages",
    },
    "wrong_tool_selection": {
        "signal": "tool called but output unused, agent backtracks",
        "check": lambda session: detect_backtracking(session),
        "fix": "Improve tool descriptions, add 'when to use' and 'when NOT to use'",
    },
}
```

---

## Prompt Logging (Safely)

```python
def log_prompt_safely(system: str, messages: list, max_chars: int = 500):
    """Log enough to debug without storing sensitive data."""
    return {
        "system_hash": hashlib.sha256(system.encode()).hexdigest()[:8],
        "system_preview": system[:200] + "..." if len(system) > 200 else system,
        "message_count": len(messages),
        "last_user_message": str(messages[-1])[:max_chars] if messages else "",
        # Never log: API keys in tool results, user PII, payment data
    }
```

---

## Agent Observability Checklist

- [ ] Every LLM call traced: model, tokens, latency, cost, stop_reason, cache hit/miss
- [ ] Every tool call traced: name, input, output (truncated), error, latency
- [ ] Session-level aggregation: total tokens, cost, iterations, success/failure
- [ ] 4 golden metrics tracked: success rate, cost per task, iterations, p95 latency
- [ ] Alerts configured for degradation thresholds
- [ ] Trace replay available — can reconstruct any past session
- [ ] Tool error rate tracked separately
- [ ] Prompt logs safe — no PII, tokens, or credentials in log store
- [ ] Trace IDs propagated — LLM call spans linked to session, tool spans linked to LLM call
- [ ] Cost tracked in USD, not just token counts
