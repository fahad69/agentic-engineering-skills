---
name: multi-agent-systems
description: "Use this skill when building systems with multiple AI agents, designing orchestrator-worker architectures, implementing subagent spawning, coordinating parallel agents, handling inter-agent communication, or when the user asks about multi-agent coordination, agent handoffs, shared state between agents, subagent results aggregation, agent specialization, agent swarms, or how to split complex tasks across multiple Claude instances."
---

# Multi-Agent Systems — Agentic Engineering

## Why Multiple Agents

A single agent has hard limits: context window fills up, tasks grow too complex for one model, some work is better done in parallel. Multi-agent systems break these constraints.

```
Single agent limitations:
  - Context window: ~200K tokens — runs out on large tasks
  - Sequential execution: one tool at a time (unless parallel calls)
  - One specialization: same model for all subtasks
  - No fault isolation: failure in one part = failure of all

Multi-agent solutions:
  - Unlimited context: each agent has its own fresh window
  - True parallelism: agents run simultaneously on independent tasks
  - Specialization: different models/prompts for different work
  - Fault isolation: one agent fails, orchestrator handles it
```

---

## The Orchestrator-Worker Pattern

The most common and reliable multi-agent pattern. One orchestrator plans and coordinates; workers execute specialized tasks.

```
User Request
    ↓
┌─────────────────────────────────┐
│  Orchestrator Agent             │
│  - Understands overall goal     │
│  - Breaks into subtasks         │
│  - Assigns to workers           │
│  - Synthesizes results          │
└──────────┬──────────────────────┘
           │ dispatches
     ┌─────┼─────────────┐
     ↓     ↓             ↓
┌────────┐ ┌──────────┐ ┌──────────┐
│Worker A│ │Worker B  │ │Worker C  │
│Search  │ │Analyze   │ │Write     │
└────────┘ └──────────┘ └──────────┘
     ↓     ↓             ↓
     └─────┴─────────────┘
           ↓ results
     Orchestrator synthesizes
           ↓
      Final Output
```

### Implementation

```python
import anthropic
import asyncio
from dataclasses import dataclass

client = anthropic.Anthropic()

@dataclass
class SubTask:
    id: str
    description: str
    worker_type: str
    dependencies: list[str]  # IDs of tasks that must complete first

@dataclass
class TaskResult:
    task_id: str
    output: str
    success: bool
    error: str | None = None

# Orchestrator: plans the work
def orchestrate(user_task: str) -> str:
    plan_response = client.messages.create(
        model="claude-opus-4-6",  # Best model for planning
        max_tokens=2000,
        system="""You are an orchestrator. Break the user's task into subtasks.
        Output JSON with this structure:
        {
          "subtasks": [
            {"id": "t1", "description": "...", "worker_type": "search|analyze|write|code", "dependencies": []}
          ]
        }""",
        messages=[{"role": "user", "content": user_task}],
    )
    
    plan = parse_json(plan_response.content[0].text)
    subtasks = [SubTask(**t) for t in plan["subtasks"]]
    
    # Execute in dependency order (parallel where possible)
    results = execute_plan(subtasks)
    
    # Synthesize final answer
    synthesis_response = client.messages.create(
        model="claude-opus-4-6",
        max_tokens=4096,
        messages=[{
            "role": "user",
            "content": f"""Original task: {user_task}
            
            Worker results:
            {format_results(results)}
            
            Synthesize a comprehensive final answer."""
        }],
    )
    
    return synthesis_response.content[0].text

# Execute tasks respecting dependency graph
async def execute_plan(subtasks: list[SubTask]) -> dict[str, TaskResult]:
    results = {}
    pending = list(subtasks)
    
    while pending:
        # Find tasks whose dependencies are all complete
        ready = [t for t in pending if all(dep in results for dep in t.dependencies)]
        
        if not ready:
            raise Exception("Circular dependency or unresolvable dependency graph")
        
        # Execute all ready tasks in parallel
        batch_results = await asyncio.gather(*[
            execute_worker(task) for task in ready
        ])
        
        for task, result in zip(ready, batch_results):
            results[task.id] = result
            pending.remove(task)
    
    return results

# Worker: executes a specific subtask
async def execute_worker(task: SubTask) -> TaskResult:
    worker_configs = {
        "search":  {"model": "claude-sonnet-4-6", "system": "You are a research specialist. Find relevant information."},
        "analyze": {"model": "claude-sonnet-4-6", "system": "You are an analyst. Extract insights from data."},
        "write":   {"model": "claude-sonnet-4-6", "system": "You are a writer. Produce clear, well-structured content."},
        "code":    {"model": "claude-opus-4-6",   "system": "You are a software engineer. Write correct, efficient code."},
    }
    
    config = worker_configs.get(task.worker_type, worker_configs["analyze"])
    
    try:
        response = client.messages.create(
            model=config["model"],
            max_tokens=4096,
            system=config["system"],
            messages=[{"role": "user", "content": task.description}],
        )
        return TaskResult(task_id=task.id, output=response.content[0].text, success=True)
    
    except Exception as e:
        return TaskResult(task_id=task.id, output="", success=False, error=str(e))
```

---

## Subagent Spawning — Agents Calling Agents

An agent can spawn subagents as tool calls. The parent agent treats the subagent like any other tool.

```python
# Tool definition: the orchestrator can call this to spawn a subagent
spawn_agent_tool = {
    "name": "spawn_agent",
    "description": """Spawn a specialized subagent to handle a complex subtask.
    Use this when a subtask requires deep focus that would distract from the main task,
    or when parallel execution would save time.
    Returns the subagent's complete output as a string.""",
    "input_schema": {
        "type": "object",
        "properties": {
            "task": {
                "type": "string",
                "description": "Complete description of what the subagent should accomplish. Be specific."
            },
            "agent_type": {
                "type": "string",
                "enum": ["researcher", "coder", "analyst", "writer"],
                "description": "The type of specialist to spawn"
            },
            "context": {
                "type": "string",
                "description": "Relevant context the subagent needs (documents, prior results, constraints)"
            }
        },
        "required": ["task", "agent_type"]
    }
}

# Tool execution: actually runs the subagent
def execute_spawn_agent(task: str, agent_type: str, context: str = "") -> str:
    agent_systems = {
        "researcher": "You are a research specialist. Thoroughly investigate the given topic. Cite sources.",
        "coder":      "You are a senior software engineer. Write production-quality code with error handling.",
        "analyst":    "You are a data analyst. Provide quantitative insights with clear reasoning.",
        "writer":     "You are a technical writer. Produce clear, structured, audience-appropriate content.",
    }
    
    prompt = f"{context}\n\nTask: {task}" if context else f"Task: {task}"
    
    response = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=8192,
        system=agent_systems[agent_type],
        messages=[{"role": "user", "content": prompt}],
    )
    
    return response.content[0].text
```

---

## State Passing Between Agents

Agents don't share memory — state must be passed explicitly.

```python
# Option 1: Pass output directly as input to next agent
result_a = run_agent(agent_a, task="Research X")
result_b = run_agent(agent_b, task=f"Analyze this research: {result_a}")

# Option 2: Shared context object (passed to all agents)
@dataclass
class AgentContext:
    task_id: str
    original_task: str
    completed_steps: list[dict]  # {"step": ..., "result": ..., "agent": ...}
    shared_state: dict           # arbitrary key-value store

def run_with_context(agent_fn, context: AgentContext, step: str):
    # Build message including all prior results
    history = "\n".join([
        f"Step '{s['step']}' result:\n{s['result']}"
        for s in context.completed_steps
    ])
    
    result = agent_fn(
        task=step,
        prior_work=history,
        shared_state=context.shared_state,
    )
    
    context.completed_steps.append({
        "step": step,
        "result": result,
        "agent": agent_fn.__name__,
    })
    
    return result

# Option 3: Shared database / cache (for truly parallel agents)
import redis

r = redis.Redis()

def write_agent_result(task_id: str, agent_id: str, result: str):
    r.setex(f"agent:{task_id}:{agent_id}", 3600, result)

def read_agent_result(task_id: str, agent_id: str) -> str | None:
    result = r.get(f"agent:{task_id}:{agent_id}")
    return result.decode() if result else None
```

---

## Agent Handoffs

When one agent completes its scope and must pass to another specialist.

```python
@dataclass
class HandoffPackage:
    completed_by: str       # which agent completed this
    work_summary: str       # what was accomplished
    artifacts: dict         # files, data, code produced
    next_agent: str         # who should take over
    instructions: str       # what the next agent should do
    context: dict           # any state the next agent needs

def run_handoff_chain(initial_task: str, agents: list[str]) -> str:
    """Run a pipeline where each agent hands off to the next."""
    handoff = HandoffPackage(
        completed_by="system",
        work_summary="",
        artifacts={},
        next_agent=agents[0],
        instructions=initial_task,
        context={},
    )
    
    for agent_name in agents:
        agent = AGENT_REGISTRY[agent_name]
        handoff = agent.run(handoff)
        
        if handoff.next_agent not in agents:
            break  # Chain complete or routing to specialist
    
    return handoff.work_summary
```

---

## Parallel Agent Execution

```python
import asyncio

async def run_agents_parallel(tasks: list[dict]) -> list[str]:
    """Run multiple independent agents simultaneously."""
    
    async def run_single_agent(task_spec: dict) -> str:
        loop = asyncio.get_event_loop()
        # Run in thread pool to avoid blocking the event loop
        result = await loop.run_in_executor(
            None,
            lambda: client.messages.create(**task_spec).content[0].text
        )
        return result
    
    # All agents run simultaneously
    results = await asyncio.gather(*[
        run_single_agent(task) for task in tasks
    ], return_exceptions=True)
    
    # Handle individual agent failures
    return [
        r if not isinstance(r, Exception) else f"Agent failed: {str(r)}"
        for r in results
    ]

# Example: parallel research across 5 domains
research_tasks = [
    {
        "model": "claude-sonnet-4-6",
        "max_tokens": 2000,
        "messages": [{"role": "user", "content": f"Research domain: {domain}"}]
    }
    for domain in ["market", "technology", "competition", "regulation", "customer"]
]

results = asyncio.run(run_agents_parallel(research_tasks))
```

---

## Failure Handling in Multi-Agent Systems

```python
class AgentExecutor:
    def __init__(self, max_retries=2, timeout_seconds=120):
        self.max_retries = max_retries
        self.timeout = timeout_seconds
    
    async def run_with_fallback(self, task: SubTask, results: dict) -> TaskResult:
        for attempt in range(self.max_retries):
            try:
                result = await asyncio.wait_for(
                    execute_worker(task),
                    timeout=self.timeout,
                )
                
                if result.success:
                    return result
                
                # Worker returned failure — retry with more context
                task.description += f"\n\nPrevious attempt failed: {result.error}. Try a different approach."
            
            except asyncio.TimeoutError:
                if attempt == self.max_retries - 1:
                    return TaskResult(
                        task_id=task.id,
                        output="Task timed out after multiple attempts.",
                        success=False,
                        error="timeout",
                    )
        
        return TaskResult(task_id=task.id, output="", success=False, error="max_retries_exceeded")
    
    def handle_partial_failure(self, results: dict[str, TaskResult], required_tasks: list[str]) -> bool:
        """Returns True if we have enough results to proceed."""
        critical_failures = [
            task_id for task_id in required_tasks
            if task_id in results and not results[task_id].success
        ]
        return len(critical_failures) == 0
```

---

## Multi-Agent Design Checklist

- [ ] Orchestrator uses strongest model (Opus) — workers match task complexity
- [ ] Tasks broken into truly independent subtasks where possible
- [ ] Dependency graph resolved — parallel execution maximized
- [ ] State passed explicitly — no implicit shared memory
- [ ] Each agent given complete context for its task (no cross-agent lookups mid-task)
- [ ] Timeout set per agent call
- [ ] Retry logic with modified instructions on second attempt
- [ ] Partial failure handled — orchestrator gracefully handles worker failures
- [ ] Results aggregated before synthesis — orchestrator sees all worker outputs together
- [ ] Max concurrency bounded — don't spawn unbounded parallel agents
