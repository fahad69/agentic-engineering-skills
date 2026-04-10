# Agentic Engineering Skills

Claude Code skills for building production-grade AI agents and agentic systems — from architecture to deployment.

## Install All Skills

```bash
npx skills install fahad69/agentic-engineering-skills
```

## Install Individual Skills

```bash
# Master skill (all agentic engineering topics)
npx skills install fahad69/agentic-engineering-skills/agentic-engineering

# Agent architecture and patterns
npx skills install fahad69/agentic-engineering-skills/agent-architecture

# Tool design and function calling
npx skills install fahad69/agentic-engineering-skills/tool-design

# Agent memory systems and RAG
npx skills install fahad69/agentic-engineering-skills/agent-memory

# LLM model selection, caching, token optimization
npx skills install fahad69/agentic-engineering-skills/llm-infrastructure

# Multi-agent coordination and orchestration
npx skills install fahad69/agentic-engineering-skills/multi-agent-systems

# Agent safety, guardrails, human-in-the-loop
npx skills install fahad69/agentic-engineering-skills/agent-safety

# Agent observability, tracing, cost tracking
npx skills install fahad69/agentic-engineering-skills/agent-observability

# Prompt engineering for agents
npx skills install fahad69/agentic-engineering-skills/prompt-engineering

# AI-native backend design
npx skills install fahad69/agentic-engineering-skills/ai-native-backend
```

## What's Included

| Skill | What You Get |
|-------|-------------|
| `agentic-engineering` | Complete agentic engineering reference — all topics |
| `agent-architecture` | Workflows vs agents, 5 patterns, agentic loop, stopping conditions |
| `tool-design` | Tool schemas, descriptions, parallel calls, error handling, security |
| `agent-memory` | In-context, RAG, episodic memory, vector DBs, retrieval strategies |
| `llm-infrastructure` | Model tiers, prompt caching, context budgets, retry logic, cost tracking |
| `multi-agent-systems` | Orchestrator-workers, subagent spawning, parallel agents, state passing |
| `agent-safety` | Minimal footprint, reversibility, HITL approval, stopping conditions, sandboxing |
| `agent-observability` | LLM traces, tool spans, 4 golden metrics, trace replay, failure debugging |
| `prompt-engineering` | System prompts, few-shot, chain-of-thought, structured output, injection defense |
| `ai-native-backend` | Idempotency, async tasks, agent sessions, gateway, streaming, agent-friendly errors |

## Who These Skills Are For

These skills are for engineers building:
- AI agents that use tools to accomplish tasks
- Multi-agent systems that coordinate across specialized models
- Production backends designed to serve AI agents
- RAG systems for agent knowledge retrieval
- Agentic workflows with safety and observability built in

## Usage in Claude Code

After installing, Claude Code automatically uses the relevant skill based on your task. You can also reference skills explicitly:

```
Use the agent-architecture skill to design a multi-step research agent.
```

```
Use the agent-safety skill to add guardrails to my agent.
```
