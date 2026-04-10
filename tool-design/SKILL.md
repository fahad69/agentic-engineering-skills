---
name: tool-design
description: "Use this skill when defining tools for AI agents, writing tool schemas, designing the agentic tool loop, handling tool results and errors, implementing parallel tool calls, or when the user asks about function calling, tool_use, tool_result, tool_choice, stop_reason, JSON schema for tools, or how to make Claude call the right tool reliably."
---

# Tool Design — Agentic Engineering

## What Tools Are

Tools are the bridge between an LLM's reasoning and the real world. The LLM cannot send emails, query databases, run code, or call APIs on its own — tools give it that capability.

The contract: **you define what tools exist and what they do. The LLM decides when and how to call them. Your code executes them.**

The LLM never executes anything. It emits a structured request. Your code runs the operation. The result flows back into the conversation.

## Tool Schema — The Exact Format

```json
{
  "name": "search_orders",
  "description": "Search for orders by customer ID, status, or date range. Returns a list of matching orders with their IDs, status, total amount, and creation date. Use this when the user asks about their orders or when you need to look up order history. Does NOT return payment details or shipping addresses.",
  "input_schema": {
    "type": "object",
    "properties": {
      "customer_id": {
        "type": "string",
        "description": "The unique customer identifier (UUID format)"
      },
      "status": {
        "type": "string",
        "enum": ["pending", "confirmed", "shipped", "delivered", "cancelled"],
        "description": "Filter orders by status. Omit to return all statuses."
      },
      "from_date": {
        "type": "string",
        "description": "Start date filter in ISO 8601 format (YYYY-MM-DD). Inclusive."
      },
      "limit": {
        "type": "integer",
        "description": "Maximum number of orders to return. Default 10, max 50.",
        "minimum": 1,
        "maximum": 50
      }
    },
    "required": ["customer_id"]
  }
}
```

**Fields:**
- `name`: `^[a-zA-Z0-9_-]{1,64}$` — no spaces, no special chars
- `description`: the most important field — Claude decides when to call a tool based entirely on this
- `input_schema`: JSON Schema object — validates inputs before Claude sends them

## Writing Tool Descriptions That Work

The description is the most critical part. Claude decides whether and how to call a tool based entirely on it.

**Bad description:**
```
"Gets orders for a customer."
```

**Good description:**
```
"Search for orders by customer ID, status, or date range. Returns a list of matching orders
with their IDs, status, total amount, and creation date. Use this when the user asks about
their orders or when you need to look up order history. Does NOT return payment details or
shipping addresses. If you need payment info, use get_payment_details instead."
```

A good description answers:
- What does this tool do?
- When should Claude use it (and when should it NOT)?
- What does each parameter mean and how does it affect behavior?
- What does the response contain?
- What are the boundaries / what does it NOT do?

Minimum 3–4 sentences per tool. More for complex tools.

## Naming Tools

```python
# Namespaced by service — prevents ambiguity as tool count grows
"github_list_prs"
"github_create_issue"
"slack_send_message"
"db_query_users"
"db_insert_order"

# Group related operations into one tool with action param (fewer tools = less confusion)
# Instead of: create_pr, review_pr, merge_pr, close_pr
# Use one tool:
{
  "name": "github_pr",
  "description": "Manage pull requests. Actions: create, review, merge, close.",
  "input_schema": {
    "properties": {
      "action": { "type": "string", "enum": ["create", "review", "merge", "close"] },
      "pr_number": { "type": "integer" },
      ...
    }
  }
}
```

## The Tool Execution Loop

```python
import anthropic

client = anthropic.Anthropic()

def run_with_tools(messages, tools, system=""):
    while True:
        response = client.messages.create(
            model="claude-opus-4-6",
            max_tokens=4096,
            system=system,
            tools=tools,
            messages=messages,
        )
        
        # Append assistant response to message history
        messages.append({"role": "assistant", "content": response.content})
        
        if response.stop_reason == "end_turn":
            # Done — extract final text response
            return next(b.text for b in response.content if b.type == "text")
        
        if response.stop_reason == "tool_use":
            # Execute all tool calls in this response
            tool_results = []
            
            for block in response.content:
                if block.type != "tool_use":
                    continue
                
                try:
                    result = execute_tool(block.name, block.input)
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": str(result),
                    })
                except Exception as e:
                    # Return error to Claude — it will adapt
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": f"Error: {str(e)}",
                        "is_error": True,
                    })
            
            # tool_result blocks must come FIRST in the user message
            messages.append({"role": "user", "content": tool_results})
            continue
        
        # stop_sequence, max_tokens, refusal
        break
    
    return None
```

**Critical formatting rules:**
- `tool_result` blocks must come BEFORE any text in the user message content array
- `tool_result` must immediately follow the assistant message that contained `tool_use`
- Every `tool_use` block in a response must have a corresponding `tool_result`

## Parallel Tool Calls

Claude can call multiple tools in a single response. Execute them concurrently.

```python
# Claude's response with multiple tool calls:
# content: [
#   tool_use(id="t1", name="search_flights", input={...}),
#   tool_use(id="t2", name="search_hotels", input={...}),
#   tool_use(id="t3", name="get_exchange_rate", input={...}),
# ]

import asyncio

async def execute_tool_async(block):
    result = await run_in_executor(execute_tool, block.name, block.input)
    return {
        "type": "tool_result",
        "tool_use_id": block.id,
        "content": str(result),
    }

# Execute all in parallel
tool_blocks = [b for b in response.content if b.type == "tool_use"]
tool_results = await asyncio.gather(*[execute_tool_async(b) for b in tool_blocks])
```

Never execute parallel tool calls sequentially — it multiplies latency unnecessarily.

## Handling Tool Errors

Return structured error messages — Claude reads them and adapts.

```python
# Transient error — Claude will retry
{
    "type": "tool_result",
    "tool_use_id": block.id,
    "content": "Error: Database connection timeout. The query can be retried.",
    "is_error": True,
}

# Permanent error — Claude won't retry, will inform user
{
    "type": "tool_result",
    "tool_use_id": block.id,
    "content": "Error: Order OD-123 not found. It may have been deleted or the ID is incorrect.",
    "is_error": True,
}

# Rate limit — Claude knows to wait
{
    "type": "tool_result",
    "tool_use_id": block.id,
    "content": "Error: Rate limit exceeded. Retry after 60 seconds.",
    "is_error": True,
}
```

Write instructive error messages. Claude uses them to decide next steps.

## Controlling When Claude Uses Tools

```python
# Default — Claude decides
tool_choice = {"type": "auto"}

# Force Claude to use at least one tool
tool_choice = {"type": "any"}

# Force a specific tool
tool_choice = {"type": "tool", "name": "search_orders"}

# Prevent any tool use
tool_choice = {"type": "none"}
```

## Strict Tool Use — Guaranteed Schema Conformance

```python
tools = [
    {
        "name": "create_order",
        "description": "...",
        "input_schema": { ... },
        "strict": True,  # Tool inputs ALWAYS match schema exactly
    }
]
```

Use `strict: True` when you need guaranteed schema conformance — prevents missing required fields and type mismatches. Essential for downstream systems that cannot handle malformed input.

## Tool Response Design

Return only high-signal information. Bloated responses waste context and slow the agent.

```python
# Bad — returns everything, wastes context
def get_user(user_id):
    user = db.query("SELECT * FROM users WHERE id = $1", user_id)
    return user  # includes internal fields, audit fields, 50 columns

# Good — return what Claude needs to reason about next steps
def get_user(user_id):
    user = db.query("SELECT id, email, name, status, plan FROM users WHERE id = $1", user_id)
    return {
        "id": user.id,
        "email": user.email,
        "name": user.name,
        "status": user.status,
        "plan": user.plan,
    }
```

Rules for tool responses:
- Return semantic identifiers (UUIDs, slugs) not opaque internal keys
- Include only fields needed for the next decision
- Include enough context for Claude to verify correctness
- Keep responses under 10KB where possible (long responses fill context fast)

## Tool Security

Every tool call is untrusted input — Claude generates the arguments based on user input.

```python
def execute_tool(name, input):
    # Validate tool name exists
    if name not in REGISTERED_TOOLS:
        raise ToolNotFoundError(f"Unknown tool: {name}")
    
    tool = REGISTERED_TOOLS[name]
    
    # Validate input against schema (don't trust Claude's output)
    validate_schema(input, tool.input_schema)
    
    # Apply authorization — the agent's user must have permission
    if not current_user.can_use_tool(name):
        raise ToolForbiddenError(f"User not authorized to use tool: {name}")
    
    # Execute with timeout
    return timeout(tool.execute, input, seconds=30)
```

Never pass tool arguments directly to shell commands, SQL queries as strings, or file paths without sanitization.

## Tool Design Checklist

- [ ] Description answers: what, when, when NOT, what it returns, what it doesn't
- [ ] Name is namespaced and descriptive
- [ ] Required vs optional params correctly marked
- [ ] `enum` used for fields with fixed valid values
- [ ] Response returns only what Claude needs for next step
- [ ] Error messages are instructive (tell Claude what to try next)
- [ ] Parallel calls execute concurrently in your code
- [ ] `strict: true` for downstream systems that need guaranteed schema
- [ ] Authorization check before executing each tool
- [ ] Timeout set on every tool execution
