---
name: ai-native-backend
description: "Use this skill when designing backend systems purpose-built to serve AI agents, building APIs that agents consume, implementing agent session management, designing idempotent agent-friendly APIs, handling long-running agentic tasks asynchronously, building agent gateways, or when the user asks about backends for AI, agent-facing API design, streaming responses for agents, agent state persistence, agent task queues, webhook callbacks for agents, or how to architect infrastructure for AI-first applications."
---

# AI-Native Backend — Agentic Engineering

## What Makes a Backend AI-Native

A traditional backend serves humans via UIs. An AI-native backend serves agents programmatically. The requirements are fundamentally different.

```
Traditional backend:              AI-native backend:
  User clicks → HTTP request        Agent decides → API call (often many)
  Short sessions (seconds)          Long sessions (minutes to hours)
  Predictable request patterns      Burst + parallel calls, unpredictable
  UI hides complexity               Agent needs structured, semantic data
  Forgiving (user retries)          Idempotent (agent may retry exact call)
  Stateless preferred               Agent state must persist across calls
  Simple errors ("Something broke") Actionable errors ("Retry with X changed")
```

---

## Agent Session Management

Agents work across multiple API calls that form a single logical session. Your backend must track this.

```python
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from uuid import uuid4

@dataclass
class AgentSession:
    session_id: str       = field(default_factory=lambda: str(uuid4()))
    agent_id: str         = ""          # which agent type
    user_id: str          = ""          # which user authorized this
    task: str             = ""          # the task being worked on
    state: str            = "active"    # active | paused | completed | failed
    
    # Context the agent needs across calls
    working_memory: dict  = field(default_factory=dict)
    tool_call_count: int  = 0
    
    # Budget tracking
    max_tool_calls: int   = 50
    max_duration_minutes: int = 30
    
    # Timestamps
    created_at: datetime  = field(default_factory=datetime.utcnow)
    last_active_at: datetime = field(default_factory=datetime.utcnow)
    expires_at: datetime  = field(default_factory=lambda: datetime.utcnow() + timedelta(hours=1))

# Session store (Redis for distributed agents)
class AgentSessionStore:
    def __init__(self, redis_client):
        self.r = redis_client
        self.ttl = 3600  # 1 hour
    
    def create(self, session: AgentSession) -> str:
        key = f"agent_session:{session.session_id}"
        self.r.setex(key, self.ttl, session.model_dump_json())
        return session.session_id
    
    def get(self, session_id: str) -> AgentSession | None:
        data = self.r.get(f"agent_session:{session_id}")
        return AgentSession.model_validate_json(data) if data else None
    
    def update(self, session: AgentSession):
        key = f"agent_session:{session.session_id}"
        session.last_active_at = datetime.utcnow()
        self.r.setex(key, self.ttl, session.model_dump_json())
    
    def expire_stale_sessions(self):
        # Called by background job every 5 minutes
        # Redis TTL handles this automatically — sessions auto-expire
        pass
```

---

## Idempotent Agent-Friendly APIs

Agents retry on network errors. Every mutation endpoint must be idempotent.

```python
# Idempotency key: agent generates it, includes it on every request
# If the same operation is submitted twice, return the same result

from fastapi import FastAPI, Header, HTTPException
from functools import wraps

app = FastAPI()

class IdempotencyStore:
    def __init__(self, redis):
        self.r = redis
    
    def get_cached(self, key: str):
        result = self.r.get(f"idempotency:{key}")
        return json.loads(result) if result else None
    
    def cache(self, key: str, result: dict, ttl_seconds: int = 86400):
        self.r.setex(f"idempotency:{key}", ttl_seconds, json.dumps(result))

idempotency_store = IdempotencyStore(redis_client)

@app.post("/bookings")
async def create_booking(
    booking_request: BookingRequest,
    idempotency_key: str = Header(alias="Idempotency-Key"),
):
    # Check if this request was already processed
    cached = idempotency_store.get_cached(idempotency_key)
    if cached:
        return cached  # Return exact same response — agent gets consistent result
    
    # Process the booking
    booking = await booking_service.create(booking_request)
    
    result = {
        "booking_id": booking.id,
        "status": booking.status,
        "created_at": booking.created_at.isoformat(),
    }
    
    # Cache the result — same request → same response forever
    idempotency_store.cache(idempotency_key, result)
    
    return result
```

---

## Async Task Pattern for Long-Running Agent Operations

Agents should not wait synchronously for operations that take >5 seconds.

```python
# Pattern: Submit → Poll / Webhook callback
from enum import Enum

class TaskStatus(Enum):
    PENDING   = "pending"
    RUNNING   = "running"
    COMPLETED = "completed"
    FAILED    = "failed"

# 1. Submit the task — immediate response with task_id
@app.post("/tasks")
async def submit_task(request: TaskRequest):
    task_id = str(uuid4())
    
    # Enqueue for background processing
    await task_queue.enqueue({
        "task_id": task_id,
        "type": request.task_type,
        "input": request.input,
        "callback_url": request.callback_url,  # Agent-provided webhook
    })
    
    return {
        "task_id": task_id,
        "status": "pending",
        "poll_url": f"/tasks/{task_id}",
        "estimated_seconds": estimate_duration(request.task_type),
    }

# 2. Poll endpoint — agent checks status
@app.get("/tasks/{task_id}")
async def get_task(task_id: str):
    task = await task_store.get(task_id)
    if not task:
        raise HTTPException(404, "Task not found")
    
    response = {
        "task_id": task_id,
        "status": task.status,
        "created_at": task.created_at,
        "updated_at": task.updated_at,
    }
    
    if task.status == TaskStatus.COMPLETED:
        response["result"] = task.result
    
    if task.status == TaskStatus.FAILED:
        response["error"] = task.error
        response["retry_after_seconds"] = 30 if task.is_retryable else None
    
    return response

# 3. Webhook callback — push result to agent when done
async def notify_agent(task, callback_url: str):
    payload = {
        "task_id": task.task_id,
        "status": task.status.value,
        "result": task.result if task.status == TaskStatus.COMPLETED else None,
        "error": task.error if task.status == TaskStatus.FAILED else None,
    }
    
    async with httpx.AsyncClient() as client:
        await client.post(callback_url, json=payload, timeout=10)
```

---

## Streaming Responses for Agents

When agents need real-time output (live code generation, step-by-step reasoning), stream it.

```python
from fastapi.responses import StreamingResponse
import anthropic

client = anthropic.Anthropic()

@app.post("/generate/stream")
async def stream_generation(request: GenerateRequest):
    async def event_stream():
        with client.messages.stream(
            model="claude-sonnet-4-6",
            max_tokens=4096,
            messages=[{"role": "user", "content": request.prompt}],
        ) as stream:
            for text in stream.text_stream:
                # Server-Sent Events format
                yield f"data: {json.dumps({'text': text})}\n\n"
            
            # Send final metadata
            final = stream.get_final_message()
            yield f"data: {json.dumps({'done': True, 'usage': {'input': final.usage.input_tokens, 'output': final.usage.output_tokens}})}\n\n"
    
    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",  # Disable nginx buffering
        },
    )
```

---

## Agent Gateway — Centralized Control Plane

A gateway is a single entry point that all agents use to call your APIs. It enforces policy uniformly.

```python
class AgentGateway:
    """Single entry point for all agent API calls. Enforces policy, tracks usage."""
    
    def __init__(self, auth_service, rate_limiter, audit_log, circuit_breakers):
        self.auth = auth_service
        self.rate_limiter = rate_limiter
        self.audit = audit_log
        self.breakers = circuit_breakers
    
    async def call(
        self,
        agent_id: str,
        session_id: str,
        tool_name: str,
        tool_input: dict,
    ) -> dict:
        # 1. Authenticate the agent
        agent = await self.auth.verify_agent(agent_id)
        
        # 2. Authorize the tool call
        if not agent.can_call(tool_name):
            raise PermissionError(f"Agent {agent_id} not authorized for {tool_name}")
        
        # 3. Rate limit
        allowed = await self.rate_limiter.check(agent_id, tool_name)
        if not allowed:
            raise RateLimitError(f"Rate limit exceeded for {agent_id}")
        
        # 4. Check circuit breaker
        if self.breakers.is_open(tool_name):
            raise ServiceUnavailableError(f"{tool_name} is temporarily unavailable")
        
        # 5. Audit log (before execution)
        await self.audit.log_call(agent_id, session_id, tool_name, tool_input)
        
        # 6. Execute
        try:
            result = await execute_tool(tool_name, tool_input)
            await self.audit.log_result(agent_id, session_id, tool_name, result, success=True)
            return result
        
        except Exception as e:
            self.breakers.record_failure(tool_name)
            await self.audit.log_result(agent_id, session_id, tool_name, {}, success=False, error=str(e))
            raise
```

---

## Agent-Friendly Error Responses

Agents read error messages and adapt. Write errors that tell the agent what to do next.

```python
# Standard error envelope for agents
def agent_error(code: str, message: str, retry_strategy: dict = None) -> dict:
    return {
        "error": {
            "code": code,
            "message": message,
            "retry": retry_strategy,
            "docs": f"/docs/errors#{code.lower()}",
        }
    }

# Examples:
AGENT_ERRORS = {
    "RATE_LIMITED": agent_error(
        "RATE_LIMITED",
        "Too many requests. Wait before retrying.",
        retry_strategy={"after_seconds": 60, "strategy": "wait_and_retry"},
    ),
    "NOT_FOUND": agent_error(
        "NOT_FOUND",
        "Resource does not exist. Do not retry — use search to find the correct ID.",
        retry_strategy={"strategy": "do_not_retry"},
    ),
    "VALIDATION_ERROR": agent_error(
        "VALIDATION_ERROR",
        "Input validation failed. Fix the input parameters and retry.",
        retry_strategy={"strategy": "fix_and_retry"},
    ),
    "CONFLICT": agent_error(
        "CONFLICT",
        "A booking with this idempotency key already exists. Use GET to retrieve it.",
        retry_strategy={"strategy": "fetch_existing"},
    ),
    "SERVICE_UNAVAILABLE": agent_error(
        "SERVICE_UNAVAILABLE",
        "Downstream service is temporarily unavailable. Retry with exponential backoff.",
        retry_strategy={"after_seconds": 30, "strategy": "exponential_backoff", "max_retries": 3},
    ),
}
```

---

## Agent Rate Limiting

Agents can make burst requests. Rate limits must account for this pattern.

```python
# Per-agent rate limits (more lenient than per-IP)
AGENT_RATE_LIMITS = {
    "default": {
        "requests_per_second": 10,    # burst
        "requests_per_minute": 300,   # sustained
        "requests_per_hour": 3000,    # daily budget
    },
    "premium": {
        "requests_per_second": 50,
        "requests_per_minute": 1000,
        "requests_per_hour": 20000,
    },
}

# Sliding window rate limiter
async def check_rate_limit(agent_id: str, tier: str = "default") -> bool:
    limits = AGENT_RATE_LIMITS[tier]
    windows = [
        ("1s", 1, limits["requests_per_second"]),
        ("1m", 60, limits["requests_per_minute"]),
        ("1h", 3600, limits["requests_per_hour"]),
    ]
    
    for window_name, window_seconds, max_requests in windows:
        key = f"rate:{agent_id}:{window_name}"
        count = await redis.incr(key)
        if count == 1:
            await redis.expire(key, window_seconds)
        if count > max_requests:
            return False
    
    return True
```

---

## AI-Native Backend Checklist

- [ ] Every mutation endpoint is idempotent (Idempotency-Key header support)
- [ ] Agent sessions persist across multiple API calls
- [ ] Long-running operations use async task pattern (submit → poll / webhook)
- [ ] Streaming endpoints available for real-time output
- [ ] Agent gateway enforces auth, authz, rate limits, circuit breakers centrally
- [ ] Error responses include retry strategy and actionable next steps
- [ ] Rate limits configured per-agent (burst-aware), not just per-IP
- [ ] Session budget tracking: max tool calls, max duration
- [ ] Full audit log of every agent API call
- [ ] Tool responses return semantic data only (no internal IDs, no raw DB rows)
- [ ] Health endpoint includes downstream dependency status (for agent circuit breaker decisions)
