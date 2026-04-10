---
name: ai-native-backend
description: "Use this skill when designing backend systems purpose-built to serve AI agents, building APIs that agents consume, implementing agent session management, designing idempotent agent-friendly APIs, handling long-running agentic tasks asynchronously, building agent gateways, designing databases for agent state, securing agent APIs with JWT and API keys, validating agent inputs, setting up background jobs for agents, or when the user asks about backends for AI, agent-facing API design, streaming responses for agents, agent state persistence, agent task queues, webhook callbacks for agents, database schema for agents, auth for agent APIs, or how to architect infrastructure for AI-first applications."
---

# AI-Native Backend — Agentic Engineering

## What Makes a Backend AI-Native

A traditional backend serves humans via UIs. An AI-native backend serves agents programmatically — it applies all the fundamentals of backend engineering, then adds agent-specific patterns on top.

```
Foundation (applies to all backends):
  HTTP · Routing · Auth · Validation · Architecture Layers
  Databases · Caching · Task Queues · Security · Observability

AI-Native Layer (agent-specific additions):
  Agent Sessions · Idempotency · Async Task Pattern
  Streaming · Agent Gateway · Agent-Friendly Errors · Agent Rate Limits
```

---

## 1. Architecture Layers for Agent Systems

Three-layer separation. The same rule applies whether you serve humans or agents.

```
Controller (HTTP in/out)   →   AgentService (business logic)   →   Repository (data access)
```

```python
# Controller — HTTP only. No business logic.
@app.post("/agent/sessions")
async def create_session(
    request: CreateSessionRequest,
    current_user: User = Depends(get_current_user),
):
    session = await agent_service.create_session(
        user_id=current_user.id,
        agent_type=request.agent_type,
        task=request.task,
    )
    return SessionResponse.from_domain(session)

# Service — all business logic. No HTTP awareness.
class AgentService:
    async def create_session(self, user_id: str, agent_type: str, task: str) -> AgentSession:
        # Validate budget
        if not await self.billing.has_quota(user_id):
            raise QuotaExceededError("Monthly agent quota reached")
        
        session = AgentSession(user_id=user_id, agent_type=agent_type, task=task)
        await self.session_repo.save(session)
        await self.audit_log.record("session_created", session_id=session.id, user_id=user_id)
        return session

# Repository — data access only. No business logic.
class AgentSessionRepository:
    async def save(self, session: AgentSession):
        await self.db.execute(
            "INSERT INTO agent_sessions (id, user_id, agent_type, task, state, created_at) VALUES ($1,$2,$3,$4,$5,$6)",
            session.id, session.user_id, session.agent_type, session.task, session.state, session.created_at,
        )
    
    async def get(self, session_id: str) -> AgentSession | None:
        row = await self.db.fetchrow("SELECT * FROM agent_sessions WHERE id = $1", session_id)
        return AgentSession.from_row(row) if row else None
```

---

## 2. Database Schema for Agent State

```sql
-- Agent sessions
CREATE TABLE agent_sessions (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id         UUID NOT NULL REFERENCES users(id),
    agent_type      VARCHAR(100) NOT NULL,
    task            TEXT NOT NULL,
    state           VARCHAR(50) NOT NULL DEFAULT 'active'
                    CHECK (state IN ('active', 'paused', 'completed', 'failed', 'expired')),
    working_memory  JSONB DEFAULT '{}',
    tool_call_count INTEGER NOT NULL DEFAULT 0,
    total_tokens    INTEGER NOT NULL DEFAULT 0,
    total_cost_usd  NUMERIC(10, 6) NOT NULL DEFAULT 0,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    expires_at      TIMESTAMPTZ NOT NULL DEFAULT NOW() + INTERVAL '1 hour'
);

CREATE INDEX ON agent_sessions (user_id);
CREATE INDEX ON agent_sessions (state) WHERE state = 'active';
CREATE INDEX ON agent_sessions (expires_at) WHERE state = 'active'; -- for expiry cleanup job

-- Agent task queue
CREATE TABLE agent_tasks (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    session_id      UUID REFERENCES agent_sessions(id),
    user_id         UUID NOT NULL REFERENCES users(id),
    task_type       VARCHAR(100) NOT NULL,
    input           JSONB NOT NULL,
    status          VARCHAR(50) NOT NULL DEFAULT 'pending'
                    CHECK (status IN ('pending', 'running', 'completed', 'failed', 'dead')),
    result          JSONB,
    error           TEXT,
    attempt_count   INTEGER NOT NULL DEFAULT 0,
    max_attempts    INTEGER NOT NULL DEFAULT 3,
    callback_url    TEXT,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    completed_at    TIMESTAMPTZ
);

CREATE INDEX ON agent_tasks (status, created_at) WHERE status = 'pending';
CREATE INDEX ON agent_tasks (session_id);

-- Episodic memory (agent learns from past actions)
CREATE TABLE agent_episodes (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id         UUID NOT NULL REFERENCES users(id),
    agent_type      VARCHAR(100) NOT NULL,
    action_type     VARCHAR(100) NOT NULL,
    action_input    JSONB NOT NULL,
    action_output   JSONB,
    outcome         VARCHAR(50) NOT NULL CHECK (outcome IN ('success', 'failure', 'partial')),
    context_summary TEXT,
    embedding       vector(1024),   -- pgvector for semantic retrieval
    tags            TEXT[],
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX ON agent_episodes (user_id, outcome);
CREATE INDEX ON agent_episodes USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100);

-- Idempotency keys
CREATE TABLE idempotency_keys (
    key             VARCHAR(255) PRIMARY KEY,
    user_id         UUID NOT NULL REFERENCES users(id),
    response_body   JSONB NOT NULL,
    status_code     INTEGER NOT NULL,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    expires_at      TIMESTAMPTZ NOT NULL DEFAULT NOW() + INTERVAL '24 hours'
);

CREATE INDEX ON idempotency_keys (expires_at); -- for cleanup
```

---

## 3. Authentication for Agent APIs

Agents authenticate differently from browsers. Two patterns:

```python
# Pattern 1: JWT — for user-authorized agents (user logged in, agent acts on their behalf)
import jwt
from fastapi import Depends, HTTPException, Header
from fastapi.security import HTTPBearer

security = HTTPBearer()

async def get_current_user(credentials = Depends(security)) -> User:
    try:
        payload = jwt.decode(
            credentials.credentials,
            SECRET_KEY,
            algorithms=["HS256"],
        )
        user_id = payload.get("sub")
        if not user_id:
            raise HTTPException(401, "Invalid token")
        
        user = await user_repo.get(user_id)
        if not user:
            raise HTTPException(401, "User not found")
        
        return user
    
    except jwt.ExpiredSignatureError:
        raise HTTPException(401, "Token expired")
    except jwt.InvalidTokenError:
        raise HTTPException(401, "Invalid token")

# Pattern 2: API Key — for service-to-service agent calls (no human session)
async def get_agent_identity(x_api_key: str = Header(alias="X-API-Key")) -> AgentIdentity:
    agent = await agent_key_repo.get_by_key(hash_key(x_api_key))
    if not agent or not agent.is_active:
        raise HTTPException(401, "Invalid or inactive API key")
    
    return agent

# Always check authorization too — who owns this resource?
async def verify_session_ownership(session_id: str, user: User) -> AgentSession:
    session = await session_repo.get(session_id)
    if not session:
        raise HTTPException(404, "Session not found")
    if session.user_id != user.id:
        raise HTTPException(403, "Not authorized to access this session")
    return session
```

---

## 4. Input Validation at API Boundaries

Validate everything before it reaches business logic. Never trust agent-generated or user-provided input.

```python
from pydantic import BaseModel, Field, validator
from uuid import UUID

class CreateSessionRequest(BaseModel):
    agent_type: str = Field(..., pattern=r"^[a-z_]{3,50}$")
    task: str = Field(..., min_length=5, max_length=10_000)
    max_iterations: int = Field(default=20, ge=1, le=100)
    callback_url: str | None = Field(default=None)
    
    @validator("callback_url")
    def validate_callback_url(cls, v):
        if v is None:
            return v
        if not v.startswith("https://"):
            raise ValueError("Callback URL must use HTTPS")
        return v
    
    @validator("task")
    def no_injection_patterns(cls, v):
        # Basic sanity check — LLMs can generate weird inputs
        forbidden = ["<script>", "javascript:", "data:", "vbscript:"]
        for pattern in forbidden:
            if pattern.lower() in v.lower():
                raise ValueError(f"Forbidden pattern in task: {pattern}")
        return v

class ToolCallRequest(BaseModel):
    session_id: UUID
    tool_name: str = Field(..., pattern=r"^[a-zA-Z0-9_]{1,64}$")
    tool_input: dict = Field(..., max_length=100_000)  # prevent huge payloads
    idempotency_key: str = Field(..., min_length=16, max_length=255)

# Set max body size at the app level — prevent DoS
app = FastAPI()
app.add_middleware(ContentSizeLimitMiddleware, max_content_size=10 * 1024 * 1024)  # 10MB
```

---

## 5. Agent Session Management

```python
# Redis for fast session access (agents call frequently)
class AgentSessionStore:
    def __init__(self, redis, db):
        self.redis = redis
        self.db = db
        self.ttl = 3600  # 1 hour
    
    async def get(self, session_id: str) -> AgentSession | None:
        # Try Redis first (hot path)
        cached = await self.redis.get(f"session:{session_id}")
        if cached:
            return AgentSession.model_validate_json(cached)
        
        # Fall back to DB (cold path)
        session = await self.db.fetch_session(session_id)
        if session:
            await self.redis.setex(f"session:{session_id}", self.ttl, session.model_dump_json())
        return session
    
    async def update(self, session: AgentSession):
        # Write-through: update both DB and cache
        await self.db.update_session(session)
        await self.redis.setex(f"session:{session.id}", self.ttl, session.model_dump_json())
    
    async def enforce_budget(self, session: AgentSession) -> None:
        if session.tool_call_count >= session.max_tool_calls:
            raise SessionBudgetExceeded("Tool call limit reached")
        if session.total_cost_usd >= session.max_cost_usd:
            raise SessionBudgetExceeded("Cost limit reached")
        from datetime import datetime, timezone
        if datetime.now(timezone.utc) > session.expires_at:
            raise SessionExpired("Session has expired")
```

---

## 6. Idempotent API Design

Agents retry on network errors. Every mutation must be idempotent.

```python
from functools import wraps

def idempotent(ttl_seconds: int = 86400):
    """Decorator: same Idempotency-Key returns same response."""
    def decorator(fn):
        @wraps(fn)
        async def wrapper(*args, idempotency_key: str = Header(alias="Idempotency-Key"), **kwargs):
            # Check cache
            cached = await idempotency_store.get(idempotency_key)
            if cached:
                return JSONResponse(content=cached["body"], status_code=cached["status"])
            
            # Execute
            response = await fn(*args, **kwargs)
            
            # Cache result
            await idempotency_store.set(
                key=idempotency_key,
                body=response,
                status=200,
                ttl=ttl_seconds,
            )
            return response
        return wrapper
    return decorator

@app.post("/agent/tool-calls")
@idempotent(ttl_seconds=86400)
async def execute_tool(request: ToolCallRequest, user: User = Depends(get_current_user)):
    session = await verify_session_ownership(str(request.session_id), user)
    return await agent_service.execute_tool(session, request.tool_name, request.tool_input)
```

---

## 7. Async Task Pattern for Long Operations

Agents should not block waiting for operations that take >5 seconds.

```python
# Submit — immediate response with task_id
@app.post("/agent/tasks", status_code=202)
async def submit_task(request: TaskRequest, user: User = Depends(get_current_user)):
    task = await task_service.create(
        user_id=user.id,
        task_type=request.task_type,
        input=request.input,
        callback_url=request.callback_url,
    )
    return {"task_id": task.id, "status": "pending", "poll_url": f"/agent/tasks/{task.id}"}

# Poll — agent checks status
@app.get("/agent/tasks/{task_id}")
async def get_task(task_id: UUID, user: User = Depends(get_current_user)):
    task = await task_repo.get(str(task_id))
    if not task or task.user_id != user.id:
        raise HTTPException(404, "Task not found")
    
    return {
        "task_id": task.id,
        "status": task.status,
        "result": task.result if task.status == "completed" else None,
        "error": task.error if task.status == "failed" else None,
        "retry_after": 30 if task.status == "failed" and task.attempt_count < task.max_attempts else None,
    }

# Background worker — processes tasks from queue
async def task_worker():
    while True:
        task = await task_queue.dequeue()
        if not task:
            await asyncio.sleep(1)
            continue
        
        try:
            result = await execute_agent_task(task)
            await task_repo.mark_completed(task.id, result)
            if task.callback_url:
                await notify_callback(task.callback_url, task.id, "completed", result)
        
        except Exception as e:
            attempt = task.attempt_count + 1
            if attempt >= task.max_attempts:
                await task_repo.mark_dead(task.id, str(e))
            else:
                # Exponential backoff retry
                delay = 2 ** attempt
                await task_repo.mark_failed_retry(task.id, str(e), retry_after_seconds=delay)
```

---

## 8. Agent Gateway — Centralized Control Plane

```python
class AgentGateway:
    """All agent API calls flow through here. Enforces policy uniformly."""
    
    async def call(self, agent_id: str, session_id: str, tool_name: str, tool_input: dict) -> dict:
        # 1. Auth
        agent = await self.auth.verify(agent_id)
        
        # 2. Authz — does this agent have permission for this tool?
        if tool_name not in agent.allowed_tools:
            raise HTTPException(403, f"Agent not authorized for tool: {tool_name}")
        
        # 3. Rate limit
        if not await self.rate_limiter.allow(agent_id, tool_name):
            raise HTTPException(429, "Rate limit exceeded. Retry after 60 seconds.")
        
        # 4. Circuit breaker
        if self.breaker.is_open(tool_name):
            raise HTTPException(503, f"{tool_name} temporarily unavailable. Retry after 30 seconds.")
        
        # 5. Validate input schema
        validate_tool_input(tool_name, tool_input)
        
        # 6. Audit
        await self.audit.log(agent_id, session_id, tool_name, tool_input)
        
        # 7. Execute with timeout
        try:
            result = await asyncio.wait_for(execute_tool(tool_name, tool_input), timeout=30)
            self.breaker.record_success(tool_name)
            return result
        except asyncio.TimeoutError:
            self.breaker.record_failure(tool_name)
            raise HTTPException(504, f"{tool_name} timed out. Retry with simpler input.")
        except Exception as e:
            self.breaker.record_failure(tool_name)
            raise
```

---

## 9. Security for Agent APIs

```python
# SQL injection — parameterized queries always (agents generate dynamic inputs)
async def search_agent_logs(session_id: str, action_type: str):
    return await db.fetch(
        "SELECT * FROM agent_episodes WHERE user_id = $1 AND action_type = $2",
        session_id, action_type,  # parameterized — never string interpolation
    )

# Path traversal — agents may generate file paths
def safe_path(base_dir: str, agent_path: str) -> str:
    resolved = os.path.abspath(os.path.join(base_dir, agent_path))
    if not resolved.startswith(os.path.abspath(base_dir)):
        raise ValueError("Path traversal detected")
    return resolved

# Security headers — set on every response
@app.middleware("http")
async def security_headers(request, call_next):
    response = await call_next(request)
    response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Content-Security-Policy"] = "default-src 'self'"
    return response

# Never log: user tasks (may contain PII), tool outputs (may contain secrets), API keys
def log_safely(session: AgentSession):
    return {
        "session_id": session.id,
        "agent_type": session.agent_type,
        "state": session.state,
        "tool_call_count": session.tool_call_count,
        # NOT: task (user input), working_memory (may have secrets)
    }
```

---

## 10. Background Jobs for Agent Infrastructure

```python
# Middleware pipeline order (same rules as any backend)
# Request ID → Security Headers → CORS → Logging → Body Parser → Rate Limit → Auth → Handler → Error Handler

# Background jobs schedule
BACKGROUND_JOBS = {
    "expire_stale_sessions": {
        "schedule": "*/5 * * * *",  # every 5 minutes
        "query": "UPDATE agent_sessions SET state = 'expired' WHERE state = 'active' AND expires_at < NOW()",
    },
    "retry_failed_tasks": {
        "schedule": "*/1 * * * *",  # every minute
        "query": "SELECT * FROM agent_tasks WHERE status = 'failed' AND attempt_count < max_attempts AND updated_at < NOW() - INTERVAL '30 seconds'",
    },
    "cleanup_idempotency_keys": {
        "schedule": "0 * * * *",   # every hour
        "query": "DELETE FROM idempotency_keys WHERE expires_at < NOW()",
    },
    "purge_old_episodes": {
        "schedule": "0 3 * * *",   # daily at 3am
        "query": "DELETE FROM agent_episodes WHERE created_at < NOW() - INTERVAL '90 days'",
    },
}

# Graceful shutdown — agent workers finish current task before stopping
async def shutdown_handler():
    print("Shutdown signal received. Draining agent workers...")
    worker_accepting_new_tasks = False  # Stop taking new tasks
    await asyncio.wait_for(wait_for_in_flight_tasks(), timeout=60)
    await close_db_pool()
    await close_redis()
    print("Shutdown complete.")
```

---

## 11. Agent-Friendly Error Responses

Write errors that tell the agent what to do next — agents read them and adapt.

```python
HTTP_STATUS_MAP = {
    "VALIDATION_ERROR":    (422, "Fix the input parameters and retry."),
    "NOT_FOUND":           (404, "Resource does not exist. Do not retry — search for the correct ID."),
    "UNAUTHORIZED":        (401, "Authentication required. Include a valid Bearer token."),
    "FORBIDDEN":           (403, "Permission denied. You don't have access to this resource."),
    "RATE_LIMITED":        (429, "Too many requests. Wait 60 seconds before retrying."),
    "CONFLICT":            (409, "Resource already exists. Use GET to retrieve it."),
    "SERVICE_UNAVAILABLE": (503, "Downstream service unavailable. Retry with exponential backoff."),
    "TIMEOUT":             (504, "Request timed out. Retry with a simpler or smaller input."),
}

def agent_error(code: str, detail: str = "", retry: dict = None) -> JSONResponse:
    message, hint = HTTP_STATUS_MAP.get(code, (500, "Internal error. Do not retry — contact support."))
    return JSONResponse(
        status_code=message,
        content={
            "error": {
                "code": code,
                "message": HTTP_STATUS_MAP[code][1],
                "detail": detail,
                "retry": retry,
            }
        },
    )
```

---

## AI-Native Backend Checklist

**Backend Fundamentals (non-negotiable):**
- [ ] Three-layer architecture: Controller → Service → Repository
- [ ] Parameterized SQL everywhere — never string interpolation
- [ ] Input validation with Pydantic/schema at every endpoint
- [ ] Auth: JWT for user-authorized agents, API keys for service-to-service
- [ ] Authorization: ownership check on every resource access
- [ ] Security headers on every response
- [ ] Max body size configured (10MB default)
- [ ] Indexes on: every FK, every WHERE column, vector column (ivfflat)
- [ ] Connection pooling for DB and Redis — never new connection per request
- [ ] Graceful shutdown: drain workers, close pools, flush logs

**Agent-Specific Additions:**
- [ ] Idempotency-Key supported on all mutation endpoints
- [ ] Async task pattern for operations > 5 seconds (submit → poll → webhook)
- [ ] Agent sessions tracked with budget: max tool calls, max cost, expiry
- [ ] Agent gateway: auth, authz, rate limit, circuit breaker centralized
- [ ] Rate limits per-agent-id (burst-aware) not just per-IP
- [ ] Streaming endpoint available for real-time output
- [ ] Error responses include retry strategy and next step hint
- [ ] Background jobs: expire sessions, retry tasks, cleanup idempotency keys
- [ ] Database schema: sessions, tasks, episodes, idempotency keys — all with proper indexes
- [ ] Audit log of every tool call with inputs (safe — no PII/secrets)
