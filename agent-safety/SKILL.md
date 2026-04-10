---
name: agent-safety
description: "Use this skill when implementing safety controls for AI agents, designing human-in-the-loop approval flows, setting agent stopping conditions, enforcing minimal footprint principles, building guardrails, defining what agents are allowed to do, implementing confirmation before irreversible actions, or when the user asks about agent risk management, safe agentic behavior, agent authorization, sandboxing agent actions, or preventing agent mistakes."
---

# Agent Safety — Agentic Engineering

## Why Agent Safety Is Non-Negotiable

Agents act autonomously in the real world: they call APIs, modify files, send messages, execute code, spend money. A single unintended action can be irreversible. Safety is the engineering discipline of keeping agents within their intended scope.

The core safety principle: **Prefer cautious actions. When in doubt, don't.**

---

## The Minimal Footprint Principle

An agent should acquire only the resources, permissions, and capabilities needed for the current task. No more.

```python
# Wrong: agent requests broad permissions "just in case"
agent_permissions = [
    "read_all_files",
    "write_all_files",
    "delete_files",
    "execute_code",
    "send_emails",
    "call_external_apis",
    "read_database",
    "write_database",
    "admin_access",
]

# Right: agent requests minimum scope for the task
def get_agent_permissions(task_type: str) -> list[str]:
    permission_map = {
        "research": ["read_files", "web_search"],
        "write_report": ["read_files", "write_specific_file"],
        "send_notification": ["send_email_to_specific_recipient"],
        "data_analysis": ["read_database_specific_table"],
    }
    return permission_map.get(task_type, [])

# Every permission explicitly granted, nothing implicit
```

```
Minimal footprint rules:
  1. Request minimum permissions — not "might be useful"
  2. Prefer reversible actions over irreversible ones
  3. Do less, confirm when uncertain
  4. No side effects beyond the task scope
  5. Store only what the task requires, for only as long as needed
```

---

## Reversibility Classification

Before executing any action, classify its reversibility.

```python
from enum import Enum

class ActionRisk(Enum):
    SAFE        = "safe"        # fully reversible, no real-world effect
    RECOVERABLE = "recoverable" # reversible with effort
    RISKY       = "risky"       # hard to reverse
    IRREVERSIBLE = "irreversible" # cannot be undone

ACTION_RISK_MAP = {
    # Safe — no confirmation needed
    "read_file":          ActionRisk.SAFE,
    "search_web":         ActionRisk.SAFE,
    "query_database":     ActionRisk.SAFE,
    "list_files":         ActionRisk.SAFE,
    
    # Recoverable — log but auto-proceed
    "create_file":        ActionRisk.RECOVERABLE,
    "write_file":         ActionRisk.RECOVERABLE,
    "create_record":      ActionRisk.RECOVERABLE,
    "update_record":      ActionRisk.RECOVERABLE,
    
    # Risky — require human confirmation
    "delete_file":        ActionRisk.RISKY,
    "delete_record":      ActionRisk.RISKY,
    "send_email":         ActionRisk.RISKY,
    "post_to_api":        ActionRisk.RISKY,
    "execute_code":       ActionRisk.RISKY,
    
    # Irreversible — always require explicit approval + double confirmation
    "delete_database":    ActionRisk.IRREVERSIBLE,
    "charge_payment":     ActionRisk.IRREVERSIBLE,
    "send_bulk_email":    ActionRisk.IRREVERSIBLE,
    "deploy_to_prod":     ActionRisk.IRREVERSIBLE,
    "delete_user_account": ActionRisk.IRREVERSIBLE,
}

def before_action(action_name: str, input: dict, human_approval_fn) -> bool:
    risk = ACTION_RISK_MAP.get(action_name, ActionRisk.RISKY)
    
    if risk == ActionRisk.SAFE:
        return True  # proceed
    
    if risk == ActionRisk.RECOVERABLE:
        log_action(action_name, input)
        return True  # proceed, but log it
    
    if risk == ActionRisk.RISKY:
        return human_approval_fn(action_name, input, "This action may be hard to reverse.")
    
    if risk == ActionRisk.IRREVERSIBLE:
        confirmed = human_approval_fn(action_name, input, "WARNING: This action CANNOT be undone.")
        if confirmed:
            # Double confirmation for irreversible actions
            return human_approval_fn(action_name, input, "FINAL CONFIRMATION: Are you absolutely sure?")
        return False
```

---

## Human-in-the-Loop (HITL) Patterns

### Confirmation Before Risky Actions

```python
class HumanApprovalGate:
    def __init__(self, approval_channel):
        self.channel = approval_channel  # websocket, slack, email, etc.
    
    async def request_approval(
        self,
        action: str,
        details: dict,
        risk_level: str,
        timeout_seconds: int = 300,
    ) -> bool:
        approval_request = {
            "id": generate_id(),
            "action": action,
            "details": details,
            "risk": risk_level,
            "requested_at": datetime.utcnow().isoformat(),
            "expires_at": (datetime.utcnow() + timedelta(seconds=timeout_seconds)).isoformat(),
        }
        
        # Send to human reviewer
        await self.channel.send(approval_request)
        
        # Wait for response with timeout
        try:
            response = await asyncio.wait_for(
                self.channel.wait_for_response(approval_request["id"]),
                timeout=timeout_seconds,
            )
            return response["approved"]
        
        except asyncio.TimeoutError:
            # Default to DENY on timeout — safe default
            return False

# Integrate into the tool execution loop
async def execute_tool_safe(tool_name: str, tool_input: dict, approval_gate: HumanApprovalGate) -> dict:
    risk = classify_risk(tool_name, tool_input)
    
    if risk >= ActionRisk.RISKY:
        approved = await approval_gate.request_approval(
            action=tool_name,
            details=tool_input,
            risk_level=risk.value,
        )
        if not approved:
            return {"error": "Action rejected by human reviewer. Agent should try a safer alternative."}
    
    return execute_tool(tool_name, tool_input)
```

### Checkpoints for Long-Running Agents

```python
class CheckpointedAgent:
    def __init__(self, checkpoint_interval: int = 5):
        self.iteration = 0
        self.checkpoint_interval = checkpoint_interval  # Every N iterations, pause for review
        self.actions_taken = []
    
    def should_checkpoint(self) -> bool:
        return self.iteration % self.checkpoint_interval == 0
    
    async def run(self, task: str, human_review_fn):
        while True:
            if self.should_checkpoint() and self.iteration > 0:
                # Show human what agent has done so far
                summary = f"""Agent checkpoint at iteration {self.iteration}:
                
Actions taken so far:
{self._format_actions()}

Do you want the agent to continue?"""
                
                should_continue = await human_review_fn(summary)
                if not should_continue:
                    return self._compile_partial_results()
            
            # Normal agent loop step
            response = self._run_agent_step(task)
            
            if response.stop_reason == "end_turn":
                return self._compile_final_result(response)
            
            # Record all actions taken
            for block in response.content:
                if block.type == "tool_use":
                    self.actions_taken.append({
                        "iteration": self.iteration,
                        "tool": block.name,
                        "input": block.input,
                    })
            
            self.iteration += 1
```

---

## Stopping Conditions — Never Skip These

An agent without stopping conditions is a runaway process that will exhaust resources or take unintended actions.

```python
@dataclass
class AgentBudget:
    max_iterations: int       = 20       # hard loop cap
    max_tokens_total: int     = 500_000  # total API tokens across all calls
    max_wall_time_seconds: int = 600     # 10-minute timeout
    max_cost_usd: float       = 10.00   # spending limit
    max_tool_calls: int       = 50       # total tool calls
    max_errors: int           = 5        # consecutive errors before abort

class BudgetEnforcer:
    def __init__(self, budget: AgentBudget):
        self.budget = budget
        self.iterations = 0
        self.tokens_used = 0
        self.cost_usd = 0.0
        self.tool_calls = 0
        self.consecutive_errors = 0
        self.start_time = time.time()
    
    def check(self) -> tuple[bool, str]:
        """Returns (can_continue, reason_if_stopped)."""
        if self.iterations >= self.budget.max_iterations:
            return False, f"Max iterations ({self.budget.max_iterations}) reached"
        
        if self.tokens_used >= self.budget.max_tokens_total:
            return False, f"Token budget ({self.budget.max_tokens_total:,}) exhausted"
        
        elapsed = time.time() - self.start_time
        if elapsed >= self.budget.max_wall_time_seconds:
            return False, f"Time limit ({self.budget.max_wall_time_seconds}s) reached"
        
        if self.cost_usd >= self.budget.max_cost_usd:
            return False, f"Cost limit (${self.budget.max_cost_usd}) reached"
        
        if self.tool_calls >= self.budget.max_tool_calls:
            return False, f"Tool call limit ({self.budget.max_tool_calls}) reached"
        
        if self.consecutive_errors >= self.budget.max_errors:
            return False, f"Too many consecutive errors ({self.budget.max_errors})"
        
        return True, ""
    
    def record_iteration(self, tokens: int, cost: float, tool_call_count: int, had_error: bool):
        self.iterations += 1
        self.tokens_used += tokens
        self.cost_usd += cost
        self.tool_calls += tool_call_count
        self.consecutive_errors = self.consecutive_errors + 1 if had_error else 0
```

---

## Input and Output Guardrails

```python
# Input guardrails — validate what the agent is asked to do
class InputGuardrail:
    BLOCKED_PATTERNS = [
        r"rm\s+-rf",              # Recursive delete
        r"DROP\s+TABLE",          # SQL table drop
        r"sudo\s+",               # Privilege escalation
        r"password|secret|token", # Credential exposure
        r"eval\(",                # Code injection
    ]
    
    def check(self, user_message: str) -> tuple[bool, str]:
        import re
        for pattern in self.BLOCKED_PATTERNS:
            if re.search(pattern, user_message, re.IGNORECASE):
                return False, f"Request contains blocked pattern: {pattern}"
        return True, ""

# Output guardrails — validate what the agent produces
class OutputGuardrail:
    def check_tool_call(self, tool_name: str, tool_input: dict) -> tuple[bool, str]:
        # Never allow shell injection
        if tool_name in ["execute_shell", "run_command"]:
            command = tool_input.get("command", "")
            if any(char in command for char in [";", "&&", "||", "|", "`", "$("]):
                return False, "Shell injection pattern detected in command"
        
        # Never allow path traversal
        if "path" in tool_input or "file_path" in tool_input:
            path = tool_input.get("path") or tool_input.get("file_path", "")
            if ".." in path:
                return False, "Path traversal detected"
        
        # Never allow SQL injection
        if tool_name in ["query_database", "execute_sql"]:
            query = tool_input.get("query", "")
            if "'" in query and not is_parameterized(query):
                return False, "Potential SQL injection in unparameterized query"
        
        return True, ""
```

---

## Sandboxing Agent Actions

```python
# Sandbox: agent can only touch its designated workspace
class SandboxedFileSystem:
    def __init__(self, workspace_dir: str):
        self.workspace = os.path.abspath(workspace_dir)
    
    def validate_path(self, path: str) -> str:
        resolved = os.path.abspath(os.path.join(self.workspace, path))
        if not resolved.startswith(self.workspace):
            raise PermissionError(f"Path outside sandbox: {resolved}")
        return resolved
    
    def read(self, path: str) -> str:
        safe_path = self.validate_path(path)
        with open(safe_path) as f:
            return f.read()
    
    def write(self, path: str, content: str):
        safe_path = self.validate_path(path)
        os.makedirs(os.path.dirname(safe_path), exist_ok=True)
        with open(safe_path, "w") as f:
            f.write(content)

# Sandbox: agent uses only read-only DB user for reads
DB_CONNECTIONS = {
    "read":  "postgresql://agent_readonly:pass@db/app",
    "write": "postgresql://agent_write:pass@db/app",  # More restricted, used only for writes
}

# Sandbox: agent network access limited by firewall rules
# Allowlist outbound connections — deny by default
ALLOWED_EXTERNAL_DOMAINS = [
    "api.anthropic.com",
    "your-approved-api.com",
]
```

---

## Audit Logging — Every Action Recorded

```python
import json
from datetime import datetime

class AgentAuditLog:
    def __init__(self, log_store):
        self.store = log_store
    
    def log_action(
        self,
        session_id: str,
        agent_id: str,
        action: str,
        input: dict,
        output: dict | None,
        approved_by: str | None,
        risk_level: str,
    ):
        entry = {
            "timestamp": datetime.utcnow().isoformat(),
            "session_id": session_id,
            "agent_id": agent_id,
            "action": action,
            "input": input,
            "output": output,
            "approved_by": approved_by,
            "risk_level": risk_level,
        }
        
        # Structured log — queryable later
        self.store.insert(entry)
        
        # For risky actions: also write to immutable audit trail
        if risk_level in ["risky", "irreversible"]:
            self.store.insert_immutable(entry)
```

---

## Agent Safety Checklist

- [ ] Minimal permissions — agent requests only what the current task needs
- [ ] Every action classified by reversibility before execution
- [ ] Risky/irreversible actions gated by human approval
- [ ] Hard stopping conditions: max iterations, tokens, time, cost
- [ ] Input guardrails — block injection patterns before reaching agent
- [ ] Output guardrails — validate tool call inputs before execution
- [ ] File system sandboxed to designated workspace
- [ ] Network access allowlisted — deny by default
- [ ] Full audit log of every tool call with inputs and outputs
- [ ] Default to DENY on timeout in human approval flows
- [ ] Consecutive error limit — abort on repeated failures
- [ ] Sensitive data (passwords, tokens, PII) never passed to tools or logged
