# Agents

Kader provides several agent types for different reasoning patterns and use cases.

## Agent Types

### BaseAgent

The foundation class for all agents. Provides core functionality for tool execution, conversation management, and session persistence.

```python
from kader.agent import BaseAgent
from kader.providers import OllamaProvider, Message

agent = BaseAgent(
    name="MyAgent",
    system_prompt="You are a helpful assistant.",
    tools=[],
    provider=OllamaProvider(model="llama3.2"),
    use_persistence=True,
    interrupt_before_tool=True,
)

# Synchronous invocation
response = agent.invoke("What is Python?")
print(response.content)

# Streaming invocation
for chunk in agent.stream("Tell me a story"):
    print(chunk.content, end="", flush=True)

# Asynchronous invocation
import asyncio
response = await agent.ainvoke("What is asyncio?")
```

#### Key Parameters

| Parameter | Type | Description |
|-----------|------|-------------|
| `name` | str | Agent name |
| `system_prompt` | str | System instructions |
| `tools` | list | List of tools |
| `provider` | BaseLLMProvider | LLM provider |
| `use_persistence` | bool | Enable session saving |
| `interrupt_before_tool` | bool | Confirm before tool execution |
| `retry_attempts` | int | Number of retry attempts |
| `max_turns` | int | LLM iterations allowed in the tool loop before the run counts as exhausted (default `10`) |
| `max_tool_calls` | int | Tool calls one run may execute before it counts as exhausted (default `50`) |
| `skills_dirs` | list[Path] | Skill directories to discover skills from |
| `inject_skills` | bool | Whether this agent adds its own `SkillsTool` and lists the skills in its prompt (default `True`; `False` when the caller has already decided the agent's skills, which is how `AgentTool` builds sub-agents) |

### ReActAgent

ReAct (Reasoning + Acting) agents use a prompt strategy that interleaves reasoning traces with actions. Better for single-step tool usage.

```python
from kader.agent import ReActAgent
from kader.providers import OllamaProvider
from kader.tools import ReadFileTool, TodoTool

react_agent = ReActAgent(
    name="ReActBot",
    tools=[ReadFileTool(), TodoTool()],
    provider=OllamaProvider(model="llama3.2"),
    interrupt_before_tool=True,
)

response = react_agent.invoke(
    "Read the file example.py and create a todo list for the tasks mentioned"
)
```

### PlanningAgent

Planning agents break down complex tasks into plans and execute them step by step using the TodoTool.

```python
from kader.agent import PlanningAgent
from kader.providers import OllamaProvider
from kader.tools import TodoTool

planner = PlanningAgent(
    name="PlannerBot",
    tools=[TodoTool()],
    provider=OllamaProvider(model="llama3.2"),
    use_persistence=True,
)

response = planner.invoke(
    "Create a Python web project with: "
    "1. Setup Flask app, "
    "2. Add routes, "
    "3. Write tests"
)
```

The PlanningAgent will:
1. Analyze the request
2. Create a plan using TodoTool
3. Execute each step
4. Update task status as it completes

## Turn Limits and Exhaustion

The tool loop in `invoke`/`ainvoke` runs at most `max_turns` LLM iterations
(default `10`, `kader.agent.DEFAULT_MAX_TURNS`). A **turn** is one LLM request
inside the loop: retry attempts and tool executions do not count as turns. The
`stream`/`astream` helpers do not use this loop and are unaffected.

When the budget runs out before the model produces a final answer without tool
calls, the run is closed explicitly instead of returning `None`:

1. A warning is logged with the agent name, the turn count and the session id.
2. An instruction is injected into the conversation asking the model to
   summarise the work done, state that the turn limit was reached and tell the
   user the task can be continued.
3. One extra **tool-free** request is made for that summary. Tools are withheld
   from the request config, and this request sits outside the `max_turns`
   budget.
4. The summary — or, if that request fails, a static fallback message — is
   persisted as a closing assistant message and returned.

Callers therefore always receive an `LLMResponse`. The persisted session ends on
an assistant message, so resuming continues from a documented state rather than
an unanswered task. If the model still emits tool calls on the wrap-up request
they are never executed: each pending call is closed with a synthetic tool
result, the same treatment the rejection path gives a declined tool call, so
providers accept the conversation on resume.

The instruction and the fallback text are class attributes, so an application
can reword them without touching the loop:

```python
class MyAgent(BaseAgent):
    MAX_TURNS_INSTRUCTION = "…your wording with {max_turns}…"
```

### Tool-call budget

One turn can hold several tool calls, so `max_turns` does not bound the work a
run can do. `max_tool_calls` (default `50`,
`kader.agent.DEFAULT_MAX_TOOL_CALLS`) counts the calls of one `invoke` or
`ainvoke`:

- A call over the budget is not executed and the user is not asked about it. The
  model gets `Tool budget exhausted (50 of 50 used) — summarize current progress
  and finish.` as its result. Calls earlier in the same turn have already run.
- The run then ends with the same tool-free summary as an exhausted turn budget,
  worded by `MAX_TOOL_CALLS_INSTRUCTION`.
- Using exactly the budget is fine: only asking for one more call ends the run.
- Calls that fail count too. Delegating to a sub-agent counts as one call for
  the planner, and the sub-agent has a budget of its own.

### Configuring the budgets

```python
agent = ReActAgent(name="worker", tools=[...], max_turns=25, max_tool_calls=100)
```

For agents built from configuration each value is resolved by source — the first
layer that declares one wins:

| Priority | Source | Applies to |
|---|---|---|
| 1 | Sub-agent YAML `max_turns`, `max_tool_calls` | that sub-agent only |
| 2 | Harness YAML, or a harness class attribute in code | the planner and every sub-agent |
| 3 | `settings.json` `max_turns`, `max_tool_calls` | the global default |
| 4 | `DEFAULT_MAX_TURNS` (`10`), `DEFAULT_MAX_TOOL_CALLS` (`50`) | fallback |

Invalid values are rejected with a `ValueError` in code and ignored with a
warning when read from configuration, so a malformed value never silently
removes the limit.

## YAML Configuration

BaseAgent supports loading configuration from YAML files:

```yaml
# agent.yaml
name: ConfiguredAgent
system_prompt: "You are configured via YAML."
tools:
  - read_file
  - write_file
provider:
  model: llama3.2
  provider: ollama
persistence: true
retry_attempts: 3
```

```python
agent = BaseAgent.from_yaml("agent.yaml")
```

## Choosing the Right Agent

| Agent Type | Use Case |
|------------|----------|
| BaseAgent | Simple tasks, custom workflows |
| ReActAgent | Single-step tool usage, reasoning + acting |
| PlanningAgent | Complex multi-step tasks, project creation |
