# Tools

Tools extend agent capabilities beyond text generation. They can read files, execute commands, manage tasks, and more.

## Built-in Tools

Kader provides several built-in tools:

```python
from kader.tools import (
    ReadFileTool,
    WriteFileTool,
    GlobTool,
    GrepTool,
    CommandExecutorTool,
    CheckTaskTool,
    ListTasksTool,
    WebSearchTool,
    WebFetchTool,
    AgentTool,
    TodoTool,
    SkillsTool,
)
```

## File System Tools

### ReadFileTool

Read contents of a file:

```python
from kader.tools import ReadFileTool

read_tool = ReadFileTool()
result = read_tool.execute(path="README.md")
print(result.content)
```

### WriteFileTool

Write or edit files:

```python
from kader.tools import WriteFileTool

write_tool = WriteFileTool()
result = write_tool.execute(
    content="# Hello World\n",
    path="new_file.md"
)
```

### GlobTool

Find files by pattern:

```python
from kader.tools import GlobTool

glob_tool = GlobTool()
result = glob_tool.execute(pattern="**/*.py")
print(result.matches)
```

### GrepTool

Search file contents:

```python
from kader.tools import GrepTool

grep_tool = GrepTool()
result = grep_tool.execute(pattern="def.*main", path=".")
print(result.matches)
```

## Command Execution

### CommandExecutorTool

Execute shell commands:

```python
from kader.tools import CommandExecutorTool

cmd_tool = CommandExecutorTool()

result = cmd_tool.execute(command="ls -la")
result = cmd_tool.execute(command="python -c 'print(1 + 1)'")
```

#### Background execution (`run_in_background`)

For long-running commands (dev servers, builds, test suites), pass
`run_in_background=True` to start the command detached and return **immediately**
without blocking the turn:

```python
cmd_tool = CommandExecutorTool()

out = cmd_tool.execute(
    command="uvicorn app:app --port 8000",
    run_in_background=True,
)
# Returns: task_id, pid, log file path, and max lifetime.
```

- **Process group**: spawned with `start_new_session=True` in its own session and
  process group, so it survives the turn and can be killed as a whole group.
  `interactive` / PTY is bypassed entirely — stdout and stderr are appended to
  `~/.kader/memory/sessions/<session_id>/tasks/<task_id>.log` (or `.../standalone/tasks/`
  when no session ID is set).
- **Platform support**: Linux, macOS, and Windows. On Linux/macOS processes run
  with `start_new_session=True` and are killed via `os.killpg`; on Windows
  processes spawn with `CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP` inside a
  Windows **Job Object** (`KILL_ON_JOB_CLOSE`), killed via `TerminateJobObject`
  (falls back to `taskkill /PID <pid> /T /F` if job assignment fails).
- **Max lifetime (watchdog)**: background tasks do not use the foreground 60s
  timeout. A background watchdog terminates the process group after **3600s by
  default**; pass `timeout` explicitly (e.g. `timeout=120`) to override the
  max lifetime for that task. When the command's shell leader **exits**, any
  remaining processes in its group are terminated immediately (so inner
  backgrounding like `sleep 303 & echo started` cannot leave stragglers).
  Put the long-running process itself in `command`, not a wrapper that
  backgrounds it and exits.
- **Stopping a task early**: there is no separate kill tool. Use the returned
  PID/pgid with `execute_command`:

  ```
  # Linux / macOS
  kill -- -<pid>       # graceful (SIGTERM)
  kill -9 -- -<pid>    # force (SIGKILL)

  # Windows (hard kill of the process tree)
  taskkill /PID <pid> /T /F
  ```

  Note: on Windows, v1 stop/reap is a hard kill (no graceful console signal);
  a terminated task reports exit code `1` (not 143/137).

- **Log files**: log files are not rotated in v1. Poll them with `check_task`
  rather than reading the whole file.

#### Guidance & guardrail against shell backgrounding

Models often default to `nohup ... &` (or trailing `&`, `disown`, `tmux`,
`screen`) to start a dev server. That is untracked, can freeze a foreground PTY
turn (the backgrounded child keeps the pipe open), and leaves orphaned servers
running after the session ends.

- **Prompting**: both the `execute_command` and `run_in_background` tool
  descriptions explicitly instruct the agent to *always* use
  `run_in_background=True` for long-running commands, and the executor and
  command-agent prompt templates include a guideline when `execute_command`
  is in their tool list.
- **Runtime guardrail (platform-aware)**: when `run_in_background` is not set and
  a shell backgrounding signal is detected at a command/segment start,
  `execute_command` **does not execute** the command. It returns a `Guidance:`
  message suggesting the same command with `run_in_background=True` (with the
  wrapper stripped).
  - POSIX: leading/segment-start `nohup`/`setsid`, `disown`, `tmux new…`,
    `screen` detach flags, or unquoted trailing `&`. Arguments
    (`grep disown notes.txt`), quoted text (`echo 'tmux new'`), `&&`, and `&>file`
    are not flagged.
  - Windows: `start /b` and PowerShell `Start-Process`/`Start-Job`. Trailing `&`
    is **never** flagged on Windows — in `cmd.exe` it is a command separator.

### CheckTaskTool

`CheckTaskTool` (`check_task`) polls a background task started with
`execute_command(run_in_background=True)`. It runs without tool confirmation
(`direct_execution=True`) and returns the status (`running`, or `exited` with
its exit code), plus a bounded tail of the log (default last 50 lines, capped
at 32 KiB read from the end of the file).

```python
from kader.tools import CheckTaskTool

check_tool = CheckTaskTool()
result = check_tool.execute(task_id="a1b2c3d4e5f6")
result = check_tool.execute(task_id="a1b2c3d4e5f6", tail_lines=100)
```

- Only live tasks tracked in the current process are known; an unknown ID
  returns an `Error: Unknown background task ...` message.
- Exit codes are reported in POSIX shell convention (`128 + signal`): e.g.
  `143 (SIGTERM)` for `kill -- -<pid>` and `137 (SIGKILL)` for `kill -9 -- -<pid>`.
  On Windows, hard-killed tasks report exit code `1`.
  (`list_tasks` reports the same convention.)
- Task IDs are scoped by session ID (`set_session_id`), with a `standalone`
  bucket fallback so main agents and their sub-agents can inspect each other's
  unscoped tasks.
- **Inheritance with `execute_command`**: background-task tools are part of the
  `execute_command` capability. Any agent whose tool registry ends up with
  `execute_command` automatically gets `check_task` and `list_tasks` by default —
  whether granted by tool name (default registry, sub-agent `tools:` allowlists,
  `BaseAgent.from_yaml`) or by instance (`BaseAgent(tools=[CommandExecutorTool()])`
  or a custom `ToolRegistry` containing `CommandExecutorTool()`). This
  inheritance is by design and has no opt-out in v1; the companion mapping lives
  in `kader.tools.background_tasks.BACKGROUND_COMPANION_TOOLS`.

### ListTasksTool

`ListTasksTool` (`list_tasks`) lists the background tasks visible to the current
session (its own session bucket plus the `standalone` fallback — the same
visibility rule as `check_task`), including both running and exited tasks.
Takes no parameters and runs without tool confirmation.

```python
from kader.tools import ListTasksTool

list_tool = ListTasksTool()
result = list_tool.execute()
# Background tasks (session '<id>'):
# - a1b2c3d4e5f6: running | PID 12345 | uvicorn app:app
# - f6e5d4c3b2a1: exited (code 0) | PID 12340 | pytest tests/
```

#### Session-close reaping

Because background tasks run in their own detached session/process group, they
outlive individual turns — so Kader cleans them up when the host process exits:

- **Interactive CLI**: `cli/app.py`'s `run()` `finally` block kills every
  still-running background task across all session buckets and prints
  `Stopped N background task(s) on exit.` (printed after fullscreen mode is
  exited so the screen clear cannot wipe the message). This covers `/exit`,
  Ctrl+C, and EOF.
- **Other hosts (YAML harness, custom harnesses)**: an `atexit` handler is
  registered once on the first background task spawn and performs the same
  cleanup, printing one line to stderr if it stopped anything.

Reaping terminates process groups with `SIGKILL` and never blocks or raises on
exit. Log files and session buckets on disk are not deleted by reaping — logs
remain under `~/.kader/memory/sessions/<session_id>/tasks/`.

## Web Tools

`WebSearchTool` and `WebFetchTool` share one contract and choose their backend
on every call, from the environment:

| `TAVILY_API_KEY` | Backend |
|---|---|
| set to a real key | Tavily — Search for `web_search`, Extract for `web_fetch` |
| unset, empty or whitespace | Ollama — `ollama.web_search` / `ollama.web_fetch` (the default) |

Put the key in `~/.kader/.env` to opt in:

```
TAVILY_API_KEY='tvly-...'
```

Both backends answer with the same shapes, so nothing about how the tools are
called changes:

```python
from kader.tools import WebFetchTool, WebSearchTool

search_tool = WebSearchTool()
results = search_tool.execute("kader agent framework", limit=5)
# [{"title": ..., "url": ..., "content": ...}, ...]

fetch_tool = WebFetchTool()
page = fetch_tool.execute("https://example.com/docs")   # str
```

Worth knowing:

- Results carry **only** `title`, `url` and `content`. Tavily's extras
  (`score`, `raw_content`, images, favicons) are deliberately dropped so they
  cannot fill the context window.
- `limit` is capped at 10 by the tool schema; Tavily itself accepts up to 20
  and the request is clamped to that range if you call the tool directly.
- Tavily charges per call — the tools use `search_depth="basic"` (1 credit),
  never `advanced`.
- A Tavily failure raises `RuntimeError` naming the backend (for example
  `Web search failed (tavily): …`). There is **no** silent fallback to Ollama:
  a bad or out-of-credit key stays visible.
- Without a key the tools behave exactly as before and require `ollama`.

## Todo Tool

Manage task lists:

```python
from kader.tools import TodoTool

todo = TodoTool()

# Create a todo list
todo.execute(
    action="create",
    todo_id="project-tasks",
    items=[
        {"id": "1", "content": "Setup project", "status": "completed"},
        {"id": "2", "content": "Write tests", "status": "pending"},
        {"id": "3", "content": "Deploy", "status": "pending"},
    ]
)

# Update todo status
todo.execute(
    action="update",
    todo_id="project-tasks",
    item_id="2",
    status="completed"
)

# Read todo list
result = todo.execute(action="read", todo_id="project-tasks")
```

## Ask User Tool

`AskUserTool` (`ask_user`) lets an agent put a decision to the user instead of guessing. The interactive harness gives it to the **planner** only; sub-agents don't get it. A project's own custom planner tool named `ask_user` takes precedence over the built-in one.

| Parameter | Type | Description |
|-----------|------|-------------|
| `questions` | array of strings | Questions to ask, in order (required) |
| `choices` | array of string arrays | Suggested answers, index-aligned with `questions`; `[]` means free text |

- The user can always answer in their own words. Menus include an "Other" entry, and a numbered text prompt accepts any other reply as typed. A number outside the list is asked again, up to 3 attempts.
- It runs without the y/n tool confirmation, and its output is never compressed.
- If nobody can answer (no terminal, EOF, Ctrl-C), the remaining questions come back as `(unanswered)` and the model is told to proceed with stated assumptions.

To use it in your own agent, pass a `HarnessUI`, or nothing to read from stdin:

```python
from kader.tools import AskUserTool

registry.register(AskUserTool(ui))
```

Every `HarnessUI` implements `can_ask() -> bool`. Return `False` when no one is there to answer.

## Agent Tool (Sub-agents)

Spawn sub-agents with isolated memory for specific tasks:

```python
from kader.tools import AgentTool
from kader.agent import BaseAgent
from kader.providers import OllamaProvider

agent_tool = AgentTool(
    name="researcher",
    provider=OllamaProvider(model="llama3.2"),
)

parent_agent = BaseAgent(
    name="ParentAgent",
    system_prompt="Delegate research to the researcher tool.",
    tools=[agent_tool],
    provider=OllamaProvider(model="llama3.2"),
)

response = parent_agent.invoke(
    "Use the researcher tool to research Python async patterns"
)
```

### AgentTool Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `name` | str | required | Tool name (used as subagent identifier) |
| `description` | str | `"Execute a specific task using an AI agent"` | Tool description for the LLM |
| `provider` | BaseLLMProvider | `None` | LLM provider for the subagent |
| `model_name` | str | `"qwen3-coder:480b-cloud"` | Model for the subagent |
| `interrupt_before_tool` | bool | `True` | Pause before tool execution for confirmation |
| `memory_manager_type` | str | `"hierarchical"` | `"hierarchical"` or `"sliding_window"` |
| `custom_system_prompt` | str | `None` | Custom system prompt instead of default |
| `custom_tools` | list[BaseTool] | `[]` | Custom tools to add to the subagent |
| `restrict_tools` | bool | `False` | When `True` the agent gets **only** `custom_tools` — the standard tool set (filesystem, shell, web) is withheld |
| `skill_names` | list[str] \| None | `None` | Skills the agent may load: `None` = every skill (executor / `/command`), `[]` = none, a list = only those |
| `max_turns` | int \| None | `None` | Turn budget for the sub-agent's tool loop (one LLM iteration per turn). `None` = the agent default (`10`); the workflow passes its harness/settings budget, and a sub-agent's own YAML `max_turns` wins for that sub-agent |
| `max_tool_calls` | int \| None | `None` | Tool calls one run may execute, resolved like `max_turns`. `None` = the agent default (`50`) |

### Creating Subagents from YAML

The preferred way to create subagents is via YAML files in the subagent directories. See the [Subagents documentation](subagents.md) for detailed information.

### AgentTool.from_subagent_config()

For programmatic subagent creation, use `from_subagent_config()`:

```python
from kader.tools import AgentTool
from kader.providers import OllamaProvider

agent_tool = AgentTool.from_subagent_config(
    name="code-reviewer",
    objective="Review code for quality issues and bugs",
    system_prompt="You are an expert code reviewer...",
    tool_names=["read_file", "grep", "glob"],
    provider=OllamaProvider(model="llama3.2"),
    interrupt_before_tool=True,
)
```

Tool names are resolved from the default registry first (filesystem, shell,
web, skills). Custom tools — project-level ones in `.kader/custom/tools/` or
user-level ones in `~/.kader/custom/tools/` — are **not** in that registry, so
pass them via `available_tools`:

```python
agent_tool = AgentTool.from_subagent_config(
    name="datetime",
    objective="Answer date/time questions",
    system_prompt="...",
    tool_names=["datetime_tool"],        # custom tool, referenced by name
    available_tools=[datetime_tool],     # ...and where to find it
    skill_names=["my-skill"],            # skills it may load (default: none)
)
```

A non-empty `tool_names` list turns into a **strict allowlist**: the sub-agent
gets exactly those tools and nothing else (no `read_file`, no
`execute_command`, no web unless listed) — `AgentTool(..., restrict_tools=True)`
does the same for direct construction. An empty list keeps the full standard
set. Skills are configured only through `skill_names` (`None` exposes every
skill, which is what the general-purpose `executor` and `/command` agents get).

`from_subagent_config(..., max_turns=...)` sets the sub-agent's turn budget from
its YAML `max_turns`; omitting it makes the sub-agent inherit the workflow's
budget. When the budget runs out the sub-agent returns its "max turns reached"
summary instead of `None` — see
[Agents — Turn Limits and Exhaustion](agents.md#turn-limits-and-exhaustion).

`AgentTool` also builds the worker itself (`AgentTool._build_agent`), passing
`inject_skills=False`. That matters because `BaseAgent.__init__` would
otherwise register an unrestricted `SkillsTool` — and append the full skills
list to the prompt — whenever the registry had none, which silently undid
`skills: absent = none`. With the flag off, the registry the `AgentTool`
built is the registry the agent runs with, exactly as given.

`PlannerExecutorWorkflow` does this for you: it hands its own custom tools
(`custom_tools` = planner + executor tools **plus** tools targeted at
`"subagent"`, deduped) to every sub-agent it creates, so a sub-agent YAML can
simply list a custom tool under `tools:`. A tool with `{"agent": "subagent"}`
in its `agent.json` is loaded for the workflow but never registered with the
planner or the executors — that is how you give a tool to one sub-agent only.
Names found in neither source are skipped with a warning.

## Skills Tool

Load specialized instructions:

```python
from kader.tools import SkillsTool

skills_tool = SkillsTool()

# Or with custom directories
from pathlib import Path
skills_tool = SkillsTool(
    skills_dirs=[Path("./custom_skills")],
    priority_dir=Path("./project_skills"),
)

result = skills_tool.execute(name="python-expert")
```

Restrict the tool to specific skills (used for sub-agents with a `skills:`
list — see [Subagents](subagents.md)):

```python
skills_tool = SkillsTool(allowed_skills=["python-expert"])
skills_tool.available_skill_names   # ['python-expert']
skills_tool.execute(name="other")   # → "Skill 'other' not found"
```

`allowed_skills=None` (the default) exposes every discovered skill; `[]`
exposes none.

### Skill Directories

When `skills_dirs` is not provided, skills are discovered from these
directories, in priority order:

1. `~/.kader/skills/` — user-level Kader skills
2. `./.kader/skills/` — project-level Kader skills
3. `~/.agents/skills/` — user-level cross-harness skills
4. `./.agents/skills/` — project-level cross-harness skills

The `.agents/skills/` directories follow the convention shared with other
harnesses and tools (for example `npx skills add`), so skills installed there
are picked up automatically. Kader directories take priority on name
collisions, and skills with malformed `SKILL.md` files are skipped with a
warning instead of failing.

### Skill File Format

```yaml
---
name: python-expert
description: Expert in Python programming and best practices
---

# Python Expert Skill

You are an expert Python developer with deep knowledge of:
- PEP 8 style guide
- Type hints and annotations
- Async/await patterns

When writing Python code:
1. Use type hints whenever possible
2. Follow PEP 8 conventions
```

## Special Commands

Special commands allow you to create custom command agents that can be invoked from the CLI. Unlike skills which are loaded by agents, special commands are executed directly from the CLI using `/<command-name>`.

```python
from kader.tools import CommandLoader

# Create command loader
loader = CommandLoader()

# Load a specific command
command = loader.load_command("lint-test")
print(command.name)        # Command name
print(command.description)  # Command description
print(command.content)     # Command instructions
print(command.base_dir)    # Command directory path

# List all available commands
all_commands = loader.list_commands()

# Get formatted description
description = loader.get_description()
```

### Command File Format

Commands can be defined in three formats:

**Option 1: Directory format** (with additional files)
```
~/.kader/commands/lint-test/
├── CONTENT.md          # Main command instructions
├── templates/          # Optional - templates
└── assets/            # Optional - files
```

**Option 2: Simple file format**
```
~/.kader/commands/lint-test.md
```

**Option 3: Directory with sub-commands**
```
~/.kader/commands/mycommand/
├── CONTENT.md           # Main command (/mycommand)
├── subcommand1.md      # Sub-command (/mycommand/subcommand1)
├── subcommand2.md      # Sub-command (/mycommand/subcommand2)
├── templates/           # Optional - shared templates
└── assets/             # Optional - shared assets
```

All formats use the same CONTENT.md or .md file format:

```yaml
---
description: Lint and test the codebase
---

# Lint and Test Agent

You are specialized in maintaining code quality.

## Instructions

1. Run linting: uv run ruff check .
2. Run tests: uv run pytest -v
3. Report results
```

Commands are loaded from:
- `./.kader/commands/` (project-level, higher priority)
- `~/.kader/commands/` (user-level)

### Using Commands from CLI

```
/lint-test
/lint-test run full check
/lint-test/lint    # Sub-command
/commands  # List all available commands
```

## Custom Tools

Create your own tools by subclassing `BaseTool`:

```python
from kader.tools import BaseTool, ParameterSchema

class WeatherTool(BaseTool):
    def __init__(self):
        super().__init__(
            name="weather",
            description="Get weather information for a city",
            parameters=[
                ParameterSchema(
                    name="city",
                    type="string",
                    description="City name",
                    required=True,
                ),
                ParameterSchema(
                    name="units",
                    type="string",
                    description="Temperature units",
                    required=False,
                ),
            ],
        )

    def execute(self, city: str, units: str = "celsius") -> str:
        weather_data = get_weather(city, units)
        return f"Weather in {city}: {weather_data}"

    async def aexecute(self, city: str, units: str = "celsius") -> str:
        return self.execute(city, units)

    def get_interruption_message(self, city: str = "", **kwargs) -> str:
        return f"Get the weather in {city}?"

weather_tool = WeatherTool()
agent = BaseAgent(
    name="WeatherBot",
    system_prompt="You report the weather.",
    tools=[weather_tool],
    provider=OllamaProvider(model="llama3.2"),
)
```

## Gitignore Filtering

File system tools automatically filter files matching `.gitignore` patterns:

```python
from pathlib import Path
from kader.tools.filesys import get_filesystem_tools

# With filtering (default)
tools = get_filesystem_tools(base_path=Path.cwd())

# Without filtering
tools = get_filesystem_tools(base_path=Path.cwd(), apply_gitignore_filter=False)
```
