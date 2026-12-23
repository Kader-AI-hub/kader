# Kader CLI

A modern terminal-based AI coding assistant built with [Rich](https://github.com/Textualize/rich) and [prompt_toolkit](https://python-prompt-toolkit.readthedocs.io/), powered by **PlannerExecutorWorkflow** with tool execution capabilities.

## Features

- 🤖 **Planner-Executor Workflow** — Intelligent agent with reasoning, planning, and tool execution
- 🛠️ **Built-in Tools** — File system, command execution, web search
- 💬 **Rich Conversation** — Beautiful markdown-rendered chat with styled panels
- 💾 **Session Persistence** — Save and load conversation sessions
- 🔧 **Tool Confirmation** — Interactive approval for tool execution
- 🤖 **Model Selection** — Per-agent model switching (main agent & sub agent)
- ⚙️ **Persistent Settings** — User preferences stored in `~/.kader/settings.json`
- 📝 **File Operations** — Integrated file system tools for coding tasks
- ☁️ **Multi-Provider Support** — Ollama, Google Gemini, Anthropic, Mistral, OpenAI, Moonshot (Kimi), Z.ai (GLM), OpenRouter, OpenCode, Groq
- 🖥️ **CLI Message Display** — Enhanced display showing agent reasoning and tool execution

## Prerequisites

- [Ollama](https://ollama.ai/) running locally (for local models) or [Ollama Cloud](https://ollama.com) (for cloud models)
- Python 3.11 or higher
- [uv](https://docs.astral.sh/uv/) package manager (recommended) or [pip](https://pypi.org/project/pip/)
- API keys for cloud providers (optional, based on model selection)

## Installation

### Using uv (recommended)

```bash
# Clone the repository
git clone https://github.com/your-repo/kader.git
cd kader

# Install dependencies
uv sync

# Run the CLI
uv run python -m cli
```

### Using pip

```bash
# Clone the repository
git clone https://github.com/your-repo/kader.git
cd kader

# Install dependencies
pip install -e .

# Run the CLI
python -m cli
```

## Commands

| Command | Description |
|---------|-------------|
| `/connect` | Connect a provider or service by setting its API key |
| `/help` | Show command reference |
| `/models` | Show and switch available models |
| `/clear` | Clear conversation and create new session |
| `/sessions` | List and load saved sessions |
| `/skills` | List loaded skills |
| `/commands` | List special commands |
| `/cost` | Show usage costs |
| `/init` | Initialize .kader directory with KADER.md |
| `/refresh` | Refresh settings and reload callbacks |
| `/update` | Check for updates and update Kader if newer version available |
| `/exit` | Exit the CLI |
| `!cmd` | Run terminal command |

## Connect Command

The `/connect` command provides an interactive way to set up provider and service API keys without manually editing files:

1. **Entry selection** — Shows an interactive list of all supported providers plus the Tavily web-search service with arrow-key navigation
2. **API key input** — Prompts you to enter or paste the API key for the selected entry
3. **Automatic saving** — Saves the key to `~/.kader/.env` and loads it into the current session

After connecting a provider, use `/models` to browse available models from that provider. After connecting Tavily, `web_search` / `web_fetch` use Tavily instead of Ollama.

## Keyboard Shortcuts

| Shortcut | Action |
|----------|--------|
| `Ctrl+C` | Cancel current operation |
| `Ctrl+D` | Exit the CLI |

## Session Management

Sessions are automatically saved to `~/.kader/memory/sessions/<session-id>/`. Each session contains:

- `session.json` — Session metadata (ID, title, timestamps)
- `conversation.json` — Full conversation history
- `checkpoint.md` — Context summaries from sub-agents
- `state.json` — Agent state persistence

Use:

- `/sessions` — List all saved sessions and load one
- `/clear` — Clear conversation and start a new session

### Session Titles

When you start a conversation, Kader automatically generates a title based on your first message. Session titles are displayed:

- In the session list when using `/sessions`
- When loading an existing session

## Tool Confirmation System

Kader includes an interactive tool confirmation system that prompts for approval before executing tools. This provides:

- Safe execution of potentially destructive operations
- Simple `[Y/n/reason]` prompt for quick approval
- Ability to provide context when rejecting a tool
- Visual feedback during tool execution

## Skills System

Kader supports skills — specialized instructions for specific domains or tasks. Skills are loaded from, in priority order:

- `~/.kader/skills/` (user-level skills)
- `./.kader/skills/` (project-level skills)
- `~/.agents/skills/` (user-level cross-harness skills)
- `./.agents/skills/` (project-level cross-harness skills)

The `.agents/skills/` directories follow the cross-harness convention used by tools like the skills CLI, so skills installed there are discovered automatically. Kader directories win on name collisions.

Use `/skills` to list all available skills. Each skill is a directory containing a `SKILL.md` file with YAML frontmatter:

```markdown
---
name: python-expert
description: Expert in Python programming and best practices
---

# Python Expert Skill

You are an expert Python developer...
```

## Special Commands

Kader supports special commands — custom command agents that can be invoked from the CLI. Commands are loaded from:

- `./.kader/commands/` (project-level commands, higher priority)
- `~/.kader/commands/` (user-level commands)

Use `/commands` to list all available special commands.

### Creating a Command

Commands can be defined in three formats:

**Option 1: Directory format** (with additional files)
```bash
mkdir -p ~/.kader/commands/mycommand
```

```
~/.kader/commands/mycommand/
├── CONTENT.md          # Main command instructions
├── templates/          # Optional - templates
└── assets/            # Optional - files
```

**Option 2: Simple file format**
```bash
# Just create a .md file directly
~/.kader/commands/mycommand.md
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

**CONTENT.md or .md file format:**
```yaml
---
description: What this command does
---

# Command Instructions

Your command agent instructions here...

## Guidelines
- Guideline 1
- Guideline 2
```

### Using Commands

Execute a command with:
```
/mycommand
/mycommand do something specific
/mycommand/subcommand specific task
```

### Example: Lint and Test Command with Sub-commands

**Directory with sub-commands:**
```
~/.kader/commands/lint-test/
├── CONTENT.md     # Main command: /lint-test
├── lint.md        # Sub-command: /lint-test/lint
└── test.md        # Sub-command: /lint-test/test
```

**lint.md:**
```yaml
---
description: Run only linting
---

Run linting only using ruff.
```

**test.md:**
```yaml
---
description: Run only tests
---

Run tests only using pytest.
```

Usage:
- `/lint-test` - Run full lint and test
- `/lint-test/lint` - Run linting only
- `/lint-test/test` - Run tests only
```

Usage: `/lint-test` or `/lint-test run full check`

## Callbacks System

Kader supports callbacks — custom code that hooks into various stages of agent execution. Callbacks can modify tool arguments, log events, transform responses, and more.

### Callback Locations

Callbacks are loaded from two locations:

- `./.kader/custom/callbacks/` — **Project-level callbacks** (auto-loaded, always enabled)
- `~/.kader/custom/callbacks/` — **User-level callbacks** (require configuration in settings.json)

### Creating a Callback

Create a Python file in the callbacks directory that defines a class extending `BaseCallback`, `ToolCallback`, or `LLMCallback`:

```python
from kader.callbacks.tool_callbacks import ToolCallback

class MyCallback(ToolCallback):
    """Custom callback that modifies tool behavior."""

    def __init__(self, enabled: bool = True):
        super().__init__(tool_names=["execute_command"], enabled=enabled)

    def on_tool_before(self, context, tool_name: str, arguments: dict) -> dict:
        """Called before tool execution."""
        # Modify arguments before execution
        return arguments

    def on_tool_after(self, context, tool_name: str, arguments: dict, result) -> dict:
        """Called after tool execution."""
        # Modify result after execution
        return result
```

### Available Callback Base Classes

| Class | Description |
|-------|-------------|
| `BaseCallback` | Abstract base class for all callbacks |
| `ToolCallback` | For tool execution events (before/after) |
| `LLMCallback` | For LLM invocation events (before/after) |

### Callback Events

| Event | Description |
|-------|-------------|
| `on_tool_before` | Called before a tool is executed |
| `on_tool_after` | Called after a tool is executed |
| `on_agent_start` | Called when agent starts execution |
| `on_agent_end` | Called when agent finishes execution |
| `on_llm_start` | Called before LLM is invoked |
| `on_llm_end` | Called after LLM response is received |
| `on_error` | Called when an error occurs |

### User-Level Callbacks Configuration

User-level callbacks must be explicitly enabled in `~/.kader/settings.json`:

```json
{
  "main-agent": {"provider": "ollama", "model": "glm-5:cloud"},
  "callbacks": [
    {"name": "my_callback", "enabled": "true"},
    {"name": "other_callback", "enabled": "false"}
  ]
}
```

- `name`: The filename (without `.py` extension) containing the callback class
- `enabled`: `"true"` to enable, `"false"` to disable

### Project-Level Callbacks

Project-level callbacks in `./.kader/custom/callbacks/` are automatically discovered and loaded. They don't require any configuration — just drop the file in the directory.

### Refresh Command

Use `/refresh` to reload settings and callbacks without restarting the CLI:

- Reloads `settings.json` from disk
- Re-discovers project-level callbacks
- Re-loads user-level callbacks based on updated settings
- Recreates the workflow with new configuration

This is useful when:
- Adding new callbacks to your project
- Enabling/disabling callbacks in settings
- Changing model or provider settings

## Custom Tools

Kader supports custom tools that can be added at user-level or project-level. Custom tools extend agent capabilities beyond built-in tools like file system, web search, and command execution.

### Tool Locations

- **Project-level**: `./.kader/custom/tools/` (auto-loaded, always enabled)
- **User-level**: `~/.kader/custom/tools/` (requires configuration in settings.json)

### Creating a Custom Tool

Create a Python file in the tools directory that defines a class extending `BaseTool`:

```python
from kader.tools.base import BaseTool, ParameterSchema, ToolCategory

class MyTool(BaseTool[str]):
    def __init__(self):
        super().__init__(
            name="my_tool",
            description="What my tool does",
            parameters=[
                ParameterSchema(
                    name="param1",
                    type="string",
                    description="Parameter description",
                    required=True,
                ),
            ],
            category=ToolCategory.UTILITY,
        )

    def execute(self, **kwargs: Any) -> str:
        param1 = kwargs.get("param1", "")
        return f"Processed: {param1}"

    async def aexecute(self, **kwargs: Any) -> str:
        return self.execute(**kwargs)

    def get_interruption_message(self, **kwargs: Any) -> str:
        return f"execute my_tool"
```

### Agent Targeting

Custom tools can be assigned to specific agents:

**For user-level tools** (in settings.json):
```json
{
  "tools": [
    {
      "name": "my_tool.MyTool",
      "enabled": "true",
      "agent": "executor"
    }
  ]
}
```

Agent options: `planner` | `executor` | `both` (default) | `subagent` (never handed to the planner or executors — only referenced by sub-agents that list it in their `tools`)

**For project-level tools** (in tool directory):
Create an `agent.json` file in the tool directory:
```json
{
  "agent": "both"
}
```

### Example: DateTimeTool

Project-level tool at `.kader/custom/tools/datetime_tool/`:

```
.kader/custom/tools/datetime_tool/
├── __init__.py
└── agent.json
```

`agent.json`:
```json
{
  "agent": "both"
}
```

Usage:
```
What time is it in Japan?
```

### User-Level Tools Configuration

User-level tools must be explicitly enabled in `~/.kader/settings.json`:

```json
{
  "main-agent": {"provider": "ollama", "model": "glm-5:cloud"},
  "tools": [
    {"name": "my_tool", "enabled": "true", "agent": "executor"},
    {"name": "other_tool", "enabled": "false", "agent": "both"}
  ]
}
```

- `name`: The filename (without `.py` extension) containing the tool class, or `module.ClassName`
- `enabled`: `"true"` to enable, `"false"` to disable
- `agent`: `"planner"`, `"executor"`, or `"both"`

### Project-Level Tools

Project-level tools in `./.kader/custom/tools/` are automatically discovered and loaded. They don't require any configuration — just add the tool to the directory.

### Refresh Command

Use `/refresh` to reload settings and tools without restarting the CLI:

- Reloads `settings.json` from disk
- Re-discovers project-level tools
- Re-loads user-level tools based on updated settings
- Recreates the workflow with new configuration

This is useful when:
- Adding new tools to your project
- Enabling/disabling tools in settings
- Changing model or provider settings

## Model Selection Interface

The `/models` command uses a two-step interactive flow:

1. **Agent selection** — Choose which agent to update (Main Agent or Sub Agent)
2. **Model selection** — Browse and pick from all available provider models

Features:

- Configure main (planner) and sub (executor) agents independently
- See the current model for the selected agent
- Changes are persisted to `~/.kader/settings.json`
- Cancel at any step without changing the current model
- Agents pinned in code show as `(pinned in code)` and are skipped — the
  Kader CLI pins no model, so both agents are available here

## Project Structure

The CLI is now a thin terminal harness built on `kader/harness`:

```
kader/harness/            # Reusable harness (framework side)
├── base.py               # BaseHarness — UI-agnostic harness logic
├── ui.py                 # HarnessUI protocol implemented by every harness
├── settings/             # KaderSettings + load/save/migrate
├── commands/             # BaseCommand + /connect, /init, /refresh, /update
├── callbacks/            # SubagentTrackerCallback + settings-driven loading
├── tools/                # ToolLoader + settings-driven loading
├── sessions.py           # Sessions metadata lock file
├── project.py            # Project dir + closest-.kader resolution
├── theme.py              # KADER_THEME + WELCOME_BANNER
├── utils.py              # Command metadata and help text
├── yaml_harness.py       # YAML harness: config loader, PlainUI, runner
└── terminal/             # Thin re-export of cli.app.KaderApp

cli/
├── app.py          # Terminal harness (Rich + prompt_toolkit) on BaseHarness
├── utils.py        # Compatibility shim -> kader.harness.utils
├── sessions_metadata.py  # Compatibility shim -> kader.harness.sessions
├── __init__.py     # Package exports
├── __main__.py     # Entry point
├── settings/       # Compatibility shim -> kader.harness.settings
├── callbacks/      # Compatibility shim -> kader.harness.callbacks
├── tools/          # Compatibility shim -> kader.harness.tools
└── commands/       # Compatibility shim -> kader.harness.commands
```

See `kader/harness/README.md` for how to build another harness (TUI, web,
headless) and `examples/harness_headless.py` for a runnable example.

## YAML Harness (`kader run`)

Run a harness described by a YAML file with plain output — no Rich panels, no
prompt_toolkit, no menus:

```bash
kader run --yaml harness.yaml "review the last commit"   # one-shot query
kader run --yaml harness.yaml                            # plain stdin loop
```

```yaml
name: reviewer
use_persistence: false
interrupt_before_tool: true
main_agent:
  provider: opencode_go
  model: gpt-6-luna
  thinking_effort: medium      # optional
sub_agent:
  provider: opencode_go
  model: gpt-6-luna
valid_agent_ids: []
# use_default_executor: false   # planner delegates only to .kader/subagents
```

- Every key overrides `~/.kader/settings.json` for that run and is never
  written back; omitted keys keep their settings value (so `/models` still
  governs them, and it skips YAML-pinned agents).
- Invalid files fail fast: unknown keys, wrong types, unknown providers,
  missing files and malformed YAML are reported together and the command
  exits non-zero.
- Tool calls are approved with `y` on stdin; when stdin is not a terminal
  they are rejected instead of running unattended.
- The harness' project is the YAML file's directory: project-level `.kader`
  content (subagents, skills, commands, custom tools, callbacks) is found in
  the closest `.kader` at or above it, so the config carries its project
  wherever you launch it from. The runner prints it as
  `[harness] project=... (.kader=...)`.

The example ships a project-level sub-agent in
`examples/harness_yaml/.kader/subagents/docs-writer.yaml`, which the planner
can delegate to even when you launch it from the repository root. Project-level
sub-agents are always enabled — no `settings.json` entry needed (only
user-level sub-agents in `~/.kader/subagents` are gated by the `subagents`
list).

It also ships two custom tools in `.kader/custom/tools/` — `datetime_tool`
and `file_stats_tool` — both kept off the planner and executors
(`{"agent": "subagent"}`) so only the sub-agent that lists them in `tools:`
gets them (`datetime`, `code-metrics`), plus the `tech-doc-structure` skill
the `docs-writer` loads via its `skills:` list. Custom tools are handed to
the workflow, so a sub-agent can reference them by name alongside the
built-in ones.

See `kader/harness/README.md` for the full schema and
`examples/harness_yaml/reviewer.yaml` for a runnable example.

## Settings

Kader stores user preferences in `~/.kader/settings.json`. This file is created automatically on first run with default values:

```json
{
  "main-agent": {"provider": "ollama", "model": "glm-5:cloud"},
  "sub-agent": {"provider": "ollama", "model": "glm-5:cloud"},
  "auto-update": false,
  "callbacks": [],
  "tools": [],
  "use_persistence": false,
  "interrupt_before_tool": true
}
```

Settings are updated automatically when you switch models via `/models` — the model changes, the configured `thinking-effort` stays. You can also edit the file directly. The `callbacks` and `tools` directories at `~/.kader/custom/callbacks` and `~/.kader/custom/tools` are also created automatically.

### Available Settings

| Field | Description | Default |
|-------|-------------|---------|
| `main-agent` | Planner block: `provider`, `model`, `thinking-effort` | `ollama` / `glm-5:cloud` |
| `sub-agent` | Executor block: `provider`, `model`, `thinking-effort` | `ollama` / `glm-5:cloud` |
| `auto-update` | Automatically update Kader on startup | `false` |
| `callbacks` | List of user-level callbacks to enable | `[]` |
| `tools` | List of user-level custom tools to enable | `[]` |
| `use_persistence` | Persist conversations to disk (when a harness does not set it in code) | `false` |
| `interrupt_before_tool` | Pause for confirmation before running tools (when a harness does not set it in code) | `true` |

`thinking-effort` is optional (`none` · `minimal` · `low` · `medium` ·
`high` · `xhigh` · `max`) and sets how hard each agent reasons; when a model
does not support the level you ask for, Kader clamps it to the nearest one it
does and logs a warning. The older flat keys (`main-agent-provider` and
friends) are still read and rewritten into blocks on the next start.

The interactive CLI always persists sessions (`use_persistence = True` in
code) and takes `interrupt_before_tool` from this file, so set
`"interrupt_before_tool": false` to stop asking before every tool run.

### Callbacks Configuration

The `callbacks` field is an array of callback objects:

```json
{
  "callbacks": [
    {"name": "my_callback", "enabled": "true"},
    {"name": "other_callback", "enabled": "false"}
  ]
}
```

- `name`: The filename (without `.py` extension) in `~/.kader/custom/callbacks/`
- `enabled`: `"true"` to enable, `"false"` to disable

When Kader starts, it automatically:
1. Creates `~/.kader/custom/callbacks/` directory if it doesn't exist
2. Discovers any callback files in that directory
3. Adds them to settings with `enabled: "false"` by default
4. Loads enabled callbacks from settings

Use `/refresh` to reload callbacks after making changes.

### Auto-Update

When `auto-update` is set to `true`, Kader will automatically check for and install updates on every startup. The update is performed silently using `uv tool upgrade kader`.

## Changing the Model

Use the `/models` command to interactively switch models per agent. Kader supports multiple providers with the format `provider:model`.

Both agents take their model from `~/.kader/settings.json`, and `/models`
persists the choice there — it only ever changes settings-driven values, so a
harness that pins `main_agent_*` / `sub_agent_*` in code keeps its model (see
[`kader/harness/README.md`](kader/harness/README.md)).

### Supported Providers

| Provider | Format | Example |
|----------|--------|---------|
| Ollama (local) | `ollama:model` | `ollama:llama3` |
| Ollama (cloud) | `ollama:model:cloud` | `ollama:minimax-m2.5:cloud` |
| Google Gemini | `google:model` | `google:gemini-2.5-flash` |
| Mistral | `mistral:model` | `mistral:small-3.1` |
| Anthropic | `anthropic:model` | `anthropic:claude-3.5-sonnet` |
| OpenAI | `openai:model` | `openai:gpt-4o` |
| Moonshot (Kimi) | `moonshot:model` | `moonshot:kimi-k2.5` |
| Z.ai (GLM) | `zai:model` | `zai:glm-5` |
| OpenRouter | `openrouter:model` | `openrouter:anthropic/claude-3.5-sonnet` |
| OpenCode | `opencode:model` | `opencode:claude-3.5-sonnet` |
| Groq | `groq:model` | `groq:llama-3.3-70b-versatile` |

### Environment Variables

API keys can be set interactively using `/connect` in the CLI (including the Tavily web-search service), or with `kader connect -p <name>`. Alternatively, set them directly:

```bash
# Ollama Cloud (get from https://ollama.com/settings)
export OLLAMA_API_KEY="your-ollama-api-key"

# Google Gemini
export GOOGLE_API_KEY="your-google-api-key"

# Tavily web search (get from https://app.tavily.com)
export TAVILY_API_KEY="your-tavily-api-key"

# Other providers...
export ANTHROPIC_API_KEY="your-anthropic-api-key"
export MISTRAL_API_KEY="your-mistral-api-key"
export OPENAI_API_KEY="your-openapi-key"
export MOONSHOT_API_KEY="your-kimi-api-key"
export ZAI_API_KEY="your-glm-api-key"
export OPENROUTER_API_KEY="your-openrouter-api-key"
export OPENCODE_API_KEY="your-opencode-api-key"
export GROQ_API_KEY="your-groq-api-key"
```

## Configuration

Kader automatically creates a `.kader` directory in your home directory on first run. This stores:

- Settings in `~/.kader/settings.json`
- Session data in `~/.kader/sessions/`
- Environment variables in `~/.kader/.env`
- Memory files in `~/.kader/memory/`

## Troubleshooting

### Common Issues

- **No models found**: Make sure your provider is configured and API keys are set
- **Connection errors**: Verify that the provider service is accessible
- **Import errors**: Run `uv sync` to ensure all dependencies are installed

### Debugging

If you encounter issues:

1. Check that your provider is configured: API keys set or Ollama running
2. Verify your model is available: `/models` to list
3. Check the logs for specific error messages
