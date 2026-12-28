<p align="center">
  <img src="assets/logos/kader.png" alt="Kader logo" width="280">
</p>

# Kader

Kader is an intelligent coding agent designed to assist with software development tasks. It provides a comprehensive framework for building AI-powered agents with advanced reasoning capabilities and tool integration.

## Features

- 🤖 **AI-powered Code Assistance** - Support for multiple LLM providers:
  - **Ollama**: Local LLM execution for privacy and speed.
  - **Ollama Cloud**: Cloud-based models via [ollama.com](https://ollama.com).
  - **Google Gemini**: Cloud-based powerful models via the Google GenAI SDK.
  - **Anthropic**: High-quality Claude models via the Anthropic SDK.
- 🖥️ **Interactive CLI** - Modern terminal interface built with Rich & prompt_toolkit:
  - **Beautiful Output**: Markdown rendering, styled panels, and dynamic tables.
  - **Interactive Tools**: Built-in interactive prompts for model selection and tool confirmation.
- ⚡ **Core CLI** - Lightweight command-line interface for one-shot operations:
  - `kader` - Launch the interactive AI coding agent
  - `kader chat -q "..."` - Send a one-shot query (no persistence)
  - `kader init` - Initialize `.kader` directory and generate KADER.md
  - `kader model` - Show and switch LLM models
  - `kader sessions` - List saved sessions and resume one
  - `kader run --yaml FILE [QUERY]` - Run a harness described by a YAML file (plain output)
  - `kader update` - Check for and install updates
  - `kader connect` - Connect a provider or service by setting its API key
- 🛠️ **Tool Integration** - File system, command execution, web search, and more.
- 🧠 **Memory Management** - State persistence, conversation history, and isolated sub-agent memory.
- 🔁 **Session Management** - Save and load conversation sessions.
- ⌨️ **Keyboard Shortcuts** - Efficient navigation and operations.
- 📝 **YAML Configuration** - Agent configuration via YAML files, and whole harnesses runnable from one file (`kader run --yaml`).
- 🔄 **Planner-Executor Framework** - Sophisticated reasoning and acting architecture using task planning and delegation.
- 🗂️ **File System Tools** - Read, write, search, and edit files with automatic `.gitignore` filtering.
- 🤝 **Agent-As-Tool** - Spawn sub-agents for specific tasks with isolated memory and automated context aggregation.
- 🎯 **Agent Skills** - Modular skill system for specialized domain knowledge and task-specific instructions.
- ⚡ **Special Commands** - Create custom command agents from `CONTENT.md` files in `~/.kader/commands`
- 🔧 **Custom Tools** - Create custom tools for specific tasks, available to planner and/or executor agents
- 🧩 **Harness Architecture** - UI-agnostic agent runtime (`kader.harness`) with pluggable UIs: interactive terminal or custom/headless UIs implementing the `HarnessUI` protocol.

## Installation

### Prerequisites

- Python 3.11 or higher
- [Ollama](https://ollama.ai/) (optional, for local LLMs)
- [uv](https://docs.astral.sh/uv/) package manager (recommended) or [pip](https://pypi.org/project/pip/)

### Using uv (recommended)

```bash
# Clone the repository
git clone https://github.com/your-repo/kader.git
cd kader

# Install dependencies with uv
uv sync

# Run the CLI
uv run python -m cli
```

### Using uv tool

With uv tool, you can install Kader globally and run it directly with the `kader` command:

```bash
# Install Kader globally using uv tool
uv tool install kader

# Run the CLI
kader
```

### Using pip

```bash
# Clone the repository
git clone https://github.com/your-repo/kader.git
cd kader

# Install in development mode
pip install -e .

# Run the CLI
python -m cli
```

## Quick Start

### Running the CLI

```bash
# Launch the interactive Kader CLI
kader

# Or run a one-shot operation
kader init       # Initialize .kader directory
kader model      # Show and switch LLM models
kader sessions   # List saved sessions and resume one
kader update     # Check for and install updates
kader connect    # Set up provider or service API keys
kader chat -q "Write a hello world in Python"  # One-shot query
kader run --yaml my-harness.yaml "Do a thing"  # YAML harness, plain output
kader run --yaml my-harness.yaml               # YAML harness, stdin loop

# Using uv or pip
uv run python -m cli
python -m cli
```

### First Steps in CLI

Once the CLI is running:

1. Type any question to start chatting with the agent.
2. Use `/help` to see available commands.
3. Use `/connect` to set up a provider's or service's API key interactively.
4. Use `/models` to check and interactively switch available models.
5. Run terminal commands directly by prefixing with `!` (e.g. `!ls -la`).

## Configuration

When the kader module is imported for the first time, it automatically creates a `.kader` directory in your home directory and a `.env` file.

### Environment Variables

The application automatically loads environment variables from `~/.kader/.env`:

- `OLLAMA_API_KEY`: API key for Ollama Cloud (for cloud models at ollama.com). Get your key from https://ollama.com/settings
- `GOOGLE_API_KEY`: API key for Google Gemini (required for Google Provider).
- `ANTHROPIC_API_KEY`: API key for Anthropic Claude (required for Anthropic Provider).
- `TAVILY_API_KEY`: Tavily API key (https://app.tavily.com). Switches the `web_search` / `web_fetch` tools from Ollama to Tavily. Set it with `/connect` or `kader connect -p tavily`.
- Additional variables can be added to the `.env` file and will be automatically loaded.

### Memory and Sessions

Kader stores data in `~/.kader/`:

- Sessions: `~/.kader/memory/sessions/`
- Configuration: `~/.kader/`
- Memory files: `~/.kader/memory/`
- Checkpoints: `~/.kader/memory/sessions/<session-id>/executors/` (Aggregated context from sub-agents)

### Settings

User preferences are stored in `~/.kader/settings.json`, created automatically on first run:

```json
{
  "main-agent": {"provider": "ollama", "model": "glm-5:cloud"},
  "sub-agent": {"provider": "ollama", "model": "glm-5:cloud"},
  "auto-update": false,
  "callbacks": [],
  "tools": [],
  "subagents": [],
  "use_persistence": false,
  "interrupt_before_tool": true
}
```

| Field                 | Description                                  | Default       |
| --------------------- | -------------------------------------------- | ------------- |
| `main-agent`          | Planner block: `provider`, `model`, `thinking-effort` | `ollama` / `glm-5:cloud` |
| `sub-agent`           | Executor block: `provider`, `model`, `thinking-effort` | `ollama` / `glm-5:cloud` |
| `auto-update`         | Automatically update Kader on startup        | `false`       |
| `callbacks`           | List of user-level callbacks to enable       | `[]`          |
| `tools`               | List of user-level custom tools to enable    | `[]`          |
| `subagents`           | List of user-level subagents to enable       | `[]`          |
| `use_persistence`     | Persist conversations to disk                | `false`       |
| `interrupt_before_tool` | Pause for confirmation before running tools | `true`        |
| `auto_install_tool_deps` | Install the packages custom tools declare without asking | `false` |

`thinking-effort` inside a block is optional (`none` · `minimal` · `low` ·
`medium` · `high` · `xhigh` · `max`) and sets how hard that agent reasons;
unsupported levels are clamped to the nearest one the model supports.

Settings are managed by `kader.harness.settings` (`KaderSettings`), which every
harness — terminal or custom — reads and writes.

`use_persistence` and `interrupt_before_tool` are the defaults for harnesses
that do not set them in code: a harness class that declares
`use_persistence` / `interrupt_before_tool` (like the Kader CLI, which always
persists) keeps its own value, so editing these two keys changes harnesses
that fall back to the settings — the interactive CLI takes
`interrupt_before_tool` from here, and `kader chat` never persists sessions.

#### Auto-Update

When `auto-update` is set to `true`, Kader will automatically check for and install updates on every startup using `uv tool upgrade kader`. The update is performed silently.

You can also manually check for updates using the `/update` command. If a newer version is available, it will upgrade Kader and restart the CLI. If you're already on the latest version, it will display a confirmation message.

## Harness

The runtime shell around the agent lives in the **`kader.harness`** package. A *harness* owns everything an agent needs to be usable by a human or a program:

- persistent settings (`~/.kader/settings.json`)
- session persistence and the sessions metadata lock file
- the `PlannerExecutorWorkflow` (planner + executors, callbacks, custom tools, subagents)
- command handling (`/models`, `/sessions`, `/cost`, special commands, `!shell`, ...)
- the conversation loop, including todo-based continuation

All user interaction goes through the `HarnessUI` protocol, so the same harness logic backs the terminal CLI and can back a TUI, a web/API server, an IDE integration or a headless runner.

### Package Layout

| Module | Purpose |
| ------ | ------- |
| `kader.harness.base` | `BaseHarness` — UI-agnostic harness core |
| `kader.harness.ui` | `HarnessUI` protocol (output, progress, callbacks, input) |
| `kader.harness.context` | `HarnessContext` — what built-in commands may depend on |
| `kader.harness.commands` | `BaseCommand` + built-in commands (`connect`, `initialize`, `refresh`, `update`) |
| `kader.harness.settings` | `KaderSettings` + load/save/ensure/migrate |
| `kader.harness.tools` | `ToolLoader` + `load_tools_from_settings` (custom tools) |
| `kader.harness.callbacks` | `SubagentTrackerCallback` + `load_callbacks_from_settings` |
| `kader.harness.sessions` | `SessionsMetadataManager` + `aupdate_sessions_metadata` |
| `kader.harness.theme` | `KADER_THEME` + `WELCOME_BANNER` (single source of branding) |
| `kader.harness.utils` | Command metadata (`COMMANDS`, `COMMAND_NAMES`, `HELP_TEXT`) |
| `kader.harness.terminal` | Thin re-export of the terminal harness (`cli.app.KaderApp`) |

### The terminal UI is a thin layer

The Rich + prompt_toolkit implementation lives in the top-level `cli` package: `KaderApp` (`cli/app.py`) subclasses `BaseHarness`, implements the `HarnessUI` methods, and adds only what is terminal-specific (slash-command dispatch, welcome banner, prompt loop). It is re-exported here:

```python
from kader.harness.terminal import KaderApp
```

Importing `kader.harness` does **not** import `cli` — the terminal harness is exposed lazily, so importing the framework does not pull in terminal dependencies beyond what `kader` already requires. Only `kader.harness.terminal` (or the lazy `kader.harness.KaderApp` attribute) imports `cli.app`.

The old top-level modules (`cli/settings`, `cli/commands`, `cli/tools`, `cli/callbacks`, `cli/utils.py` and `cli/sessions_metadata.py`) are now backward-compatible shims that re-export from `kader.harness`, so existing imports (`from cli.settings import load_settings`, ...) keep working.

### Running a custom / headless harness

Implement the **full** `HarnessUI` protocol, subclass `BaseHarness`, and assign your UI before calling `super().__init__()` (the harness wires the UI callbacks while building the workflow, so a partial UI fails at construction):

```python
import asyncio

from kader.harness import BaseHarness


class HeadlessUI:
    """Any object implementing the HarnessUI protocol (see kader/harness/ui.py)."""

    # ── Output ──
    def print_raw(self, *args, **kwargs): print(*args)
    def print_user_message(self, message): print(f">>> {message}")
    def print_assistant_message(self, message, model_name=None, usage_cost=None, session_title=None): print(message)
    def print_system_message(self, message, style="kader.info"): print(message)
    def print_panel(self, title, body, border_style="cyan"): print(title, body)
    def print_table(self, title, columns, rows): print(title, rows)
    def clear(self): pass

    # ── Progress ──
    def start_spinner(self): pass
    def stop_spinner(self): pass

    # ── Agent-thread callbacks (required at construction) ──
    def confirm_tool(self, message): return (True, None)      # auto-approve
    def direct_execution(self, message, tool_name, tool_args=None): pass
    def tool_execution_result(self, tool_name, success, result, tool_args=None): pass
    def display_tool_content(self, tool_name, tool_args): pass
    def command_output(self, output): print(output, end="")
    def command_input(self): return None
    def subagent_start(self, agent_name): pass
    def subagent_end(self, agent_name): pass

    # ── Harness-loop input ──
    def can_ask(self): return False
    async def choice(self, message, options): return None
    async def prompt(self, text): return ""


class MyHarness(BaseHarness):
    name = "my_harness"           # workflow/agent name used for persistence
    use_persistence = False       # no session files for a throwaway harness
    valid_agent_ids = set()       # keep this harness out of the sessions lock file

    def __init__(self):
        self.ui = HeadlessUI()
        super().__init__()


response = asyncio.run(MyHarness().arun("Summarize the repository"))
```

A complete, runnable example lives in [`examples/harness_headless.py`](examples/harness_headless.py):

```bash
uv run python examples/harness_headless.py "Summarize pyproject.toml"
```

See [`kader/harness/README.md`](kader/harness/README.md) for the full layout, the useful `BaseHarness` API and the harness identity class attributes.

## CLI Commands

### Core CLI Commands

| Command | Description |
| ------- | ----------- |
| `kader` | Launch the interactive AI coding agent |
| `kader chat -q "..."` | Send a one-shot query to the AI agent (no persistence) |
| `kader init` | Initialize .kader directory and generate KADER.md |
| `kader model` | Show and switch LLM models |
| `kader sessions` | List saved sessions and resume a session |
| `kader run --yaml FILE [QUERY]` | Run a harness described by a YAML file (plain output, no fancy UI) |
| `kader update` | Check for and install updates |
| `kader connect` | Connect a provider or service by setting its API key |
| `kader doctor` | Check custom tools and the packages they need |
| `kader --version` / `-v` | Show the installed version |

### Interactive CLI Commands

| Command     | Description                                                      |
| ----------- | ---------------------------------------------------------------- |
| `/connect`  | Connect a provider or service by setting its API key           |
| `/help`     | Show command reference                                           |
| `/models`   | Show available models (Ollama local & cloud, Google & Anthropic) |
| `/clear`    | Clear conversation and create new session                        |
| `/sessions` | List and load saved sessions                                     |
| `/skills`   | List loaded skills                                               |
| `/commands` | List special commands                                            |
| `/cost`     | Show usage costs                                                 |
| `/init`     | Initialize .kader directory with KADER.md                        |
| `/refresh`  | Reload settings, callbacks and tools, then rebuild the workflow  |
| `/update`   | Check for updates and update Kader if newer version available    |
| `/exit`     | Exit the CLI                                                     |
| `!cmd`      | Run terminal command                                             |

### Keyboard Shortcuts

| Shortcut | Action                   |
| -------- | ------------------------ |
| `Ctrl+C` | Cancel current operation |
| `Ctrl+D` | Exit the CLI             |

## Project Structure

```
kader/
├── cli/                    # Terminal harness + backward-compatible shims
│   ├── app.py             # KaderApp — Rich + prompt_toolkit UI for BaseHarness
│   ├── __init__.py        # Package exports (KaderApp, main)
│   ├── __main__.py        # Entry point for `python -m cli`
│   ├── utils.py           # Shim -> kader.harness.utils
│   ├── sessions_metadata.py # Shim -> kader.harness.sessions
│   ├── settings/          # Shim -> kader.harness.settings
│   ├── callbacks/         # Shim -> kader.harness.callbacks
│   ├── tools/             # Shim -> kader.harness.tools
│   └── commands/          # Shim -> kader.harness.commands
│       ├── base.py        # Base command class
│       ├── connect.py     # /connect command
│       ├── initialize.py  # /init command
│       ├── refresh.py     # /refresh command
│       └── update.py      # /update command
├── examples/              # Example implementations
│   ├── memory_example.py  # Memory management examples
│   ├── google_example.py  # Google Gemini provider examples
│   ├── anthropic_example.py # Anthropic Claude provider examples
│   ├── planner_executor_example.py # Advanced workflow examples
│   ├── turn_limit_example.py # Turn budget / exhaustion demo (mock provider, offline)
│   ├── harness_headless.py # Headless (non-terminal) harness example
│   ├── harness_yaml/     # Harness described in YAML (kader run --yaml)
│   │   ├── .kader/subagents/ # Project-level sub-agent (docs-writer)
│   │   └── reviewer.yaml # Harness config: pinned models, turn budget, plain runner
│   ├── skills/           # Agent skills examples
│   │   ├── hello/        # Greeting skill with instructions
│   │   ├── calculator/   # Math calculation skill
│   │   └── react_agent.py # Skills demo with ReAct agent
│   └── README.md         # Examples documentation
├── kader/                # Core framework
│   ├── agent/            # Agent implementations (Planning, ReAct)
│   ├── cli/              # Core CLI (kader command-line interface)
│   ├── harness/          # UI-agnostic harness runtime (kader.harness)
│   │   ├── base.py       # BaseHarness — settings, sessions, workflow, commands
│   │   ├── ui.py         # HarnessUI protocol (pluggable UIs)
│   │   ├── context.py    # HarnessContext protocol
│   │   ├── commands/     # Built-in commands (connect, init, refresh, update)
│   │   ├── settings/     # KaderSettings load/save/migrate
│   │   ├── tools/        # Custom tool loader
│   │   ├── callbacks/    # Callback loading + subagent tracker
│   │   ├── sessions.py   # Sessions metadata manager
│   │   ├── theme.py      # KADER_THEME + WELCOME_BANNER
│   │   ├── utils.py      # Command metadata + help text
│   │   ├── terminal/     # Re-export of cli.app.KaderApp
│   │   └── README.md     # How to build a harness
│   ├── memory/           # Memory management & persistence
│   ├── providers/        # LLM providers + LLMProviderFactory
│   ├── tools/            # Tools (File System, Web, Command, AgentTool)
│   ├── prompts/          # Prompt templates (Jinja2)
│   ├── workflows/        # Workflow executors (PlannerExecutorWorkflow)
│   └── utils/            # Utilities (Checkpointer, ContextAggregator)
├── pyproject.toml        # Project dependencies
├── README.md             # This file
└── uv.lock               # Dependency lock file
```

## Core Components

### Agents

Kader provides a robust agent architecture:

- **ReActAgent**: Reasoning and Acting agent that combines thoughts with actions.
- **PlanningAgent**: High-level agent that breaks complex tasks into manageable plans.
- **BaseAgent**: Abstract base class for creating custom agent behaviors.

### LLM Providers

Kader supports multiple backends:

- **OllamaProvider**: Connects to locally running Ollama instances.
- **OllamaProvider (Cloud)**: Connects to cloud models at ollama.com (requires OLLAMA_API_KEY).
- **GoogleProvider**: High-performance access to Gemini models.
- **AnthropicProvider**: Full support for Claude models.

### Agent-As-Tool (AgentTool)

The `AgentTool` allows a `PlanningAgent` (Architect) to delegate work to a `ReActAgent` (Worker). It features:

- **Persistent Memory**: Sub-agent conversations are saved to JSON.
- **Context Aggregation**: Sub-agent research and actions are automatically merged into the main session's `checkpoint.md` via `ContextAggregator`.

### Agent Skills

Kader supports a modular skill system for domain-specific knowledge and specialized instructions:

- **Skill Structure**: Skills are defined as directories containing `SKILL.md` files with YAML frontmatter
- **Skill Loading**: Skills are loaded from `~/.kader/skills` and `./.kader/skills` (highest priority), then the cross-harness `~/.agents/skills` and `./.agents/skills` directories
- **Skill Injection**: Available skills are automatically injected into the system prompt
- **Skills Tool**: Agents can load skills dynamically using the `skills_tool`

### Special Commands

Kader supports special commands — custom command agents that can be invoked from the CLI:

- **Command Structure**: Commands can be defined as either:
  - **Directory**: `<command-name>/CONTENT.md` (can include additional files like templates, assets)
  - **Direct file**: `<command-name>.md` (simple command without extra files)
  - **Sub-commands**: `<command-name>/<subcommand>.md` (multiple commands in one directory)
- **Command Loading**: Commands are loaded from `./.kader/commands/` (higher priority) and `~/.kader/commands/`
- **Command Invocation**: Use `/<command-name> <task>` or `/<command-name>/<subcommand> <task>` to execute a command
- **Memory Persistence**: Command executions are saved to `~/.kader/memory/sessions/<session-id>/executors/<command-name>-<uuid>/conversation.json`

#### Creating a Special Command

**Option 1: Directory format** (with additional files)

```
~/.kader/commands/mycommand/
├── CONTENT.md          # Required - command instructions
├── templates/          # Optional - templates, scripts
└── assets/            # Optional - files
```

**Option 2: Simple file format**

```
~/.kader/commands/mycommand.md
```

**Option 3: Directory with sub-commands**

```
~/.kader/commands/mycommand/
├── CONTENT.md           # Main command (/mycommand)
├── subcommand1.md       # Sub-command (/mycommand/subcommand1)
├── subcommand2.md       # Sub-command (/mycommand/subcommand2)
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

#### Example: Lint and Test Command

```
~/.kader/commands/lint-test/
└── CONTENT.md
```

```yaml
---
description: Lint and test the codebase
---

You are a Lint and Test Agent. Run linting and tests when requested.

## Instructions

1. Run: uv run ruff check .
2. Run: uv run ruff format --check .
3. Run: uv run pytest -v
4. Report results
```

**Usage:**

```
/lint-test
/lint-test run full check
```

Use `/commands` to list all available special commands.

### Subagents (Custom Sub-Agents)

Subagents are specialized AI agents that can be delegated to by the planner in the Planner-Executor workflow. They are defined as YAML files and automatically discovered and registered as tools that the planner can invoke.

#### Subagent File Format

Subagents are loaded from:

- `./.kader/subagents/` — Project-level subagents (always enabled)
- `~/.kader/subagents/` — User-level subagents (gated by `settings.json`)

Each subagent is a YAML file with the following structure:

**Option 1: Flat file format**

```
~/.kader/subagents/code_reviewer.yaml
```

**Option 2: Directory format** (with additional template files)

```
~/.kader/subagents/code_reviewer/
└── template.yaml
```

**YAML format:**

```yaml
name: code-reviewer
objective: >
  Use for code review tasks including analyzing code quality,
  finding bugs, suggesting improvements, and reviewing pull requests
system_prompt: |
  You are an expert code reviewer specializing in thorough,
  constructive code reviews. Focus on code quality, bug detection,
  and best practices.
tools:
  - read_file
  - read_directory
  - grep
  - glob
```

| Field           | Description                                                               |
| --------------- | ------------------------------------------------------------------------- |
| `name`          | Unique subagent identifier (kebab-case, used as tool name)                |
| `objective`     | Description to help the planner decide when to use this subagent          |
| `system_prompt` | The system prompt defining the subagent's behavior and instructions       |
| `tools`         | List of tool names available to the subagent (empty = all standard tools; non-empty = strict allowlist) |
| `skills`        | List of skill names the subagent may load (absent = no skills) |

#### How Subagents Work

1. **Discovery**: On workflow startup, Kader scans subagent directories for YAML files
2. **Registration**: Each discovered subagent becomes an `AgentTool` registered with the planner
3. **Delegation**: The planner can invoke subagents by name (e.g., `code-reviewer`) to handle specialized tasks
4. **Isolation**: Each subagent runs with its own memory context, tool set, and provider
5. **Context Aggregation**: Subagent outputs are automatically aggregated into the session's checkpoint

#### User-Level Subagent Configuration

User-level subagents are controlled via `~/.kader/settings.json`:

```json
{
  "subagents": [
    { "name": "code-reviewer", "enabled": "true" },
    { "name": "research-agent", "enabled": "false" }
  ]
}
```

- `name`: Matches the YAML file stem (e.g., `code-reviewer` from `code_reviewer.yaml`)
- `enabled`: `"true"` to enable, `"false"` to disable
- Subagents not listed in settings are skipped
- Project-level subagents are always enabled regardless of settings

### Subagent UI Context

When your planner delegates tasks to an executor or custom subagent, the CLI shows a distinct UI indicating you are inside a subagent context:

```
[Kader is thinking... spinner]

[^^] Executor Started
│ Entering subagent mode — actions are now executed by Executor │

[Executor is working... spinner]

  ⚡ [executor] read_file: Reading file...
  [+] [executor] read_file completed successfully

[✓] Executor finished
  [+] executor completed successfully
```

This visual distinction helps you understand which agent is executing actions at any point during a conversation.

### Custom Tools

Kader supports custom tools that can be added at user-level or project-level. Custom tools extend agent capabilities beyond built-in tools.

#### Tool Locations

- **Project-level**: `./.kader/custom/tools/` (always enabled)
- **User-level**: `~/.kader/custom/tools/` (requires configuration in settings.json)

If a tool needs extra Python packages, list them in a `requirements.txt` in the tool's directory. Kader asks before installing them. See the [CLI docs](docs/cli/index.md#tools-that-need-extra-packages).

#### Creating a Custom Tool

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

#### Agent Targeting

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

#### Example: DateTimeTool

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

### File System Tools with Gitignore Filtering

The file system tools (`read_directory`, `grep`, `glob`) automatically filter out files and directories that match patterns defined in `.gitignore` files.

You can disable this filtering by passing `apply_gitignore_filter=False` when creating tools:

```python
from pathlib import Path
from kader.tools.filesys import get_filesystem_tools

# With filtering (default)
tools = get_filesystem_tools(base_path=Path.cwd())

# Without filtering
tools = get_filesystem_tools(base_path=Path.cwd(), apply_gitignore_filter=False)
```

Example skill structure:

```
~/.kader/skills/hello/
├── SKILL.md
└── scripts/
    └── hello.py
```

Example skill (`SKILL.md`):

```yaml
---
name: hello
description: Skill for ALL greeting requests
---

# Hello Skill

This skill provides the greeting format you must follow.

## How to greet

Always greet the user with:
- A warm welcome
- Their name if mentioned
- A friendly emoji
```

### Memory Management

- **SlidingWindowConversationManager**: Maintains context within token limits.
- **PersistentSlidingWindowConversationManager**: Auto-saves sub-agent history.
- **Checkpointer**: Generates markdown summaries of agent actions.

## Development

### Setting up for Development

```bash
# Clone the repository
git clone https://github.com/your-repo/kader.git
cd kader

# Install in development mode with uv
uv sync

# Run the CLI
uv run python -m cli
```

### Running Tests

```bash
# Run tests with uv
uv run pytest

# Run tests with specific options
uv run pytest --verbose
```

### Code Quality

Kader uses various tools for maintaining code quality:

```bash
# Run linter
uv run ruff check .

# Format code
uv run ruff format .
```

## Troubleshooting

### Common Issues

- **No models found**: Ensure your providers are correctly configured. Use `/connect` to set API keys interactively. For Ollama, run `ollama serve`.
- **Connection errors**: Verify internet access for cloud providers and local service availability for Ollama.

## Contributing

We welcome contributions! Please see [CONTRIBUTING.md](CONTRIBUTING.md) for detailed guidelines on:

- Setting up your development environment
- Code style guidelines
- Running tests
- Submitting pull requests

### Quick Start for Contributors

```bash
# Fork and clone
git clone https://github.com/your-username/kader.git
cd kader

# Install dependencies
uv sync

# Run tests
uv run pytest

# Run linter
uv run ruff check .
```

### Coding with AI

This project ships AI skills so coding agents get the right context on demand. There are two sets to know about:

#### 1. Contributing to this repository — `contributing-to-kader`

When working with AI assistants on this codebase, they should use the `contributing-to-kader` skill located in [`.kader/skills/contributing-to-kader`](.kader/skills/contributing-to-kader). This skill provides AI agents with essential guidelines including:

- Core development rules (linting, formatting, testing)
- Key commands for development workflow
- Project structure overview
- Best practices for contributing

#### 2. Developing with the Kader framework — the official [kader-skills](https://github.com/Kader-AI-hub/kader-skills) pack

If you are building on top of Kader (agents, harnesses, tools, providers), have your AI assistant load the official [kader-skills](https://github.com/Kader-AI-hub/kader-skills) pack (also on [skills.sh](https://www.skills.sh/kader-ai-hub/kader-skills)), which teaches Kader's API on demand:

| Skill | Covers |
| ----- | ------ |
| [`kader-core`](https://github.com/Kader-AI-hub/kader-skills/tree/main/skills/kader-core) | Providers, tool system, memory/sessions, callbacks, configuration (`~/.kader`, `settings.json`, env keys, agent YAML) |
| [`kader-agents`](https://github.com/Kader-AI-hub/kader-skills/tree/main/skills/kader-agents) | `BaseAgent`/ReAct/Planning, Planner-Executor workflow, YAML sub-agents, special commands, the skills system |
| [`kader-harness`](https://github.com/Kader-AI-hub/kader-skills/tree/main/skills/kader-harness) | `BaseHarness`, `HarnessUI` protocol, project `.kader` discovery, YAML harnesses, CLI reference |

Install all three in one command (or individual skills with `--skill kader-core`, etc.):

```bash
npx skills add Kader-AI-hub/kader-skills
```

Skills install into `./.agents/skills/`, a directory Kader discovers automatically. Manual alternatives and per-skill installation are described in [Working with Agents](docs/working-with-agents.md#the-kader-skills-pack).

AI assistants can load any installed skill with the `skills_tool` to get specialized instructions, and you can list loaded skills inside the CLI with `/skills`.

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- Built with [Rich](https://github.com/Textualize/rich) and [prompt_toolkit](https://python-prompt-toolkit.readthedocs.io/) for the beautiful CLI interface.
- Uses [Ollama](https://ollama.ai/) for local LLM execution.
- Powered by [Google Gemini](https://ai.google.dev/) for advanced cloud-based reasoning.
- Enhanced by [Anthropic Claude](https://www.anthropic.com/) for high-quality coding assistance.
