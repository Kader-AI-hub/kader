# Kader Harness

A **harness** is the runtime shell around a Kader agent. It owns everything an
agent needs to be usable by a human or a program:

- persistent settings (`~/.kader/settings.json`)
- session persistence and the sessions metadata lock file
- the `PlannerExecutorWorkflow` (planner + executors, callbacks, custom tools, subagents)
- command handling (`/models`, `/sessions`, `/cost`, special commands, `!shell`, ...)
- the conversation loop, including todo-based continuation

All user interaction goes through the `HarnessUI` protocol, so the same harness
logic backs the terminal CLI and can back a TUI, a web/API server, an IDE
integration or a headless runner.

## Layout

```
kader/harness/
├── __init__.py        # public API (lazy-exposes the terminal harness)
├── base.py            # BaseHarness — UI-agnostic harness logic
├── ui.py              # HarnessUI protocol (output, progress, callbacks, input)
├── context.py         # HarnessContext — what built-in commands may depend on
├── settings/          # KaderSettings + load/save/ensure/migrate
├── commands/          # BaseCommand + connect / initialize / refresh / update
├── callbacks/         # SubagentTrackerCallback + load_callbacks_from_settings
├── tools/             # ToolLoader + load_tools_from_settings
├── sessions.py        # SessionsMetadataManager + aupdate_sessions_metadata
├── project.py         # project dir + closest-.kader resolution
├── theme.py           # KADER_THEME + WELCOME_BANNER (single source)
├── utils.py           # command metadata (COMMANDS, COMMAND_NAMES, HELP_TEXT)
├── yaml_harness.py    # YAML harness: config loader, PlainUI, runner
└── terminal/          # thin re-export of the terminal harness (cli.app.KaderApp)
```

## Building a harness

Implement `HarnessUI`, then subclass `BaseHarness`:

```python
import asyncio

from kader.harness import BaseHarness


class MyUI:
    """Any object implementing the HarnessUI protocol."""

    def print_raw(self, *args, **kwargs): print(*args)
    def print_user_message(self, message): print(f">>> {message}")
    def print_assistant_message(self, message, model_name=None, usage_cost=None, session_title=None): print(message)
    def print_system_message(self, message, style="kader.info"): print(message)
    def print_panel(self, title, body, border_style="cyan"): print(title, body)
    def print_table(self, title, columns, rows): print(title, rows)
    def clear(self): pass
    def start_spinner(self): pass
    def stop_spinner(self): pass
    def confirm_tool(self, message): return (True, None)      # auto-approve
    def direct_execution(self, message, tool_name, tool_args=None): pass
    def tool_execution_result(self, tool_name, success, result, tool_args=None): pass
    def display_tool_content(self, tool_name, tool_args): pass
    def command_output(self, output): print(output, end="")
    def command_input(self): return None
    def subagent_start(self, agent_name): pass
    def subagent_end(self, agent_name): pass
    def can_ask(self): return False
    async def choice(self, message, options): return None
    async def prompt(self, text): return ""


class MyHarness(BaseHarness):
    name = "my_harness"          # workflow / session identity
    use_persistence = True       # persist conversations (overrides settings)
    interrupt_before_tool = True # ask before running tools (overrides settings)
    # Optional: pin the planner in code (sub_agent likewise); anything left
    # None comes from ~/.kader/settings.json. One block = provider + model +
    # thinking effort (from kader.harness.settings import AgentModelSpec)
    main_agent = AgentModelSpec(
        provider="google", model="gemini-2.5-pro", thinking_effort="medium"
    )
    valid_agent_ids = {"my_harness", "my_harness_planner"}

    def __init__(self, session_id=None):
        self.ui = MyUI()         # or: implement the protocol yourself
        super().__init__(session_id)


harness = MyHarness()
response = asyncio.run(harness.arun("Summarize the repository"))
```

A complete, runnable example lives in `examples/harness_headless.py`.

### YAML harnesses

The same harness can be described in a YAML file instead of Python and run
with plain-text output (no Rich, no prompt_toolkit, no menus):

```bash
kader run --yaml harness.yaml "fix the tests"   # one-shot
kader run --yaml harness.yaml                   # plain stdin loop
```

```yaml
name: reviewer                      # defaults to the file stem
use_persistence: false              # omitted keys fall back to settings.json
interrupt_before_tool: false
use_default_executor: true          # false = only your own sub-agents
executor_names: [executor]          # optional (currently not used)
memory_dir: ~/.kader/memory         # optional, ~ expanded
valid_agent_ids: [reviewer]         # optional, defaults to name + name_planner

# One block per agent: provider, model and thinking effort together
main_agent:
  provider: google
  model: gemini-2.5-pro
  thinking_effort: medium           # optional: none|minimal|low|medium|high|xhigh|max
sub_agent:                          # optional
  provider: ollama
  model: glm-5:cloud
  thinking_effort: low
```

Every key is a programmatic override, so the YAML wins over
`~/.kader/settings.json` and is never written back there; keys you leave out
keep their settings value (and therefore stay changeable with `/models`, which
skips YAML-pinned agents). A block may declare only `thinking_effort` — the
model then still comes from `settings.json`. The flat keys
(`main_agent_provider` and friends) are deprecated but still accepted.

In code:

```python
from kader.harness import build_yaml_harness, run_yaml_harness

harness = build_yaml_harness("harness.yaml")   # validates + builds
asyncio.run(run_yaml_harness("harness.yaml", "fix the tests"))
```

`load_harness_config(path)` validates strictly and raises
`HarnessConfigError` listing every problem at once (unknown key, wrong type,
unknown provider, missing file, malformed YAML) — the `kader run` command
prints it and exits non-zero.

`PlainUI` confirms tool calls with `y/n` on stdin and **rejects** them when
stdin is not a terminal, so a piped/CI run never executes tools unattended;
it prints `>>>`/`<<<` turns, `-> tool`/`<- tool` lines and plain tables.

A runnable example lives in `examples/harness_yaml/reviewer.yaml`, together
with project-level content in `examples/harness_yaml/.kader/`: three sub-agents
(`docs-writer`, `datetime`, `code-metrics`), two custom tools — both kept off
the planner/executors with `agent: "subagent"` so only the sub-agent that
lists them in `tools:` gets them — and the `tech-doc-structure` skill the
`docs-writer` loads through its `skills:` list. The harness'
project is the
YAML file's directory, so all of it is found no matter which directory you
launch it from (the runner prints the resolved directory as
`[harness] project=... (.kader=...)`). Project-level sub-agents are always
enabled, while user-level ones in `~/.kader/subagents` need an entry in the
`subagents` list of `~/.kader/settings.json`.

### Useful `BaseHarness` API

| Member | Purpose |
|---|---|
| `arun(message)` | Run the workflow (with todo continuation) and return the response |
| `_handle_chat(message)` | Guarded chat turn: prints user/assistant messages, generates session titles, handles errors |
| `_handle_models()` / `_handle_cost()` / `_handle_skills()` / `_handle_commands()` | Built-in command handlers (`/models` only offers settings-driven agents) |
| `_handle_list_sessions()` / `_load_session_by_id(id)` | Session management |
| `_get_special_command(input)` / `_handle_special_command(...)` | User-defined `/commands` executed via `AgentTool` |
| `_handle_terminal_command(cmd)` | `!cmd` shell passthrough |
| `_refresh_settings()` | Reload settings, re-resolve the overrides and rebuild the workflow |
| `workflow` / `session_id` | Active workflow and session id |

### Class attributes (harness identity)

| Attribute | Default | Meaning |
|---|---|---|
| `name` | `"kader_harness"` | Workflow/agent name used for persistence |
| `executor_names` | `["executor"]` | Accepted for compatibility; not used by the workflow (see `use_default_executor`) |
| `use_persistence` | `None` → `settings.json` (`false`) | Persist conversations to disk |
| `interrupt_before_tool` | `None` → `settings.json` (`true`) | Require tool confirmation |
| `main_agent` | `None` → `settings.json` | Planner block: `AgentModelSpec(provider, model, thinking_effort)` |
| `sub_agent` | `None` → `settings.json` | Executor block: `AgentModelSpec(provider, model, thinking_effort)` |
| `main_agent_provider` / `main_agent_model` | `None` → `settings.json` (`ollama` / `glm-5:cloud`) | Legacy flat shorthands for the planner block |
| `sub_agent_provider` / `sub_agent_model` | `None` → `settings.json` (`ollama` / `glm-5:cloud`) | Legacy flat shorthands for the executor block |
| `memory_dir` | `None` (`~/.kader/memory`) | Where sessions are stored |
| `valid_agent_ids` | `None` (Kader CLI ids) | Agent ids accepted when scanning sessions |
| `project_dir` | `None` → `Path.cwd()` | Root of the harness' project |
| `walk_up_project_dir` | `False` | `False`: `<project_dir>/.kader`; `True`: closest ancestor `.kader` |
| `use_default_executor` | `True` | Give the planner the built-in general-purpose `executor` |

The six `None`-able attributes above are resolved at start-up and again on
`_refresh_settings()`: an explicit value on the harness class or instance
wins, otherwise the value comes from `~/.kader/settings.json`. Declared values
are never written back to the settings file.

### Default executor

By default the planner also gets a built-in, general-purpose `executor`
sub-agent (`use_default_executor = True`) that handles tasks no specialized
sub-agent fits. Set it to `False` — as a class attribute or as the
`use_default_executor` YAML key — to make the planner delegate **only** to the
sub-agents you provide:

```yaml
use_default_executor: false   # workers come from .kader/subagents only
```

Rules:

- With the flag off and at least one **enabled** sub-agent (project-level, or
  user-level allowed by the `subagents` list in `settings.json`), the built-in
  `executor` is not registered at all.
- With the flag off and **no** enabled sub-agent, the workflow logs a warning
  and creates the built-in `executor` anyway — a planner with no delegation
  target could not act, and the flag must not be a way to shoot yourself in
  the foot.
- With the flag on (default), a sub-agent named `executor` is skipped in
  favour of the built-in one; with the flag off, that name is free for your own
  sub-agent.
- `use_default_executor` is programmatic only (not a `settings.json` key) and
  is never written anywhere — the runner prints it as
  `[harness] default_executor=...`.
- The planner prompt follows the registry: with the flag off it says there is
  no general-purpose executor and to delegate only to the listed sub-agents;
  with it on (and no sub-agents) it points at the general `executor`.

```python
from kader.harness.settings import AgentModelSpec


class PinnedHarness(BaseHarness):
    main_agent = AgentModelSpec(   # pin the planner in code
        provider="google", model="gemini-2.5-pro", thinking_effort="medium"
    )
    # sub_agent stays None → settings.json
```

Pinning either agent's provider or model also pins the agent: `/models` then
offers only the settings-driven agents (and none when both are pinned) — to
change a pinned model, change the attribute in code. `/models` keeps an
agent's `thinking_effort` when it switches its model. The Kader CLI and
`kader chat` pin nothing model-wise (both agents come from settings, so
`/models` works for both); the CLI hardcodes `use_persistence = True`,
`kader chat` and `examples/harness_headless.py` hardcode
`use_persistence = False`.

### Project directory

Project-level `.kader` content — subagents, skills, commands, custom tools and
custom callbacks — is discovered from the harness' project, **not** from the
process working directory:

```python
from kader.harness import find_closest_kader_dir, resolve_project_kader_dir

resolve_project_kader_dir(project_dir)                    # project_dir/.kader
resolve_project_kader_dir(project_dir, walk_up=True)      # closest ancestor .kader
find_closest_kader_dir(anchor)                            # walk up manually

harness.project_kader_dir                                 # resolved .kader dir
```

- `YamlHarness` sets `project_dir` to the YAML file's directory and
  `walk_up_project_dir = True`, so `kader run --yaml path/to/harness.yaml`
  carries its own `.kader` wherever you launch it from.
- `KaderApp` and `kader chat` keep the defaults — exactly `<cwd>/.kader`,
  no walk-up — so their behaviour is unchanged.
- Everything project-scoped uses it: the workflow's `subagents_dirs` and
  `skills_dirs`, `/skills`, `/commands`, special commands, and the
  `load_tools_from_settings()` / `load_callbacks_from_settings()` project
  directories (both take an optional `project_kader_dir`, defaulting to
  `./.kader`).

## The terminal harness

The Rich + prompt_toolkit implementation lives in the top-level `cli` package
(`cli.app.KaderApp`) and is re-exported here:

```python
from kader.harness.terminal import KaderApp
```

`kader.harness` itself never imports `cli`, so importing the framework does not
pull in terminal dependencies beyond what `kader` already requires.

## Compatibility shims

`cli/settings`, `cli/callbacks`, `cli/tools`, `cli/commands`, `cli/utils.py`
and `cli/sessions_metadata.py` re-export the harness modules, so existing
imports (`from cli.settings import load_settings`, ...) keep working.
