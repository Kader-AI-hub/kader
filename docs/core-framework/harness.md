# Harness

A **harness** is the runtime shell around a Kader agent. The agent (provider,
tools, memory) and the workflow (planner + executors) know *how* to work; the
harness owns everything needed to make that usable:

- persistent settings (`~/.kader/settings.json`)
- session persistence and the sessions metadata lock file
- the `PlannerExecutorWorkflow` (planner, executors, callbacks, custom tools,
  sub-agents, skills)
- command handling (`/models`, `/sessions`, `/cost`, special commands,
  `!shell`, …)
- the conversation loop, including todo-based continuation and the hand-over
  of unfinished TODO items

All user interaction goes through the `HarnessUI` protocol, so the same
harness logic backs the interactive terminal CLI, a TUI, a web/API server or a
headless runner.

## Package layout

| Module | Purpose |
|--------|---------|
| `kader/harness/base.py` | `BaseHarness` — UI-agnostic harness logic (settings, sessions, workflow, commands, conversation loop) |
| `kader/harness/ui.py` | `HarnessUI` protocol (output, progress, callbacks, input) |
| `kader/harness/context.py` | `HarnessContext` — the surface built-in commands may depend on |
| `kader/harness/settings/` | `KaderSettings` + load / save / ensure / migrate |
| `kader/harness/commands/` | `BaseCommand` + connect / initialize / refresh / update |
| `kader/harness/callbacks/` | `SubagentTrackerCallback` + settings-driven loading |
| `kader/harness/tools/` | `ToolLoader` + settings-driven loading |
| `kader/harness/sessions.py` | `SessionsMetadataManager` + `aupdate_sessions_metadata` |
| `kader/harness/project.py` | Project directory + closest-`.kader` resolution |
| `kader/harness/theme.py` | `KADER_THEME` + `WELCOME_BANNER` (single source) |
| `kader/harness/utils.py` | Command metadata (`COMMANDS`, `COMMAND_NAMES`, `HELP_TEXT`) |
| `kader/harness/yaml_harness.py` | YAML harness: config loader, `PlainUI`, runner |
| `kader/harness/terminal/` | Thin re-export of the terminal harness (`cli.app.KaderApp`) |

## Quick start

Implement `HarnessUI`, then subclass `BaseHarness`:

```python
import asyncio

from kader.harness import BaseHarness


class MyUI:
    # ── Output ──────────────────────────────────────────────
    def print_raw(self, *args, **kwargs): print(*args)
    def print_user_message(self, message): print(f">>> {message}")
    def print_assistant_message(self, message, model_name=None,
                                usage_cost=None, session_title=None):
        print(f"<<< {message}")
    def print_system_message(self, message, style="kader.info"): print(message)
    def print_panel(self, title, body, border_style="cyan"): print(body)
    def print_table(self, title, columns, rows): print(title)
    def clear(self): ...
    # ── Progress ────────────────────────────────────────────
    def start_spinner(self): ...
    def stop_spinner(self): ...
    # ── Agent-thread callbacks ──────────────────────────────
    def confirm_tool(self, message): return (True, None)   # auto-approve
    def direct_execution(self, message, tool_name, tool_args=None): ...
    def tool_execution_result(self, tool_name, success, result, tool_args=None): ...
    def display_tool_content(self, tool_name, tool_args): ...
    def command_output(self, output): print(output, end="")
    def command_input(self): return None
    def subagent_start(self, agent_name): ...
    def subagent_end(self, agent_name): ...
    # ── Harness-loop input ──────────────────────────────────
    def can_ask(self): return False
    async def choice(self, message, options): return None
    async def prompt(self, text): return ""


class MyHarness(BaseHarness):
    name = "my_harness"          # workflow / session identity
    use_persistence = True       # programmatic override of settings.json
    interrupt_before_tool = True

    def __init__(self, session_id=None):
        self.ui = MyUI()         # or implement the protocol on `self`
        super().__init__(session_id)


harness = MyHarness()
response = asyncio.run(harness.arun("Summarize the repository"))
```

!!! warning
    A full `HarnessUI` implementation is mandatory. `BaseHarness` wires
    `ui.command_output`, `ui.command_input`, `ui.subagent_start/end`,
    `confirm_tool`, `direct_execution` and `tool_execution_result` while
    building the workflow, so a partial UI raises `AttributeError` at
    construction.

A complete runnable example lives in `examples/harness_headless.py`; a
YAML-driven one lives in `examples/harness_yaml/`.

## Class attributes

| Attribute | Default | Meaning |
|---|---|---|
| `name` | `"kader_harness"` | Workflow/agent name used for persistence |
| `executor_names` | `["executor"]` | Accepted for compatibility; not used by the workflow (see `use_default_executor`) |
| `use_persistence` | `None` → `settings.json` (`false`) | Persist conversations to disk |
| `interrupt_before_tool` | `None` → `settings.json` (`true`) | Require tool confirmation |
| `max_turns` | `None` → `settings.json` (`10`) | Turn budget for the planner and every sub-agent (a sub-agent's own YAML `max_turns` wins for that sub-agent) |
| `max_tool_calls` | `None` → `settings.json` (`50`) | Tool calls one run of the planner or of a sub-agent may execute (same rule) |
| `main_agent` | `None` → `settings.json` | Planner block: `AgentModelSpec(provider, model, thinking_effort)` |
| `sub_agent` | `None` → `settings.json` | Executor block: `AgentModelSpec(provider, model, thinking_effort)` |
| `main_agent_provider` / `main_agent_model` | `None` → `settings.json` (`ollama` / `glm-5:cloud`) | Legacy flat shorthands for the planner block |
| `sub_agent_provider` / `sub_agent_model` | `None` → `settings.json` (`ollama` / `glm-5:cloud`) | Legacy flat shorthands for the executor block |
| `memory_dir` | `None` (`~/.kader/memory`) | Where sessions are stored |
| `valid_agent_ids` | `None` (Kader CLI ids) | Agent ids accepted when scanning sessions |
| `project_dir` | `None` → `Path.cwd()` | Root of the harness' project |
| `walk_up_project_dir` | `False` | `False`: `<project_dir>/.kader`; `True`: closest ancestor `.kader` |
| `use_default_executor` | `True` | Give the planner the built-in general-purpose `executor` |

### Precedence rule

The `None`-able attributes (`use_persistence`, `interrupt_before_tool`,
`max_turns`, `max_tool_calls`, the
two agent blocks and their flat shorthands) are resolved at start-up and again
on `_refresh_settings()`:

1. **Programmatic** — an explicit value on the harness class or instance wins
   (this is what a harness YAML file sets).
2. **Settings** — otherwise the value comes from `~/.kader/settings.json`.

Agent blocks resolve **field by field**: a declared `thinking_effort` does not
pin the model, and a declared flat `main_agent_provider` wins over the
provider of a declared `main_agent` block (the block keeps its effort).

Declared values are **never written back** to the settings file, so
`/models` and `_refresh_settings()` only ever change settings-driven values.

```python
from kader.harness import BaseHarness
from kader.harness.settings import AgentModelSpec


class PinnedHarness(BaseHarness):
    # Pin the planner in code: provider, model and effort together
    main_agent = AgentModelSpec(
        provider="google", model="gemini-4-neon", thinking_effort="medium"
    )
    # sub_agent stays None → settings.json
```

Pinning either agent's provider or model pins the whole agent: `/models` then
offers only the settings-driven agents (and none when both are pinned). When
`/models` does switch a model, that agent's configured `thinking_effort` is
preserved.

## Project directory

Project-level `.kader` content — sub-agents, skills, commands, custom tools
and custom callbacks — is discovered from the harness' project, **not** from
the process working directory:

```python
from kader.harness import find_closest_kader_dir, resolve_project_kader_dir

resolve_project_kader_dir(project_dir)                # project_dir/.kader
resolve_project_kader_dir(project_dir, walk_up=True)  # closest ancestor .kader

harness.project_kader_dir                             # resolved .kader dir
```

- `YamlHarness` sets `project_dir` to the YAML file's directory and
  `walk_up_project_dir = True`, so `kader run --yaml path/to/harness.yaml`
  carries its own `.kader` wherever you launch it from.
- `KaderApp` and `kader chat` keep the defaults — exactly `<cwd>/.kader`,
  no walk-up — so their behaviour is unchanged.
- Everything project-scoped uses it: the workflow's `subagents_dirs` and
  `skills_dirs`, `/skills`, `/commands`, special commands, and the
  `load_tools_from_settings()` / `load_callbacks_from_settings()` project
  directories.

## Default executor

By default the planner also gets a built-in, general-purpose `executor`
sub-agent (`use_default_executor = True`) for tasks no specialized sub-agent
fits. Set it to `False` — as a class attribute or as the `use_default_executor`
YAML key — to make the planner delegate **only** to sub-agents you provide:

- With at least one **enabled** sub-agent, the built-in `executor` is not
  registered.
- With none, the workflow logs a warning and creates the built-in `executor`
  anyway — a planner with no delegation target could not act.
- With the flag on (default), a sub-agent named `executor` is skipped in
  favour of the built-in one; with it off, that name is free for your own.
- The planner prompt follows the registry: it never points at an `executor`
  tool that is absent.

## Built-in command handlers

| Member | Purpose |
|---|---|
| `arun(message)` | Run the workflow (with todo continuation) and return the response |
| `_handle_chat(message)` | Guarded chat turn: prints user/assistant messages, generates session titles, handles errors |
| `_handle_models()` / `_handle_cost()` / `_handle_skills()` / `_handle_commands()` | Built-in command handlers |
| `_handle_list_sessions()` / `_load_session_by_id(id)` | Session management |
| `_get_special_command(input)` / `_handle_special_command(...)` | User-defined `/commands` executed via `AgentTool` |
| `_handle_terminal_command(cmd)` | `!cmd` shell passthrough |
| `_refresh_settings()` | Reload settings, re-resolve the overrides and rebuild the workflow |
| `workflow` / `session_id` | Active workflow and session id |

## Conversation loop

`arun(message)` runs one turn and then applies todo-based continuation: while
the planner's current TODO list is incomplete, the harness sends `continue`
(up to three attempts) until the plan is done.

Before sending anything to the planner — the user's message and every
`continue` — the harness reads the planner's current TODO list. If it still
holds `not-started` or `in-progress` items, they are handed to the planner as
a `PENDING TODO` block prefixed to the message, telling it to resume the work
if it still applies or close the list out (marking only what was genuinely
done as `completed`, and deleting the list when it no longer applies). The
block is rebuilt from disk on each call, so it disappears as soon as the list
is resolved.

That is what keeps a plan left open by an earlier request from silently
derailing a later, unrelated one: the unfinished items are handed over by the
code instead of being left for the model to guess at.

## YAML harness

The same harness can be described in a YAML file instead of Python and run
with plain-text output (no Rich, no prompt_toolkit, no menus):

```bash
kader run --yaml harness.yaml "fix the tests"   # one-shot query
kader run --yaml harness.yaml                   # plain stdin loop
```

```yaml
name: reviewer                      # defaults to the file stem
use_persistence: false              # omitted keys fall back to settings.json
interrupt_before_tool: true
max_turns: 12                       # turn budget: harness YAML wins over settings.json
max_tool_calls: 40                  # tool calls one agent run may execute
use_default_executor: true          # false = only your own sub-agents
executor_names: [executor]          # optional (currently not used)
memory_dir: ~/.kader/memory         # optional, ~ expanded
valid_agent_ids: [reviewer]         # optional, defaults to name + name_planner

# One block per agent: provider, model and thinking effort together
main_agent:
  provider: google
  model: gemini-4-neon
  thinking_effort: medium           # optional: none|minimal|low|medium|high|xhigh|max
sub_agent:                          # optional
  provider: ollama
  model: glm-5:cloud
  thinking_effort: low
```

Every key is a programmatic override: the YAML wins over
`~/.kader/settings.json` and is never written back there. Keys you leave out
keep their settings value (and therefore stay changeable with `/models`, which
skips YAML-pinned agents). A block may also declare only `thinking_effort` —
the model then still comes from `settings.json`.

`max_turns` and `max_tool_calls` declared here are the budgets for the planner
and for every sub-agent; a sub-agent's own YAML then wins for that sub-agent
only.

The deprecated flat keys (`main_agent_provider`, `main_agent_model`,
`sub_agent_provider`, `sub_agent_model`) are still accepted; a declared block
wins over them.

```python
from kader.harness import build_yaml_harness, run_yaml_harness

harness = build_yaml_harness("harness.yaml")   # validates + builds
asyncio.run(run_yaml_harness("harness.yaml", "fix the tests"))
```

`load_harness_config(path)` validates strictly and raises `HarnessConfigError`
listing every problem at once — unknown key, wrong type, unknown provider,
missing file, malformed YAML — and `kader run` prints the message and exits
non-zero.

`PlainUI` confirms tool calls with `y/n` on stdin and **rejects** them when
stdin is not a terminal, so a piped/CI run never executes tools unattended; it
prints `>>>`/`<<<` turns, `-> tool`/`<- tool` lines and plain tables, plus a
banner:

```
[harness] examples/harness_yaml/reviewer.yaml
[harness] project=/…/examples/harness_yaml (.kader=/…/examples/harness_yaml/.kader)
[harness] planner=google:gemini-2.5-pro executor=ollama:glm-5:cloud
[harness] persistence=False interrupt_before_tool=True
[harness] max_turns=12 max_tool_calls=40
[harness] default_executor=True
```

## Custom tools and sub-agents

A harness loads custom tools and sub-agents through the settings loaders and
the workflow:

- project-level tools from `<project>/.kader/custom/tools`, user-level from
  `~/.kader/custom/tools` — targeting via `agent.json`
  (`planner` | `executor` | `both` | `subagent`);
- a tool's `requirements.txt` is installed only if the UI's `can_ask()` is true
  and the user says yes, or if `auto_install_tool_deps` is on in settings.json
  (see [Tools That Need Extra Packages](../cli/index.md#tools-that-need-extra-packages));
- sub-agents from `<project>/.kader/subagents` and `~/.kader/subagents`;
- a sub-agent's `tools:` list is a **strict allowlist**, and its `skills:`
  list decides which skills it may load.

See [Subagents](subagents.md) and [Tools](tools.md) for the details.

## Examples

| Example | What it shows |
|---|---|
| `examples/harness_headless.py` | Headless harness: `HarnessUI` with plain `print`, auto-approved tools, pinned models |
| `examples/harness_yaml/` | A harness described entirely in YAML: three sub-agents, two custom tools, one skill |
| `kader run --yaml examples/harness_yaml/reviewer.yaml` | Running that harness from any directory |
| `examples/harness_tool_deps/` | A sub-agent whose custom tool needs `pandas`, installed from the tool's `requirements.txt` |

## The terminal harness

The Rich + prompt_toolkit implementation lives in the top-level `cli` package
(`cli.app.KaderApp`) and is re-exported here:

```python
from kader.harness.terminal import KaderApp
```

`kader.harness` itself never imports `cli`, so importing the framework does
not pull in terminal dependencies beyond what `kader` already requires.

## Compatibility shims

`cli/settings`, `cli/callbacks`, `cli/tools`, `cli/commands`, `cli/utils.py`
and `cli/sessions_metadata.py` re-export the harness modules, so existing
imports (`from cli.settings import load_settings`, …) keep working.
