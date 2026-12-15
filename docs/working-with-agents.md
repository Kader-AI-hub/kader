# Working with Agents

This page is a practical overview of working with agents in Kader: the agent
types you can build on, how the Planner-Executor workflow drives them, and how
to extend them with skills — including the official
[kader-skills](https://github.com/Kader-AI-hub/kader-skills) pack.

## Agent Types

| Agent | Class | Use it for |
| ----- | ----- | ---------- |
| Base | `BaseAgent` | Custom agent behavior — core tool execution, conversation management, session persistence |
| ReAct | `ReActAgent` | Reasoning + acting loops: interleave thoughts with tool calls |
| Planning | `PlanningAgent` | Breaking complex tasks into manageable plans, then delegating the work |

See [Agents](core-framework/agents.md) for the full API (invoke, stream,
`ainvoke`) and key parameters.

## The Planner-Executor Workflow

The standard Kader session runs a **Planner-Executor** workflow: a planning
agent breaks your request into steps and delegates them to executor agents
(and to custom [subagents](core-framework/subagents.md)) that carry out the
work with tools. Each subagent runs with isolated memory and its output is
aggregated back into the session checkpoint.

Everything around the workflow — settings, sessions, commands, the
conversation loop — lives in the harness. See
[Harness](core-framework/harness.md) to build your own.

## Working with Skills

Skills are modular packages of domain knowledge and task-specific
instructions (`SKILL.md` files) that are injected into an agent's system
prompt on demand. They are how you teach an agent a new workflow without
writing code.

Kader discovers skills from these directories, in priority order:

1. `~/.kader/skills/` — user-level Kader skills
2. `./.kader/skills/` — project-level Kader skills
3. `~/.agents/skills/` — user-level cross-harness skills (skills CLI)
4. `./.agents/skills/` — project-level cross-harness skills (skills CLI)

Kader directories take priority on name collisions, so skills installed with
`npx skills add` are picked up automatically without overriding your own.

- List the loaded skills inside the CLI with `/skills`.
- Agents can also load skills dynamically with the `skills_tool`.
- Full details: [CLI Reference — Skills System](cli/index.md#skills-system) and
  [Tools — Skills Tool](core-framework/tools.md#skills-tool).

## The kader-skills Pack

The official skill pack for Kader lives in
[`Kader-AI-hub/kader-skills`](https://github.com/Kader-AI-hub/kader-skills)
and is published on
[skills.sh](https://www.skills.sh/kader-ai-hub/kader-skills).
It contains three skills that teach an AI agent Kader's API on demand, sourced
from the official docs and verified against the source (targets Kader v2.17.x).

| Skill | Covers |
| ----- | ------ |
| [`kader-core`](https://github.com/Kader-AI-hub/kader-skills/tree/main/skills/kader-core) | Providers, tool system, memory/sessions, callbacks, configuration (`~/.kader`, `settings.json`, env keys, agent YAML) |
| [`kader-agents`](https://github.com/Kader-AI-hub/kader-skills/tree/main/skills/kader-agents) | `BaseAgent`/ReAct/Planning, Planner-Executor workflow, YAML sub-agents, special commands, the skills system |
| [`kader-harness`](https://github.com/Kader-AI-hub/kader-skills/tree/main/skills/kader-harness) | `BaseHarness`, `HarnessUI` protocol, project `.kader` discovery, YAML harnesses, CLI reference |

Each skill follows the progressive-disclosure anatomy: a lean `SKILL.md` plus
`references/` (deep dives), `scripts/` (runnable helpers) and `assets/`
(copy-ready templates).

### Install

All three skills in one command (via the
[skills.sh pack](https://www.skills.sh/kader-ai-hub/kader-skills)):

```bash
npx skills add kader-ai-hub/kader-skills
```

Or install individual skills straight from the repository:

```bash
npx skills add Kader-AI-hub/kader-skills --skill kader-core    # or --skill kader-agents / kader-harness
```

Both install into `./.agents/skills/`, a directory Kader discovers
automatically. Verify inside the CLI with `/skills`, or from Python:

```bash
npx skills list        # what's installed
npx skills update      # pull latest versions
npx skills find kader  # search the skills.sh catalog
```

### Manual copy

Copy the skills into any Kader-discovered directory (priority order):

```bash
# project-level (always enabled)
mkdir -p .kader && cp -r skills/* .kader/skills/

# or user-level
mkdir -p ~/.kader/skills && cp -r skills/* ~/.kader/skills/

# or cross-harness (.agents works with Kader and other tools)
mkdir -p .agents/skills && cp -r skills/* .agents/skills/
```

Verify from Python:

```python
from kader.tools import SkillLoader

[s.name for s in SkillLoader().list_skills()]
```

## Subagents and Special Commands

- **Subagents** are YAML-defined specialists the planner can delegate to
  (code reviewer, research agent, ...). See
  [Subagents](core-framework/subagents.md).
- **Special commands** are custom command agents invoked as `/<name> <task>`
  from `~/.kader/commands` or `./.kader/commands`. See the
  [CLI Reference](cli/index.md).

## Next Steps

- [Getting Started Guide](guide.md) — install Kader and run your first session
- [Agents API](core-framework/agents.md) — agent classes in depth
- [kader-skills on skills.sh](https://www.skills.sh/kader-ai-hub/kader-skills) — the skill pack
