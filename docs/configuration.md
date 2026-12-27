# Configuration

Kader can be configured through environment variables, YAML files, and the `.kader` directory in your home folder.

## Environment Variables

| Variable | Description | Required |
|----------|-------------|----------|
| `KADER_DIR` | Kader config directory (default: `~/.kader`) | No |
| `OLLAMA_API_KEY` | Ollama Cloud API key (get from https://ollama.com/settings) | For Ollama Cloud |
| `GEMINI_API_KEY` | Google Gemini API key | For Google Provider |
| `MISTRAL_API_KEY` | Mistral API key | For Mistral Provider |
| `ANTHROPIC_API_KEY` | Anthropic API key | For Anthropic Provider |
| `OPENAI_API_KEY` | OpenAI API key | For OpenAI Provider |
| `MOONSHOT_API_KEY` | Moonshot AI key | For Moonshot Provider |
| `ZAI_API_KEY` | Z.ai (GLM) API key | For Z.ai Provider |
| `OPENROUTER_API_KEY` | OpenRouter key | For OpenRouter Provider |
| `OPENCODE_API_KEY` | OpenCode API key | For OpenCode Provider |
| `GROQ_API_KEY` | Groq API key | For Groq Provider |
| `TAVILY_API_KEY` | Tavily API key (get from https://app.tavily.com). Switches the `web_search` / `web_fetch` tools to Tavily instead of Ollama | No — the tools use Ollama when it is unset |

API keys can be set interactively using the `/connect` command in the CLI (or `kader connect`), or manually by editing `~/.kader/.env` — both offer Tavily alongside the model providers. An empty value counts as unset.

## .kader Directory

When the kader module is imported for the first time, it automatically creates a `.kader` directory in your home directory:

```
~/.kader/
├── .env                   # Environment variables
├── settings.json          # User preferences (model/provider)
├── memory/               # Memory and session storage
│   └── sessions/         # Saved conversation sessions
├── skills/               # User-level skills
├── commands/             # User-level special commands
├── subagents/            # User-level sub-agents
├── custom/
│   ├── callbacks/        # User-level callbacks
│   └── tools/            # User-level custom tools
└── KADER.md              # Agent instructions file
```

## YAML Agent Configuration

BaseAgent supports loading configuration from YAML files:

```yaml
# agent.yaml
name: ConfiguredAgent
system_prompt: "You are a helpful coding assistant."
tools:
  - read_file
  - write_file
  - todo_tool
provider:
  model: llama3.2
  provider: ollama
persistence: true
retry_attempts: 3
interrupt_before_tool: true
```

```python
agent = BaseAgent.from_yaml("agent.yaml")
```

## Provider Configuration Format

### Ollama (Local)

```yaml
provider:
  provider: ollama
  model: llama3.2
  base_url: "http://localhost:11434"
  timeout: 120
```

### Ollama (Cloud)

```yaml
provider:
  provider: ollama
  model: minimax-m2.5
  base_url: "https://ollama.com"
  # api_key: "your-ollama-api-key"  # Or set OLLAMA_API_KEY env var
```

### Google Gemini

```yaml
provider:
  provider: google
  model: gemini-2.0-flash
  temperature: 0.7
  max_tokens: 2048
```

### Anthropic

```yaml
provider:
  provider: anthropic
  model: claude-3-5-sonnet-20241022
  temperature: 0.7
```

### OpenAI-Compatible

```yaml
provider:
  provider: openai
  model: gpt-4o
  base_url: "https://api.openai.com/v1"
  api_key: "your-openai-key"
```

For Groq, OpenRouter, etc., use the appropriate `base_url`.

## Session Storage

Sessions are saved to `~/.kader/memory/sessions/` and include:
- Conversation history
- Agent state
- Tool execution logs
- Sub-agent contexts (for aggregated context)

## Settings

User preferences are stored in `~/.kader/settings.json`, created automatically on first run.
Each agent is one block holding its provider, model and thinking effort:

```json
{
  "main-agent": {"provider": "ollama", "model": "glm-5:cloud"},
  "sub-agent": {"provider": "ollama", "model": "glm-5:cloud"},
  "auto-update": false,
  "callbacks": [],
  "tools": [],
  "subagents": [],
  "use_persistence": false,
  "interrupt_before_tool": true,
  "max_turns": 10,
  "confirm_tools": []
}
```

| Field | Description | Default |
|-------|-------------|---------|
| `main-agent` | Planner block: `provider`, `model` and `thinking-effort` | `ollama` / `glm-5:cloud` |
| `sub-agent` | Executor block: `provider`, `model` and `thinking-effort` | `ollama` / `glm-5:cloud` |
| `auto-update` | Automatically update Kader on startup | `false` |
| `callbacks` | List of user-level callbacks to enable | `[]` |
| `tools` | List of user-level custom tools to enable | `[]` |
| `subagents` | List of user-level subagents to enable | `[]` |
| `use_persistence` | Persist conversations to disk (when a harness does not set it in code) | `false` |
| `interrupt_before_tool` | Pause for confirmation before running tools (when a harness does not set it in code) | `true` |
| `max_turns` | LLM iterations allowed in an agent's tool loop before the run is closed with a "max turns reached" summary (when a harness or sub-agent does not set it) | `10` |
| `confirm_tools` | Tools that must ask first although they normally run directly (when a harness does not set it) | `[]` |

With `interrupt_before_tool` on, `execute_command` and custom tools ask before
they run. The built-in tools that read, search or edit files, the web tools and
delegation to sub-agents run directly. To be asked before files change:

```json
"confirm_tools": ["edit_file", "write_file"]
```

This applies to the planner, to every sub-agent and to `/commands`. `/init` runs
without confirmation. Names must be exact: an unknown name has no effect.

`max_turns` must be a positive integer; a bad value is ignored with a warning
and the previous default is kept. Precedence, highest first: a sub-agent's own
YAML `max_turns` (that sub-agent only) → harness YAML / harness class attribute
(planner and all sub-agents) → this `settings.json` value → `10`. See
[Agents — Turn Limits and Exhaustion](core-framework/agents.md#turn-limits-and-exhaustion).

### Thinking effort

`thinking-effort` is optional and controls how hard the model reasons on each
request. Accepted values, from least to most compute:

`none` · `minimal` · `low` · `medium` · `high` · `xhigh` · `max`

```json
{
  "main-agent": {
    "provider": "google",
    "model": "gemini-4-neon",
    "thinking-effort": "medium"
  },
  "sub-agent": {
    "provider": "ollama",
    "model": "glm-5:cloud",
    "thinking-effort": "low"
  }
}
```

Omitting the key lets the model use its own default. Asking for a level a
particular model does not support never breaks a run: Kader maps it to the
nearest supported level and logs a warning (always-on thinking models clamp
`none` up to their lowest level). The effort reaches the provider as its
default `ModelConfig.reasoning_effort`, so it applies to every agent call the
harness makes.

!!! note "Migration"
    The older flat keys (`main-agent-provider`, `main-agent-model`,
    `sub-agent-provider`, `sub-agent-model`) are still read, with a warning,
    and are rewritten into blocks the first time `kader` starts.

Settings are updated automatically when switching models via the `/models` CLI command — the model changes, the configured `thinking-effort` stays. You can also edit the file directly.

!!! note "Harness overrides"
    A harness may pin these values in code or in a harness YAML file —
    `use_persistence`, `interrupt_before_tool`, `max_turns`, `confirm_tools`,
    the `main_agent` /
    `sub_agent` blocks and their legacy `main_agent_provider` /
    `main_agent_model` / `sub_agent_provider` / `sub_agent_model`
    shorthands. An explicit programmatic value always wins over
    `settings.json` and is **never** written back, so `/models` and
    `/refresh` only change the settings-driven values. See
    [Harness](core-framework/harness.md#precedence-rule).

### Callbacks Configuration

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

### Tools Configuration

```json
{
  "tools": [
    {"name": "my_tool", "enabled": "true", "agent": "executor"},
    {"name": "other_tool", "enabled": "false", "agent": "both"}
  ]
}
```

- `name`: The filename (without `.py` extension) in `~/.kader/custom/tools/`, or `module.ClassName`
- `enabled`: `"true"` to enable, `"false"` to disable
- `agent`: `"planner"`, `"executor"`, `"both"`, or `"subagent"` (which agents can use the tool — `"subagent"` means only sub-agents that list it in their `tools`)

### Subagents Configuration

User-level subagents in `~/.kader/subagents/` are gated by the `subagents` field in settings:

```json
{
  "subagents": [
    {"name": "code-reviewer", "enabled": "true"},
    {"name": "research-agent", "enabled": "false"}
  ]
}
```

- `name`: Matches the subagent YAML name field (or the YAML file stem)
- `enabled`: `"true"` to enable, `"false"` to disable
- Subagents not listed in settings are **skipped**
- **Project-level subagents** in `./.kader/subagents/` are always enabled regardless of settings

### Auto-Update

When `auto-update` is set to `true`, Kader will automatically check for and install updates on every startup. The update is performed silently using `uv tool upgrade kader`.

You can also manually check for updates using the `/update` command. If a newer version is available, it will upgrade Kader and restart the CLI. If you're already on the latest version, it will display a confirmation message.
