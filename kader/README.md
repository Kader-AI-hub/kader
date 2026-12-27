# Kader Core Framework

A comprehensive Python framework for building intelligent AI coding agents with tool integration, memory management, and multi-provider LLM support.

## Overview

Kader is a flexible framework that enables developers to create AI agents capable of reasoning, planning, and executing tasks using various Large Language Models (LLMs). It provides a unified API for working with different LLM providers while maintaining a consistent interface for tools and memory management.

### Key Features

- **Multi-Provider Support**: Connect to Ollama, Google Gemini, Anthropic, Mistral, OpenAI, and any OpenAI-compatible API
- **Agent Types**: BaseAgent, ReActAgent, and PlanningAgent for different reasoning patterns
- **Tool System**: Build custom tools with automatic schema generation for any LLM provider
- **Memory Management**: Persistent sessions, conversation history with sliding windows, and state management
- **Callback System**: Hook into agent execution for logging, monitoring, and argument/result transformation
- **Workflows**: Planner-Executor pattern for complex multi-step tasks
- **Session Persistence**: Save and resume agent conversations
- **Harness Architecture**: UI-agnostic agent runtime (`kader.harness`) — reuse the full agent runtime with the interactive terminal UI or your own custom/headless UI via the `HarnessUI` protocol
- **Core CLI**: Built-in command-line interface (`kader` command) for one-shot operations like `chat`, `init`, `model`, `sessions`, `update`, and `connect`

## Installation

### Prerequisites

- Python 3.11 or higher
- [uv](https://docs.astral.sh/uv/) package manager (recommended) or pip

### Install Kader

```bash
# Clone the repository
git clone https://github.com/your-repo/kader.git
cd kader

# Using uv (recommended)
uv sync

# Or using pip
pip install -e .
```

### Provider-Specific Setup

For cloud providers, create a `.env` file in `~/.kader/.env`:

```bash
# Ollama Cloud (get from https://ollama.com/settings)
OLLAMA_API_KEY='your-api-key'

# Google Gemini
GEMINI_API_KEY='your-api-key'

# Mistral
MISTRAL_API_KEY='your-api-key'

# Anthropic
ANTHROPIC_API_KEY='your-api-key'

# OpenAI
OPENAI_API_KEY='your-api-key'

# OpenAI-Compatible Providers
MOONSHOT_API_KEY='your-api-key'
GROQ_API_KEY='your-api-key'
OPENROUTER_API_KEY='your-api-key'
```

For local LLM inference with Ollama, install from https://ollama.ai and pull your desired model:

```bash
ollama pull llama3.2
ollama pull qwen2.5
```

For cloud models via Ollama Cloud, get an API key from https://ollama.com/settings and set it in your environment:

```bash
export OLLAMA_API_KEY="your-api-key"
```

Then use cloud models with the `OllamaProvider` by specifying the cloud host:

## Core Concepts

### 1. Providers

Providers are the bridge between Kader and LLM services. Each provider implements a common interface:

```python
from kader.providers import Message, OllamaProvider

provider = OllamaProvider(model="llama3.2")
response = provider.invoke([Message.user("Hello!")])
print(response.content)
```

### 2. Tools

Tools extend agent capabilities beyond text generation. They can read files, execute commands, manage tasks, and more:

```python
from kader.tools import ReadFileTool, WriteFileTool, CommandExecutorTool

tools = [
    ReadFileTool(),
    WriteFileTool(),
    CommandExecutorTool(),
]
```

### 3. Agents

Agents combine providers, tools, and memory to accomplish tasks:

```python
from kader.agent import BaseAgent
from kader.providers import OllamaProvider
from kader.tools import ReadFileTool

agent = BaseAgent(
    name="Assistant",
    system_prompt="You are a helpful coding assistant.",
    tools=[ReadFileTool()],
    provider=OllamaProvider(model="llama3.2"),
)
```

### 4. Memory

Memory systems manage conversation history and agent state:

```python
from kader.memory import SlidingWindowConversationManager, FileSessionManager

# Session persistence
session_mgr = FileSessionManager()
session = session_mgr.create_session("my-agent")

# Conversation windowing
conv_mgr = SlidingWindowConversationManager(window_size=20)
conv_mgr.add_message(Message.user("Hello"))
```

## Quick Start

### Basic Agent Setup

```python
import sys
from pathlib import Path

# Add kader to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from kader.agent import BaseAgent
from kader.providers import OllamaProvider
from kader.tools import ReadFileTool, WriteFileTool

# 1. Initialize provider
provider = OllamaProvider(model="llama3.2")

# 2. Create agent with tools
agent = BaseAgent(
    name="CodingAssistant",
    system_prompt="You are a helpful coding assistant. Use tools when needed.",
    tools=[ReadFileTool(), WriteFileTool()],
    provider=provider,
)

# 3. Invoke the agent
response = agent.invoke("Read the file README.md and summarize it")
print(response.content)
```

### Full Example with Todo Tool

```python
from kader.agent import BaseAgent
from kader.tools import TodoTool
from kader.providers import OllamaProvider

# Initialize agent with TodoTool
agent = BaseAgent(
    name="PlannerBot",
    system_prompt=(
        "You are a helpful planning assistant. "
        "Use the 'todo_tool' to manage tasks. "
        "Always check the todo list before adding new items."
    ),
    tools=[TodoTool()],
    model_name="llama3.2",
    use_persistence=True,
)

# Create and manage tasks
response = agent.invoke(
    "Create a todo list with ID 'my-tasks' containing: "
    "1. Learn Python, 2. Build an agent, 3. Deploy to production"
)
print(response.content)
```

## Agent Types

### BaseAgent

The foundation class for all agents. Provides core functionality for tool execution, conversation management, and session persistence.

```python
from kader.agent import BaseAgent
from kader.providers import OllamaProvider, Message

# Create a basic agent
agent = BaseAgent(
    name="MyAgent",
    system_prompt="You are a helpful assistant.",
    tools=[],  # Add your tools here
    provider=OllamaProvider(model="llama3.2"),
    use_persistence=True,  # Enable session saving
    interrupt_before_tool=True,  # Confirm before tool execution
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

#### YAML Configuration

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
persistence: true
retry_attempts: 3
```

```python
agent = BaseAgent.from_yaml("agent.yaml")
```

### ReActAgent

ReAct (Reasoning + Acting) agents use a prompt strategy that interleaves reasoning traces with actions. Better for single-step tool usage.

```python
from kader.agent import ReActAgent
from kader.providers import OllamaProvider
from kader.tools import ReadFileTool, TodoTool

# ReAct agent with tools
react_agent = ReActAgent(
    name="ReActBot",
    tools=[ReadFileTool(), TodoTool()],
    provider=OllamaProvider(model="llama3.2"),
    interrupt_before_tool=True,
)

# The agent will reason about the task and use tools as needed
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

# Planning agent automatically creates and manages task lists
planner = PlanningAgent(
    name="PlannerBot",
    tools=[TodoTool()],
    provider=OllamaProvider(model="llama3.2"),
    use_persistence=True,
)

# The agent will:
# 1. Analyze the request
# 2. Create a plan using TodoTool
# 3. Execute each step
# 4. Update task status as it completes
response = planner.invoke(
    "Create a Python web project with: "
    "1. Setup Flask app, "
    "2. Add routes, "
    "3. Write tests"
)
```

## LLM Providers

### OllamaProvider

For local LLM inference. Best for privacy, speed, and offline capability.

```python
from kader.providers import OllamaProvider, Message

# Local model (default - connects to localhost:11434)
provider = OllamaProvider(
    model="llama3.2",          # Model name
)

# Cloud model (requires OLLAMA_API_KEY environment variable)
provider = OllamaProvider(
    model="minimax-m2.5",      # Cloud model name
    host="https://ollama.com",  # Cloud endpoint
    api_key="your-api-key",     # Or set OLLAMA_API_KEY env var
)

# Custom local endpoint
provider = OllamaProvider(
    model="llama3.2",
    host="http://localhost:11434",
)

# Basic invocation
messages = [
    Message.system("You are helpful."),
    Message.user("What is Ollama?"),
]
response = provider.invoke(messages)
print(response.content)

# Streaming
for chunk in provider.stream(messages):
    print(chunk.content, end="", flush=True)

# Async
import asyncio
response = await provider.ainvoke(messages)
```

### GoogleProvider

Google Gemini models via the Google GenAI SDK.

```python
from kader.providers import GoogleProvider, Message, ModelConfig

provider = GoogleProvider(
    model="gemini-2.0-flash",
    default_config=ModelConfig(temperature=0.7, max_tokens=2048),
)

# Requires GEMINI_API_KEY in environment
response = provider.invoke([Message.user("Hello from Gemini!")])
```

### AnthropicProvider

Anthropic Claude models via the Anthropic SDK.

```python
from kader.providers import AnthropicProvider, Message, ModelConfig

provider = AnthropicProvider(
    model="claude-3-5-sonnet-20241022",
    default_config=ModelConfig(temperature=0.7),
)

# Requires ANTHROPIC_API_KEY
response = provider.invoke([Message.user("Hello from Claude!")])
```

Configuration via environment or parameters:
```bash
export GEMINI_API_KEY="your-key"
```

### MistralProvider

Mistral AI models for cloud inference.

```python
from kader.providers import MistralProvider, Message, ModelConfig

provider = MistralProvider(
    model="mistral-large-latest",
    default_config=ModelConfig(temperature=0.7),
)

# Requires MISTRAL_API_KEY
response = provider.invoke([Message.user("Hello from Mistral!")])
```

### OpenAICompatibleProvider

Connect to OpenAI, Groq, OpenRouter, Moonshot AI, and other OpenAI-compatible APIs.

```python
from kader.providers import OpenAICompatibleProvider, Message, OpenAIProviderConfig

# Standard OpenAI
openai_provider = OpenAICompatibleProvider(
    model="gpt-4o",
    provider_config=OpenAIProviderConfig(
        api_key="your-openai-key",
    ),
)

# Groq (fast inference)
groq_provider = OpenAICompatibleProvider(
    model="llama-3.3-70b-versatile",
    provider_config=OpenAIProviderConfig(
        api_key="your-groq-key",
        base_url="https://api.groq.com/openai/v1",
    ),
)

# OpenRouter (200+ models)
openrouter_provider = OpenAICompatibleProvider(
    model="anthropic/claude-3.5-sonnet",
    provider_config=OpenAIProviderConfig(
        api_key="your-openrouter-key",
        base_url="https://openrouter.ai/api/v1",
    ),
)
```

## Tools

### Built-in Tools

Kader provides several built-in tools for common tasks:

```python
from kader.tools import (
    ReadFileTool,
    WriteFileTool,
    GlobTool,
    GrepTool,
    CommandExecutorTool,
    AgentTool,
    TodoTool,
)
```

### File System Tools

```python
from kader.tools import ReadFileTool, WriteFileTool, GlobTool

# Read a file
read_tool = ReadFileTool()
result = read_tool.execute(path="README.md")
print(result.content)

# Write or edit files
write_tool = WriteFileTool()
result = write_tool.execute(
    content="# Hello World\n",
    path="new_file.md"
)

# Find files by pattern
glob_tool = GlobTool()
result = glob_tool.execute(pattern="**/*.py")
print(result.matches)
```

### Command Execution

```python
from kader.tools import CommandExecutorTool

cmd_tool = CommandExecutorTool()

# Execute shell commands
result = cmd_tool.execute(command="ls -la")

# Run Python code
result = cmd_tool.execute(command="python -c 'print(1 + 1)'")
```

### Todo Tool

```python
from kader.tools import TodoTool

todo = TodoTool()

# Create a todo list
todo.execute(
    action="create",
    todo_id="project-tasks",
    items=[
        {"task": "Setup project", "status": "not-started"},
        {"task": "Write tests", "status": "not-started"},
        {"task": "Deploy", "status": "not-started"},
    ]
)

# Update todo status
todo.execute(
    action="update",
    todo_id="project-tasks",
    items=[
        {"task": "Setup project", "status": "completed"},
        {"task": "Write tests", "status": "in-progress"},
        {"task": "Deploy", "status": "not-started"},
    ]
)

# Read todo list
result = todo.execute(action="read", todo_id="project-tasks")

# Delete todo list
todo.execute(action="delete", todo_id="project-tasks")
```

#### Automatic Metadata Tracking

Every create, update, or delete operation automatically updates a per-session metadata file at:
`~/.kader/memory/sessions/<session_id>/todos/metadata-<session_id>.json`

This metadata file tracks completion statistics for all todo lists in a session:

```json
{
  "session-id": "abc-123",
  "plans": {
    "project-tasks": {
      "completed": false,
      "remaining-tasks": 2,
      "completed-tasks": 1
    }
  }
}
```

- `completed`: `true` only when all tasks are done
- `remaining-tasks`: count of incomplete tasks
- `completed-tasks`: count of completed tasks

Metadata updates run asynchronously in the background and never block tool execution.

### Agent Tool (Sub-agents)

Spawn sub-agents with isolated memory for specific tasks:

```python
from kader.tools import AgentTool
from kader.agent import BaseAgent
from kader.providers import OllamaProvider

# Create an agent tool
agent_tool = AgentTool(
    name="researcher",
    provider=OllamaProvider(model="llama3.2"),
)

# Use it within another agent
parent_agent = BaseAgent(
    name="ParentAgent",
    system_prompt="Delegate research to the researcher tool.",
    tools=[agent_tool],
    provider=OllamaProvider(model="llama3.2"),
)

# The parent can delegate tasks to sub-agents
response = parent_agent.invoke(
    "Use the researcher tool to research Python async patterns"
)
```

### Skills Tool

Load specialized instructions (skills) for specific domains or tasks:

```python
from kader.tools import SkillsTool
from kader.agent import BaseAgent
from kader.providers import OllamaProvider

# Create skills tool (loads from ~/.kader/skills, ./.kader/skills,
# ~/.agents/skills and ./.agents/skills)
skills_tool = SkillsTool()

# Or specify custom skill directories
from pathlib import Path
skills_tool = SkillsTool(
    skills_dirs=[Path("./custom_skills")],
    priority_dir=Path("./project_skills"),  # Check this directory first
)

# Use it within an agent
agent = BaseAgent(
    name="SkillfulAgent",
    system_prompt="Load a skill when it fits the task.",
    tools=[skills_tool],
    provider=OllamaProvider(model="llama3.2"),
)

# Load a specific skill
result = skills_tool.execute(name="python-expert")
print(result["content"])  # The skill's instructions
```

#### Skill File Format

Skills are stored in directories named after the skill, each containing a `SKILL.md` file with YAML frontmatter:

```markdown
---
name: python-expert
description: Expert in Python programming and best practices
---

# Python Expert Skill

You are an expert Python developer with deep knowledge of:
- PEP 8 style guide
- Type hints and annotations
- Async/await patterns
- Performance optimization

When writing Python code:
1. Use type hints whenever possible
2. Follow PEP 8 conventions
3. Write docstrings in Google style
4. Prefer list comprehensions over loops
```

#### Available Methods

```python
# Load a specific skill by name
skill = skill_loader.load_skill("python-expert")

# List all available skills
all_skills = skill_loader.list_skills()

# Get formatted description of all skills
description = skill_loader.get_description()
```

### Special Commands

Special commands allow you to create custom command agents that can be invoked from the CLI. Unlike skills which are loaded by agents, special commands are executed directly from the CLI using `/<command-name>`.

```python
from kader.tools import CommandLoader

# Create command loader
loader = CommandLoader()

# Or specify custom command directories
from pathlib import Path
loader = CommandLoader(
    commands_dirs=[Path("./commands")],
    priority_dir=Path("./project_commands"),  # Check this directory first
)

# Load a specific command
command = loader.load_command("lint-test")
print(command.name)        # Command name
print(command.description)  # Command description
print(command.content)     # Command instructions
print(command.base_dir)    # Command directory path

# List all available commands
all_commands = loader.list_commands()

# Get formatted description of all commands
description = loader.get_description()
```

#### Command File Format

Commands can be defined in two formats:

**Option 1: Directory format** (with additional files)
```
~/.kader/commands/lint-test/
├── CONTENT.md          # Required - command instructions
├── templates/          # Optional - templates
└── assets/            # Optional - files
```

**Option 2: Simple file format**
```
~/.kader/commands/lint-test.md
```

Both formats use the same CONTENT.md or .md file format:

```markdown
---
description: Lint and test the codebase
---

# Lint and Test Agent

You are specialized in maintaining code quality.

## Instructions

1. Run linting: uv run ruff check .
2. Run formatting check: uv run ruff format --check .
3. Run tests: uv run pytest -v
4. Report results
```

Commands are loaded from:
- `./.kader/commands/` (project-level, higher priority)
- `~/.kader/commands/` (user-level)

#### Using Commands from CLI

```
/lint-test
/lint-test run full check
/commands  # List all available commands
```

### Custom Tools

Create your own tools by subclassing `BaseTool`:

```python
from kader.tools import BaseTool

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
                    description="Temperature units (celsius/fahrenheit)",
                    required=False,
                ),
            ],
        )

    def execute(self, city: str, units: str = "celsius") -> ToolResult:
        # Implement your tool logic
        weather_data = get_weather(city, units)  # Your implementation
        return ToolResult(
            status="success",
            content=f"Weather in {city}: {weather_data}",
        )

# Use the custom tool
weather_tool = WeatherTool()
agent = BaseAgent(
    name="WeatherBot",
    tools=[weather_tool],
    provider=OllamaProvider(model="llama3.2"),
)
```

#### Using Custom Tools in CLI

When using Kader via the CLI, custom tools can be loaded from:

- **Project-level**: `./.kader/custom/tools/` (auto-loaded, always enabled)
- **User-level**: `~/.kader/custom/tools/` (requires configuration in settings.json)

**User-level configuration** (in `~/.kader/settings.json`):
```json
{
  "tools": [
    {"name": "my_tool", "enabled": "true", "agent": "executor"}
  ]
}
```

Agent options: `planner` | `executor` | `both` (default) | `subagent` (never handed to the planner or executors — only referenced by sub-agents that list it in their `tools`)

**Project-level configuration** (create `agent.json` in tool directory):
```json
{
  "agent": "both"
}
```

## Memory Management

### AgentState

Key-value storage for agent data:

```python
from kader.memory import AgentState

state = AgentState(agent_id="my-agent")

# Set values
state.set("user_name", "Alice")
state.set("preferences", {"theme": "dark", "language": "en"})

# Get values
print(state.get("user_name"))
print(state.get("preferences"))

# Check existence
if "user_name" in state:
    print("User name is set")
```

### Session Management

Persist sessions to disk:

```python
from kader.memory import FileSessionManager, AgentState

# Create session manager
session_mgr = FileSessionManager()

# Create new session
session = session_mgr.create_session("my-agent")
print(f"Session ID: {session.session_id}")

# Save agent state
state = AgentState(agent_id="my-agent")
state.set("counter", 0)
session_mgr.save_agent_state(session.session_id, state)

# Load session later
loaded_state = session_mgr.load_agent_state(session.session_id)
```

### Conversation Management

Sliding window for managing conversation history:

```python
from kader.memory import SlidingWindowConversationManager
from kader.providers import Message

# Create conversation manager with window size
conv_mgr = SlidingWindowConversationManager(window_size=10)

# Add messages
conv_mgr.add_message(Message.user("Hello"))
conv_mgr.add_message(Message.assistant("Hi there!"))
conv_mgr.add_message(Message.user("How are you?"))

# Get messages (automatically manages window)
messages = conv_mgr.get_messages()

# Persist conversation
session_mgr.save_conversation(session_id, [msg.message for msg in conv_mgr.get_messages()])
```

### Tool Output Compression

Compress tool outputs to save token space:

```python
from kader.memory import ToolOutputCompressor
from kader.memory.compression import CompressionConfig, CompressionStrategy

# Without arguments it uses rules made for each built-in tool
compressor = ToolOutputCompressor(
    custom_rules={
        "read_file": CompressionConfig(
            max_chars=1000,
            strategy=CompressionStrategy.TRUNCATE_END,
        ),
    },
)

compressed = compressor.compress(
    tool_name="read_file",
    output="Very long file content..."
)
```

## Callbacks

The callback system allows you to hook into various stages of agent execution for logging, monitoring, and transforming arguments and results.

### Callback Types

#### ToolCallback

Callbacks for tool execution events:

```python
from kader.callbacks import ToolCallback, CallbackContext

class MyToolCallback(ToolCallback):
    def on_tool_before(
        self,
        context: CallbackContext,
        tool_name: str,
        arguments: dict,
    ) -> dict:
        print(f"Calling {tool_name} with {arguments}")
        return arguments  # Can modify arguments

    def on_tool_after(
        self,
        context: CallbackContext,
        tool_name: str,
        arguments: dict,
        result,
    ):
        print(f"{tool_name} returned: {result}")
        return result  # Can modify result
```

#### LLMCallback

Callbacks for LLM invocation events:

```python
from kader.callbacks import LLMCallback, CallbackContext

class MyLLMCallback(LLMCallback):
    def on_llm_start(
        self,
        context: CallbackContext,
        messages: list,
        config,
    ) -> tuple:
        print(f"LLM call starting with {len(messages)} messages")
        return messages, config  # Can modify messages and config

    def on_llm_end(
        self,
        context: CallbackContext,
        messages: list,
        response,
    ):
        print(f"LLM response: {response.content}")
        return response  # Can modify response
```

#### AgentCallback

Callbacks for agent start/end events:

```python
from kader.callbacks import BaseCallback, CallbackContext

class MyAgentCallback(BaseCallback):
    def on_agent_start(self, context: CallbackContext) -> None:
        print(f"Agent {context.agent_name} starting!")

    def on_agent_end(self, context: CallbackContext) -> None:
        print(f"Agent {context.agent_name} finished!")
```

### Using Callbacks with Agents

```python
from kader.agent import BaseAgent
from kader.callbacks import ToolCallback, LLMCallback, BaseCallback, CallbackContext
from kader.providers import OllamaProvider
from kader.tools import ReadFileTool

# Create callbacks
class LoggingToolCallback(ToolCallback):
    def on_tool_before(self, context, tool_name, arguments):
        print(f"[LOG] Calling {tool_name}")
        return arguments

class LoggingLLMCallback(LLMCallback):
    def on_llm_start(self, context, messages, config):
        print(f"[LOG] LLM call starting")
        return messages, config

    def on_llm_end(self, context, messages, response):
        print(f"[LOG] LLM response received")
        return response

class AgentEventsCallback(BaseCallback):
    def on_agent_start(self, context):
        print(f"[LOG] Agent starting!")

    def on_agent_end(self, context):
        print(f"[LOG] Agent finished!")

# Initialize agent with callbacks
agent = BaseAgent(
    name="my_agent",
    system_prompt="You are a helpful assistant.",
    tools=[ReadFileTool()],
    provider=OllamaProvider(model="llama3.2"),
    callbacks=[
        LoggingToolCallback(),
        LoggingLLMCallback(),
        AgentEventsCallback(),
    ],
)

response = agent.invoke("Read the file README.md")
```

### Callback Execution Order

1. `on_agent_start` - At the beginning of agent execution
2. `on_llm_start` - Before each LLM call
3. `on_llm_end` - After each LLM call
4. `on_tool_before` - Before each tool execution
5. `on_tool_after` - After each tool execution
6. `on_agent_end` - At the end of agent execution

### Built-in Callbacks

Kader provides ready-to-use callbacks:

```python
from kader.callbacks import LoggingToolCallback, LoggingLLMCallback

# Log all tool executions
agent = BaseAgent(
    callbacks=[LoggingToolCallback()]
)

# Log LLM calls for specific models
agent = BaseAgent(
    callbacks=[LoggingLLMCallback(model_names=["mistral-vibe-cli"])]
)
```

## Workflows

### PlannerExecutorWorkflow

A sophisticated workflow that combines a PlanningAgent with sub-agent delegation:

```python
from kader.workflows import PlannerExecutorWorkflow
from kader.providers import OllamaProvider

# Create workflow
workflow = PlannerExecutorWorkflow(
    name="project_workflow",
    provider=OllamaProvider(model="llama3.2"),
    interrupt_before_tool=True,
)

# Execute complex task
result = workflow.run(
    "Create a Python project with: "
    "1. A hello world function, "
    "2. A test file, "
    "3. A requirements.txt"
)

print(result)
```

The workflow:
1. Creates a PlanningAgent with TodoTool and AgentTool
2. PlanningAgent breaks down the task into subtasks
3. Uses AgentTool to delegate subtasks to executor agents
4. Updates todo status as tasks complete
5. Summarizes completed work

#### Using Subagents with PlannerExecutorWorkflow

The workflow supports **custom subagents** — specialized agents defined as YAML files that are automatically discovered and registered as tools. This allows you to create domain-specific agents (code reviewer, researcher, tester) that the planner can delegate to.

```python
from kader.workflows import PlannerExecutorWorkflow
from kader.workflows.subagents import SubagentLoader, SubagentConfig

# The workflow automatically discovers subagents from:
# - ~/.kader/subagents/ (user-level)
# - ./.kader/subagents/ (project-level)

workflow = PlannerExecutorWorkflow(
    name="project_workflow",
    provider=OllamaProvider(model="llama3.2"),
    interrupt_before_tool=True,
    # Subagents are loaded automatically from default directories
    # You can also specify custom directories:
    subagents_dirs=[Path("./custom_subagents")],
    # And filter by settings:
    enabled_subagents=[{"name": "code-reviewer", "enabled": "true"}],
)

result = workflow.run("Review the code in src/ and fix any issues")
```

### Creating Subagents

Subagents are defined as YAML files in the subagents directories. Each subagent becomes a dedicated tool that the planner can invoke.

#### YAML Structure

```yaml
name: code-reviewer
objective: "Use for code review tasks including analyzing code quality, finding bugs, suggesting improvements, and reviewing pull requests"
system_prompt: |
  You are an expert code reviewer. Focus on:
  - Code quality and readability
  - Bug detection and edge case analysis
  - Performance optimization
  - Security vulnerability identification
tools:
  - read_file
  - read_directory
  - grep
  - glob
```

#### SubagentConfig

Programmatic access to subagent configuration:

```python
from kader.workflows.subagents import SubagentConfig, SubagentLoader

# Create a subagent config manually
config = SubagentConfig(
    name="research-agent",
    objective="Use for web research and information gathering",
    system_prompt="You are a research agent...",
    tools=["web_search", "web_fetch"],  # strict allowlist (empty = all standard)
    skills=["research-skill"],  # skills it may load; None/[] = none
)

# Or load from YAML
loader = SubagentLoader()
all_subagents = loader.list_subagents()
print(loader.get_description())

# Load a specific subagent by name
config = loader.load_subagent("code-reviewer")
print(f"Name: {config.name}")
print(f"Objective: {config.objective}")
```

> **Isolation is enforced at runtime.** `tools:` is a strict allowlist and
> `skills:` governs the agent that actually runs: the sub-agent's worker is
> built with `inject_skills=False`, so nothing adds an unrestricted skills tool
> back on top of the registry the `AgentTool` produced. `skills:` absent means
> the sub-agent has no skills tool at all. The planner is the opposite by
> design — it keeps an unrestricted skills tool, alongside read-only file tools
> and no write or shell tool.

#### Subagent Discovery

Subagents follow the same priority pattern as skills:
- `~/.kader/subagents/` takes priority over `./.kader/subagents/` on name collision
- Flat file: `{name}.yaml`
- Directory: `{name}/template.yaml`
- User-level subagents are gated by `settings.json` (`subagents` field)
- Project-level subagents are always enabled

### Custom Workflows

Extend `BaseWorkflow` for custom patterns:

```python
from kader.workflows import BaseWorkflow

class MyWorkflow(BaseWorkflow):
    def __init__(self, name: str, provider, **kwargs):
        super().__init__(name, provider)
        # Initialize your workflow components

    def run(self, task: str) -> str:
        # Implement your workflow logic
        result = self._execute_steps(task)
        return result

    async def arun(self, task: str) -> str:
        # Async implementation
        return await self._execute_steps_async(task)
```

## Harness

A **harness** is the runtime shell around a Kader agent — the layer that makes an agent usable by a human or a program. It owns everything the agent needs:

- persistent settings (`~/.kader/settings.json`)
- session persistence and the sessions metadata lock file
- the `PlannerExecutorWorkflow` (planner + executors, callbacks, custom tools, subagents)
- command handling (`/models`, `/sessions`, `/cost`, special commands, `!shell`, ...)
- the conversation loop, including todo-based continuation

All user interaction goes through the `HarnessUI` protocol, so the same harness logic backs the interactive terminal CLI and can back a TUI, a web/API server, an IDE integration or a headless runner.

### Package Layout

| Module | Purpose |
|--------|---------|
| `kader/harness/base.py` | `BaseHarness` — UI-agnostic harness logic (settings, sessions, workflow, commands, conversation loop) |
| `kader/harness/ui.py` | `HarnessUI` protocol (output, progress, callbacks, input) |
| `kader/harness/context.py` | `HarnessContext` — what built-in commands may depend on |
| `kader/harness/settings/` | `KaderSettings` + load/save/ensure/migrate |
| `kader/harness/commands/` | `BaseCommand` + connect / initialize / refresh / update |
| `kader/harness/callbacks/` | `SubagentTrackerCallback` + `load_callbacks_from_settings` |
| `kader/harness/tools/` | `ToolLoader` + `load_tools_from_settings` |
| `kader/harness/sessions.py` | `SessionsMetadataManager` + `aupdate_sessions_metadata` |
| `kader/harness/theme.py` | `KADER_THEME` + `WELCOME_BANNER` (single source) |
| `kader/harness/terminal/` | Thin re-export of the terminal harness (`cli.app.KaderApp`) |

### Building a Harness

Implement the `HarnessUI` protocol, then subclass `BaseHarness`:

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
    # Optional: pin the planner in code (sub_agent likewise)
    main_agent = AgentModelSpec(
        provider="google", model="gemini-2.5-pro", thinking_effort="medium"
    )

    def __init__(self, session_id=None):
        self.ui = MyUI()
        super().__init__(session_id)


harness = MyHarness()
response = asyncio.run(harness.arun("Summarize the repository"))
```

A complete, runnable example lives in `examples/harness_headless.py`. The same
harness can also be described in YAML instead of Python and run with plain
output: `kader run --yaml harness.yaml [query]` (schema and details in
[`harness/README.md`](harness/README.md)).

Settings-backed attributes — `use_persistence`, `interrupt_before_tool` and
the two model blocks (`main_agent` / `sub_agent`, each holding provider,
model and `thinking_effort`, with `main_agent_provider` / `main_agent_model` /
`sub_agent_provider` / `sub_agent_model` as legacy flat shorthands) — default
to the `settings.json` values when a harness does not declare them; declaring
them in code (as above) always wins and is never written back to the settings
file. So the Kader CLI persists sessions and `kader chat` never does, the
CLI's `interrupt_before_tool` comes from settings, and a harness that pins
one or both agents in code keeps those models while `/models` and
`/refresh` keep working for the settings-driven ones.

Project-level `.kader` content (subagents, skills, commands, custom tools,
callbacks) is discovered from the harness' `project_dir` instead of the
process working directory: by default exactly `<cwd>/.kader`, and
`walk_up_project_dir = True` uses the closest ancestor `.kader`. A YAML
harness anchors on its own file's directory, so it carries its project
wherever you launch it from (`harness.project_kader_dir` shows what was
resolved).

### The Terminal Harness

The Rich + prompt_toolkit implementation lives in the top-level `cli` package (`cli.app.KaderApp`) and is re-exported by the harness:

```python
from kader.harness.terminal import KaderApp
```

`kader.harness` does **not** import `cli` at import time — the terminal harness is exposed lazily, so importing the framework does not pull in terminal dependencies beyond what `kader` already requires. Only `kader.harness.terminal` (or the lazy `kader.harness.KaderApp` attribute) imports `cli.app`. The `cli/*` modules (`cli/settings`, `cli/callbacks`, `cli/tools`, `cli/commands`, `cli/utils.py`, `cli/sessions_metadata.py`) are backward-compatible shims that re-export the harness modules, so existing imports (`from cli.settings import load_settings`, ...) keep working.

See [`kader/harness/README.md`](harness/README.md) for full API details — the useful `BaseHarness` members (`arun`, `_handle_chat`, command handlers, `_refresh_settings`, `workflow` / `session_id`) and the class attributes that define harness identity (`name`, `executor_names`, `use_persistence`, `interrupt_before_tool`, `use_default_executor`, `main_agent`, `sub_agent`, `main_agent_provider`, `main_agent_model`, `sub_agent_provider`, `sub_agent_model`, `memory_dir`, `valid_agent_ids`).

## Examples

See the `examples/` directory for complete working examples:

| Example | Description |
|---------|-------------|
| `ollama_example.py` | Local LLM with Ollama |
| `google_example.py` | Google Gemini integration |
| `mistral_example.py` | Mistral AI integration |
| `anthropic_example.py` | Anthropic Claude integration |
| `openai_compatible_example.py` | OpenAI, Groq, OpenRouter |
| `memory_example.py` | Memory management |
| `todo_agent/main.py` | Todo-based planning agent |
| `harness_headless.py` | Headless (non-terminal) harness built on `BaseHarness` |
| `harness_yaml/reviewer.yaml` | Harness described in YAML, run with `kader run --yaml` |
| `harness_yaml/.kader/subagents/docs-writer.yaml` | Project-level sub-agent for that harness |
| `harness_yaml/.kader/subagents/datetime.yaml` | Date/time sub-agent using the custom tool below |
| `harness_yaml/.kader/custom/tools/datetime_tool/` | Custom tool attached to the datetime sub-agent |
| `harness_yaml/.kader/subagents/code-metrics.yaml` | Metrics sub-agent using the stats tool below |
| `harness_yaml/.kader/custom/tools/file_stats_tool/` | Read-only file/directory stats tool (only for the code-metrics sub-agent) |
| `harness_yaml/.kader/skills/tech-doc-structure/SKILL.md` | Document structure skill loaded by the docs-writer sub-agent |

Run examples:
```bash
cd examples
python ollama_example.py

# Headless harness (no terminal UI)
python harness_headless.py "Summarize pyproject.toml"

# YAML harness (plain terminal output, no fancy UI)
kader run --yaml harness_yaml/reviewer.yaml "review this repo"
```

## API Reference

### Core Classes

| Class | Description |
|-------|-------------|
| `BaseAgent` | Foundation agent class |
| `ReActAgent` | Reasoning + Acting agent |
| `PlanningAgent` | Task planning agent |
| `OllamaProvider` | Local LLM provider |
| `GoogleProvider` | Google Gemini provider |
| `MistralProvider` | Mistral AI provider |
| `AnthropicProvider` | Anthropic Claude provider |
| `OpenAICompatibleProvider` | OpenAI-compatible providers |
| `FileSessionManager` | Session persistence |
| `SlidingWindowConversationManager` | Conversation history |
| `ToolOutputCompressor` | Token optimization |
| `PlannerExecutorWorkflow` | Planning + execution workflow |
| `BaseHarness` | UI-agnostic harness around a workflow (`kader.harness`) |
| `HarnessUI` | Protocol every harness UI implements (`kader.harness`) |
| `HarnessContext` | Surface built-in harness commands depend on (`kader.harness`) |
| `KaderSettings` | Persistent settings (`~/.kader/settings.json`) |
| `SessionsMetadataManager` | Sessions metadata lock file |
| `KaderApp` | Terminal harness (`kader.harness.terminal` → `cli.app.KaderApp`) |

### Callback Classes

| Class | Description |
|-------|-------------|
| `BaseCallback` | Base callback class |
| `ToolCallback` | Tool execution callbacks |
| `LLMCallback` | LLM invocation callbacks |
| `LoggingToolCallback` | Built-in tool logging |
| `LoggingLLMCallback` | Built-in LLM logging |

### Key Functions

- `Message.system()` - Create system message
- `Message.user()` - Create user message
- `Message.assistant()` - Create assistant message

## Configuration

### Environment Variables

| Variable | Description |
|----------|-------------|
| `KADER_DIR` | Kader config directory (default: `~/.kader`) |
| `OLLAMA_API_KEY` | Ollama Cloud API key (for cloud models at ollama.com) |
| `GEMINI_API_KEY` | Google Gemini API key |
| `MISTRAL_API_KEY` | Mistral API key |
| `OPENAI_API_KEY` | OpenAI API key |
| `MOONSHOT_API_KEY` | Moonshot AI key |
| `GROQ_API_KEY` | Groq API key |
| `OPENROUTER_API_KEY` | OpenRouter key |
| `TAVILY_API_KEY` | Tavily API key — switches the `web_search`/`web_fetch` tools to Tavily; unset means Ollama |

### YAML Agent Configuration

```yaml
name: MyAgent
system_prompt: "You are a helpful assistant."
tools:
  - read_file
  - write_file
  - todo_tool
provider:
  model: llama3.2
persistence: true
retry_attempts: 3
```

## Troubleshooting

### Common Issues

**No models found (Ollama)**
- Ensure Ollama is running: `ollama serve`
- Pull a model: `ollama pull llama3.2`

**API key errors**
- Check your `.env` file in `~/.kader/.env`
- Verify API key is correct and has sufficient credits

**Import errors**
- Ensure Kader is installed: `pip install -e .`
- Check Python version (3.11+ required)

**Tool execution failures**
- Check tool permissions
- Verify file paths exist for file operations

## License

MIT License - see LICENSE file for details.
