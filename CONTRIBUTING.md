# Contributing to Kader

Thank you for your interest in contributing to Kader! This document provides guidelines and instructions for contributing to the project.

## Table of Contents

- [Code of Conduct](#code-of-conduct)
- [Ways to Contribute](#ways-to-contribute)
- [Development Setup](#development-setup)
- [Development Workflow](#development-workflow)
- [Code Style Guidelines](#code-style-guidelines)
- [Testing](#testing)
- [Documentation](#documentation)
- [Continuous Integration](#continuous-integration)
- [Pull Request Process](#pull-request-process)
- [Releases](#releases)
- [Project Structure](#project-structure)
- [AI-Assisted Contributions](#ai-assisted-contributions)

## Code of Conduct

Be respectful, inclusive, and constructive in all interactions.

## Ways to Contribute

- **Bug Reports**: Open an issue with a clear description and reproduction steps.
- **Feature Requests**: Open an issue describing the feature and its use case.
- **Code Contributions**: Fix bugs, add features, or improve documentation.
- **Documentation**: Improve the README, the [MkDocs site](https://kader-ai-hub.github.io/kader/), docstrings, or examples.

## Development Setup

### Prerequisites

- Python 3.11 or higher (`requires-python = ">=3.11"` in `pyproject.toml`; CI runs on 3.11)
- [uv](https://docs.astral.sh/uv/) package manager (recommended)

### Setup Steps

```bash
# Clone the repository
git clone https://github.com/Kader-AI-hub/kader.git
cd kader

# Install dependencies (includes dev group: pytest, ruff)
uv sync

# Run the CLI to verify setup
uv run kader
# or
uv run python -m cli
```

## Development Workflow

Rules for every code change:

- **Inspect the current branch first.** Before doing anything, run `git branch --show-current` and `git status` to see where you are and whether the working tree is clean.
- **Never add or commit on `main`.** Do not stage, commit, or push changes while on `main`.
- **Work on a new branch.** Check out a fresh branch from an up-to-date `main` before editing files:

```bash
git checkout main
git pull origin main
git checkout -b <type>/<short-description>
```

- Commit only on the feature branch, then open a pull request into `main`.

### Commit Messages

This repository uses [Conventional Commits](https://www.conventionalcommits.org/). Release tooling derives the next version from commit messages since the last tag, so keep prefixes consistent:

- `feat:` — a new feature (bumps the minor version)
- `fix:` — a bug fix (bumps the patch version)
- `docs:`, `test:`, `style:`, `refactor:`, `perf:`, `chore:` — no version bump
- Scope is optional but encouraged: `feat(harness): ...`, `fix(subagents): ...`

Example: `feat(tools): add a Tavily backend to the web tools`.

## Code Style Guidelines

### Python Version

- Use Python 3.11+ features
- Target version: py311

### Formatting

- Line length: 88 characters (Black-compatible)
- Use double quotes for strings
- Use trailing commas in multi-line collections

### Imports

Group imports in this order:

1. Standard library imports
2. Third-party imports
3. Local imports (`from kader.*`)
4. Relative imports (for same package)

Use absolute imports for cross-package references and relative imports within the same package.

Example:

```python
import json
import os
from pathlib import Path
from typing import Any, AsyncIterator, Iterator, Optional, Union

import yaml
from tenacity import RetryError, stop_after_attempt, wait_exponential

from kader.memory import ConversationManager
from kader.providers.base import BaseLLMProvider
from kader.tools import BaseTool, ToolRegistry

from .logger import agent_logger
```

### Type Hints

- Use type hints for all function parameters and return types
- Use `|` syntax for unions (Python 3.11+)
- Use `list[...]`, `dict[...]` instead of `typing.List`, `typing.Dict`
- Use `Optional[...]` or `... | None` for nullable types

### Naming Conventions

- Classes: PascalCase (e.g., `BaseAgent`, `OllamaProvider`)
- Functions/Methods: snake_case (e.g., `invoke`, `get_next_response`)
- Constants: UPPER_SNAKE_CASE (e.g., `DEFAULT_MODEL`, `MIN_WIDTH`)
- Private methods/attributes: `_leading_underscore`
- Module names: snake_case (e.g., `base.py`, `ollama.py`)

### Error Handling

- Use specific exceptions, not bare `except:`
- Use `try/except/finally` for resource cleanup
- Log errors with context using loguru
- Use tenacity for retry logic with exponential backoff

Example:

```python
from loguru import logger
from tenacity import retry, stop_after_attempt, wait_exponential

@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=4, max=10))
def fetch_data():
    try:
        return api_call()
    except ConnectionError as e:
        logger.error(f"Connection failed: {e}")
        raise
```

### Documentation

- Use docstrings for modules, classes, and functions
- Follow Google-style docstrings
- Include type information in docstrings only when it adds clarity

Example:

```python
def initialize_kader_config():
    """
    Initialize the .kader directory in user's home with required configuration.

    Creates the directory, sets up the .env file, and loads environment variables.

    Returns:
        Tuple of (kader_dir, success) where success is a boolean indicating
        whether initialization succeeded.
    """
```

### Async Patterns

- Use `async def` for I/O-bound operations
- Provide both sync and async versions when appropriate (`method` and `amethod`)
- Use `asyncio` for concurrency
- Use `AsyncIterator` for streaming responses

### Ruff Configuration

The project uses Ruff for linting and formatting:

```toml
[tool.ruff]
line-length = 88
target-version = "py311"

[tool.ruff.lint]
select = ["E", "F", "W", "I"]
ignore = ["E501"]

[tool.ruff.lint.per-file-ignores]
"examples/*" = ["E402", "F841", "F402"]
"tests/*" = ["E402"]
```

## Testing

### Running Tests

```bash
# Run all tests
uv run pytest

# Run a single test file
uv run pytest tests/test_base_agent.py -v

# Run tests in a subdirectory (tests mirror the source layout)
uv run pytest tests/providers -v
uv run pytest tests/tools -v

# Run a specific test function
uv run pytest tests/test_base_agent.py::test_agent_mock_invocation -v

# Run tests with verbose output
uv run pytest -v
```

### Testing Guidelines

- Use pytest with asyncio support (`asyncio_mode = "auto"` is configured in `pyproject.toml`)
- Use fixtures in `tests/conftest.py` for shared setup
- Mock external services (LLM providers, filesystem)
- Tests mirror the source structure: provider tests live in `tests/providers/`, tool tests in `tests/tools/`
- Tests mock `Path.home()` to avoid touching the real `~/.kader` directory
- Do not assume external providers are reachable — mock network calls
- Always clean up resources (temp files, logger handlers)
- All new functionality must include tests

### Linting and Formatting

Before submitting a pull request, ensure your code passes linting and formatting checks (CI runs both):

```bash
# Run linter
uv run ruff check .

# Fix linting issues automatically
uv run ruff check . --fix

# Format code
uv run ruff format .

# Check formatting without modifying
uv run ruff format --check .
```

## Documentation

The documentation site is built with [MkDocs](https://www.mkdocs.org/) (Material theme) from the `docs/` directory; navigation is defined in `mkdocs.yml`.

```bash
# Install the docs dependency group
uv sync --group docs

# Serve locally with hot reload
uv run mkdocs serve

# Build the static site
uv run mkdocs build
```

When you change behavior, update the matching page:

- `docs/guide.md` — getting started
- `docs/configuration.md` — settings, env keys, `~/.kader`
- `docs/working-with-agents.md` — agents, sub-agents, skills
- `docs/core-framework/` — harness, agents, providers, tools, memory, callbacks, subagents
- `docs/cli/` — CLI reference

Docs are deployed automatically to [kader-ai-hub.github.io/kader](https://kader-ai-hub.github.io/kader/) when changes to `docs/**` or `mkdocs.yml` merge into `main`.

## Continuous Integration

Every push and pull request against `main` runs the CI workflow (`.github/workflows/ci.yml`):

1. **Lint** — `uv run ruff check .` and `uv run ruff format --check .`
2. **Test** — `uv run pytest tests/ -v` on Python 3.11

Other workflows:

- `pages.yml` — builds and deploys the MkDocs site on pushes to `main` that touch `docs/**` or `mkdocs.yml`
- `release.yml` — builds and publishes to PyPI when a `v*` tag is pushed
- `opencode.yml` — runs the `/oc` comment command on issues and pull requests

Your PR must pass CI before it can be merged.

## Pull Request Process

1. **Fork and Branch**: Fork the repository and create a feature branch from an up-to-date `main`.
2. **Make Changes**: Implement your changes following the code style guidelines.
3. **Add Tests**: Write tests for new functionality or bug fixes.
4. **Run Tests**: Ensure all tests pass locally (`uv run pytest`).
5. **Lint and Format**: Run Ruff to check and fix code style.
6. **Update Docs**: Update `docs/`, README, and docstrings where behavior changed.
7. **Commit**: Write clear, Conventional Commit messages.
8. **Push**: Push your branch to your fork.
9. **Open PR**: Open a pull request into `main` with a clear description of the changes.

### PR Checklist

- [ ] Code follows the style guidelines
- [ ] Tests pass locally (`uv run pytest`)
- [ ] Linting passes (`uv run ruff check .`)
- [ ] Formatting passes (`uv run ruff format --check .`)
- [ ] New tests added for new functionality
- [ ] Documentation updated if needed
- [ ] Commit messages follow the Conventional Commits format

## Releases

Releases are handled by maintainers:

1. Version bumps are made in `pyproject.toml` on a `release/vX.Y.Z` branch via PR (e.g., `chore(release): bump version to 2.17.3`).
2. Merging the release PR lands the new version on `main`.
3. Pushing a matching `v*` tag triggers the Release workflow, which runs `uv build` and `uv publish` to PyPI.

The version is calculated from Conventional Commits since the last tag unless explicitly overridden.

## Project Structure

```
kader/
├── kader/                    # Core framework
│   ├── agent/                # BaseAgent, ReAct/Planning agents, logger
│   ├── callbacks/            # Callback system
│   ├── cli/                  # CLI entry point (kader.cli.app)
│   ├── config.py             # Configuration handling
│   ├── harness/              # Reusable harness, YAML runner, terminal UI
│   ├── memory/               # Memory management & session persistence (JSONL)
│   ├── providers/            # LLM providers, model catalog, pricing, reasoning effort
│   ├── prompts/              # Prompt templates
│   ├── tools/                # Tools (filesystem, web, command, AgentTool, skills)
│   ├── utils/                # Utilities (checkpointer, context aggregator)
│   └── workflows/            # Planner-Executor workflow, sub-agents
├── cli/                      # Interactive CLI implementation (Rich + prompt_toolkit)
│   ├── app.py                # Main application
│   ├── commands/             # CLI commands
│   ├── settings/             # CLI settings
│   └── tools/                # CLI-specific tools
├── docs/                     # MkDocs documentation source
├── examples/                 # Example scripts (agents, harness, sub-agents, skills)
├── tests/                    # Test files mirroring the source structure
│   ├── providers/            # Provider tests
│   ├── tools/                # Tool tests
│   └── conftest.py           # Shared fixtures
├── .github/workflows/        # CI, docs deploy, release, opencode workflows
├── .kader/                   # Project-level agent config (commands, skills, KADER.md)
├── .agents/skills/           # Agent skills used when working on this repo
├── mkdocs.yml                # Documentation site config
├── pyproject.toml            # Project dependencies and configuration
└── uv.lock                   # Dependency lock file (do not edit manually)
```

## AI-Assisted Contributions

This project ships context for AI coding agents:

- **`AGENTS.md` / `.kader/KADER.md`** — development rules (branch workflow, build/lint/test commands, code style) that agents must follow in this repository.
- **`.kader/skills/contributing-to-kader`** — the skill AI assistants load to get repo-specific guidelines, commands, and structure.
- **[kader-skills](https://github.com/Kader-AI-hub/kader-skills)** — the official skill pack (`kader-core`, `kader-agents`, `kader-harness`) for building *on top of* the Kader framework. Install with `npx skills add Kader-AI-hub/kader-skills`; skills are discovered from `./.agents/skills/`.

If you use an AI assistant for your contribution, make sure its output still follows the guidelines in this document and passes CI.

## Questions?

If you have questions about contributing, feel free to open an issue for discussion.

Thank you for contributing to Kader!
