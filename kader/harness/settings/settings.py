"""Kader CLI Settings management.

Provides a dataclass for validating and persisting user settings in
~/.kader/settings.json, including the per-agent model block (provider,
model and thinking effort) for the main (planner) and sub (executor)
agents.

The JSON shape is one block per agent::

    {
      "main-agent": {"provider": "ollama", "model": "glm-5:cloud",
                     "thinking-effort": "medium"},
      "sub-agent":  {"provider": "ollama", "model": "glm-5:cloud"}
    }

The pre-block flat keys (``main-agent-provider`` and friends) are still
*read* — with a warning — and are rewritten into blocks by
:func:`migrate_settings`, which runs on every CLI start.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, ClassVar

from loguru import logger

from kader.agent.base import DEFAULT_MAX_TURNS
from kader.providers.base import REASONING_EFFORT_LADDER
from kader.providers.llm_factory import LLMProviderFactory

VALID_PROVIDERS: set[str] = set(LLMProviderFactory.PROVIDERS.keys())

#: Reasoning effort values accepted in ``thinking-effort``. Requesting a level
#: a particular model does not support is fine: providers clamp it at request
#: time (see :func:`kader.providers.base.resolve_effort`).
VALID_REASONING_EFFORTS: tuple[str, ...] = REASONING_EFFORT_LADDER

# Defaults matching the current DEFAULT_MODEL = "glm-5:cloud" (ollama)
_DEFAULT_PROVIDER = "ollama"
_DEFAULT_MAIN_MODEL = "glm-5:cloud"
_DEFAULT_SUB_MODEL = "glm-5:cloud"

# Mapping between JSON hyphenated keys and Python snake_case fields for the
# scalar/list settings. The per-agent blocks are handled by AgentModelSpec.
_JSON_KEY_MAP: dict[str, str] = {
    "auto-update": "auto_update",
    "callbacks": "callbacks",
    "tools": "tools",
    "subagents": "subagents",
    "use_persistence": "use_persistence",
    "interrupt_before_tool": "interrupt_before_tool",
    "max_turns": "max_turns",
    "confirm_tools": "confirm_tools",
}

_FIELD_KEY_MAP: dict[str, str] = {v: k for k, v in _JSON_KEY_MAP.items()}

# Per-agent block: KaderSettings attribute -> JSON key of the nested block
_AGENT_BLOCK_JSON_KEY: dict[str, str] = {
    "main_agent": "main-agent",
    "sub_agent": "sub-agent",
}

# Legacy flat keys that used to hold the same information. They are read as a
# fallback and removed by migrate_settings().
_FLAT_AGENT_JSON_KEY: dict[str, dict[str, str]] = {
    "main_agent": {
        "provider": "main-agent-provider",
        "model": "main-agent-model",
    },
    "sub_agent": {
        "provider": "sub-agent-provider",
        "model": "sub-agent-model",
    },
}


@dataclass
class AgentModelSpec:
    """Provider, model and thinking effort for one agent, as a single block.

    Attributes:
        provider: LLM provider name (validated against ``VALID_PROVIDERS``).
        model: Model identifier for the provider.
        thinking_effort: Reasoning/thinking effort, one of
            ``VALID_REASONING_EFFORTS``. ``None`` means "let the model use
            its own default".
    """

    provider: str | None = None
    model: str | None = None
    thinking_effort: str | None = None

    def __post_init__(self) -> None:
        """Validate provider and effort values after initialisation."""
        if self.provider and self.provider not in VALID_PROVIDERS:
            raise ValueError(
                f"Invalid provider '{self.provider}'. "
                f"Valid providers: {sorted(VALID_PROVIDERS)}"
            )
        if self.thinking_effort and (
            self.thinking_effort not in VALID_REASONING_EFFORTS
        ):
            raise ValueError(
                f"Invalid thinking_effort '{self.thinking_effort}'. "
                f"Valid values: {', '.join(VALID_REASONING_EFFORTS)}"
            )

    # ── Derived values ───────────────────────────────────────────────

    @property
    def model_string(self) -> str | None:
        """Return the ``provider:model`` string, or whichever part is set."""
        if self.provider and self.model:
            return f"{self.provider}:{self.model}"
        return self.model or self.provider or None

    def overlay(self, override: "AgentModelSpec | None") -> "AgentModelSpec":
        """Return a copy where every non-``None`` field of *override* wins.

        This is the "declared value wins, otherwise keep what we had" rule
        used to merge harness/code declarations over settings.json.

        Args:
            override: Spec whose set fields take precedence, or None.

        Returns:
            A new AgentModelSpec with the merged values.
        """
        if override is None:
            return replace(self)
        return AgentModelSpec(
            provider=(
                override.provider if override.provider is not None else self.provider
            ),
            model=override.model if override.model is not None else self.model,
            thinking_effort=(
                override.thinking_effort
                if override.thinking_effort is not None
                else self.thinking_effort
            ),
        )

    # ── JSON serialisation ───────────────────────────────────────────

    def to_json_dict(self) -> dict[str, Any]:
        """Return the block as a JSON dict (unset fields are omitted)."""
        data: dict[str, Any] = {}
        if self.provider:
            data["provider"] = self.provider
        if self.model:
            data["model"] = self.model
        if self.thinking_effort:
            data["thinking-effort"] = self.thinking_effort
        return data

    @classmethod
    def from_json_dict(cls, data: Any) -> "AgentModelSpec":
        """Build a spec from a JSON block.

        Unknown sub-keys are ignored with a warning (settings.json has always
        been tolerant of unknown keys); invalid values raise ``ValueError``.

        Args:
            data: The raw block from settings.json.

        Returns:
            The parsed AgentModelSpec.

        Raises:
            ValueError: If the block is not a mapping or a value is invalid.
        """
        if not isinstance(data, dict):
            raise ValueError(
                "agent block must be a mapping of "
                "provider/model/thinking-effort, "
                f"got {type(data).__name__}"
            )

        known = {"provider", "model", "thinking-effort"}
        for key in data:
            if key not in known:
                logger.warning(f"Ignoring unknown key '{key}' in agent block")

        return cls(
            provider=data.get("provider"),
            model=data.get("model"),
            thinking_effort=data.get("thinking-effort"),
        )


@dataclass(init=False)
class KaderSettings:
    """Persistent user settings for Kader CLI.

    Each agent is stored as one :class:`AgentModelSpec` block (provider,
    model, thinking effort). The historical flat attributes
    (``main_agent_provider`` and friends) remain available as properties so
    existing code and tests keep working; they read and write the block.

    Attributes:
        main_agent: Provider/model/thinking-effort block for the planner.
        sub_agent: Provider/model/thinking-effort block for executor
            sub-agents.
        auto_update: Whether to automatically update Kader on startup.
        callbacks: List of user-level callbacks to enable.
                   Format: [{"name": "module.ClassName", "enabled": "true/false"}]
        tools: List of user-level custom tools to enable.
               Format: [{"name": "module.ClassName", "enabled": "true/false", "agent": "planner|executor|both"}]
        subagents: List of user-level subagents to enable.
                  Format: [{"name": "subagent-name", "enabled": "true/false"}]
        use_persistence: Whether harnesses that do not override it in code
            persist conversations to disk.
        interrupt_before_tool: Whether harnesses that do not override it in
            code pause for confirmation before running a tool.
        max_turns: Turn budget for the agent tool loop, used by the planner
            and by every sub-agent that does not declare its own. Harness YAML
            declared on a harness overrides this value; a sub-agent's YAML
            ``max_turns`` overrides both for that sub-agent only.
        confirm_tools: Tools that ask for confirmation although they normally
            run directly (``["edit_file", "write_file"]`` for example). Empty
            by default, and only used when ``interrupt_before_tool`` is on.
    """

    VALID_PROVIDERS: ClassVar[set[str]] = VALID_PROVIDERS

    main_agent: AgentModelSpec
    sub_agent: AgentModelSpec
    auto_update: bool
    callbacks: list[dict[str, Any]]
    tools: list[dict[str, Any]]
    subagents: list[dict[str, Any]]
    use_persistence: bool
    interrupt_before_tool: bool
    max_turns: int
    confirm_tools: list[str]

    def __init__(
        self,
        *,
        main_agent: AgentModelSpec | None = None,
        sub_agent: AgentModelSpec | None = None,
        # Legacy flat construction, still used across the code base
        main_agent_provider: str | None = None,
        sub_agent_provider: str | None = None,
        main_agent_model: str | None = None,
        sub_agent_model: str | None = None,
        auto_update: bool = False,
        callbacks: list[dict[str, Any]] | None = None,
        tools: list[dict[str, Any]] | None = None,
        subagents: list[dict[str, Any]] | None = None,
        use_persistence: bool = False,
        interrupt_before_tool: bool = True,
        max_turns: int = DEFAULT_MAX_TURNS,
        confirm_tools: list[str] | None = None,
    ) -> None:
        """Build settings from nested blocks and/or legacy flat values.

        Args:
            main_agent: Full planner block; flat values below overlay it.
            sub_agent: Full executor block; flat values below overlay it.
            main_agent_provider: Legacy planner provider.
            sub_agent_provider: Legacy executor provider.
            main_agent_model: Legacy planner model.
            sub_agent_model: Legacy executor model.
            auto_update: Whether to automatically update Kader on startup.
            callbacks: User-level callbacks to enable.
            tools: User-level custom tools to enable.
            subagents: User-level subagents to enable.
            use_persistence: Persist conversations to disk by default.
            interrupt_before_tool: Pause for tool confirmation by default.
            max_turns: Turn budget for the agent tool loop (default: 10).
            confirm_tools: Tools that ask although they normally run directly.

        Raises:
            ValueError: If a provider, thinking effort or ``max_turns`` is
                not recognised.
        """
        default_main = AgentModelSpec(
            provider=_DEFAULT_PROVIDER, model=_DEFAULT_MAIN_MODEL
        )
        default_sub = AgentModelSpec(
            provider=_DEFAULT_PROVIDER, model=_DEFAULT_SUB_MODEL
        )

        self.main_agent = (main_agent or default_main).overlay(
            AgentModelSpec(
                provider=main_agent_provider,
                model=main_agent_model,
            )
        )
        self.sub_agent = (sub_agent or default_sub).overlay(
            AgentModelSpec(
                provider=sub_agent_provider,
                model=sub_agent_model,
            )
        )

        self.auto_update = auto_update
        self.callbacks = list(callbacks) if callbacks is not None else []
        self.tools = list(tools) if tools is not None else []
        self.subagents = list(subagents) if subagents is not None else []
        self.use_persistence = use_persistence
        self.interrupt_before_tool = interrupt_before_tool
        if (
            not isinstance(max_turns, int)
            or isinstance(max_turns, bool)
            or max_turns < 1
        ):
            raise ValueError(f"max_turns must be a positive integer, got {max_turns!r}")
        self.max_turns = max_turns
        self.confirm_tools = list(confirm_tools) if confirm_tools is not None else []

    # ── Legacy flat accessors (view onto the nested blocks) ──────────

    @property
    def main_agent_provider(self) -> str | None:
        """Planner provider (legacy flat view of ``main_agent``)."""
        return self.main_agent.provider

    @main_agent_provider.setter
    def main_agent_provider(self, value: str | None) -> None:
        self.main_agent = replace(self.main_agent, provider=value)

    @property
    def main_agent_model(self) -> str | None:
        """Planner model (legacy flat view of ``main_agent``)."""
        return self.main_agent.model

    @main_agent_model.setter
    def main_agent_model(self, value: str | None) -> None:
        self.main_agent = replace(self.main_agent, model=value)

    @property
    def sub_agent_provider(self) -> str | None:
        """Executor provider (legacy flat view of ``sub_agent``)."""
        return self.sub_agent.provider

    @sub_agent_provider.setter
    def sub_agent_provider(self, value: str | None) -> None:
        self.sub_agent = replace(self.sub_agent, provider=value)

    @property
    def sub_agent_model(self) -> str | None:
        """Executor model (legacy flat view of ``sub_agent``)."""
        return self.sub_agent.model

    @sub_agent_model.setter
    def sub_agent_model(self, value: str | None) -> None:
        self.sub_agent = replace(self.sub_agent, model=value)

    # ── Serialisation helpers ─────────────────────────────────────────

    def to_dict(self) -> dict[str, Any]:
        """Return settings as a dict with hyphenated JSON keys.

        The agents are emitted as nested ``main-agent`` / ``sub-agent``
        blocks; the legacy flat keys are never written.
        """
        data: dict[str, Any] = {
            json_key: getattr(self, field_name)
            for field_name, json_key in _FIELD_KEY_MAP.items()
        }
        for attr, json_key in _AGENT_BLOCK_JSON_KEY.items():
            data[json_key] = getattr(self, attr).to_json_dict()
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> KaderSettings:
        """Create a ``KaderSettings`` from a dict with hyphenated JSON keys.

        Nested agent blocks are preferred; the legacy flat keys
        (``main-agent-provider`` and friends) are still accepted as a
        fallback, with a warning. Unknown keys are silently ignored;
        missing keys use defaults.

        Raises:
            ValueError: If an agent block or its values are invalid.
        """
        bool_fields = {
            "auto_update",
            "use_persistence",
            "interrupt_before_tool",
        }
        int_fields = {"max_turns"}
        defaults = cls()
        kwargs: dict[str, Any] = {}

        for json_key, field_name in _JSON_KEY_MAP.items():
            if json_key not in data:
                continue
            if field_name in bool_fields:
                kwargs[field_name] = _coerce_bool(
                    data[json_key], getattr(defaults, field_name)
                )
            elif field_name in int_fields:
                kwargs[field_name] = _coerce_int(
                    data[json_key], getattr(defaults, field_name)
                )
            elif field_name == "confirm_tools":
                kwargs[field_name] = _coerce_names(data[json_key], json_key)
            elif field_name in ("callbacks", "tools", "subagents"):
                value = data[json_key]
                if isinstance(value, list):
                    kwargs[field_name] = value
            else:
                kwargs[field_name] = data[json_key]

        for attr, json_key in _AGENT_BLOCK_JSON_KEY.items():
            if json_key in data:
                kwargs[attr] = AgentModelSpec.from_json_dict(data[json_key])
                continue
            legacy = _legacy_agent_spec(data, attr)
            if legacy is not None:
                logger.warning(
                    f"settings.json uses the legacy flat keys for {attr}; "
                    f"'{json_key}' is written on the next save"
                )
                # Feed the legacy values in as flat constructor values so the
                # block defaults (provider/model) still fill the gaps.
                if legacy.provider is not None:
                    kwargs[f"{attr}_provider"] = legacy.provider
                if legacy.model is not None:
                    kwargs[f"{attr}_model"] = legacy.model

        return cls(**kwargs)

    def get_main_model_string(self) -> str:
        """Return the full ``provider:model`` string for the main agent."""
        return self.main_agent.model_string or ""

    def get_sub_model_string(self) -> str:
        """Return the full ``provider:model`` string for the sub agent."""
        return self.sub_agent.model_string or ""


# ── File I/O ──────────────────────────────────────────────────────────


def _coerce_bool(value: Any, default: bool = False) -> bool:
    """Coerce a settings JSON value to a bool.

    Accepts real booleans, the strings ``"true"``/``"false"`` (any case) and
    numbers. Anything unusable (``None``, lists, dicts, other strings) keeps
    *default* so a bad value never flips a setting silently.
    """
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        if value.lower() in ("true", "false"):
            return value.lower() == "true"
        return default
    if isinstance(value, (int, float)):
        return bool(value)
    return default


def _coerce_names(value: Any, key: str) -> list[str]:
    """Coerce a settings JSON value to a list of names.

    One name may be given as a plain string. Anything that is not a non-empty
    string is dropped with a warning, so a typo does not go unnoticed.
    """
    items = [value] if isinstance(value, str) else value
    if not isinstance(items, list):
        logger.warning(f"Ignoring invalid {key} value {value!r}; expected a list")
        return []
    names = [item for item in items if isinstance(item, str) and item]
    if len(names) != len(items):
        logger.warning(f"Ignoring entries of {key} that are not names: {value!r}")
    return names


def _coerce_int(value: Any, default: int) -> int:
    """Coerce a settings JSON value to a positive int.

    Accepts ints, whole floats and digit strings. Anything else — booleans,
    non-whole numbers, other types or a value below 1 — keeps *default* and
    logs a warning, so a malformed value never silently removes the turn
    limit.
    """
    candidate: int | None = None
    if isinstance(value, bool):
        pass
    elif isinstance(value, int):
        candidate = value
    elif isinstance(value, float) and value.is_integer():
        candidate = int(value)
    elif isinstance(value, str) and value.strip().lstrip("+-").isdigit():
        candidate = int(value)

    if candidate is None or candidate < 1:
        logger.warning(f"Ignoring invalid max_turns value {value!r}; keeping {default}")
        return default
    return candidate


def _legacy_agent_spec(data: dict[str, Any], attr: str) -> AgentModelSpec | None:
    """Build a spec from the legacy flat keys of *attr*'s agent block.

    Args:
        data: Raw settings dict as read from settings.json.
        attr: ``"main_agent"`` or ``"sub_agent"``.

    Returns:
        The spec built from the flat keys, or None when none are present.
    """
    keys = _FLAT_AGENT_JSON_KEY[attr]
    provider = data.get(keys["provider"])
    model = data.get(keys["model"])
    if provider is None and model is None:
        return None
    return AgentModelSpec(provider=provider, model=model)


def _migrate_agent_blocks(data: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """Rewrite the legacy flat agent keys into nested blocks.

    Runs *before* the "add missing keys" pass so a user's provider and model
    are carried into the block instead of being replaced by defaults.

    Args:
        data: Raw settings dict as read from settings.json.

    Returns:
        Tuple of (updated data, whether anything changed).
    """
    migrated = False
    for attr, json_key in _AGENT_BLOCK_JSON_KEY.items():
        keys = _FLAT_AGENT_JSON_KEY[attr]
        has_flat = any(key in data for key in keys.values())

        if json_key not in data and has_flat:
            data[json_key] = AgentModelSpec(
                provider=data.get(keys["provider"]),
                model=data.get(keys["model"]),
            ).to_json_dict()
            migrated = True
            logger.info(f"Migrated flat agent keys into '{json_key}'")

        for key in keys.values():
            if key in data:
                del data[key]
                migrated = True

    return data, migrated


def get_settings_path() -> Path:
    """Return the path to ``~/.kader/settings.json``."""
    return Path.home() / ".kader" / "settings.json"


def load_settings(path: Path | None = None) -> KaderSettings:
    """Load settings from *path* (defaults to ``get_settings_path()``).

    Returns default settings when the file is missing or malformed.
    """
    path = path or get_settings_path()

    if not path.exists():
        return KaderSettings()

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return KaderSettings.from_dict(data)
    except (json.JSONDecodeError, ValueError, TypeError) as exc:
        logger.warning(f"Failed to parse settings at {path}: {exc}")
        return KaderSettings()


def save_settings(settings: KaderSettings, path: Path | None = None) -> None:
    """Persist *settings* to *path* (defaults to ``get_settings_path()``)."""
    path = path or get_settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(settings.to_dict(), indent=2) + "\n",
        encoding="utf-8",
    )


def ensure_settings_file(path: Path | None = None) -> KaderSettings:
    """Create ``settings.json`` with defaults if it does not exist.

    Returns the loaded (or newly created) settings.
    """
    path = path or get_settings_path()

    if not path.exists():
        settings = KaderSettings()
        save_settings(settings, path)
        return settings

    return load_settings(path)


def migrate_settings(path: Path | None = None) -> KaderSettings:
    """Check for missing keys in settings file and add them with defaults.

    Reads the existing settings file, adds any missing keys with their
    default values, and saves the updated file. Existing keys are preserved.
    Also auto-discovers user-level callbacks from ~/.kader/custom/callbacks
    and adds them to settings if not already present.

    Returns the loaded (potentially migrated) settings.
    """
    path = path or get_settings_path()

    if not path.exists():
        return KaderSettings()

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, ValueError, TypeError) as exc:
        logger.warning(f"Failed to parse settings at {path}: {exc}")
        return KaderSettings()

    if not isinstance(data, dict):
        logger.warning(f"Settings at {path} are not a mapping; using defaults")
        return KaderSettings()

    # Carry the legacy flat agent keys into their blocks first, so the
    # "add missing keys" pass below cannot overwrite them with defaults.
    data, migrated = _migrate_agent_blocks(data)

    defaults = KaderSettings()
    default_dict = defaults.to_dict()

    for key, default_value in default_dict.items():
        if key not in data:
            data[key] = default_value
            migrated = True
            logger.info(f"Added missing setting '{key}' with default value")

    data = _migrate_user_callbacks(data)
    if data.get("_callbacks_migrated"):
        migrated = True
        del data["_callbacks_migrated"]

    data = _migrate_user_tools(data)
    if data.get("_tools_migrated"):
        migrated = True
        del data["_tools_migrated"]

    data = _migrate_user_subagents(data)
    if data.get("_subagents_migrated"):
        migrated = True
        del data["_subagents_migrated"]

    if migrated:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(data, indent=2) + "\n",
            encoding="utf-8",
        )
        logger.info(f"Migrated settings file at {path}")

    return KaderSettings.from_dict(data)


def _migrate_user_callbacks(data: dict[str, Any]) -> dict[str, Any]:
    """Auto-discover user-level callbacks and add them to settings.

    Checks ~/.kader/custom/callbacks for callback files and adds any
    that are not already in the settings callbacks list.
    Creates the directory if it doesn't exist.

    Args:
        data: Existing settings data dict

    Returns:
        Updated data dict with discovered callbacks
    """
    user_callbacks_dir = Path.home() / ".kader" / "custom" / "callbacks"

    if not user_callbacks_dir.exists():
        try:
            user_callbacks_dir.mkdir(parents=True, exist_ok=True)
            logger.info(f"Created user callbacks directory: {user_callbacks_dir}")
        except Exception as e:
            logger.warning(f"Failed to create user callbacks directory: {e}")
            return data
        return data

    existing_callbacks = data.get("callbacks", [])
    existing_names = {
        cb.get("name") for cb in existing_callbacks if isinstance(cb, dict)
    }

    discovered: list[dict[str, str]] = []
    for callback_file in user_callbacks_dir.iterdir():
        if not callback_file.is_file() or callback_file.suffix != ".py":
            continue
        if callback_file.stem.startswith("_"):
            continue

        callback_name = callback_file.stem
        if callback_name not in existing_names:
            discovered.append({"name": callback_name, "enabled": "false"})
            logger.info(f"Discovered user callback: {callback_name}")

    if discovered:
        data["callbacks"] = existing_callbacks + discovered
        data["_callbacks_migrated"] = True
        logger.info(f"Added {len(discovered)} user callbacks to settings")

    return data


def _migrate_user_tools(data: dict[str, Any]) -> dict[str, Any]:
    """Auto-discover user-level tools and add them to settings.

    Checks ~/.kader/custom/tools for tool files and adds any
    that are not already in the settings tools list.
    Creates the directory if it doesn't exist.

    Args:
        data: Existing settings data dict

    Returns:
        Updated data dict with discovered tools
    """
    user_tools_dir = Path.home() / ".kader" / "custom" / "tools"

    if not user_tools_dir.exists():
        try:
            user_tools_dir.mkdir(parents=True, exist_ok=True)
            logger.info(f"Created user tools directory: {user_tools_dir}")
        except Exception as e:
            logger.warning(f"Failed to create user tools directory: {e}")
            return data
        return data

    existing_tools = data.get("tools", [])
    existing_names = {
        tool.get("name") for tool in existing_tools if isinstance(tool, dict)
    }

    discovered: list[dict[str, str]] = []
    for tool_entry in user_tools_dir.iterdir():
        name = None
        if (
            tool_entry.is_file()
            and tool_entry.suffix == ".py"
            and not tool_entry.stem.startswith("_")
        ):
            name = tool_entry.stem
        elif tool_entry.is_dir() and (tool_entry / "__init__.py").exists():
            name = tool_entry.name

        if name and name not in existing_names:
            discovered.append({"name": name, "enabled": "false", "agent": "both"})
            logger.info(f"Discovered user tool: {name}")

    if discovered:
        data["tools"] = existing_tools + discovered
        data["_tools_migrated"] = True
        logger.info(f"Added {len(discovered)} user tools to settings")

    return data


def _migrate_user_subagents(data: dict[str, Any]) -> dict[str, Any]:
    """Auto-discover user-level subagents and add them to settings.

    Checks ~/.kader/subagents for subagent YAML files and adds any
    that are not already in the settings subagents list.
    Creates the directory if it doesn't exist.

    Args:
        data: Existing settings data dict

    Returns:
        Updated data dict with discovered subagents
    """
    user_subagents_dir = Path.home() / ".kader" / "subagents"

    if not user_subagents_dir.exists():
        try:
            user_subagents_dir.mkdir(parents=True, exist_ok=True)
            logger.info(f"Created user subagents directory: {user_subagents_dir}")
        except Exception as e:
            logger.warning(f"Failed to create user subagents directory: {e}")
            return data
        return data

    existing_subagents = data.get("subagents", [])
    existing_names = {
        sa.get("name") for sa in existing_subagents if isinstance(sa, dict)
    }

    discovered: list[dict[str, str]] = []
    for entry in sorted(user_subagents_dir.iterdir()):
        name = None
        if entry.is_file() and entry.suffix == ".yaml":
            name = entry.stem
        elif entry.is_dir() and (entry / "template.yaml").exists():
            name = entry.name

        if name and name not in existing_names:
            discovered.append({"name": name, "enabled": "true"})
            logger.info(f"Discovered user subagent: {name}")

    if discovered:
        data["subagents"] = existing_subagents + discovered
        data["_subagents_migrated"] = True
        logger.info(f"Added {len(discovered)} user subagents to settings")

    return data
