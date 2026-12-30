"""Tool loader for Kader harnesses.

Provides functionality to discover and load custom tools from directories,
similar to how callbacks and skills are loaded.
"""

from __future__ import annotations

import importlib
import importlib.util
import inspect
import sys
from pathlib import Path
from typing import Callable, Iterator

from loguru import logger

from kader.tools.base import BaseTool

from .venv import (
    ToolVenv,
    ToolVenvError,
    clean_text,
    declared_packages,
    require_uv,
    requirements_file,
)


def describe_tool_error(name: str, error: Exception, tool_file: Path) -> str:
    """
    Explain to the user why a custom tool was skipped and how to fix it.

    Args:
        name: Name of the tool that could not be loaded
        error: What went wrong while importing or creating it
        tool_file: The tool's Python file

    Returns:
        A plain-text message (no markup)
    """
    skipped = f"Custom tool '{name}' was skipped"
    if isinstance(error, ModuleNotFoundError) and error.name:
        module = error.name.split(".")[0]
        # A missing submodule of an installed package is not a missing package.
        if module == error.name and module != name:
            requirements = requirements_file(tool_file)
            move = ""
            if tool_file.name != "__init__.py":
                new_file = requirements.with_name("__init__.py")
                move = f'Move the tool to "{new_file}". '
            return (
                f"{skipped}: it needs the Python package '{module}', which is "
                f'not installed. {move}Add it to "{requirements}" and '
                "restart Kader (the package name can differ from the import name)"
            )
    return f"{skipped}: {type(error).__name__}: {error}"


class ToolLoader:
    """Loads tools from tools directories."""

    def __init__(
        self,
        tools_dirs: list[Path] | None = None,
        priority_dir: Path | None = None,
        on_warning: Callable[[str], None] | None = None,
        venv: ToolVenv | None = None,
        approve_install: Callable[[str, list[str]], bool] | None = None,
    ) -> None:
        """
        Initialize the tool loader.

        Args:
            tools_dirs: List of directories to load tools from.
                        If None, defaults to ~/.kader/custom/tools
                        and ./.kader/custom/tools
            priority_dir: Optional directory to check first (higher priority).
                         If provided, this directory is checked before others.
            on_warning: Called with a message for the user when a tool cannot
                        be loaded.
            venv: Environment for the packages of the tools that declare any.
            approve_install: Called with a tool's name and its requirements
                             before they are installed. Without it, nothing
                             is ever installed.
        """
        self._priority_dir = priority_dir
        self._on_warning = on_warning
        self._venv = venv
        self._approve_install = approve_install
        self._tool_files: dict[type[BaseTool], Path] = {}

        if tools_dirs is None:
            home_tools = Path.home() / ".kader" / "custom" / "tools"
            cwd_tools = Path.cwd() / ".kader" / "custom" / "tools"
            tools_dirs = [home_tools, cwd_tools]

        if priority_dir is not None:
            tools_dirs = [priority_dir] + tools_dirs

        self.tools_dirs = tools_dirs

    def _find_tool_file(self, name: str) -> tuple[Path, Path] | None:
        """
        Find the tool file in the tools directories.

        Args:
            name: Name of the tool to find

        Returns:
            Tuple of (tools_dir, tool_file) if found, None otherwise
        """
        for tools_dir in self.tools_dirs:
            if not tools_dir.exists():
                continue

            tool_file = tools_dir / f"{name}.py"
            if tool_file.exists():
                return (tools_dir, tool_file)

            tool_dir = tools_dir / name
            init_file = tool_dir / "__init__.py"
            if tool_dir.exists() and init_file.exists():
                return (tools_dir, init_file)

        return None

    def find_tool_file(self, name: str) -> Path | None:
        """
        Find a tool's Python file without running it.

        Args:
            name: Tool name as in settings.json ("my_tool" or "my_tool.MyTool")

        Returns:
            The file, or None if there is none
        """
        found = self._find_tool_file(name.rsplit(".", 1)[0])
        return found[1] if found else None

    def _warn(self, message: str) -> None:
        """Show a message to the user, if anyone is listening."""
        if self._on_warning is not None:
            self._on_warning(clean_text(message))

    def report_failure(
        self, name: str, error: Exception, tool_class: type[BaseTool]
    ) -> None:
        """
        Tell the user that a loaded tool could not be created.

        Args:
            name: Name of the tool
            error: What went wrong
            tool_class: The class, as returned by this loader
        """
        tool_file = self._tool_files[tool_class]
        self._warn(describe_tool_error(name, error, tool_file))

    def _prepare_packages(self, name: str, tool_file: Path) -> bool:
        """
        Make a tool's declared packages importable, installing them if allowed.

        Args:
            name: Name of the tool
            tool_file: The tool's Python file

        Returns:
            False if the tool must be skipped (the user has been told why)
        """
        if self._venv is None:
            return True
        try:
            packages = declared_packages(tool_file)
            if not packages:
                return True
            requirements = requirements_file(tool_file)
            if not self._venv.is_installed(requirements):
                require_uv()  # before asking: a yes would be useless without it
                if self._approve_install is None or not self._approve_install(
                    clean_text(name), packages
                ):
                    logger.warning(f"Packages of {tool_file} are not installed")
                    self._warn(
                        f"Custom tool '{name}' was skipped: its packages are not "
                        f"installed ({', '.join(packages)}). "
                        "Restart Kader in a terminal to be asked, or set "
                        '"auto_install_tool_deps": true in ~/.kader/settings.json, '
                        "or install them yourself and restart:\n"
                        f"{self._venv.install_commands(requirements)}"
                    )
                    return False
                self._venv.install(requirements)
            self._venv.activate()
            return True
        except (ToolVenvError, OSError) as e:
            logger.warning(f"Packages of {tool_file} are not available: {e}")
            self._warn(f"Custom tool '{name}' was skipped: {e}")
            return False

    def _get_tool_class(
        self, module_name: str, module_path: Path
    ) -> type[BaseTool] | None:
        """
        Find and return tool classes from a module.

        Args:
            module_name: Name of the module to search
            module_path: Path to the module file

        Returns:
            The first BaseTool subclass found, or None
        """
        if not self._prepare_packages(module_name, module_path):
            return None
        try:
            spec = importlib.util.spec_from_file_location(module_name, module_path)
            if spec is None or spec.loader is None:
                return None

            module = importlib.util.module_from_spec(spec)
            sys.modules[module_name] = module

            spec.loader.exec_module(module)

            for _, obj in inspect.getmembers(module, inspect.isclass):
                if (
                    issubclass(obj, BaseTool)
                    and obj is not BaseTool
                    and not obj.__name__.startswith("_")
                ):
                    self._tool_files[obj] = module_path
                    return obj

            return None
        except Exception as e:
            logger.warning(f"Failed to load tool class from {module_path}: {e}")
            self._warn(describe_tool_error(module_name, e, module_path))
            return None

    def load_tool(self, name: str) -> type[BaseTool] | None:
        """
        Load a tool by name.

        Args:
            name: Name of the tool to load (can include class name,
                  e.g., "my_tool.MyTool" or just "MyTool" or "my_tool")

        Returns:
            Tool class if found, None otherwise
        """
        if "." in name:
            parts = name.rsplit(".", 1)
            module_name = parts[0]
            class_name = parts[1]

            result = self._find_tool_file(module_name)
            if result is None:
                return None

            _, tool_file = result

            tool_class = self._get_tool_class(module_name, tool_file)
            if tool_class is None:
                return None

            if tool_class.__name__ != class_name:
                logger.warning(
                    f"Tool class name mismatch: expected {class_name}, "
                    f"found {tool_class.__name__}"
                )
                return None

            return tool_class

        result = self._find_tool_file(name)
        if result is None:
            return None

        _, tool_file = result

        module_name = name
        return self._get_tool_class(module_name, tool_file)

    def iter_tool_files(self) -> Iterator[tuple[str, Path]]:
        """
        Find the tools in all directories without running any of them.

        Yields:
            Tuples of (tool name, the tool's Python file)
        """
        for tools_dir in self.tools_dirs:
            if not tools_dir.exists():
                continue

            for tool_entry in sorted(tools_dir.iterdir()):
                if tool_entry.is_file():
                    if tool_entry.suffix == ".py" and tool_entry.stem[:1] != "_":
                        yield tool_entry.stem, tool_entry
                elif tool_entry.is_dir():
                    init_file = tool_entry / "__init__.py"
                    if init_file.exists():
                        yield tool_entry.name, init_file

    def list_tools(self) -> list[type[BaseTool]]:
        """
        List all available tools from all directories.

        Returns:
            List of all available tool classes
        """
        tools: list[type[BaseTool]] = []
        seen_names: set[str] = set()

        for name, tool_file in self.iter_tool_files():
            if name in seen_names:
                continue
            tool_class = self._get_tool_class(name, tool_file)
            if tool_class:
                tools.append(tool_class)
                seen_names.add(name)

        return tools


def load_tool_from_directory(tool_dir: Path) -> type[BaseTool] | None:
    """
    Load a tool from a specific directory.

    Args:
        tool_dir: Directory containing the tool (with __init__.py)

    Returns:
        Tool class if found, None otherwise
    """
    init_file = tool_dir / "__init__.py"
    if not init_file.exists():
        return None

    module_name = tool_dir.name
    loader = ToolLoader(tools_dirs=[tool_dir.parent])
    return loader._get_tool_class(module_name, init_file)


__all__ = ["ToolLoader", "load_tool_from_directory"]
