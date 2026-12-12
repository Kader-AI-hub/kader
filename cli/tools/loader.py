"""Tool loader for Kader CLI (compatibility shim).

The implementation moved to :mod:`kader.harness.tools.loader`.
"""

from kader.harness.tools.loader import ToolLoader, load_tool_from_directory

__all__ = ["ToolLoader", "load_tool_from_directory"]
