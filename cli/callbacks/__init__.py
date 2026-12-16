"""CLI callbacks integration (compatibility shim).

The implementation moved to :mod:`kader.harness.callbacks`.
"""

from kader.harness.callbacks import (
    SubagentTrackerCallback,
    load_callbacks_from_settings,
)

from .reasoning_logger import ReasoningLoggerCallback

__all__ = [
    "load_callbacks_from_settings",
    "SubagentTrackerCallback",
    "ReasoningLoggerCallback",
]
