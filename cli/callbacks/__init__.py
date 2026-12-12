"""CLI callbacks integration (compatibility shim).

The implementation moved to :mod:`kader.harness.callbacks`.
"""

from kader.harness.callbacks import (
    SubagentTrackerCallback,
    load_callbacks_from_settings,
)

__all__ = ["load_callbacks_from_settings", "SubagentTrackerCallback"]
