"""Sessions metadata management for Kader CLI (compatibility shim).

The implementation moved to :mod:`kader.harness.sessions`.
"""

from kader.harness.sessions import (
    DEFAULT_VALID_AGENT_IDS,
    SessionsMetadataManager,
    aupdate_sessions_metadata,
)

__all__ = [
    "DEFAULT_VALID_AGENT_IDS",
    "SessionsMetadataManager",
    "aupdate_sessions_metadata",
]
