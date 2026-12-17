"""
Kader Memory Module

Provides memory management for agents following the AWS Strands agents SDK hierarchy:
- State Management: AgentState for persistent state, RequestState for request-scoped context
- Session Management: FileSessionManager for filesystem-based persistence
- Conversation Management: SlidingWindowConversationManager for context windowing

Memory is stored locally in $HOME/.kader/memory as directories and JSON files.
"""

# Core types
# Conversation management
# Compression
from .compression import (
    CompressionConfig,
    CompressionStrategy,
    ToolOutputCompressor,
    compress_tool_output,
)
from .conversation import (
    ConversationManager,
    ConversationMessage,
    NullConversationManager,
    SlidingWindowConversationManager,
)
from .jsonl import (
    aload_conversation_messages,
    asave_conversation_messages,
    load_conversation_messages,
    save_conversation_messages,
)

# Session management
from .session import (
    AsyncFileSessionManager,
    FileSessionManager,
    Session,
    SessionManager,
)

# State management
from .state import (
    AgentState,
    RequestState,
)
from .summarization import (
    ConversationSummary,
    HierarchicalConversationManager,
)
from .types import (
    MemoryConfig,
    SessionType,
    decode_bytes_values,
    encode_bytes_values,
    get_default_memory_dir,
    get_timestamp,
    load_json,
    save_json,
)

__all__ = [
    # Types
    "SessionType",
    "MemoryConfig",
    "get_timestamp",
    "get_default_memory_dir",
    "save_json",
    "load_json",
    "encode_bytes_values",
    "decode_bytes_values",
    # Conversation file storage
    "save_conversation_messages",
    "load_conversation_messages",
    "asave_conversation_messages",
    "aload_conversation_messages",
    # State
    "AgentState",
    "RequestState",
    # Session
    "Session",
    "SessionManager",
    "FileSessionManager",
    "AsyncFileSessionManager",
    # Conversation
    "ConversationMessage",
    "ConversationManager",
    "SlidingWindowConversationManager",
    "NullConversationManager",
    # Summarization
    "ConversationSummary",
    "HierarchicalConversationManager",
    # Compression
    "CompressionConfig",
    "CompressionStrategy",
    "ToolOutputCompressor",
    "compress_tool_output",
]
