"""
Kader configuration management module.

This module handles the creation and management of the .kader directory
in the user's home directory, including creating the required .env file
with OLLAMA_API_KEY and loading environment variables.

The .kader directory and the .env file it contains are kept owner-only
(``0o700`` / ``0o600``): the file holds provider API keys, so on a shared
machine other accounts must not be able to read it. Tightening is applied
to files created by older versions too, on every startup.
"""

import json
import os
import sys
from pathlib import Path

#: Owner-only mode for ``~/.kader/.env``: it holds provider API keys.
ENV_FILE_MODE = 0o600

#: Owner-only mode for ``~/.kader``: keeps everything inside it (sessions,
#: memory, logs) unreachable for other users of a shared machine.
KADER_DIR_MODE = 0o700


def _is_windows() -> bool:
    """Return True on platforms where POSIX permission bits are meaningless."""
    return sys.platform.startswith("win")


def tighten_permissions(path: Path, mode: int) -> bool:
    """Restrict ``path`` to ``mode``, only ever removing permission bits.

    The applied mode is the intersection of the current bits and ``mode``, so
    a user who made something stricter (``0o500``) keeps it that way, while
    legacy loose modes (``0o644``, ``0o755``, ...) are reduced to owner-only.

    Best-effort on purpose: a failure (file owned by another user, read-only
    filesystem, ...) must not abort configuration, since callers treat it as
    fatal and would lose ``KADER_DIR`` / ``ENV_FILE_PATH``. Such files stay at
    their current mode instead.

    Args:
        path: File or directory to tighten.
        mode: Target permission bits (e.g. ``0o600``).

    Returns:
        True if the path is now at most ``mode``, False if it could not be
        tightened.
    """
    if _is_windows():
        return True

    try:
        current = path.stat().st_mode & 0o777
    except OSError:
        return False

    target = current & mode
    if target != current:
        try:
            os.chmod(path, target)
        except OSError:
            return False

    return True


def load_env_file(env_file_path):
    """
    Load environment variables from a .env file.
    This function reads the .env file and sets the variables in os.environ.
    """
    if not env_file_path.exists():
        return False

    try:
        with open(env_file_path, "r", encoding="utf-8") as file:
            for line in file:
                line = line.strip()
                # Skip comments and empty lines
                if line and not line.startswith("#") and "=" in line:
                    key, value = line.split("=", 1)
                    key = key.strip()
                    value = value.strip()

                    # Remove surrounding quotes if present
                    if value.startswith('"') and value.endswith('"'):
                        value = value[1:-1]
                    elif value.startswith("'") and value.endswith("'"):
                        value = value[1:-1]

                    # Set the environment variable if it's not already set
                    if key not in os.environ:
                        os.environ[key] = value
        return True
    except Exception as e:
        print(f"Error loading .env file: {str(e)}")
        return False


def _write_env_file(env_file_path: Path, content: str) -> None:
    """Write ``content`` to the env file without ever exposing it.

    The file is opened with :data:`ENV_FILE_MODE` so a brand-new file is never
    created looser than owner-only, and an existing loose file is tightened
    *before* any bytes are written, so no key lands on disk readable by others.

    Args:
        env_file_path: Path to the .env file.
        content: Full file content to write.

    Raises:
        OSError: If the file cannot be opened or written.
    """
    fd = os.open(
        env_file_path,
        os.O_WRONLY | os.O_CREAT | os.O_TRUNC,
        ENV_FILE_MODE,
    )
    try:
        if not _is_windows():
            try:
                os.fchmod(fd, ENV_FILE_MODE)
            except OSError:
                # Un-tightenable file (owned by someone else, ...): still
                # write the content, callers decide what to do with the mode.
                pass
        handle = os.fdopen(fd, "w", encoding="utf-8")
    except BaseException:
        os.close(fd)
        raise
    with handle:
        handle.write(content)


def save_env_var(env_file_path: Path, key: str, value: str) -> bool:
    """
    Save or update an environment variable in the .env file.

    Reads the existing .env file, updates or appends the given key=value pair,
    and writes the result back. Also sets the variable in os.environ for the
    current session.

    The file is written owner-only (``0o600``): a new file starts that way and
    an existing loose one is tightened before the key is written, so the key is
    never stored with group/other access.

    Args:
        env_file_path: Path to the .env file.
        key: The environment variable name (e.g., "OPENAI_API_KEY").
        value: The value to set.

    Returns:
        True if successful, False otherwise.
    """
    try:
        lines: list[str] = []
        key_found = False

        if env_file_path.exists():
            with open(env_file_path, "r", encoding="utf-8") as f:
                for line in f:
                    stripped = line.strip()
                    if not stripped or stripped.startswith("#") or "=" not in stripped:
                        lines.append(line.rstrip("\n"))
                        continue

                    line_key, _ = stripped.split("=", 1)
                    if line_key.strip() == key:
                        lines.append(f"{key}='{value}'")
                        key_found = True
                    else:
                        lines.append(line.rstrip("\n"))

        if not key_found:
            lines.append(f"{key}='{value}'")

        _write_env_file(env_file_path, "\n".join(lines) + "\n")

        os.environ[key] = value
        return True
    except Exception as e:
        print(f"Error saving env var {key}: {e}")
        return False


def get_kader_directory():
    """Get the path to the .kader directory in the user's home directory."""
    return Path.home() / ".kader"


def ensure_kader_directory():
    """
    Ensure that the .kader directory exists in the user's home directory.
    Creates it if it doesn't exist.
    """
    kader_dir = get_kader_directory()

    # Create the directory if it doesn't exist (mode is masked by the umask,
    # so tighten_permissions below makes the result exact).
    kader_dir.mkdir(exist_ok=True, mode=KADER_DIR_MODE)

    # Restrict the directory to the owner on Unix-like systems. Tighten-only:
    # an already-restrictive mode set by the user is left alone, and a loose
    # one is fixed so other users cannot reach ~/.kader at all.
    tighten_permissions(kader_dir, KADER_DIR_MODE)

    return kader_dir


def ensure_env_file(kader_dir):
    """
    Ensure that the .env file exists in the .kader directory with the
    required API key configurations.

    The file is always owner-only (``0o600``): newly created ones from the
    start, and pre-existing ones tightened in place so installs created by
    older versions are fixed on their next startup. The content of an
    existing file is never rewritten.

    Args:
        kader_dir: The ``.kader`` directory.

    Returns:
        Path to the ``.env`` file.
    """
    env_file = kader_dir / ".env"

    # Create the .env file if it doesn't exist
    if not env_file.exists():
        default_env_content = """# Kader Configuration
# Ollama API Key (for local Ollama models)
OLLAMA_API_KEY=''

# Tavily API Key (switches the web_search / web_fetch tools to Tavily)
# Left empty the tools use Ollama instead.
# Get your API key from: https://app.tavily.com
TAVILY_API_KEY=''

# Google Gemini API Key (for Google Gemini models)
# Get your API key from: https://aistudio.google.com/apikey
GEMINI_API_KEY=''

# Anthropic API Key (for Claude models)
# Get your API key from: https://console.anthropic.com/settings/keys
ANTHROPIC_API_KEY=''
"""
        try:
            _write_env_file(env_file, default_env_content)
        except OSError:
            # Lost the creation race (or the file is un-writable): fall
            # through, the tighten below still applies to whatever exists.
            pass

    # Tighten an existing (possibly legacy 0o644) file; content untouched.
    tighten_permissions(env_file, ENV_FILE_MODE)

    return env_file


_DEFAULT_SETTINGS = {
    "main-agent": {"provider": "ollama", "model": "glm-5:cloud"},
    "sub-agent": {"provider": "ollama", "model": "glm-5:cloud"},
    "callbacks": [],
    "tools": [],
    "subagents": [],
    "use_persistence": False,
    "interrupt_before_tool": True,
}


def _ensure_settings_file(settings_path):
    """Create settings.json with defaults if it does not exist.

    Args:
        settings_path: Path to the settings.json file.
    """
    if not settings_path.exists():
        settings_path.write_text(
            json.dumps(_DEFAULT_SETTINGS, indent=2) + "\n",
            encoding="utf-8",
        )


def initialize_kader_config():
    """
    Initialize the .kader directory in the user's home directory with required configuration files.
    This function creates the directory, sets up the .env file with OLLAMA_API_KEY,
    and loads all environment variables from the .env file.
    """
    try:
        # Ensure the .kader directory exists
        kader_dir = ensure_kader_directory()

        # Ensure the .env file exists with the required configuration
        ensure_env_file(kader_dir)

        # Ensure settings.json exists with default configuration
        _ensure_settings_file(kader_dir / "settings.json")

        # Load environment variables from the .env file
        env_file_path = kader_dir / ".env"
        load_env_file(env_file_path)

        # Optionally add the .kader directory to the Python path so it can be accessed
        kader_dir_str = str(kader_dir)
        if kader_dir_str not in sys.path:
            sys.path.insert(0, kader_dir_str)

        return kader_dir, True

    except PermissionError as e:
        print(
            f"Permission denied: Unable to create .kader directory in {Path.home()}. {str(e)}"
        )
        return None, False
    except Exception as e:
        print(f"Error initializing Kader config: {str(e)}")
        return None, False


# Initialize the configuration when the module is imported
kader_dir, success = initialize_kader_config()

if success:
    # Define constants for other modules to use
    KADER_DIR = kader_dir
    ENV_FILE_PATH = kader_dir / ".env"

__version__ = "0.1.0"
__author__ = "Kader Project"
__all__ = [
    "KADER_DIR",
    "ENV_FILE_PATH",
    "ENV_FILE_MODE",
    "KADER_DIR_MODE",
    "initialize_kader_config",
    "get_kader_directory",
    "ensure_kader_directory",
    "ensure_env_file",
    "load_env_file",
    "tighten_permissions",
]
