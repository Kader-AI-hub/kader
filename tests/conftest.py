"""
Pytest configuration for the Kader test suite.
"""

import os
import sys

# Add the project root to the Python path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)


# If we need any fixtures, we can add them here
import shutil
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest
from loguru import logger

# Patch Path.home() at conftest import time, before any test module imports
# `kader`: importing `kader` runs initialize_kader_config() at module import
# time (kader/config.py), which creates ~/.kader. Mocking only inside the
# per-test fixture below is too late — collection imports happen first.
_session_home = Path(tempfile.mkdtemp(prefix="kader-session-home-"))
_session_home_patcher = patch("pathlib.Path.home", return_value=_session_home)
_session_home_patcher.start()


@pytest.hookimpl(tryfirst=True)
def pytest_sessionfinish(session, exitstatus):
    """Restore Path.home and clean up the session-level home directory."""
    _session_home_patcher.stop()
    try:
        logger.remove()
    except Exception:
        pass
    shutil.rmtree(_session_home, ignore_errors=True)


@pytest.fixture(autouse=True)
def mock_kader_home():
    """
    Global fixture to ensure no test ever touches the real ~/.kader directory.
    This creates a temporary directory and mocks Path.home() to return it,
    effectively isolating all tests to a temporary environment.
    """
    # Create a temporary directory to act as the fake home
    temp_home = tempfile.mkdtemp()
    temp_home_path = Path(temp_home)

    # Mock Path.home() to return our temporary directory
    # We use a patcher so we can start/stop it cleanly
    patcher = patch("pathlib.Path.home", return_value=temp_home_path)
    _ = patcher.start()

    yield temp_home_path

    # Cleanup
    patcher.stop()

    # Remove all logger handlers to release file locks on Windows
    try:
        logger.remove()
    except Exception:
        pass

    shutil.rmtree(temp_home)
