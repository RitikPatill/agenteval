"""Shared fixtures for AgentEval tests."""
import os

import pytest


@pytest.fixture(autouse=True)
def stub_mode(monkeypatch):
    """Force stub mode for all tests — no real API calls."""
    monkeypatch.setenv("AGENTEVAL_STUB", "1")
