"""
conftest.py: global test configuration (ENSy).
"""

import ensy  # noqa: F401  first, so the kernel settings apply before NumPy is imported
import pytest


# ──────────────────────────────────────────────────────────────
# Fixtures
# ──────────────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def base_url() -> str:
    """Base URL for the Vite dev server (frontend)."""
    return "http://localhost:5173"


@pytest.fixture(scope="session")
def backend_url() -> str:
    """Base URL for the FastAPI backend."""
    return "http://127.0.0.1:3000"


@pytest.fixture(scope="session")
def browser_context_args(browser_context_args: dict) -> dict:
    """
    Global browser context settings: fixed at 1920x1080 Full HD.
    """
    return {
        **browser_context_args,
        "viewport": {"width": 1920, "height": 1080},
        "locale": "en-US",
    }


# ──────────────────────────────────────────────────────────────
# Tests that need the Hugging Face Hub
# ──────────────────────────────────────────────────────────────

def _hub_reachable() -> bool:
    try:
        import requests

        return requests.head("https://huggingface.co", timeout=5).status_code < 500
    except Exception:
        return False


def pytest_configure(config):
    config.addinivalue_line("markers", "requires_hub: needs huggingface.co (skipped when it cannot be reached)")


def pytest_collection_modifyitems(config, items):
    marked = [it for it in items if it.get_closest_marker("requires_hub")]
    if marked and not _hub_reachable():
        skip = pytest.mark.skip(reason="huggingface.co cannot be reached (tokenizers and weights are needed)")
        for it in marked:
            it.add_marker(skip)
