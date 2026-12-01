"""Fixtures shared by every test directory."""
import pytest
import torch


@pytest.fixture(autouse=True)
def _restore_grad_mode():
    """Put torch's global gradient switch back after each test.

    ``analysis.coding_comparison.populations.make_population`` calls
    ``torch.set_grad_enabled(False)`` for the whole process. Its tests run
    early in the session, and without this fixture every later test that
    calls ``backward()`` fails with "does not require grad".
    """
    was_enabled = torch.is_grad_enabled()
    yield
    torch.set_grad_enabled(was_enabled)
