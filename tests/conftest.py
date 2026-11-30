import pytest


@pytest.fixture(autouse=True)
def no_external_tracing(monkeypatch):
    """Never send traces from tests, even if a developer's shell has Langfuse keys."""
    for var in ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY"):
        monkeypatch.delenv(var, raising=False)
