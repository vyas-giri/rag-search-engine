"""Tracing is opt-in: no keys means no callbacks and no network."""

from src.agents.graph import RECURSION_LIMIT, run_config
from src.observability import tracing


def test_tracing_off_without_keys():
    assert not tracing.tracing_enabled()
    assert tracing.callbacks() == []
    tracing.flush()  # no-op, must not raise


def test_tracing_on_with_keys(monkeypatch):
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-test")
    monkeypatch.setenv("LANGFUSE_TRACING_ENABLED", "false")  # build the handler, export nothing
    [handler] = tracing.callbacks()
    from langfuse.langchain import CallbackHandler

    assert isinstance(handler, CallbackHandler)


def test_run_config_carries_backstop_and_name():
    config = run_config("chat", {"tags": ["x"]})
    assert config["recursion_limit"] == RECURSION_LIMIT
    assert config["run_name"] == "chat" and config["callbacks"] == [] and config["tags"] == ["x"]
