"""Optional Langfuse tracing for agent runs.

Tracing turns on only when LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY are set
(LANGFUSE_BASE_URL picks the region/self-hosted server), so tests, CI and
anyone cloning the repo run without a Langfuse account. Each agent run becomes
one trace with a span per graph node and per LLM call (prompts, tokens, cost,
latency).
"""

import os


def tracing_enabled() -> bool:
    return bool(os.environ.get("LANGFUSE_PUBLIC_KEY") and os.environ.get("LANGFUSE_SECRET_KEY"))


def callbacks() -> list:
    """LangChain callbacks to pass in a graph's run config; empty when tracing is off."""
    if not tracing_enabled():
        return []
    from langfuse.langchain import CallbackHandler

    return [CallbackHandler()]


def flush() -> None:
    """Send buffered spans now. Short-lived scripts must call this before exiting."""
    if tracing_enabled():
        from langfuse import get_client

        get_client().flush()
