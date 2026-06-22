"""Regression test for issue #49983 — OpenRouter free models that lack
tool/function calling return an HTTP 404 that must surface a clear,
actionable hint instead of an opaque failure.

Source-inspection style (matches test_nous_oauth_401_guidance.py): the
actionable hint is buried inside the long run_conversation retry loop, so we
assert against the function source that the 404 tool-unsupported detection
covers the free-tier wording variants and not just the single legacy
"support tool use" substring.

Root cause: the detection only matched "support tool use" in error_msg,
but free-tier / :free OpenRouter models return 404s worded differently
(e.g. "No allowed providers are available for the given model" or
"No endpoints found that support tool calling"), so the hint never fired
and the user saw a raw 404.
"""
from __future__ import annotations

import inspect

from agent import conversation_loop


def _source() -> str:
    return inspect.getsource(conversation_loop.run_conversation)


def test_detection_gated_on_404_status():
    """The tool-unsupported hint must be gated on an HTTP 404, not any error."""
    source = _source()
    assert "_tool_unsupported_404" in source
    assert "status_code == 404" in source


def test_detection_covers_free_tier_wording_variants():
    """Free-tier 404 wordings beyond the legacy substring must be matched."""
    source = _source()
    for needle in (
        "support tool use",
        "support tool calling",
        "support tools",
        "no allowed providers are available",
    ):
        assert needle in source, (
            f"run_conversation no longer matches the {needle!r} OpenRouter "
            "tool-unsupported 404 variant (regression of #49983)."
        )


def test_hint_still_gated_on_openrouter():
    """The hint must only fire for OpenRouter endpoints."""
    source = _source()
    assert "agent._is_openrouter_url()" in source
    assert "and _tool_unsupported_404" in source
