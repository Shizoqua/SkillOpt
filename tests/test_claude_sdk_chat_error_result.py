"""SDK chat exec must not return an error result as a successful reply.

Fake SDK messages stand in for the real client; no model is called.
"""

from __future__ import annotations

import sys
import types
from typing import Any

import pytest

from skillopt.model import codex_harness


def _install_fake_sdk(monkeypatch, messages: list[Any]) -> None:
    sdk = types.ModuleType("claude_agent_sdk")

    class _Options:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    class _Client:
        def __init__(self, options):
            self._options = options

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def query(self, prompt):
            return None

        def receive_response(self):
            async def gen():
                for msg in messages:
                    yield msg

            return gen()

    sdk.ClaudeAgentOptions = _Options
    sdk.ClaudeSDKClient = _Client
    monkeypatch.setitem(sys.modules, "claude_agent_sdk", sdk)


def _assistant(text: str) -> types.SimpleNamespace:
    return types.SimpleNamespace(
        content=[types.SimpleNamespace(text=text)],
        result=None,
    )


def _result(
    *,
    result: str,
    is_error: bool,
    usage: dict[str, int] | None = None,
) -> types.SimpleNamespace:
    return types.SimpleNamespace(
        result=result,
        is_error=is_error,
        content=None,
        usage=usage or {},
    )


def test_sdk_chat_raises_when_final_result_is_error(monkeypatch) -> None:
    _install_fake_sdk(
        monkeypatch,
        [
            _assistant("partial"),
            _result(
                result="API Error: 529 overloaded_error",
                is_error=True,
                usage={"input_tokens": 10, "output_tokens": 2},
            ),
        ],
    )

    with pytest.raises(RuntimeError, match="API Error: 529"):
        codex_harness._run_claude_code_sdk_chat_exec(
            system="sys",
            prompt="hi",
            model="claude-sonnet-4-6",
            timeout=10,
            schema=None,
        )


def test_run_chat_sdk_mode_does_not_return_error_text(monkeypatch) -> None:
    _install_fake_sdk(
        monkeypatch,
        [_result(result="API Error: 529 overloaded_error", is_error=True)],
    )
    monkeypatch.setattr(
        codex_harness,
        "get_claude_code_exec_config",
        lambda: {"use_sdk": "sdk", "empty_response_retries": 0},
    )

    with pytest.raises(RuntimeError):
        codex_harness.run_claude_code_chat(
            system="sys",
            prompt="hi",
            model="claude-sonnet-4-6",
            timeout=10,
        )


def test_sdk_chat_success_result_returns_text_and_usage(monkeypatch) -> None:
    # Guard: a successful result keeps the existing text and usage behavior.
    _install_fake_sdk(
        monkeypatch,
        [
            _assistant("ignored"),
            _result(
                result="final answer",
                is_error=False,
                usage={"input_tokens": 7, "output_tokens": 3},
            ),
        ],
    )

    text, usage = codex_harness._run_claude_code_sdk_chat_exec(
        system="sys",
        prompt="hi",
        model="claude-sonnet-4-6",
        timeout=10,
        schema=None,
    )

    assert text == "final answer"
    assert usage == {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10}


def test_run_chat_sdk_mode_success_returns_text(monkeypatch) -> None:
    # Guard: the public chat entry point still returns successful replies.
    _install_fake_sdk(
        monkeypatch,
        [_result(result="ok reply", is_error=False, usage={"input_tokens": 1, "output_tokens": 1})],
    )
    monkeypatch.setattr(
        codex_harness,
        "get_claude_code_exec_config",
        lambda: {"use_sdk": "sdk", "empty_response_retries": 0},
    )

    text, usage = codex_harness.run_claude_code_chat(
        system="sys",
        prompt="hi",
        model="claude-sonnet-4-6",
        timeout=10,
    )

    assert text == "ok reply"
    assert usage["total_tokens"] == 2
