"""Token totals for run_claude_code_chat must include every billed attempt.

``run_claude_code_chat`` can make several model calls for one logical chat:
empty-response retries (``empty_response_retries``) and, in auto mode, a CLI
call after an empty SDK reply. Each billed call's usage must be summed into the
returned usage instead of only the last call's usage being kept.
"""

from __future__ import annotations

from typing import Any

import pytest

from skillopt.model import codex_harness


def _config(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {"use_sdk": "auto", "empty_response_retries": 0}
    base.update(overrides)
    return base


def _usage(prompt: int, completion: int) -> dict[str, int]:
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
    }


def test_empty_retry_usage_is_summed_across_attempts(monkeypatch: pytest.MonkeyPatch) -> None:
    replies = [("", _usage(3, 4)), ("answer", _usage(5, 6))]
    monkeypatch.setattr(
        codex_harness,
        "get_claude_code_exec_config",
        lambda: _config(use_sdk="sdk", empty_response_retries=1),
    )
    monkeypatch.setattr(
        codex_harness,
        "_run_claude_code_sdk_chat_exec",
        lambda **_kwargs: replies.pop(0),
    )

    text, usage = codex_harness.run_claude_code_chat(
        system="sys", prompt="hi", model="m", timeout=10
    )

    assert text == "answer"
    assert usage == {"prompt_tokens": 8, "completion_tokens": 10, "total_tokens": 18}


def test_empty_sdk_reply_usage_is_kept_when_cli_answers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(codex_harness, "get_claude_code_exec_config", lambda: _config())
    monkeypatch.setattr(
        codex_harness,
        "_run_claude_code_sdk_chat_exec",
        lambda **_kwargs: ("", _usage(7, 2)),
    )
    monkeypatch.setattr(
        codex_harness,
        "_run_claude_code_cli_chat_exec",
        lambda **_kwargs: ("from cli", _usage(11, 13)),
    )

    text, usage = codex_harness.run_claude_code_chat(
        system="sys", prompt="hi", model="m", timeout=10
    )

    assert text == "from cli"
    assert usage == {"prompt_tokens": 18, "completion_tokens": 15, "total_tokens": 33}


def test_single_successful_attempt_usage_is_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    # Guard: with one attempt the returned usage is exactly that attempt's usage.
    monkeypatch.setattr(codex_harness, "get_claude_code_exec_config", lambda: _config(empty_response_retries=1))
    monkeypatch.setattr(
        codex_harness,
        "_run_claude_code_sdk_chat_exec",
        lambda **_kwargs: ("ok", _usage(5, 6)),
    )

    text, usage = codex_harness.run_claude_code_chat(
        system="sys", prompt="hi", model="m", timeout=10
    )

    assert text == "ok"
    assert usage == {"prompt_tokens": 5, "completion_tokens": 6, "total_tokens": 11}
