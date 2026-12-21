"""Structured chat results from the Claude CLI print path."""
from __future__ import annotations

import json
from types import SimpleNamespace

from skillopt.model import claude_backend

TOOL_CALL = {"name": "lookup_weather", "arguments": "{\"city\": \"Paris\"}"}


def _fake_cli_run(result_value):
    """Return a fake subprocess.run that emits one CLI result event."""

    def fake_run(*args, **kwargs):
        event = {
            "type": "result",
            "result": result_value,
            "usage": {"input_tokens": 1, "output_tokens": 1},
        }
        return SimpleNamespace(
            returncode=0,
            stdout=json.dumps(event) + "\n",
            stderr="",
        )

    return fake_run


def _chat_structured(monkeypatch, result_value):
    monkeypatch.setattr(claude_backend.subprocess, "run", _fake_cli_run(result_value))
    monkeypatch.setattr(claude_backend.time, "sleep", lambda _seconds: None)
    messages = [
        {"role": "system", "content": "You are a helpful test fixture."},
        {"role": "user", "content": "Check the weather in Paris."},
    ]
    message, _usage = claude_backend.chat_target_messages(
        messages,
        retries=1,
        return_message=True,
    )
    return message


def test_structured_result_json_string_populates_tool_calls(monkeypatch) -> None:
    result_text = json.dumps({"content": "Calling a tool.", "tool_calls": [TOOL_CALL]})

    message = _chat_structured(monkeypatch, result_text)

    assert message.content == "Calling a tool."
    assert len(message.tool_calls) == 1
    call = message.tool_calls[0]
    assert call.function.name == "lookup_weather"
    assert call.function.arguments == "{\"city\": \"Paris\"}"


def test_structured_result_dict_still_populates_tool_calls(monkeypatch) -> None:
    result_value = {"content": "Calling a tool.", "tool_calls": [TOOL_CALL]}

    message = _chat_structured(monkeypatch, result_value)

    assert message.content == "Calling a tool."
    assert [call.function.name for call in message.tool_calls] == ["lookup_weather"]


def test_structured_result_plain_text_is_kept_as_content(monkeypatch) -> None:
    message = _chat_structured(monkeypatch, "Plain answer without JSON.")

    assert message.content == "Plain answer without JSON."
    assert message.tool_calls == []


def test_structured_result_non_object_json_is_kept_as_text(monkeypatch) -> None:
    message = _chat_structured(monkeypatch, "[1, 2, 3]")

    assert message.content == "[1, 2, 3]"
    assert message.tool_calls == []
