"""Non-integral learning_rate values must not be silently truncated.

decide_autonomous_learning_rate uses the returned integer as the update
budget. A fractional value such as 0.5 or 2.5 used to fall through to a
string regex and be truncated to 0 or 2, with the record showing a normal
decision (fallback=False, clamped=False). Those values now take the existing
fallback path.
"""
from __future__ import annotations

import pytest

from skillopt.optimizer import lr_autonomous
from skillopt.optimizer.lr_autonomous import decide_autonomous_learning_rate

FIVE_EDITS = {"edits": [{"op": "append", "content": f"e{i}"} for i in range(5)]}


def _run_with_response(monkeypatch: pytest.MonkeyPatch, response: str) -> dict:
    def fake_chat(*args: object, **kwargs: object) -> tuple[str, dict]:
        return response, {}

    monkeypatch.setattr(lr_autonomous, "chat_optimizer", fake_chat)
    return decide_autonomous_learning_rate(
        skill_content="skill",
        merged_patch=FIVE_EDITS,
        update_mode="patch",
        rollout_hard=0.5,
        rollout_soft=0.5,
        rollout_n=4,
    )


@pytest.mark.parametrize("raw", ["0.5", "2.5", "1e-05", "4.75"])
def test_fractional_learning_rate_is_not_truncated(monkeypatch: pytest.MonkeyPatch, raw: str) -> None:
    res = _run_with_response(monkeypatch, '{"learning_rate": ' + raw + "}")
    assert res["fallback"] is True
    assert res["learning_rate"] == 0
    assert res["raw_learning_rate"] == 0


def test_integer_valued_float_still_used_as_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    res = _run_with_response(monkeypatch, '{"learning_rate": 3.0}')
    assert res["fallback"] is False
    assert res["clamped"] is False
    assert res["learning_rate"] == 3
    assert res["raw_learning_rate"] == 3


def test_plain_int_still_used_as_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    res = _run_with_response(monkeypatch, '{"learning_rate": 2}')
    assert res["fallback"] is False
    assert res["learning_rate"] == 2


def test_boolean_learning_rate_still_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    res = _run_with_response(monkeypatch, '{"learning_rate": true}')
    assert res["fallback"] is True
    assert res["learning_rate"] == 0


def test_negative_integer_still_floors_at_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    res = _run_with_response(monkeypatch, '{"learning_rate": -2}')
    assert res["fallback"] is False
    assert res["raw_learning_rate"] == 0
    assert res["learning_rate"] == 0
