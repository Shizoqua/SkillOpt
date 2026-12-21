"""run_gbrain summary records the models that produced the run.

Uses synthetic seeds and the mock backend (no model calls). The per-seed run is
replaced with a stub so only the summary written by main() is under test.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from skillopt_sleep.backend import DualBackend
from skillopt_sleep.experiments import run_gbrain


class _FakeBackend:
    """Minimal backend: a name, optional model, and a token counter."""

    def __init__(self, name: str, model: str = "") -> None:
        self.name = name
        if model:
            self.model = model

    def tokens_used(self) -> int:
        return 0


def _stub_run(monkeypatch) -> None:
    monkeypatch.setattr(run_gbrain, "find_data_root", lambda _p: "/synthetic/root")
    monkeypatch.setattr(run_gbrain, "load_seed",
                        lambda _root, seed: ("# skill", [SimpleNamespace(split="test")]))
    monkeypatch.setattr(run_gbrain, "run_seed",
                        lambda backend, seed, skill, tasks, **kw: {
                            "seed": seed, "held_out_before": 0.0, "held_out_after": 0.0,
                            "improved": False, "nights": 0})


def _run_main(monkeypatch, capsys, argv):
    _stub_run(monkeypatch)
    assert run_gbrain.main(argv + ["--seeds", "synthetic-seed", "--json"]) == 0
    return json.loads(capsys.readouterr().out)


def test_split_models_are_recorded_in_summary(monkeypatch, capsys):
    summary = _run_main(monkeypatch, capsys, [
        "--backend", "mock", "--optimizer-model", "synthetic-opt-7",
        "--target-model", "synthetic-tgt-3",
    ])
    assert summary["optimizer_model"] == "synthetic-opt-7"
    assert summary["target_model"] == "synthetic-tgt-3"
    assert summary["model"] == "(default)"  # legacy key kept unchanged


def test_role_model_overrides_shared_model(monkeypatch, capsys):
    summary = _run_main(monkeypatch, capsys, [
        "--backend", "mock", "--model", "synthetic-shared",
        "--target-model", "synthetic-tgt-3",
    ])
    assert summary["target_model"] == "synthetic-tgt-3"
    assert summary["optimizer_model"] == "synthetic-shared"
    assert summary["model"] == "synthetic-shared"


def test_single_backend_without_models_still_says_default(monkeypatch, capsys):
    """Guard: a plain run with no model names keeps the existing values."""
    summary = _run_main(monkeypatch, capsys, ["--backend", "mock"])
    assert summary["model"] == "(default)"


def test_single_backend_model_is_recorded(monkeypatch, capsys):
    """Guard: --model alone is reported for both roles, as before."""
    summary = _run_main(monkeypatch, capsys, ["--backend", "mock", "--model", "synthetic-m"])
    assert summary["model"] == "synthetic-m"


@pytest.mark.parametrize("backend, kwargs, expected", [
    # backend's own model is used when no explicit name is given
    (_FakeBackend("fake"), {"model": "", "optimizer_model": "", "target_model": ""},
     {"optimizer_model": "(default)", "target_model": "(default)"}),
    (_FakeBackend("fake", model="backend-m"),
     {"model": "", "optimizer_model": "", "target_model": ""},
     {"optimizer_model": "backend-m", "target_model": "backend-m"}),
    # dual backend: each side reports its own backend's model
    (DualBackend(target=_FakeBackend("t", "tgt-b"), optimizer=_FakeBackend("o", "opt-b")),
     {"model": "", "optimizer_model": "", "target_model": ""},
     {"optimizer_model": "opt-b", "target_model": "tgt-b"}),
    # explicit role names win over the backend's own model
    (DualBackend(target=_FakeBackend("t", "tgt-b"), optimizer=_FakeBackend("o", "opt-b")),
     {"model": "", "optimizer_model": "explicit-opt", "target_model": "explicit-tgt"},
     {"optimizer_model": "explicit-opt", "target_model": "explicit-tgt"}),
])
def test_summary_models_helper(backend, kwargs, expected):
    assert run_gbrain._summary_models(backend, **kwargs) == expected
