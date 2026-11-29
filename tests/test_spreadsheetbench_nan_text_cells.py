"""Text cells that read as "nan" compare equal when their text is equal.

``_transform_value`` converted any string that ``float()`` accepts. "nan"
parses to a float that is not equal to itself, so two identical "nan" text
cells were scored as different. Non-finite text now stays as text, and finite
numbers are converted as before.
"""

from __future__ import annotations

import pytest

openpyxl = pytest.importorskip("openpyxl")

from skillopt.envs.spreadsheetbench.evaluator import compare_workbooks  # noqa: E402


def _workbook(path, value):
    wb = openpyxl.Workbook()
    wb.active["A1"] = value
    wb.save(path)
    return str(path)


def _compare(tmp_path, gold_value, pred_value):
    gold = _workbook(tmp_path / "gt.xlsx", gold_value)
    pred = _workbook(tmp_path / "pred.xlsx", pred_value)
    return compare_workbooks(gold, pred, "A1")


@pytest.mark.parametrize("text", ["nan", "NaN", "NAN"])
def test_identical_nan_text_cells_match(tmp_path, text):
    assert _compare(tmp_path, text, text) == (True, "")


def test_different_text_cells_still_do_not_match(tmp_path):
    ok, msg = _compare(tmp_path, "nan", "n/a")

    assert ok is False
    assert "A1" in msg


@pytest.mark.parametrize("text", ["inf", "Infinity"])
def test_identical_infinity_text_still_matches(tmp_path, text):
    assert _compare(tmp_path, text, text) == (True, "")


@pytest.mark.parametrize(("gold", "pred"), [(3, 3.0), (2.5, 2.5), ("3", 3), ("1.234", 1.23)])
def test_numbers_are_compared_as_before(tmp_path, gold, pred):
    assert _compare(tmp_path, gold, pred) == (True, "")


def test_numeric_mismatch_is_still_a_mismatch(tmp_path):
    ok, _ = _compare(tmp_path, 3, 4)

    assert ok is False
