"""A comma inside a quoted sheet name is part of the name, not a separator.

``compare_workbooks`` split ``answer_position`` on every comma. For a sheet
named ``Sales, 2024`` the reference ``'Sales, 2024'!A1`` became the two parts
``'Sales`` and ``2024'!A1``, and the first one raised an uncaught ValueError
from openpyxl during scoring.
"""

from __future__ import annotations

import pytest

openpyxl = pytest.importorskip("openpyxl")

from skillopt.envs.spreadsheetbench.evaluator import compare_workbooks  # noqa: E402


def _workbook(path, sheet_title, cells):
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = sheet_title
    for ref, value in cells.items():
        ws[ref] = value
    wb.save(path)
    return str(path)


@pytest.fixture
def make_pair(tmp_path):
    def make(gold_value, pred_value, sheet_title="Sales, 2024"):
        gold = _workbook(tmp_path / "gt.xlsx", sheet_title, {"A1": gold_value, "B2": 7})
        pred = _workbook(tmp_path / "pred.xlsx", sheet_title, {"A1": pred_value, "B2": 7})
        return gold, pred

    return make


def test_quoted_sheet_name_with_comma_matching_value_passes(make_pair):
    gold, pred = make_pair(5, 5)

    assert compare_workbooks(gold, pred, "'Sales, 2024'!A1") == (True, "")


def test_double_quoted_sheet_name_with_comma_matching_value_passes(make_pair):
    gold, pred = make_pair(5, 5)

    assert compare_workbooks(gold, pred, '"Sales, 2024"!A1') == (True, "")


def test_quoted_sheet_name_with_comma_reports_a_mismatch(make_pair):
    gold, pred = make_pair(5, 6)

    ok, msg = compare_workbooks(gold, pred, "'Sales, 2024'!A1")

    assert ok is False
    assert "A1" in msg


def test_quoted_sheet_name_with_comma_in_a_list_of_positions(make_pair):
    gold, pred = make_pair(5, 5)

    assert compare_workbooks(gold, pred, "'Sales, 2024'!A1, 'Sales, 2024'!B2") == (True, "")


def test_unquoted_positions_are_compared_as_before(tmp_path):
    gold = _workbook(tmp_path / "gt.xlsx", "Sheet1", {"A1": 1, "B1": 2})
    pred = _workbook(tmp_path / "pred.xlsx", "Sheet1", {"A1": 1, "B1": 3})

    ok, msg = compare_workbooks(gold, pred, "A1,B1")

    assert ok is False
    assert "B1" in msg
