#!/usr/bin/env python3
"""fetch_fills_fubon.py 純函式單元測試（不連線、不登入）。"""

from __future__ import annotations

import re
import tempfile
import unittest
from datetime import date, datetime
from pathlib import Path

import fetch_fills_fubon as ff


class FakeEnum:
    """模擬 SDK 列舉：str() 會是 'BSAction.Buy' 這種格式。"""

    def __init__(self, prefix: str, name: str) -> None:
        self.prefix = prefix
        self.name = name

    def __str__(self) -> str:
        return f"{self.prefix}.{self.name}"


class FakeFill:
    def __init__(self, **kw) -> None:
        base = dict(
            date="2026/12/10", branch_no="6460", account="1234567", seq_no=None,
            order_no="x0001", stock_no="2409", buy_sell=FakeEnum("BSAction", "Buy"),
            filled_no="00000001", filled_avg_price=30.15, filled_qty=2000, filled_price=30.15,
            order_type=FakeEnum("OrderType", "DayTrade"), filled_time="09:35:12.345", user_def=None,
        )
        base.update(kw)
        self.__dict__.update(base)


class FakeAccount:
    def __init__(self, account: str, account_type: str = "stock") -> None:
        self.account = account
        self.account_type = account_type
        self.branch_no = "6460"


class TestDateWindows(unittest.TestCase):
    def test_forward_windows_cover_range_in_30_day_chunks(self):
        ws = ff.windows_forward(date(2026, 1, 1), date(2026, 2, 15), span_days=30)
        self.assertEqual(ws, [("20260101", "20260130"), ("20260131", "20260215")])

    def test_forward_single_day(self):
        self.assertEqual(ff.windows_forward(date(2026, 12, 14), date(2026, 12, 14)), [("20261214", "20261214")])

    def test_backward_windows_start_from_end_and_never_overlap(self):
        gen = ff.windows_backward(date(2026, 12, 14), span_days=30)
        self.assertEqual(next(gen), ("20261115", "20261214"))
        self.assertEqual(next(gen), ("20261016", "20261114"))


class TestEnumName(unittest.TestCase):
    def test_strips_enum_prefix(self):
        self.assertEqual(ff.enum_name(FakeEnum("BSAction", "Sell")), "Sell")

    def test_plain_string_and_none(self):
        self.assertEqual(ff.enum_name("DayTrade"), "DayTrade")
        self.assertEqual(ff.enum_name(None), "")


class TestFillToRow(unittest.TestCase):
    def test_converts_fields_and_normalizes_date(self):
        row = ff.fill_to_row(FakeFill())
        self.assertEqual(row["date"], "2026-12-10")
        self.assertEqual(row["filled_time"], "09:35:12.345")
        self.assertEqual(row["stock_no"], "2409")
        self.assertEqual(row["buy_sell"], "Buy")
        self.assertEqual(row["order_type"], "DayTrade")
        self.assertEqual(row["filled_price"], 30.15)
        self.assertEqual(row["filled_qty"], 2000)
        self.assertEqual(row["order_no"], "x0001")
        self.assertEqual(row["filled_no"], "00000001")

    def test_drops_account_identifiers(self):
        row = ff.fill_to_row(FakeFill())
        self.assertNotIn("account", row)
        self.assertNotIn("branch_no", row)


class TestMergeRows(unittest.TestCase):
    def test_dedup_by_date_order_fill_symbol(self):
        a = ff.fill_to_row(FakeFill())
        b = ff.fill_to_row(FakeFill(filled_no="00000002", filled_time="09:36:00.000"))
        merged = ff.merge_rows([a], [a, b])
        self.assertEqual(len(merged), 2)

    def test_sorted_by_date_then_time(self):
        late = ff.fill_to_row(FakeFill(filled_no="2", filled_time="10:00:00.000"))
        early = ff.fill_to_row(FakeFill(filled_no="1", filled_time="09:01:00.000"))
        other_day = ff.fill_to_row(FakeFill(filled_no="3", date="2026/12/09", filled_time="13:00:00.000"))
        merged = ff.merge_rows([], [late, early, other_day])
        self.assertEqual([r["filled_no"] for r in merged], ["3", "1", "2"])

    def test_csv_roundtrip_then_merge_does_not_duplicate(self):
        a = ff.fill_to_row(FakeFill())
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "fills.csv"
            ff.write_rows(p, [a])
            again = ff.merge_rows(ff.read_rows(p), [a])
        self.assertEqual(len(again), 1)


class TestCollectFills(unittest.TestCase):
    def _query(self, pages):
        calls = []

        def q(start, end):
            calls.append((start, end))
            return pages[len(calls) - 1] if len(calls) <= len(pages) else (True, [], "")

        return q, calls

    def test_walk_back_stops_after_consecutive_empty_windows(self):
        q, calls = self._query([(True, [FakeFill(filled_no="1")], ""), (True, [FakeFill(filled_no="2")], "")])
        windows = ff.windows_backward(date(2026, 12, 14))
        rows, notes = ff.collect_fills(q, windows, stop_after_empty=2, pause_fn=lambda _: None)
        self.assertEqual(len(rows), 2)
        self.assertEqual(len(calls), 4)

    def test_explicit_range_queries_every_window(self):
        q, calls = self._query([])
        windows = ff.windows_forward(date(2026, 1, 1), date(2026, 4, 30))
        rows, _ = ff.collect_fills(q, windows, stop_after_empty=None, pause_fn=lambda _: None)
        self.assertEqual(rows, [])
        self.assertEqual(len(calls), len(windows))

    def test_failed_query_is_reported_and_counts_as_empty(self):
        q, calls = self._query([(False, None, "查詢區間超過可查範圍"), (False, None, "查詢區間超過可查範圍")])
        rows, notes = ff.collect_fills(q, ff.windows_backward(date(2026, 12, 14)), stop_after_empty=2,
                                       pause_fn=lambda _: None)
        self.assertEqual(rows, [])
        self.assertEqual(len(calls), 2)
        self.assertTrue(any("查詢區間超過可查範圍" in n for n in notes))


class TestRealizedToRow(unittest.TestCase):
    def test_signed_pnl_from_profit_and_loss_fields(self):
        obj = FakeFill(realized_profit=0, realized_loss=203, date="2026/12/10")
        row = ff.realized_to_row(obj)
        self.assertEqual(row["realized_pnl"], -203)
        self.assertEqual(row["date"], "2026-12-10")
        self.assertNotIn("account", row)


class TestAccountSelection(unittest.TestCase):
    def test_picks_first_stock_account(self):
        accs = [FakeAccount("9990001", "futopt"), FakeAccount("1234567", "stock")]
        self.assertEqual(ff.pick_stock_account(accs).account, "1234567")

    def test_suffix_selects_specific_account(self):
        accs = [FakeAccount("1111111"), FakeAccount("2222567")]
        self.assertEqual(ff.pick_stock_account(accs, suffix="567").account, "2222567")

    def test_mask_account_keeps_last_three(self):
        self.assertEqual(ff.mask_account("1234567"), "****567")


class TestMarketHours(unittest.TestCase):
    def test_weekday_session_is_market_hours(self):
        self.assertTrue(ff.is_market_hours(datetime(2026, 12, 14, 10, 0)))   # 週一

    def test_after_close_and_weekend_are_not(self):
        self.assertFalse(ff.is_market_hours(datetime(2026, 12, 14, 14, 0)))
        self.assertFalse(ff.is_market_hours(datetime(2026, 12, 13, 10, 0)))  # 週日


class TestReadOnlyGuard(unittest.TestCase):
    def test_source_never_touches_order_apis(self):
        src = Path(ff.__file__).read_text(encoding="utf-8")
        for bad in ("place_order", "modify_price", "modify_quantity", "cancel_order",
                    "batch_place_order", "single_condition", "multi_condition"):
            self.assertNotIn(bad, src, f"唯讀工具不得出現 {bad}")
        self.assertIsNone(re.search(r"\bimport\s+.*\bOrder\b", src), "唯讀工具不得 import Order")


if __name__ == "__main__":
    unittest.main()
