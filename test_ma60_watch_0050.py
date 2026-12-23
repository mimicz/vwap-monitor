#!/usr/bin/env python3
"""ma60_watch_0050.py 單元測試（解析、除權息/分割還原、狀態切換與連續天數、訊息格式）。"""

from __future__ import annotations

import unittest

from ma60_watch_0050 import (
    DailyClose, build_adjusted_closes, evaluate_regime, format_message,
    parse_roc_slash_date, parse_stock_day_rows,
)


class TestMa60Watch0050(unittest.TestCase):
    def test_parse_stock_day_rows(self):
        self.assertEqual(parse_roc_slash_date("115/12/22"), "2026-12-22")
        rows = [
            ["115/12/21", "100", "9000", "92.00", "93.50", "91.50", "93.15", "+1.15", "500"],
            ["115/12/22", "100", "9000", "91.95", "92.75", "90.35", "90.45", "X0.00", "500"],
        ]
        bars = parse_stock_day_rows(rows)
        self.assertEqual(len(bars), 2)
        self.assertEqual(bars[0].date, "2026-12-21")
        self.assertAlmostEqual(bars[0].change, 1.15)
        self.assertFalse(bars[0].is_ex_mark)
        self.assertTrue(bars[1].is_ex_mark)
        self.assertIsNone(bars[1].change)

    def test_build_adjusted_closes_handles_split_and_ex_rights(self):
        bars = [
            DailyClose("2025-06-16", 188.0, 189.0, 187.0, 188.0, 0.0),
            # 除息 4 元：參考價 184.0，收 185.84 (+1%)
            DailyClose("2025-06-17", 185.0, 186.0, 184.5, 185.84, None, is_ex_mark=True),
            # 1 拆 4：開盤/收盤跳 -75%，保護歸零
            DailyClose("2025-06-18", 47.0, 47.5, 46.5, 47.0, None, is_ex_mark=True),
        ]
        adj = build_adjusted_closes(bars, ex_map={("0050", "2025-06-17"): 184.0})
        self.assertAlmostEqual(adj[-1], 47.0, places=6)
        # 2025-06-18 被保護為 0% 報酬，與前一日還原價相等
        self.assertAlmostEqual(adj[2], adj[1], places=6)
        # 2025-06-17 相對 2025-06-16 為 +1%
        self.assertAlmostEqual(adj[1] / adj[0], 185.84 / 184.0, places=6)

    def test_evaluate_regime_detects_flip_down_and_up(self):
        # 64 天持平於 100.0，最後 1 天跌到 95.0 -> 狀態由多翻空
        bars = [
            DailyClose(f"2026-09-{(i % 28) + 1:02d}", 100.0, 100.5, 99.5, 100.0, 0.0)
            for i in range(64)
        ]
        bars.append(DailyClose("2026-12-22", 100.0, 100.0, 94.5, 95.0, -5.0))
        snap = evaluate_regime(bars)
        self.assertFalse(snap.above_ma60)
        self.assertFalse(snap.prev_above_ma60)  # 連續持平 100 == MA60(100)
        self.assertFalse(snap.flipped)
        self.assertIn("空手避險", format_message(snap))

        # 63 天 90 -> 1 天 95 (站上 MA60) -> 1 天 88 (-7.37%, 未觸發 10.5% 分割保護，翻空)
        bars2 = [
            DailyClose(f"2026-{i // 28 + 1:02d}-{(i % 28) + 1:02d}", 90.0, 90.5, 89.5, 90.0, 0.0)
            for i in range(63)
        ]
        bars2.append(DailyClose("2026-12-21", 94.0, 95.5, 93.5, 95.0, 5.0))
        bars2.append(DailyClose("2026-12-22", 90.0, 91.0, 87.5, 88.0, -7.0))
        snap2 = evaluate_regime(bars2)
        self.assertTrue(snap2.prev_above_ma60)
        self.assertFalse(snap2.above_ma60)
        self.assertTrue(snap2.flipped)
        self.assertEqual(snap2.streak_days, 1)
        self.assertIn("狀態切換：跌破 MA60", format_message(snap2))

    def test_evaluate_regime_bull_streak(self):
        bars = [
            DailyClose(f"2026-{i // 28 + 1:02d}-{(i % 28) + 1:02d}", 90.0, 90.5, 89.5, 90.0, 0.0)
            for i in range(62)
        ]
        bars.append(DailyClose("2026-12-20", 95.0, 96.0, 94.5, 95.0, 5.0))
        bars.append(DailyClose("2026-12-21", 96.0, 97.0, 95.5, 96.0, 1.0))
        bars.append(DailyClose("2026-12-22", 97.0, 98.0, 96.5, 97.0, 1.0))
        snap = evaluate_regime(bars)
        self.assertTrue(snap.above_ma60)
        self.assertFalse(snap.flipped)
        self.assertEqual(snap.streak_days, 3)
        msg = format_message(snap)
        self.assertIn("多頭續抱", msg)
        self.assertIn("連續 3 個交易日", msg)


if __name__ == "__main__":
    unittest.main()
