#!/usr/bin/env python3
"""overnight_study.py 單元測試（純運算，不連線）。"""

from __future__ import annotations

import math
import unittest

import overnight_study as ov
from strategy_core import Candle


def C(d, t, o, c):
    return Candle(timestamp=f"{d}T{t}:00.000+08:00", open=o, high=max(o, c), low=min(o, c), close=c,
                  volume=100, date=d, time=t)


class TestParsing(unittest.TestCase):
    def test_roc_date(self):
        self.assertEqual(ov.parse_roc_date("114年01月02日"), "2025-01-02")
        self.assertEqual(ov.parse_roc_date("112年07月18日"), "2023-07-18")

    def test_twt49u_rows_to_reference_prices(self):
        rows = [["114年01月02日", "2454", "聯發科", "1,415.00", "1,386.00", "29.000000", "息"],
                ["112年07月18日", "0050", "元大台灣50", "132.00", "130.10", "1.900000", "息"]]
        m = ov.parse_twt49u_rows(rows)
        self.assertEqual(m[("2454", "2025-01-02")], 1386.0)
        self.assertEqual(m[("0050", "2023-07-18")], 130.10)


class TestDailyReturns(unittest.TestCase):
    def test_overnight_and_intraday_split(self):
        raw = {"2026-12-01": (10.0, [C("2026-12-01", "09:00", 10.1, 10.2), C("2026-12-01", "13:30", 10.3, 10.3)])}
        r = ov.daily_returns("1234", raw, {})[0]
        self.assertAlmostEqual(r.r_on, 0.01)
        self.assertAlmostEqual(r.r_id, 10.3 / 10.1 - 1)
        self.assertFalse(r.excluded)

    def test_ex_dividend_day_uses_reference_price(self):
        raw = {"2026-07-18": (10.0, [C("2026-07-18", "09:00", 9.9, 9.9), C("2026-07-18", "13:30", 9.9, 9.95)])}
        r = ov.daily_returns("0050", raw, {("0050", "2026-07-18"): 9.8})[0]
        self.assertTrue(r.adjusted)
        self.assertAlmostEqual(r.r_on, 9.9 / 9.8 - 1)     # 沒調整會是 -1%，調整後是 +1.02%

    def test_gap_beyond_price_limit_is_corporate_action(self):
        raw = {"2025-06-18": (188.0, [C("2025-06-18", "09:00", 47.0, 47.2), C("2025-06-18", "13:30", 47.2, 47.3)])}
        r = ov.daily_returns("0050", raw, {})[0]
        self.assertTrue(r.excluded)

    def test_missing_reference_uses_previous_close(self):
        raw = {"2026-12-01": (10.0, [C("2026-12-01", "09:00", 10.0, 10.0), C("2026-12-01", "13:30", 10.0, 10.5)]),
               "2026-12-02": (0.0, [C("2026-12-02", "09:00", 10.71, 10.7), C("2026-12-02", "13:30", 10.7, 10.7)])}
        rs = ov.daily_returns("1234", raw, {})
        self.assertAlmostEqual(rs[1].prev_close, 10.5)
        self.assertAlmostEqual(rs[1].r_on, 10.71 / 10.5 - 1)


class TestSummary(unittest.TestCase):
    def _r(self, sym, d, on, intra, excluded=False):
        return ov.DayRet(symbol=sym, date=d, prev_close=10.0, open=10.0 * (1 + on),
                         close=10.0 * (1 + on) * (1 + intra), r_on=on, r_id=intra, adjusted=False, excluded=excluded)

    def test_equal_weight_cross_section_by_date(self):
        rows = [self._r("A", "2026-12-01", 0.01, -0.02), self._r("B", "2026-12-01", 0.03, 0.00),
                self._r("A", "2026-12-02", 0.00, 0.01), self._r("B", "2026-12-02", 0.02, 0.01)]
        series = ov.equal_weight_series(rows)
        self.assertEqual([d for d, _, _ in series], ["2026-12-01", "2026-12-02"])
        self.assertAlmostEqual(series[0][1], 0.02)
        self.assertAlmostEqual(series[0][2], -0.01)

    def test_excluded_days_are_dropped(self):
        rows = [self._r("A", "2026-12-01", 0.01, 0.0), self._r("B", "2026-12-01", -0.7, 0.0, excluded=True)]
        self.assertAlmostEqual(ov.equal_weight_series(rows)[0][1], 0.01)

    def test_stats(self):
        s = ov.series_stats([0.01, -0.01, 0.02, 0.0])
        self.assertEqual(s["n"], 4)
        self.assertAlmostEqual(s["mean"], 0.005)
        self.assertAlmostEqual(s["cum_log"], sum(math.log(1 + x) for x in [0.01, -0.01, 0.02, 0.0]))
        self.assertAlmostEqual(s["t"], 0.005 / (s["sd"] / 2))
        self.assertAlmostEqual(s["pos_rate"], 0.5)


if __name__ == "__main__":
    unittest.main()
