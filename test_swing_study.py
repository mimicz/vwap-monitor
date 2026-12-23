#!/usr/bin/env python3
"""swing_study.py 與 intraday_candidates_study.py 核心邏輯單元測試（因果性、除權息還原、分割保護、嚴格穿價成交）。"""

from __future__ import annotations

import unittest

from bt2_engine import DayData, EngineConfig
from intraday_candidates_study import simulate_vwap_limit_day
from strategy_core import Candle, compute_vwap_and_bands
from swing_study import build_adjusted_daily, is_limit_up_close, swing_cost
from tw_market import CostModel


def _c(d: str, t: str, o: float, h: float, low: float, c: float, v: float = 100.0) -> Candle:
    return Candle(timestamp=f"{d}T{t}:00.000+08:00", open=o, high=h, low=low, close=c, volume=v, date=d, time=t)


class TestSwingStudy(unittest.TestCase):
    def test_ex_rights_and_split_adjustment(self):
        raw = {
            "2025-06-16": (100.0, [_c("2025-06-16", "09:00", 100.0, 102.0, 99.0, 100.0, 1000)]),
            # 除息日：除息參考價 95.0（配息 5 元），開盤 96.0 -> 真實隔夜報酬應為 +1.0526%（而非 -4%）
            "2025-06-17": (100.0, [_c("2025-06-17", "09:00", 96.0, 97.0, 95.5, 96.0, 1000)]),
            # 分割日（如 0050 1 拆 4）：開盤跳空 -75%，r_on 應被保護歸零而非大跌 75%
            "2025-06-18": (96.0, [_c("2025-06-18", "09:00", 24.0, 24.5, 23.8, 24.24, 4000)]),
        }
        ex_map = {("T", "2025-06-17"): 95.0}
        bars = build_adjusted_daily("T", raw, ex_map)
        self.assertEqual(len(bars), 3)
        self.assertTrue(bars[1].adjusted)
        self.assertAlmostEqual(bars[1].r_on, 96.0 / 95.0 - 1.0, places=6)
        self.assertTrue(bars[2].event_excluded)
        self.assertEqual(bars[2].r_on, 0.0)
        # 2025-06-18 盤中漲 +1% (24.24 / 24.0 - 1)
        self.assertAlmostEqual(bars[2].r_id, 0.01, places=6)
        self.assertAlmostEqual(bars[2].adj_close / bars[1].adj_close, 1.01, places=6)

    def test_swing_cost_uses_non_daytrade_tax(self):
        comm, tax = swing_cost(100_000.0, 100_000.0, is_etf=False, commission_discount=0.30)
        self.assertEqual(comm, 42 + 42)
        self.assertEqual(tax, 300)   # 0.30%
        _, etf_tax = swing_cost(100_000.0, 100_000.0, is_etf=True, commission_discount=0.30)
        self.assertEqual(etf_tax, 100)  # 0.10%

    def test_is_limit_up_close_detects_locked_close(self):
        raw = {
            "2026-12-01": (30.0, [_c("2026-12-01", "09:00", 31.0, 33.0, 31.0, 33.0, 1000)]),
            "2026-12-02": (30.0, [_c("2026-12-02", "09:00", 31.0, 32.95, 31.0, 32.95, 1000)]),
        }
        bars = build_adjusted_daily("T", raw, {})
        self.assertTrue(is_limit_up_close(bars[0]))
        self.assertFalse(is_limit_up_close(bars[1]))


class TestVwapLimitFill(unittest.TestCase):
    def _day_with_pullback_low(self, pullback_low: float) -> DayData:
        # 昨收 29.0 -> 共 9 根 K 棒（>= 8），09:20 時 VWAP 精確為 30.00（typical price 皆設成 30.00）
        cs = compute_vwap_and_bands([
            _c("2026-12-01", "09:00", 30.0, 30.1, 29.9, 30.0, 100),
            _c("2026-12-01", "09:05", 30.0, 30.1, 29.9, 30.0, 100),
            _c("2026-12-01", "09:10", 30.0, 30.1, 29.9, 30.0, 100),
            _c("2026-12-01", "09:15", 30.0, 30.1, 29.9, 30.0, 100),
            # 09:20 running_high 30.3 > early_high 30.1，typical=(30.3+29.5+30.2)/3=30.0 -> VWAP=30.00
            _c("2026-12-01", "09:20", 30.0, 30.3, 29.5, 30.2, 100),
            _c("2026-12-01", "09:25", 30.2, 30.3, pullback_low, 30.2, 100),
            _c("2026-12-01", "13:15", 30.2, 30.3, 30.1, 30.2, 100),
            _c("2026-12-01", "13:20", 30.2, 30.3, 30.1, 30.2, 100),
            _c("2026-12-01", "13:30", 30.5, 30.5, 30.5, 30.5, 100),
        ])
        return DayData("T", "2026-12-01", 29.0, cs)

    def test_touch_only_does_not_fill(self):
        day = self._day_with_pullback_low(30.00)
        self.assertAlmostEqual(day.candles[4].vwap, 30.00, places=4)
        cfg = EngineConfig(notional=190_000, cost=CostModel(commission_discount=0.3, slippage_ticks=0.0))
        trs = simulate_vwap_limit_day(day, cfg, min_up_pct=1.5, exit_mode="sl_1.5")
        self.assertEqual(len(trs), 0)

    def test_trade_through_one_tick_fills_at_limit(self):
        day = self._day_with_pullback_low(29.95)
        self.assertAlmostEqual(day.candles[4].vwap, 30.00, places=4)
        cfg = EngineConfig(notional=190_000, cost=CostModel(commission_discount=0.3, slippage_ticks=0.0))
        trs = simulate_vwap_limit_day(day, cfg, min_up_pct=1.5, exit_mode="sl_1.5")
        self.assertEqual(len(trs), 1)
        self.assertEqual(trs[0].entry_time, "09:25")
        self.assertAlmostEqual(trs[0].entry_price, 30.00)
        self.assertEqual(trs[0].exit_reason, "13:30時間出場")


if __name__ == "__main__":
    unittest.main()
