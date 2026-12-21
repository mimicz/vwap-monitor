#!/usr/bin/env python3
"""開盤即進場（引擎）、跳空大漲做空、加倍攤平／反向加倍 的單元測試（純運算）。"""

from __future__ import annotations

import unittest

import scaling_study as sc
from bt2_engine import DayData, EngineConfig, EntryIntent, Strategy, run_day
from gap_strategies import GapFadeStrategy
from strategy_core import Candle, compute_vwap_and_bands
from tw_market import CostModel

ZERO_COST = CostModel(commission_rate=0.0, min_commission=0, day_trade_tax_rate=0.0, slippage_ticks=0.0)


def bars(rows, d="2026-12-01"):
    cs = [Candle(timestamp=f"{d}T{t}:00.000+08:00", open=o, high=h, low=l, close=c, volume=v, date=d, time=t)
          for t, o, h, l, c, v in rows]
    return compute_vwap_and_bands(cs)


DAY = [("09:00", 31.0, 31.2, 30.8, 30.9, 500), ("09:05", 30.9, 31.0, 30.6, 30.7, 300),
       ("13:20", 30.7, 30.8, 30.5, 30.6, 200), ("13:30", 30.5, 30.5, 30.5, 30.5, 400)]


class PreOpen(Strategy):
    name = "preopen"

    def __init__(self, intent):
        self.intent = intent

    def preopen_entry(self, day):
        return EntryIntent(**vars(self.intent))


class TestPreopenEntry(unittest.TestCase):
    def test_fills_at_first_bar_open_without_slippage_when_overridden(self):
        day = DayData("T", "2026-12-01", 30.0, bars(DAY))
        cfg = EngineConfig(notional=30_000, cost=CostModel(slippage_ticks=1.0), time_exit="13:30")
        tr = run_day(PreOpen(EntryIntent(side="SHORT", label="x", entry_slip_ticks=0.0)), day, cfg)[0]
        self.assertEqual(tr.entry_time, "09:00")
        self.assertAlmostEqual(tr.entry_price, 31.0)
        self.assertAlmostEqual(tr.exit_price, 30.5)          # 13:30 收盤競價，不計滑價

    def test_default_slippage_applies_to_preopen_entry(self):
        day = DayData("T", "2026-12-01", 30.0, bars(DAY))
        cfg = EngineConfig(notional=30_000, cost=CostModel(slippage_ticks=1.0), time_exit="13:30")
        tr = run_day(PreOpen(EntryIntent(side="SHORT", label="x")), day, cfg)[0]
        self.assertAlmostEqual(tr.entry_price, 30.95)        # 開盤後放空，賣在開盤價低一檔


class TestGapFade(unittest.TestCase):
    def test_shorts_when_open_gaps_up_beyond_threshold(self):
        day = DayData("T", "2026-12-01", 30.0, bars(DAY))   # 開 31.0，跳空 +3.3%
        it = GapFadeStrategy(min_gap=0.02).preopen_entry(day)
        self.assertEqual(it.side, "SHORT")
        self.assertIsNone(it.stop_loss)

    def test_no_trade_below_threshold_or_near_limit_up(self):
        self.assertIsNone(GapFadeStrategy(min_gap=0.04).preopen_entry(DayData("T", "2026-12-01", 30.0, bars(DAY))))
        near_limit = [("09:00", 32.8, 32.9, 32.5, 32.6, 500)] + DAY[1:]
        self.assertIsNone(GapFadeStrategy(min_gap=0.02, max_gap=0.09).preopen_entry(
            DayData("T", "2026-12-01", 30.0, bars(near_limit))))

    def test_stop_above_open(self):
        it = GapFadeStrategy(min_gap=0.02, stop_pct=0.02).preopen_entry(DayData("T", "2026-12-01", 30.0, bars(DAY)))
        self.assertAlmostEqual(it.stop_loss, 31.65)          # 31.0 × 1.02 = 31.62 → 往上進位到 31.65

    def test_uses_ex_rights_reference_price(self):
        day = DayData("T", "2026-12-01", 30.0, bars(DAY))
        s = GapFadeStrategy(min_gap=0.02, ex_map={("T", "2026-12-01"): 30.5})   # 參考價 30.5 → 跳空只有 +1.6%
        self.assertIsNone(s.preopen_entry(day))


class TestCheckpoints(unittest.TestCase):
    def test_prices_at_checkpoints_use_bar_open_and_final_close(self):
        cs = bars([("09:20", 10.0, 10.1, 9.9, 10.0, 1), ("09:25", 10.05, 10.1, 10.0, 10.1, 1),
                   ("10:30", 9.9, 10.0, 9.8, 9.9, 1), ("13:30", 9.95, 9.95, 9.95, 9.95, 1)])
        ps = sc.checkpoint_prices(cs, ("09:25", "10:25"))
        self.assertEqual(ps, [10.05, 9.9, 9.95])             # 10:25 沒有 K 棒 → 用下一根開盤；最後一個是收盤


class TestScalingRules(unittest.TestCase):
    def test_average_down_sells_when_above_average_cost(self):
        r = sc.average_down([10.0, 9.9, 9.8, 10.0, 9.5], side=1, cost=ZERO_COST, rule="price")
        self.assertEqual((r.exit_step, r.max_lots), (3, 7))
        self.assertAlmostEqual(r.net, (10.0 - (10.0 + 19.8 + 39.2) / 7) * 7000)

    def test_average_down_closes_at_final_point(self):
        r = sc.average_down([10.0, 9.9, 9.8, 9.7, 9.6], side=1, cost=ZERO_COST, rule="price")
        self.assertEqual((r.exit_step, r.max_lots), (4, 15))

    def test_flip_and_double(self):
        r = sc.flip_double([10.0, 9.9, 10.0, 10.2, 10.3], side=1, cost=ZERO_COST, rule="price")
        self.assertAlmostEqual(r.net, -100 - 200 + 800)
        self.assertEqual((r.exit_step, r.max_lots), (3, 4))

    def test_hold_one(self):
        r = sc.hold_one([10.0, 9.9, 10.0, 10.2, 10.3], side=-1, cost=ZERO_COST)
        self.assertAlmostEqual(r.net, -300)

    def test_net_rule_requires_profit_after_costs(self):
        cost = CostModel(commission_discount=0.3, slippage_ticks=0.0)
        # 10.00 → 10.05：價格有賺，但扣完手續費與稅是虧 → 「淨賺才賣」不會在第 1 個點出場
        r_price = sc.average_down([10.0, 10.05, 10.05, 10.05, 10.05], side=1, cost=cost, rule="price")
        r_net = sc.average_down([10.0, 10.05, 10.05, 10.05, 10.05], side=1, cost=cost, rule="net")
        self.assertEqual(r_price.exit_step, 1)
        self.assertEqual(r_net.exit_step, 4)

    def test_momentum_direction(self):
        cs = bars([("09:00", 10.0, 10.1, 9.9, 10.0, 1), ("09:25", 10.2, 10.3, 10.1, 10.2, 1)])
        self.assertEqual(sc.direction("momentum", cs, 10.2, None), 1)
        self.assertEqual(sc.direction("long", cs, 9.8, None), 1)


if __name__ == "__main__":
    unittest.main()
