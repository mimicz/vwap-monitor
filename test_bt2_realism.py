#!/usr/bin/env python3
"""回測 v2 偏樂觀處的修正：限價停利要「穿價」才算成交、t 值以「每日損益」計算（同日多筆交易彼此相關）。"""

from __future__ import annotations

import unittest

from backtest_v2 import _verdict
from bt2_engine import DayData, EngineConfig, EntryIntent, Strategy, Trade, run_day, summarize
from strategy_core import Candle, compute_vwap_and_bands
from tw_market import CostModel


def _bars(rows):
    cs = [Candle(timestamp=f"2026-12-01T{t}:00.000+08:00", open=o, high=h, low=l, close=c, volume=v,
                 date="2026-12-01", time=t) for t, o, h, l, c, v in rows]
    return compute_vwap_and_bands(cs)


class OneShot(Strategy):
    name = "oneshot"

    def __init__(self, intent: EntryIntent):
        self.intent = intent

    def entry_signal(self, day, i):
        return EntryIntent(**vars(self.intent)) if i == 0 else None


def _run(high_after_entry: float, side: str = "LONG", tp: float = 30.30, **cfg_kw):
    if side == "LONG":
        rows = [("09:00", 30.0, 30.1, 29.9, 30.0, 100),
                ("09:05", 30.0, high_after_entry, 29.95, 30.1, 100),
                ("13:15", 30.1, 30.15, 30.05, 30.1, 100)]
        it = EntryIntent(side="LONG", label="x", stop_loss=29.5, take_profit=tp)
    else:
        rows = [("09:00", 30.0, 30.1, 29.9, 30.0, 100),
                ("09:05", 30.0, 30.05, high_after_entry, 29.9, 100),
                ("13:15", 29.9, 29.95, 29.85, 29.9, 100)]
        it = EntryIntent(side="SHORT", label="x", stop_loss=30.5, take_profit=tp)
    day = DayData("T", "2026-12-01", 30.0, _bars(rows))
    cfg = EngineConfig(notional=30_000, cost=CostModel(slippage_ticks=0), **cfg_kw)
    return run_day(OneShot(it), day, cfg)[0]


class TestLimitFill(unittest.TestCase):
    def test_touch_only_does_not_fill_by_default(self):
        self.assertEqual(_run(30.30).exit_reason, "13:15時間出場")

    def test_trading_one_tick_through_fills_at_limit(self):
        tr = _run(30.35)
        self.assertEqual(tr.exit_reason, "限價停利")
        self.assertAlmostEqual(tr.exit_price, 30.30)

    def test_touch_mode_keeps_old_behaviour(self):
        self.assertEqual(_run(30.30, limit_fill="touch").exit_reason, "限價停利")

    def test_short_needs_trade_through_too(self):
        self.assertEqual(_run(29.70, side="SHORT", tp=29.70).exit_reason, "13:15時間出場")
        self.assertEqual(_run(29.65, side="SHORT", tp=29.70).exit_reason, "限價停利")


def _trade(date: str, net: float) -> Trade:
    return Trade(strategy="s", symbol="T", date=date, side="LONG", label="x", signal_time="09:00",
                 entry_time="09:05", entry_price=30.0, exit_time="10:00", exit_price=30.0, exit_reason="r",
                 shares=1000, gross=net, commission=0, tax=0, net=net, ret_pct=net / 300.0,
                 r_multiple=None, mfe_pct=0.0, mae_pct=0.0, bars_held=1)


class TestDailyT(unittest.TestCase):
    def test_t_stat_uses_daily_pnl(self):
        trades = ([_trade("2026-12-01", 100)] * 3 + [_trade("2026-12-02", -50)] * 3
                  + [_trade("2026-12-03", 100)] * 3)
        m = summarize(trades)
        self.assertEqual(m["n_days"], 3)
        self.assertAlmostEqual(m["t_stat_daily"], 1.0)
        self.assertAlmostEqual(m["se_expectancy_daily"], 50.0)
        self.assertGreater(m["t_stat"], m["t_stat_daily"])   # 逐筆算會高估顯著性

    def test_verdict_uses_daily_t(self):
        oos = {"n": 40, "expectancy": 120.0, "t_stat": 3.0, "t_stat_daily": 1.5}
        self.assertIn("1.50", _verdict(oos, beat_random=3.0))


if __name__ == "__main__":
    unittest.main()
