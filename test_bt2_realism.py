#!/usr/bin/env python3
"""回測 v2 偏樂觀處的修正：限價停利要「穿價」才算成交、t 值以「每日損益」計算（同日多筆交易彼此相關）。"""

from __future__ import annotations

import unittest

from backtest_v2 import _verdict
from bt2_engine import (
    DayData, EngineConfig, EntryIntent, Strategy, Trade, apply_daily_loss_cap, run_day, summarize,
)
from bt2_exit_strategies import ExitWrappedStrategy
from exit_rules import ExitProfile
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


def _trade(date: str, net: float, entry_time: str = "09:05", exit_time: str = "10:00", symbol: str = "T") -> Trade:
    return Trade(strategy="s", symbol=symbol, date=date, side="LONG", label="x", signal_time="09:00",
                 entry_time=entry_time, entry_price=30.0, exit_time=exit_time, exit_price=30.0, exit_reason="r",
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

    def test_goal_metrics(self):
        trades = [
            _trade("2026-11-01", 500),
            _trade("2026-11-02", -200),
            _trade("2026-11-03", 100),
            _trade("2026-12-01", -300),
            _trade("2026-12-01", -100),
        ]
        m = summarize(trades)
        self.assertEqual(m["n_days"], 4)
        self.assertAlmostEqual(m["avg_trades_per_day"], 5 / 4)
        self.assertAlmostEqual(m["win_day_rate"], 0.5)
        self.assertEqual(m["n_months"], 2)
        self.assertAlmostEqual(m["win_month_rate"], 0.5)


class TestDailyLossCap(unittest.TestCase):
    def test_stops_new_entries_causally_and_resets_next_day(self):
        trades = [
            # t1 exits at 09:30 with -10,000; t2 entered at 09:20 BEFORE t1 closed so it still runs
            _trade("2026-12-01", -10_000, entry_time="09:05", exit_time="09:30", symbol="A"),
            _trade("2026-12-01", 2_000, entry_time="09:20", exit_time="09:40", symbol="B"),
            # t3 enters at 09:35 when t1 is already closed (-10,000 <= -10,000) -> blocked!
            _trade("2026-12-01", -5_000, entry_time="09:35", exit_time="10:00", symbol="C"),
            # Next day resets cleanly
            _trade("2026-12-02", 3_000, entry_time="09:05", exit_time="09:30", symbol="A"),
        ]
        kept, hit_days = apply_daily_loss_cap(trades, 10_000.0)
        self.assertEqual(hit_days, 1)
        self.assertEqual([(t.date, t.symbol) for t in kept],
                         [("2026-12-01", "A"), ("2026-12-01", "B"), ("2026-12-02", "A")])

    def test_disabled_when_non_positive(self):
        trades = [_trade("2026-12-01", -20_000), _trade("2026-12-01", -5_000)]
        kept, hit_days = apply_daily_loss_cap(trades, 0.0)
        self.assertEqual(len(kept), 2)
        self.assertEqual(hit_days, 0)


class PreopenOneShot(Strategy):
    name = "preopen_one"

    def preopen_entry(self, day):
        return EntryIntent(side="LONG", label="pre", sl_pct=1.0, tp_pct=1.0)


class TestExitWrappedPreopen(unittest.TestCase):
    def test_preopen_entry_is_forwarded_and_adapted(self):
        day = DayData("T", "2026-12-01", 30.0, _bars([
            ("09:00", 30.0, 30.2, 29.8, 30.1, 100),
            ("09:05", 30.1, 30.3, 30.0, 30.2, 100),
            ("13:15", 30.2, 30.3, 30.1, 30.2, 100),
        ]))
        prof = ExitProfile(name="custom_pct", init_stop="pct", init_stop_value=2.0, target_pct=3.0)
        wrapped = ExitWrappedStrategy(PreopenOneShot(), prof)
        it = wrapped.preopen_entry(day)
        self.assertIsNotNone(it)
        self.assertEqual(it.sl_pct, 2.0)
        self.assertEqual(it.tp_pct, 3.0)
        # Also verify it actually trades from bar 0 when executed through run_day
        cfg = EngineConfig(notional=30_000, cost=CostModel(slippage_ticks=0))
        trs = run_day(wrapped, day, cfg)
        self.assertEqual(len(trs), 1)
        self.assertEqual(trs[0].entry_time, "09:00")


if __name__ == "__main__":
    unittest.main()
