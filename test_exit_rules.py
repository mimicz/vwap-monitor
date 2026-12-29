#!/usr/bin/env python3
"""出場規則單元測試：保本、吊燈停損只上移、時間停損、VWAP 出場、R 停利、漲跌停鎖死、是否偷看未來。"""

from __future__ import annotations

import statistics
import tempfile
import unittest
from pathlib import Path

from bt2_engine import DayData, EngineConfig, EntryIntent, Strategy, UniverseFilter, load_universe, run_day, tag_top_rvol
from bt2_exit_strategies import ExitWrappedStrategy, run_exit, run_scale_out
from bt2_strategies import OrbStrategy, VwapCoreStrategy
from exit_rules import PRESETS, ExitContext, ExitProfile, ExitTracker, evaluate_exit, initial_stop_price
from make_synthetic_data import generate
from strategy_core import Candle, compute_vwap_and_bands
from tw_market import CostModel


def bars(rows):
    cs = [Candle(timestamp=f"2026-12-01T{t}:00.000+08:00", open=o, high=h, low=l, close=c, volume=v,
                 date="2026-12-01", time=t) for t, o, h, l, c, v in rows]
    return compute_vwap_and_bands(cs)


UP = bars([
    ("09:00", 30.00, 30.10, 29.95, 30.05, 500),
    ("09:05", 30.05, 30.30, 30.05, 30.25, 400),
    ("09:10", 30.25, 30.60, 30.20, 30.55, 400),
    ("09:15", 30.55, 30.90, 30.50, 30.85, 400),
    ("09:20", 30.85, 30.95, 30.60, 30.70, 300),
    ("09:25", 30.70, 30.75, 30.40, 30.45, 300),
])


class TestExitRules(unittest.TestCase):
    def test_breakeven_moves_stop(self):
        p = ExitProfile("be", breakeven_r=1.0)
        st = evaluate_exit(p, side="LONG", entry_price=30.05, init_stop=29.85, candles=UP, entry_index=1, i=2)
        self.assertAlmostEqual(st.stop, 30.10)          # 成本 30.05 + 1 檔
        self.assertTrue(any("保本" in n for n in st.notes))

    def test_chandelier_only_ratchets(self):
        p = ExitProfile("ch", trail_atr_mult=1.0)
        stops = [evaluate_exit(p, side="LONG", entry_price=30.05, init_stop=29.85, candles=UP,
                               entry_index=1, i=i).stop for i in range(1, 6)]
        self.assertEqual(stops, sorted(stops))

    def test_tracker_equals_stateless(self):
        p = PRESETS["combo"]
        tr = ExitTracker(p, side="LONG", entry_price=30.05, init_stop=29.85, entry_index=1)
        for i in range(1, 6):
            a = tr.state(UP, i)
            b = evaluate_exit(p, side="LONG", entry_price=30.05, init_stop=29.85, candles=UP, entry_index=1, i=i)
            self.assertEqual((a.stop, a.close_exit, a.mfe_r), (b.stop, b.close_exit, b.mfe_r))

    def test_time_stop(self):
        flat = bars([(f"09:{m:02d}", 30.0, 30.05, 29.95, 30.0, 100) for m in range(0, 40, 5)])
        p = ExitProfile("ts", time_stop_bars=3, time_stop_min_r=0.5)
        self.assertIsNone(evaluate_exit(p, side="LONG", entry_price=30.0, init_stop=29.8, candles=flat,
                                        entry_index=1, i=2).close_exit)
        self.assertIn("時間停損", evaluate_exit(p, side="LONG", entry_price=30.0, init_stop=29.8, candles=flat,
                                              entry_index=1, i=3).close_exit)

    def test_vwap_close_exit_short(self):
        p = ExitProfile("vc", vwap_close_exit=True)
        st = evaluate_exit(p, side="SHORT", entry_price=30.0, init_stop=30.3, candles=UP, entry_index=1, i=3)
        self.assertEqual(st.close_exit, "收盤站回VWAP")

    def test_target_r(self):
        st = evaluate_exit(ExitProfile("t2", target_r=2.0), side="LONG", entry_price=30.0, init_stop=29.8,
                           candles=UP, entry_index=1, i=1)
        self.assertAlmostEqual(st.target, 30.40)

    def test_etf_context_uses_etf_tick_size(self):
        etf_bars = bars([
            ("09:00", 11.29, 11.35, 11.28, 11.32, 100),
            ("09:05", 11.32, 11.36, 11.30, 11.34, 100),
        ])
        ctx_etf = ExitContext(symbol="00991A")
        p = ExitProfile("tp", init_stop="pct", init_stop_value=0.5, min_stop_ticks=3.0, target_r=2.0)
        sl_etf = initial_stop_price(p, "LONG", 11.29, None, ctx_etf)
        self.assertAlmostEqual(sl_etf, 11.23)   # 0.01 ETF tick，不是股票 0.05
        st = evaluate_exit(p, side="LONG", entry_price=11.29, init_stop=sl_etf,
                           candles=etf_bars, entry_index=0, i=1, ctx=ctx_etf)
        self.assertAlmostEqual(st.target, 11.41) # 11.29 + 2 * 0.06 = 11.41（合法 0.01 ETF 檔位）
        sl_50 = initial_stop_price(p, "LONG", 90.00, None, ExitContext(symbol="0050"))
        self.assertAlmostEqual(sl_50, 89.55)    # 0.05 ETF tick，不是股票 0.10

    def test_atr_init_stop_in_engine(self):
        class One(Strategy):
            name = "one"
            def entry_signal(self, day, i):
                return EntryIntent(side="LONG", label="x", stop_loss=29.0) if i == 0 else None
        day = DayData("T", "2026-12-01", 30.0, UP, atr14=1.0)
        prof = ExitProfile("atr", init_stop="atr", init_stop_value=0.25, target_r=2.0)
        cfg = EngineConfig(notional=30_000, cost=CostModel(slippage_ticks=0))
        trs = run_day(ExitWrappedStrategy(One(), prof), day, cfg)
        self.assertEqual(trs[0].exit_reason, "限價停利")          # 30.05 + 2 × 0.25 = 30.55，09:10 碰到
        self.assertAlmostEqual(trs[0].exit_price, 30.55)

    def test_limit_lock_short_cannot_cover(self):
        locked = bars([
            ("09:00", 30.0, 30.2, 29.9, 30.0, 100),
            ("09:05", 30.0, 33.0, 30.0, 33.0, 100),
            ("09:10", 33.0, 33.0, 33.0, 33.0, 50),
            ("13:15", 33.0, 33.0, 33.0, 33.0, 50),
            ("13:30", 33.0, 33.0, 33.0, 33.0, 50),
        ])
        class Short(Strategy):
            name = "s"
            def entry_signal(self, day, i):
                return EntryIntent(side="SHORT", label="x", stop_loss=30.5) if i == 0 else None
        day = DayData("T", "2026-12-01", 30.0, locked)
        trs = run_day(Short(), day, EngineConfig(notional=30_000, cost=CostModel(slippage_ticks=0)))
        self.assertIn("盤中停損", trs[0].exit_reason)   # 09:05 尚未鎖死，停損成交在 30.5
        trs2 = run_day(Short(), DayData("T", "2026-12-01", 30.0, [locked[0]] + locked[2:]),
                       EngineConfig(notional=30_000, cost=CostModel(slippage_ticks=0)))
        self.assertIn("鎖死", trs2[0].exit_reason)


class FakeMP:
    def __init__(self, side, price, t=None, stop=None, sym="2409"):
        self.symbol, self.side, self.entry_price, self.entry_time, self.init_stop = sym, side, price, t, stop

    def key(self):
        return (self.symbol, self.side, self.entry_price)


class TestMonitorBridge(unittest.TestCase):
    def setUp(self):
        import monitor_exit_bridge as eb
        self.eb = eb
        eb._LAST_STOP_NOTIFIED.clear()
        eb._FIRST_SEEN.clear()

    def tearDown(self):
        self.eb.configure("legacy")

    def test_legacy_does_nothing(self):
        self.eb.configure("legacy")
        self.assertEqual(self.eb.evaluate_manual_exit(FakeMP("LONG", 30.25, "09:05", 30.0), UP,
                                                      ref_price=29.8, open_price=30.0), (None, None))

    def test_breakeven_then_stop(self):
        self.eb.configure("breakeven_1r", 0.0024)
        down = UP + bars([("09:30", 30.45, 30.50, 30.00, 30.05, 300)])[-1:]
        dec, info = self.eb.evaluate_manual_exit(FakeMP("LONG", 30.25, "09:05", 30.0), UP[:5],
                                                 ref_price=29.8, open_price=30.0)
        self.assertIsNone(dec)
        self.assertIn("停損調整", info)
        dec, _ = self.eb.evaluate_manual_exit(FakeMP("LONG", 30.25, "09:05", 30.0), list(UP) + [down[-1]],
                                              ref_price=29.8, open_price=30.0)
        self.assertIsNotNone(dec)
        self.assertIn("盤中觸及停損", dec.signal_type)

    def test_unknown_profile_falls_back(self):
        self.assertEqual(self.eb.configure("no_such_rule"), "legacy")


class TestExitNoLookAhead(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        d = Path(tempfile.mkdtemp())
        generate(d, n_symbols=10, n_days=160, seed=9)
        cls.uni = load_universe(d)
        cls.days = [x for v in cls.uni.values() for x in v]
        tag_top_rvol(cls.uni, tag="orb_selected", at_time="09:00", top_n=20, min_rvol=0.0,
                     day_filter=UniverseFilter(enabled=False).passes)
        cls.cfg = EngineConfig(cost=CostModel(commission_discount=0, min_commission=0, day_trade_tax_rate=0,
                                              slippage_ticks=0))

    def _t(self, trades):
        g = [t.gross / (t.entry_price * t.shares) for t in trades]
        return statistics.fmean(g) / (statistics.stdev(g) / len(g) ** 0.5)

    def test_all_presets_zero_edge(self):
        for base in (VwapCoreStrategy("push"), OrbStrategy(atr_frac=0.25)):
            for name, prof in PRESETS.items():
                trs = run_exit(base, prof, self.days, self.cfg)
                if len(trs) < 50:
                    continue
                self.assertLess(self._t(trs), 2.5, f"{base.name}+{name} 在隨機資料上顯著賺錢")

    def test_scale_out_merges(self):
        base = OrbStrategy(atr_frac=0.25)
        legs = [(0.5, PRESETS["target_2r"]), (0.5, PRESETS["breakeven_1r"])]
        merged = run_scale_out(base, legs, self.days, self.cfg, "s")
        single = run_exit(base, PRESETS["eod"], self.days, self.cfg)
        self.assertEqual(len(merged), len(single))


if __name__ == "__main__":
    unittest.main(verbosity=2)
