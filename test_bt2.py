#!/usr/bin/env python3
"""回測 v2 單元測試：成本、檔位、成交邏輯、是否偷看未來、富邦下載切段。"""

from __future__ import annotations

import statistics
import tempfile
import unittest
from pathlib import Path

import fetch_data_fubon as fdf
from bt2_engine import (
    DayData, EngineConfig, EntryIntent, Strategy, UniverseFilter, load_universe, run_day,
    run_strategy, summarize, tag_top_rvol,
)
from bt2_strategies import build_strategy
from make_synthetic_data import generate
from strategy_core import Candle, compute_vwap_and_bands
from tw_market import CostModel, apply_slippage, breakeven_win_rate, round_to_tick, tick_size


def _bars(rows):
    cs = [Candle(timestamp=f"2026-12-01T{t}:00.000+08:00", open=o, high=h, low=l, close=c, volume=v,
                 date="2026-12-01", time=t) for t, o, h, l, c, v in rows]
    return compute_vwap_and_bands(cs)


class OneShot(Strategy):
    """在指定那根收盤發出進場意圖。"""
    name = "oneshot"

    def __init__(self, at: int, intent: EntryIntent):
        self.at, self.intent = at, intent

    def entry_signal(self, day, i):
        if i == self.at:
            return EntryIntent(**vars(self.intent))
        return None


class TestCosts(unittest.TestCase):
    def test_tick_and_round(self):
        self.assertEqual(tick_size(9.99), 0.01)
        self.assertEqual(tick_size(30), 0.05)
        self.assertEqual(tick_size(50), 0.10)
        self.assertEqual(round_to_tick(30.03, "up"), 30.05)
        self.assertEqual(round_to_tick(30.03, "down"), 30.00)
        self.assertAlmostEqual(apply_slippage(30.0, 1, +1), 30.05)
        self.assertAlmostEqual(apply_slippage(30.0, 1, -1), 29.95)
        # ETF 官方升降單位：未滿 50 元 0.01、50 元以上 0.05
        self.assertEqual(tick_size(11.29, symbol="00991A"), 0.01)
        self.assertEqual(tick_size(23.79, symbol="00631L"), 0.01)
        self.assertEqual(tick_size(49.99, symbol="0056"), 0.01)
        self.assertEqual(tick_size(50.00, symbol="0050"), 0.05)
        self.assertEqual(tick_size(190.0, symbol="0050"), 0.05)
        self.assertEqual(round_to_tick(90.03, "up", symbol="0050"), 90.05)
        self.assertAlmostEqual(apply_slippage(11.29, 1, +1, symbol="00991A"), 11.30)
        self.assertAlmostEqual(apply_slippage(90.00, 1, -1, symbol="0050"), 89.95)

    def test_etf_engine_uses_etf_tick_size(self):
        cfg = EngineConfig(notional=190_000, cost=CostModel(slippage_ticks=1.0), time_exit="13:30")
        rows = [("09:20", 11.29, 11.30, 11.28, 11.29, 100),
                ("09:25", 11.29, 11.35, 11.29, 11.34, 100),
                ("13:30", 11.34, 11.35, 11.33, 11.34, 100)]
        day = DayData(symbol="00991A", date="2026-12-29", ref_price=11.00, candles=_bars(rows))
        trades = run_day(OneShot(0, EntryIntent(side="LONG", label="t")), day, cfg)
        self.assertEqual(len(trades), 1)
        self.assertAlmostEqual(trades[0].entry_price, 11.30)   # +1 ETF tick (0.01), 不是股票 0.05
        rows50 = [("09:20", 90.00, 90.05, 89.95, 90.00, 100),
                  ("09:25", 90.00, 90.10, 90.00, 90.05, 100),
                  ("13:30", 90.05, 90.10, 90.00, 90.05, 100)]
        day50 = DayData(symbol="0050", date="2026-12-29", ref_price=89.00, candles=_bars(rows50))
        trades50 = run_day(OneShot(0, EntryIntent(side="LONG", label="t")), day50, cfg)
        self.assertAlmostEqual(trades50[0].entry_price, 90.05) # +1 ETF tick (0.05), 不是股票 0.10

    def test_round_trip_cost(self):
        cm = CostModel(commission_discount=0.28)
        com, tax = cm.round_trip("LONG", 30.0, 30.3, 6000)
        self.assertEqual(com, int(180000 * 0.001425 * 0.28) + int(181800 * 0.001425 * 0.28))
        self.assertEqual(tax, int(181800 * 0.0015))          # 多單：稅在賣出（出場）
        com_s, tax_s = cm.round_trip("SHORT", 30.0, 29.7, 6000)
        self.assertEqual(tax_s, int(180000 * 0.0015))        # 空單：稅在先賣（進場）
        self.assertEqual(CostModel(commission_discount=0.01).commission(10_000), 20)  # 最低 20 元

    def test_breakeven(self):
        self.assertAlmostEqual(breakeven_win_rate(1.0, 1.0), 0.5)
        self.assertAlmostEqual(breakeven_win_rate(0.76, 2.04), 2.04 / 2.80)


class TestFills(unittest.TestCase):
    def setUp(self):
        self.cfg = EngineConfig(notional=30_000, cost=CostModel(slippage_ticks=1.0), time_exit="13:15")

    def _day(self, rows):
        return DayData(symbol="T", date="2026-12-01", ref_price=30.0, candles=_bars(rows))

    def test_market_entry_next_open_with_slippage(self):
        day = self._day([
            ("09:00", 30.0, 30.1, 29.9, 30.0, 100), ("09:05", 30.0, 30.2, 30.0, 30.2, 100),
            ("09:10", 30.4, 30.5, 30.3, 30.4, 100), ("13:15", 30.4, 30.5, 30.3, 30.5, 100),
        ])
        trs = run_day(OneShot(1, EntryIntent(side="LONG", label="x")), day, self.cfg)
        self.assertEqual(len(trs), 1)
        self.assertEqual(trs[0].entry_time, "09:10")
        self.assertAlmostEqual(trs[0].entry_price, 30.45)    # 下一根開盤 30.40 + 1 檔
        self.assertAlmostEqual(trs[0].exit_price, 30.45)     # 13:15 收盤 30.50 - 1 檔

    def test_signal_close_mode(self):
        cfg = EngineConfig(notional=30_000, cost=CostModel(slippage_ticks=0.0), fill_mode="signal_close")
        day = self._day([
            ("09:00", 30.0, 30.1, 29.9, 30.0, 100), ("09:05", 30.0, 30.2, 30.0, 30.2, 100),
            ("09:10", 30.4, 30.5, 30.3, 30.4, 100), ("13:15", 30.4, 30.5, 30.3, 30.5, 100),
        ])
        trs = run_day(OneShot(1, EntryIntent(side="LONG", label="x")), day, cfg)
        self.assertAlmostEqual(trs[0].entry_price, 30.2)

    def test_gap_through_stop_fills_at_open(self):
        day = self._day([
            ("09:00", 30.0, 30.1, 29.9, 30.0, 100), ("09:05", 30.0, 30.2, 30.0, 30.2, 100),
            ("09:10", 30.2, 30.3, 30.1, 30.2, 100), ("09:15", 29.5, 29.6, 29.4, 29.5, 100),
        ])
        trs = run_day(OneShot(1, EntryIntent(side="LONG", label="x", stop_loss=30.0)), day, self.cfg)
        self.assertEqual(trs[0].exit_reason, "盤中停損")
        self.assertAlmostEqual(trs[0].exit_price, 29.45)     # 開盤 29.50 跳空穿越，再滑 1 檔

    def test_stop_order_entry_ignores_pre_trigger_low(self):
        # 紅 K：開→低→高→收，低點出現在觸價之前，不該被算成停損
        day = self._day([
            ("09:00", 30.0, 30.2, 29.9, 30.1, 100),
            ("09:05", 30.1, 30.6, 29.8, 30.5, 100),
            ("13:15", 30.5, 30.6, 30.4, 30.5, 100),
        ])
        it = EntryIntent(side="LONG", label="orb", order="stop", trigger=30.25, stop_loss=29.85)
        trs = run_day(OneShot(0, it), day, EngineConfig(notional=30_000, cost=CostModel(slippage_ticks=0)))
        self.assertEqual(trs[0].exit_reason, "13:15時間出場")


class TestNoLookAhead(unittest.TestCase):
    """隨機漫步資料、零成本零滑價：所有策略的平均毛報酬都不該顯著為正。"""

    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        generate(cls.tmp, n_symbols=10, n_days=160, seed=5)
        cls.uni = load_universe(cls.tmp)
        cls.days = [d for ds in cls.uni.values() for d in ds]
        tag_top_rvol(cls.uni, tag="orb_selected", at_time="09:00", top_n=20, min_rvol=0.0,
                     day_filter=UniverseFilter(enabled=False).passes)

    def test_zero_edge(self):
        cfg = EngineConfig(cost=CostModel(commission_discount=0, min_commission=0, day_trade_tax_rate=0,
                                          slippage_ticks=0))
        for name in ("vwap_push", "vwap_v3", "vwap_trail", "orb"):
            trs = run_strategy(build_strategy(name), self.days, cfg)
            self.assertGreater(len(trs), 100, name)
            g = [t.gross / (t.entry_price * t.shares) for t in trs]
            t_stat = statistics.fmean(g) / (statistics.stdev(g) / len(g) ** 0.5)
            self.assertLess(t_stat, 2.5, f"{name} 在隨機資料上顯著賺錢，可能偷看未來（t={t_stat:.2f}）")

    def test_costs_make_it_negative(self):
        trs = run_strategy(build_strategy("vwap_push"), self.days, EngineConfig())
        self.assertLess(summarize(trs)["expectancy"], 0)


class FakeHist:
    def __init__(self):
        self.calls = []

    def candles(self, **p):
        self.calls.append(p)
        if p["timeframe"] == "D":
            return {"data": [{"date": "2026-11-30", "close": 30.0}, {"date": "2026-12-01", "close": 30.5}]}
        if p["from"] != "2026-06-01":
            err = Exception("Not Found")
            err.status_code = 404  # type: ignore[attr-defined]
            raise err
        return {"data": [{"date": "2026-12-01T09:00:00.000+08:00", "open": 30, "high": 30.2, "low": 29.9,
                          "close": 30.1, "volume": 120, "average": 30.05}]}


class FakeRest:
    def __init__(self):
        self.historical = FakeHist()


class TestFetch(unittest.TestCase):
    def test_chunks_under_one_year(self):
        ch = fdf._chunks("2025-01-01", "2026-12-10")
        self.assertTrue(all((fdf.datetime.strptime(b, "%Y-%m-%d") - fdf.datetime.strptime(a, "%Y-%m-%d")).days < 365
                            for a, b in ch))

    def test_fetch_and_404(self):
        fdf.REQUEST_GAP_SEC = 0.0
        rows = fdf.fetch_symbol(FakeRest(), "2409", "2026-06-01", "2026-12-31")
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["ref_price"], 30.0)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "2409.csv"
            self.assertEqual(fdf.merge_save(p, rows), 1)
            self.assertEqual(fdf.merge_save(p, rows), 1)   # 重複執行不會重複寫入


if __name__ == "__main__":
    unittest.main(verbosity=2)
