#!/usr/bin/env python3
"""
v2 精華版單元測試：VWAP ±1σ/+2σ 通道、B 級反追高護欄、+2σ 過熱停利提醒與 14 日 RVOL 快取
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from fubon_stock_screener import Candidate, ScreenerConfig, format_report, run_intraday_screen
from fubon_vwap_backtester import Bar, StrategyConfig, backtest_single_day, build_demo_datasets
from fubon_vwap_monitor import (
    ActiveShortPosition,
    ManualPosition,
    evaluate_signals,
    load_positions_file,
    sync_positions_if_updated,
    sync_watchlist_if_updated,
)
from rvol_cache import (
    build_or_update_rvol_cache,
    build_or_update_volatility_cache,
    calc_rvol,
    compute_avg_daily_range_pct,
    compute_baseline_from_raw_bars,
    format_rvol_tag,
    load_rvol_cache,
    load_volatility_cache,
    save_rvol_cache,
)
from strategy_core import (
    Candle,
    StrategyParams,
    compute_vwap_and_bands,
    evaluate_bar_signals,
    round_down_tw_tick,
)


class FakeHistoricalForRvol:
    def __init__(self):
        self.called_symbols = []

    def candles(self, **params):
        sym = params.get("symbol")
        self.called_symbols.append(sym)
        return {
            "data": [
                {"date": "2026-12-07T09:00:00.000+08:00", "volume": 1000},
                {"date": "2026-12-07T09:05:00.000+08:00", "volume": 1500},
                {"date": "2026-12-08T09:00:00.000+08:00", "volume": 2000},
                {"date": "2026-12-08T09:05:00.000+08:00", "volume": 2500},
                # 當日資料應被排除
                {"date": "2026-12-09T09:00:00.000+08:00", "volume": 9999},
            ]
        }


class FakeRestForRvol:
    def __init__(self):
        self.historical = FakeHistoricalForRvol()


class FakeSnap:
    def quotes(self, market="TSE"):
        return {
            "data": [
                {
                    "symbol": "3481",
                    "openPrice": 33.0,
                    "highPrice": 33.8,
                    "lowPrice": 32.9,
                    "lastPrice": 33.5,
                    "tradeVolume": 7000,
                }
            ]
        }


class FakeRestSnap:
    def __init__(self):
        self.snapshot = FakeSnap()


class TestV2StrategyAndRvol(unittest.TestCase):
    def test_compute_vwap_bands_min_sigma_and_zero_volume(self):
        # 1. 極小波動 + 零成交量保護：sigma 不得為 0，必須 >= vwap * 0.003
        flat_bars = [
            Candle("2026-12-09T09:00:00.000+08:00", 30.0, 30.0, 30.0, 30.0, 0.0, 0.0),
            Candle("2026-12-09T09:05:00.000+08:00", 30.0, 30.0, 30.0, 30.0, 0.0, 0.0),
        ]
        compute_vwap_and_bands(flat_bars)
        self.assertAlmostEqual(flat_bars[-1].vwap, 30.0, places=3)
        self.assertAlmostEqual(flat_bars[-1].sigma, 0.09, places=4)  # 30.0 * 0.003 = 0.09
        self.assertAlmostEqual(flat_bars[-1].upper_1, 30.09, places=3)
        self.assertAlmostEqual(flat_bars[-1].upper_2, 30.18, places=3)
        self.assertAlmostEqual(flat_bars[-1].lower_1, 29.91, places=3)

        # 2. 有官方累計 average 時，sigma 應以單根典型價計算而非累計 average（避免標準差失真）
        bars_real = [
            Candle("2026-12-09T09:00:00.000+08:00", 30.0, 31.0, 29.0, 30.0, 1000, average=30.0),
            Candle("2026-12-09T09:05:00.000+08:00", 31.0, 33.0, 31.0, 32.0, 1000, average=31.0),
        ]
        compute_vwap_and_bands(bars_real)
        # tp0 = 30, tp1 = 32, vwap1 = 31 -> sigma = sqrt((1000*1 + 1000*1)/2000) = 1.0
        self.assertAlmostEqual(bars_real[1].vwap, 31.0, places=3)
        self.assertAlmostEqual(bars_real[1].sigma, 1.0, places=4)
        self.assertAlmostEqual(bars_real[1].upper_1, 32.0, places=3)
        self.assertAlmostEqual(bars_real[1].upper_2, 33.0, places=3)

    def test_b_grade_capped_at_upper1_while_a_grade_allowed(self):
        # 情境一：B 級回踩但收盤已衝破 +1σ -> 應被反追高護欄攔截
        bars_b_chase = [
            Candle("2026-12-09T09:00:00.000+08:00", 30.0, 31.2, 30.0, 30.4, 1000, average=30.30),
            Candle("2026-12-09T09:05:00.000+08:00", 30.4, 30.6, 30.2, 30.4, 1000, average=30.35),
            Candle("2026-12-09T09:10:00.000+08:00", 30.4, 30.5, 30.3, 30.4, 1000, average=30.38),
            Candle("2026-12-09T09:15:00.000+08:00", 30.4, 30.5, 30.35, 30.45, 1000, average=30.40),
            # 收盤 31.05 未破早盤高 31.20（屬 B 級），但已遠高於 +1σ 上軌
            Candle("2026-12-09T09:20:00.000+08:00", 30.45, 31.10, 30.45, 31.05, 1500, average=30.50),
        ]
        compute_vwap_and_bands(bars_b_chase)
        self.assertGreater(bars_b_chase[-1].close, bars_b_chase[-1].upper_1)
        sigs, skip_note = evaluate_bar_signals(
            bars_b_chase,
            4,
            ref_price=30.0,
            open_price=30.0,
            early_high=31.2,
            params=StrategyParams(cap_b_grade_at_upper1=True, enable_upper2_alert=False),
            is_monitor_mode=True,
        )
        self.assertEqual(sigs, [])
        self.assertIsNotNone(skip_note)
        self.assertIn("略過 B 級追高", skip_note or "")

        # 情境二：A 級突破早盤高點，即使收盤 > +1σ 仍應放行
        bars_a = [
            Candle("2026-12-09T09:00:00.000+08:00", 30.0, 30.6, 30.0, 30.4, 1000, average=30.30),
            Candle("2026-12-09T09:05:00.000+08:00", 30.4, 30.6, 30.2, 30.4, 1000, average=30.35),
            Candle("2026-12-09T09:10:00.000+08:00", 30.4, 30.5, 30.3, 30.4, 1000, average=30.38),
            Candle("2026-12-09T09:15:00.000+08:00", 30.4, 30.5, 30.35, 30.45, 1000, average=30.40),
            Candle("2026-12-09T09:20:00.000+08:00", 30.45, 31.20, 30.45, 31.15, 2000, average=30.55),
        ]
        compute_vwap_and_bands(bars_a)
        self.assertGreater(bars_a[-1].close, bars_a[-1].upper_1)
        sigs_a, _ = evaluate_bar_signals(
            bars_a,
            4,
            ref_price=30.0,
            open_price=30.0,
            early_high=30.6,
            params=StrategyParams(cap_b_grade_at_upper1=True, enable_upper2_alert=False),
            is_monitor_mode=True,
        )
        self.assertEqual([s.signal_type for s in sigs_a], ["A級｜出量突破早盤高點"])

    def test_upper2_overheated_alert_once(self):
        quote = {"referencePrice": 30.0, "openPrice": 30.0, "avgPrice": 30.30}
        bars = [
            Candle("2026-12-09T09:00:00.000+08:00", 30.0, 30.3, 29.9, 30.1, 1000, average=30.1),
            Candle("2026-12-09T09:05:00.000+08:00", 30.1, 30.3, 30.0, 30.2, 1000, average=30.15),
            Candle("2026-12-09T09:10:00.000+08:00", 30.2, 30.3, 30.1, 30.2, 1000, average=30.18),
            Candle("2026-12-09T09:15:00.000+08:00", 30.2, 30.3, 30.1, 30.25, 1000, average=30.20),
            # 12:15 收盤急拉遠超 +2σ（非 09:20-12:00 開倉時段，應單獨觸發 +2σ 過熱停利參考）
            Candle("2026-12-09T12:15:00.000+08:00", 30.3, 31.6, 30.3, 31.5, 1200, average=30.30),
        ]
        compute_vwap_and_bands(bars)
        self.assertGreaterEqual(bars[-1].close, bars[-1].upper_2)

        _, evs1 = evaluate_signals("3481", "群創", quote, bars, rvol=1.8, upper2_already_notified=False)
        self.assertEqual([e.signal_type for e in evs1], ["+2σ過熱帶｜分批停利參考"])
        self.assertIn("RVOL 1.80x", evs1[0].message)

        # 已通知過一次後不再重複洗版
        _, evs2 = evaluate_signals("3481", "群創", quote, bars, rvol=1.8, upper2_already_notified=True)
        self.assertEqual(evs2, [])

    def test_rvol_cache_and_screener_display(self):
        raw_bars = [
            {"date": "2026-12-07T09:00:00.000+08:00", "volume": 1000},
            {"date": "2026-12-07T09:05:00.000+08:00", "volume": 1000},
            {"date": "2026-12-08T09:00:00.000+08:00", "volume": 2000},
            {"date": "2026-12-08T09:05:00.000+08:00", "volume": 2000},
            {"date": "2026-12-09T09:00:00.000+08:00", "volume": 99999},  # 今日排除
        ]
        base = compute_baseline_from_raw_bars(raw_bars, exclude_date="2026-12-09", lookback_days=14)
        # 09:00 均量 = (1000+2000)/2 = 1500; 09:05 累計均量 = (2000+4000)/2 = 3000
        self.assertEqual(base["09:00"], 1500.0)
        self.assertEqual(base["09:05"], 3000.0)

        with tempfile.TemporaryDirectory() as tmpdir:
            cdir = Path(tmpdir)
            fake_rest = FakeRestForRvol()
            m1 = build_or_update_rvol_cache(fake_rest, ["3481"], date_str="2026-12-09", sleep_sec=0.0, cache_dir=cdir)
            self.assertIn("3481", m1)
            self.assertEqual(fake_rest.historical.called_symbols, ["3481"])

            # 第二次不應重打 API（增量命中快取）
            m2 = build_or_update_rvol_cache(fake_rest, ["3481"], date_str="2026-12-09", sleep_sec=0.0, cache_dir=cdir)
            self.assertEqual(fake_rest.historical.called_symbols, ["3481"])
            self.assertEqual(m2["3481"]["09:05"], 3500.0)

            loaded = load_rvol_cache("2026-12-09", cache_dir=cdir)
            self.assertEqual(loaded["3481"]["09:05"], 3500.0)
            self.assertEqual(calc_rvol("3481", "09:10", 7000.0, loaded), 2.0)
            self.assertIn("⚡ RVOL 2.00x", format_rvol_tag(2.0))
            self.assertIn("🔥 RVOL 2.80x", format_rvol_tag(2.8))

            # 驗證 screener 附上 RVOL 顯示但不強制封鎖
            pool = [Candidate("3481", "群創", prev_close=33.0, prev_volume_lots=50000)]
            qualified = run_intraday_screen(pool, ScreenerConfig(), rest_stock=FakeRestSnap(), rvol_baseline=loaded)
            self.assertEqual(len(qualified), 1)
            self.assertEqual(qualified[0].rvol, 2.0)
            rep = format_report(qualified, "intraday", 5)
            self.assertIn("RVOL 2.00x", rep)

    def test_v3_volatility_filter_lower2_alert_and_dual_backtest(self):
        # 1. 驗證 20 日平均日振幅計算（排除當日）與選股高波動濾網
        raw_daily = [
            {"date": "2026-12-07", "open": 25.0, "high": 26.0, "low": 25.0, "close": 25.5},  # 4.00%
            {"date": "2026-12-08", "open": 25.5, "high": 27.0, "low": 25.47, "close": 26.0},  # 6.00%
            {"date": "2026-12-09", "open": 26.0, "high": 30.0, "low": 20.0, "close": 26.0},  # 當日排除
        ]
        avg_r = compute_avg_daily_range_pct(raw_daily, exclude_date="2026-12-09", lookback_days=20)
        self.assertAlmostEqual(avg_r or 0.0, 5.0, places=1)

        class FakeHistDaily:
            def candles(self, **params):
                if params.get("symbol") == "2409":
                    return {"data": raw_daily}
                return {
                    "data": [
                        {"date": "2026-12-07", "open": 30.0, "high": 30.4, "low": 29.8, "close": 30.0},  # 2.0%
                        {"date": "2026-12-08", "open": 30.0, "high": 30.5, "low": 29.9, "close": 30.0},  # 2.0%
                    ]
                }

        class FakeSnapDual:
            def quotes(self, market="TSE"):
                return {
                    "data": [
                        {"symbol": "2409", "openPrice": 26.0, "highPrice": 26.8, "lowPrice": 25.9, "lastPrice": 26.5, "tradeVolume": 8000},
                        {"symbol": "2892", "openPrice": 30.0, "highPrice": 30.3, "lowPrice": 29.9, "lastPrice": 30.2, "tradeVolume": 8000},
                    ]
                }

        class FakeRestDual:
            def __init__(self):
                self.historical = FakeHistDaily()
                self.snapshot = FakeSnapDual()

        with tempfile.TemporaryDirectory() as tmpdir:
            cdir = Path(tmpdir)
            rest = FakeRestDual()
            vol_map = build_or_update_volatility_cache(
                rest, ["2409", "2892"], date_str="2026-12-09", sleep_sec=0.0, cache_dir=cdir
            )
            loaded_vol = load_volatility_cache("2026-12-09", cache_dir=cdir)
            self.assertEqual(vol_map, loaded_vol)
            self.assertGreaterEqual(loaded_vol["2409"], 3.5)
            self.assertLess(loaded_vol["2892"], 3.5)

            pool = [
                Candidate("2409", "友達", prev_close=26.0, prev_volume_lots=50000),
                Candidate("2892", "第一金", prev_close=30.0, prev_volume_lots=50000),
            ]
            qualified = run_intraday_screen(
                pool,
                ScreenerConfig(min_avg_range_20d_pct=3.5),
                rest_stock=rest,
                volatility_map=loaded_vol,
            )
            self.assertEqual([c.symbol for c in qualified], ["2409"])
            rep = format_report(qualified, "intraday", 5)
            self.assertIn("20日均振", rep)

        # 2. 驗證對稱 -2σ 過冷帶提醒（每檔每日限一次）與向下取整台股檔位
        self.assertEqual(round_down_tw_tick(33.65 * 0.99), 33.30)
        quote = {"referencePrice": 30.0, "openPrice": 30.0, "avgPrice": 29.80}
        bars_down = [
            Candle("2026-12-09T09:00:00.000+08:00", 30.0, 30.1, 29.8, 29.9, 1000, average=29.95),
            Candle("2026-12-09T09:05:00.000+08:00", 29.9, 30.0, 29.7, 29.8, 1000, average=29.90),
            Candle("2026-12-09T09:10:00.000+08:00", 29.8, 29.9, 29.7, 29.8, 1000, average=29.88),
            Candle("2026-12-09T09:15:00.000+08:00", 29.8, 29.9, 29.7, 29.75, 1000, average=29.85),
            Candle("2026-12-09T12:15:00.000+08:00", 29.7, 29.7, 28.4, 28.5, 1500, average=29.70),
        ]
        compute_vwap_and_bands(bars_down)
        self.assertLessEqual(bars_down[-1].close, bars_down[-1].lower_2)
        _, ev_l2 = evaluate_signals("2409", "友達", quote, bars_down, lower2_already_notified=False)
        self.assertIn("-2σ過冷帶｜空單分批停利參考", [e.signal_type for e in ev_l2])
        _, ev_l2_dup = evaluate_signals("2409", "友達", quote, bars_down, lower2_already_notified=True)
        self.assertNotIn("-2σ過冷帶｜空單分批停利參考", [e.signal_type for e in ev_l2_dup])

        # 3. 驗證新版回測支援雙向（含空方模擬）、不加碼與每日限 1 筆
        datasets = build_demo_datasets()
        _, _, ref_short, bars_3481 = datasets[0]
        _, trs_short = backtest_single_day(
            "3481",
            [Bar(**vars(b)) for b in bars_3481],
            ref_short,
            StrategyConfig(trade_side="both", max_trades_per_day=1, addon_budget=0.0),
        )
        self.assertEqual(len(trs_short), 1)
        self.assertEqual(trs_short[0].side, "SHORT")
        self.assertFalse(trs_short[0].added_on)

    def test_short_entry_and_buy_to_cover_stop_and_take_profit(self):
        # 1. 雙向選股：早盤溫和偏空 (-1.5%) 應入選並標註 [偏空]
        class FakeSnapBear:
            def quotes(self, market="TSE"):
                return {
                    "data": [
                        {"symbol": "2409", "openPrice": 26.0, "highPrice": 26.1, "lowPrice": 25.5, "lastPrice": 25.6, "tradeVolume": 8000},
                        {"symbol": "3481", "openPrice": 33.0, "highPrice": 33.1, "lowPrice": 30.0, "lastPrice": 30.0, "tradeVolume": 9000},
                    ]
                }

        class FakeRestBear:
            def __init__(self):
                self.snapshot = FakeSnapBear()

        pool = [
            Candidate("2409", "友達", prev_close=26.0, prev_volume_lots=50000),
            Candidate("3481", "群創", prev_close=33.0, prev_volume_lots=50000),  # 跌 -9.09% 排除
        ]
        qualified = run_intraday_screen(
            pool,
            ScreenerConfig(min_avg_range_20d_pct=3.5),
            rest_stock=FakeRestBear(),
            volatility_map={"2409": 5.5, "3481": 5.2},
        )
        self.assertEqual([c.symbol for c in qualified], ["2409"])
        rep = format_report(qualified, "intraday", 5)
        self.assertIn("[偏空]", rep)

        # 2. 09:20-11:00 做空進場訊號（收盤高於 -2σ）-> 應顯示「做空訊號（先賣）」
        quote = {"referencePrice": 30.0, "openPrice": 30.0, "avgPrice": 30.15}
        bars_short_entry = [
            Candle("2026-12-10T09:00:00.000+08:00", 30.0, 30.70, 29.90, 30.40, 1000, average=30.25),
            Candle("2026-12-10T09:05:00.000+08:00", 30.40, 30.50, 29.80, 30.10, 1000, average=30.22),
            Candle("2026-12-10T09:10:00.000+08:00", 30.10, 30.25, 29.85, 30.00, 1000, average=30.20),
            Candle("2026-12-10T09:15:00.000+08:00", 30.00, 30.18, 29.95, 30.05, 1000, average=30.20),
            Candle("2026-12-10T09:20:00.000+08:00", 30.05, 30.05, 29.80, 29.85, 1100, average=30.15),
        ]
        compute_vwap_and_bands(bars_short_entry)
        self.assertGreater(bars_short_entry[-1].close, bars_short_entry[-1].lower_2)
        _, ev_entry = evaluate_signals("2409", "友達", quote, bars_short_entry)
        self.assertEqual([e.direction for e in ev_entry], ["SHORT"])
        self.assertIn("【做空訊號（先賣）｜反彈不過均價線續殺】", ev_entry[0].message)

        # 2b. 空單防追空地板護欄：收盤已低於 -2σ 時不發新做空訊號（還原 12/11 友達 22.40 < -2σ 22.44）
        bars_floor_short = [
            Candle("2026-12-11T09:00:00.000+08:00", 30.0, 30.35, 29.9, 30.2, 1000, average=30.20),
            Candle("2026-12-11T09:05:00.000+08:00", 30.2, 30.3, 30.0, 30.1, 1000, average=30.20),
            Candle("2026-12-11T09:10:00.000+08:00", 30.1, 30.2, 29.9, 30.0, 1000, average=30.20),
            Candle("2026-12-11T09:15:00.000+08:00", 30.0, 30.15, 29.95, 30.05, 1000, average=30.20),
            Candle("2026-12-11T09:20:00.000+08:00", 30.05, 30.05, 29.8, 29.85, 1100, average=30.15),
        ]
        compute_vwap_and_bands(bars_floor_short)
        self.assertLessEqual(bars_floor_short[-1].close, bars_floor_short[-1].lower_2)
        raw_fl, note_fl = evaluate_bar_signals(
            bars_floor_short, 4, ref_price=30.0, open_price=30.0, early_high=30.35,
            params=StrategyParams(), is_monitor_mode=True,
        )
        self.assertNotIn("SHORT", [s.direction for s in raw_fl])
        self.assertIn("略過空單追空地板", note_fl or "")

        # 11:00 後出現同型態 -> 改標註不新開空單（11:05 驗證做空 11:00 截止）
        bars_late_short = list(bars_short_entry[:-1]) + [
            Candle("2026-12-10T11:05:00.000+08:00", 30.05, 30.05, 29.8, 29.85, 1100, average=30.15)
        ]
        compute_vwap_and_bands(bars_late_short)
        _, ev_late = evaluate_signals("2409", "友達", quote, bars_late_short)
        self.assertIn("11:00 後不新開空單", ev_late[0].message)

        # 3. 追蹤中空單 -> 站回 VWAP 觸發「空單買進回補｜停損出場」
        active_pos = ActiveShortPosition(
            entry_time="09:20",
            entry_timestamp=bars_short_entry[-1].timestamp,
            entry_price=29.85,
            entry_vwap=30.15,
        )
        bars_stop = list(bars_short_entry) + [
            Candle("2026-12-10T09:25:00.000+08:00", 29.85, 30.30, 29.85, 30.25, 1200, average=30.16)
        ]
        compute_vwap_and_bands(bars_stop)
        _, ev_stop = evaluate_signals(
            "2409", "友達", {"referencePrice": 30.0, "openPrice": 30.0, "avgPrice": 30.16}, bars_stop, active_short=active_pos
        )
        cover_stops = [e for e in ev_stop if e.direction == "SHORT_COVER"]
        self.assertEqual(len(cover_stops), 1)
        self.assertEqual(cover_stops[0].signal_type, "空單停損回補｜站回均價線VWAP")
        self.assertIn("【空單買進回補｜停損出場】", cover_stops[0].message)

        # 4. 追蹤中空單 -> 殺破 -2σ 且獲利 >= 0.60% 觸發「空單買進回補｜停利出場」（且不重複發泛用 -2σ）
        bars_tp = list(bars_short_entry) + [
            Candle("2026-12-10T09:25:00.000+08:00", 29.85, 29.85, 29.00, 29.10, 1500, average=30.05)
        ]
        compute_vwap_and_bands(bars_tp)
        self.assertLessEqual(bars_tp[-1].close, bars_tp[-1].lower_2)
        _, ev_tp = evaluate_signals(
            "2409", "友達", {"referencePrice": 30.0, "openPrice": 30.0, "avgPrice": 30.05}, bars_tp, active_short=active_pos
        )
        self.assertEqual([e.direction for e in ev_tp], ["SHORT_COVER"])
        self.assertIn("空單停利回補", ev_tp[0].signal_type)
        self.assertIn("【空單買進回補｜停利出場】", ev_tp[0].message)

        # 5. 低檔爆量長下影線 -> 發出明確防誤看文案「空單警戒｜低檔爆量長下影線（非做多買點）」並抑制新空單
        bars_lshadow = [
            Candle("2026-12-10T09:00:00.000+08:00", 30.0, 30.2, 29.9, 30.1, 1000, average=30.05),
            Candle("2026-12-10T09:05:00.000+08:00", 30.1, 30.1, 29.8, 29.9, 1000, average=30.00),
            Candle("2026-12-10T09:10:00.000+08:00", 29.9, 30.0, 29.7, 29.8, 1000, average=29.95),
            Candle("2026-12-10T09:15:00.000+08:00", 29.8, 29.9, 29.6, 29.7, 1000, average=29.90),
            # body=0.05, lower_shadow=0.35 > max(0.075, 0.118), vol_ratio=2.0
            Candle("2026-12-10T09:20:00.000+08:00", 29.7, 29.75, 29.30, 29.65, 2000, average=29.85),
        ]
        compute_vwap_and_bands(bars_lshadow)
        _, ev_ls = evaluate_signals(
            "2409", "友達", {"referencePrice": 30.0, "openPrice": 30.0, "avgPrice": 29.85}, bars_lshadow
        )
        self.assertIn("低檔爆量長下影線", {e.signal_type for e in ev_ls})
        self.assertNotIn("SHORT", {e.direction for e in ev_ls})
        ls_msg = next(e.message for e in ev_ls if e.signal_type == "低檔爆量長下影線")
        self.assertIn("非做多買點", ls_msg)

    def test_telegram_notify_toggle_retry_and_token_masking(self):
        import logging
        import os
        from telegram_notify import (
            is_telegram_notify_enabled,
            parse_chat_ids,
            send_telegram_message,
        )

        # 1. Placeholder 與開關判定
        orig_flag = os.environ.get("ENABLE_TELEGRAM_NOTIFY")
        try:
            os.environ["ENABLE_TELEGRAM_NOTIFY"] = "true"
            self.assertFalse(is_telegram_notify_enabled("你的_Token", "123456"))
            self.assertFalse(is_telegram_notify_enabled("123:ABC", "你的_Chat_ID"))
            self.assertTrue(is_telegram_notify_enabled("123:ABC", "11111, -10022222"))
            self.assertEqual(parse_chat_ids("11111, -10022222, 你的ID"), ["11111", "-10022222"])

            os.environ["ENABLE_TELEGRAM_NOTIFY"] = "false"
            self.assertFalse(is_telegram_notify_enabled("123:ABC", "11111"))
            os.environ["ENABLE_TELEGRAM_NOTIFY"] = "true"

            # 2. 多 chat_id + HTTP 429 重試（含 retry_after）+ 成功回傳 True
            calls = []
            sleeps = []

            class FakeResp:
                def __init__(self, status_code, text="", payload=None):
                    self.status_code = status_code
                    self.text = text
                    self._payload = payload or {}

                def json(self):
                    return self._payload

            def fake_post(url, json=None, timeout=10):
                calls.append((url, dict(json or {})))
                if len(calls) == 1:
                    return FakeResp(429, "Too Many Requests", {"parameters": {"retry_after": 2}})
                return FakeResp(200, '{"ok": true}')

            ok = send_telegram_message(
                "測試推播內容",
                bot_token="999:SECRET_TOKEN_XYZ",
                chat_id="11111,-10022222",
                post_fn=fake_post,
                sleep_fn=sleeps.append,
            )
            self.assertTrue(ok)
            # 11111 重試一次後成功 + -10022222 一次成功 = 3 次呼叫
            self.assertEqual(len(calls), 3)
            self.assertEqual(sleeps, [2.0])
            self.assertEqual(calls[0][1]["chat_id"], "11111")
            self.assertEqual(calls[2][1]["chat_id"], "-10022222")

            # 3. 連線例外時日誌不可洩漏 Bot Token
            captured = []

            class ListHandler(logging.Handler):
                def emit(self, record):
                    captured.append(self.format(record))

            test_logger = logging.getLogger("test_tg_mask")
            test_logger.setLevel(logging.WARNING)
            test_logger.handlers.clear()
            test_logger.addHandler(ListHandler())

            def failing_post(url, json=None, timeout=10):
                raise RuntimeError(f"Failed POST {url}")

            ok_fail = send_telegram_message(
                "失敗測試",
                bot_token="999:SECRET_TOKEN_XYZ",
                chat_id="11111",
                max_retries=0,
                logger=test_logger,
                post_fn=failing_post,
            )
            self.assertFalse(ok_fail)
            self.assertTrue(captured)
            self.assertNotIn("SECRET_TOKEN_XYZ", captured[0])
            self.assertIn("***BOT_TOKEN***", captured[0])

            # 4. dry_run 模式不發送請求
            dry_calls = []
            ok_dry = send_telegram_message(
                "乾跑測試",
                bot_token="999:SECRET_TOKEN_XYZ",
                chat_id="11111",
                dry_run=True,
                post_fn=lambda *a, **kw: dry_calls.append(a),
            )
            self.assertFalse(ok_dry)
            self.assertEqual(dry_calls, [])
        finally:
            if orig_flag is None:
                os.environ.pop("ENABLE_TELEGRAM_NOTIFY", None)
            else:
                os.environ["ENABLE_TELEGRAM_NOTIFY"] = orig_flag

    def test_watchlist_hot_reload_sync(self):
        import logging
        import os

        logger = logging.getLogger("test_hot_reload")
        with tempfile.TemporaryDirectory() as tmpdir:
            wl = Path(tmpdir) / "watchlist.txt"
            wl.write_text("# date=2026-12-11 mode=intraday count=2\n2883,2610\n", encoding="utf-8")
            m0 = wl.stat().st_mtime_ns

            # 1. mtime 未變動 -> 不重載
            cur, add0, rem0, m1 = sync_watchlist_if_updated(
                ["2883", "2610"], wl, today_str="2026-12-11", last_mtime_ns=m0, logger=logger
            )
            self.assertEqual(cur, ["2883", "2610"])
            self.assertEqual(add0, [])
            self.assertEqual(rem0, [])
            self.assertEqual(m1, m0)

            # 2. 使用者新增三檔並移除一檔（強制遞增 mtime 避免同毫秒）
            wl.write_text("# date=2026-12-11 mode=intraday count=4\n2883,2409,3481,2324,2409\n", encoding="utf-8")
            os.utime(wl, ns=(m0 + 1_000_000, m0 + 1_000_000))
            cur2, add2, rem2, m2 = sync_watchlist_if_updated(
                cur, wl, today_str="2026-12-11", last_mtime_ns=m1, logger=logger
            )
            self.assertEqual(cur2, ["2883", "2409", "3481", "2324"])
            self.assertEqual(add2, ["2409", "3481", "2324"])
            self.assertEqual(rem2, ["2610"])
            self.assertGreater(m2 or 0, m1 or 0)

            # 3. 編輯中暫時存成空白檔 -> 安全保留原清單不中斷
            wl.write_text("# date=2026-12-11\n\n", encoding="utf-8")
            os.utime(wl, ns=(m2 + 1_000_000, m2 + 1_000_000))
            cur3, add3, rem3, _ = sync_watchlist_if_updated(
                cur2, wl, today_str="2026-12-11", last_mtime_ns=m2, logger=logger
            )
            self.assertEqual(cur3, cur2)
            self.assertEqual(add3, [])
            self.assertEqual(rem3, [])

    def test_manual_positions_hot_reload_and_long_short_exits(self):
        import logging
        import os

        logger = logging.getLogger("test_manual_pos")
        with tempfile.TemporaryDirectory() as tmpdir:
            pf = Path(tmpdir) / "positions.txt"
            pf.write_text(
                "# 註解行\n2409,SHORT,22.30,1000\n2324,多,24.40,4000 # 中文別名與行尾註解\nbad_line\n",
                encoding="utf-8",
            )
            loaded = load_positions_file(pf)
            self.assertEqual(
                loaded,
                [
                    ManualPosition("2409", "SHORT", 22.30, 1000),
                    ManualPosition("2324", "LONG", 24.40, 4000),
                ],
            )
            m0 = pf.stat().st_mtime_ns
            pos1, ch1, m1 = sync_positions_if_updated(loaded, pf, last_mtime_ns=m0, logger=logger)
            self.assertFalse(ch1)
            self.assertEqual(pos1, loaded)

            # 更新檔案 -> 熱重載偵測到變更
            pf.write_text("2324,LONG,24.40,4000\n", encoding="utf-8")
            os.utime(pf, ns=(m1 + 1_000_000, m1 + 1_000_000))
            pos2, ch2, _ = sync_positions_if_updated(pos1, pf, last_mtime_ns=m1, logger=logger)
            self.assertTrue(ch2)
            self.assertEqual(pos2, [ManualPosition("2324", "LONG", 24.40, 4000)])

        # 1. 還原今日仁寶 (2324) 在 VWAP 24.45 下方以 24.40 買進 4,000 股：
        #    收 24.40 持平時不誤觸停損；收 24.30 跌破成本且在 VWAP 下方時觸發「多單停損賣出」並算出 -400 元
        bars_flat = [
            Candle("2026-12-11T09:00:00.000+08:00", 24.5, 24.6, 24.35, 24.45, 1000, average=24.46),
            Candle("2026-12-11T09:05:00.000+08:00", 24.45, 24.55, 24.35, 24.45, 1000, average=24.46),
            Candle("2026-12-11T09:10:00.000+08:00", 24.45, 24.5, 24.35, 24.40, 1000, average=24.45),
            Candle("2026-12-11T09:15:00.000+08:00", 24.40, 24.5, 24.35, 24.40, 1000, average=24.45),
            Candle("2026-12-11T11:40:00.000+08:00", 24.40, 24.45, 24.35, 24.40, 1000, average=24.45),
        ]
        compute_vwap_and_bands(bars_flat)
        mp_long = [ManualPosition("2324", "LONG", 24.40, 4000)]
        _, ev_hold = evaluate_signals(
            "2324", "仁寶", {"referencePrice": 25.15, "openPrice": 24.5, "avgPrice": 24.45},
            bars_flat, manual_positions=mp_long,
        )
        self.assertNotIn("LONG_EXIT", [e.direction for e in ev_hold])

        bars_drop = list(bars_flat[:-1]) + [
            Candle("2026-12-11T11:45:00.000+08:00", 24.40, 24.40, 24.25, 24.30, 1000, average=24.45)
        ]
        compute_vwap_and_bands(bars_drop)
        _, ev_lstop = evaluate_signals(
            "2324", "仁寶", {"referencePrice": 25.15, "openPrice": 24.5, "avgPrice": 24.45},
            bars_drop, manual_positions=mp_long,
        )
        long_exits = [e for e in ev_lstop if e.direction == "LONG_EXIT"]
        self.assertEqual(len(long_exits), 1)
        self.assertIn("-400 元", long_exits[0].message)
        self.assertIn("4,000 股", long_exits[0].message)
        self.assertIn("多單賣出平倉（停損出場）", long_exits[0].message)

        # 2. 還原今日友達 (2409) 空單 @ 22.30 (1,000股) -> 11:40 站回 VWAP 22.58 收 22.60 觸發「真實部位空單停損回補」
        bars_short_stop = [
            Candle("2026-12-11T09:00:00.000+08:00", 22.9, 23.0, 22.5, 22.7, 1000, average=22.65),
            Candle("2026-12-11T09:05:00.000+08:00", 22.7, 22.8, 22.4, 22.6, 1000, average=22.62),
            Candle("2026-12-11T09:10:00.000+08:00", 22.6, 22.7, 22.3, 22.4, 1000, average=22.60),
            Candle("2026-12-11T09:15:00.000+08:00", 22.4, 22.5, 22.25, 22.45, 1000, average=22.58),
            Candle("2026-12-11T11:40:00.000+08:00", 22.45, 22.65, 22.45, 22.60, 1000, average=22.58),
        ]
        compute_vwap_and_bands(bars_short_stop)
        mp_short = [ManualPosition("2409", "SHORT", 22.30, 1000)]
        _, ev_sstop = evaluate_signals(
            "2409", "友達", {"referencePrice": 24.05, "openPrice": 22.9, "avgPrice": 22.58},
            bars_short_stop, manual_positions=mp_short,
        )
        self.assertEqual([e.direction for e in ev_sstop], ["SHORT_COVER"])
        self.assertIn("-300 元", ev_sstop[0].message)
        self.assertIn("1,000 股", ev_sstop[0].message)
        self.assertIn("空單買進回補（停損出場）", ev_sstop[0].message)

        # 3. 同一部位已通知過 (key 在 notified_manual_keys) -> 不再重複洗版
        _, ev_dup = evaluate_signals(
            "2409", "友達", {"referencePrice": 24.05, "openPrice": 22.9, "avgPrice": 22.58},
            bars_short_stop, manual_positions=mp_short, notified_manual_keys={mp_short[0].key()},
        )
        self.assertEqual(ev_dup, [])

    def test_line_notify_toggle(self):
        import os
        from fubon_vwap_monitor import is_line_notify_enabled

        orig = os.environ.get("ENABLE_LINE_NOTIFY")
        try:
            os.environ.pop("ENABLE_LINE_NOTIFY", None)
            self.assertTrue(is_line_notify_enabled())
            os.environ["ENABLE_LINE_NOTIFY"] = "false"
            self.assertFalse(is_line_notify_enabled())
            os.environ["ENABLE_LINE_NOTIFY"] = "0"
            self.assertFalse(is_line_notify_enabled())
            os.environ["ENABLE_LINE_NOTIFY"] = "true"
            self.assertTrue(is_line_notify_enabled())
        finally:
            if orig is None:
                os.environ.pop("ENABLE_LINE_NOTIFY", None)
            else:
                os.environ["ENABLE_LINE_NOTIFY"] = orig


if __name__ == "__main__":
    unittest.main(verbosity=2)
