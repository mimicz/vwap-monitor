#!/usr/bin/env python3
"""
fubon_stock_screener.py 與 watchlist 串接邏輯單元測試（無外部連線）
"""

from __future__ import annotations

import logging
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

from fubon_stock_screener import (
    TZ_TAIPEI,
    Candidate,
    ScreenerConfig,
    format_report,
    is_eligible_ticker,
    load_watchlist_file,
    run_intraday_screen,
    save_watchlist_file,
)
from fubon_vwap_monitor import resolve_watchlist


class FakeSnapshot:
    def __init__(self, items):
        self._items = items

    def quotes(self, market="TSE"):
        return {"market": market, "data": self._items}


class FakeRestStock:
    def __init__(self, items):
        self.snapshot = FakeSnapshot(items)


class TestScreenerAndIntegration(unittest.TestCase):
    def test_is_eligible_ticker(self):
        cfg = ScreenerConfig()
        # 預設：只限一般型 ETF（00 開頭，排除正2/反1 L/R 與一般上市個股）
        self.assertTrue(is_eligible_ticker("0050", cfg))
        self.assertTrue(is_eligible_ticker("00878", cfg))
        self.assertTrue(is_eligible_ticker("00919", cfg))
        self.assertTrue(is_eligible_ticker("00981A", cfg))
        self.assertTrue(is_eligible_ticker("00991A", cfg))
        self.assertTrue(is_eligible_ticker("00687B", cfg))
        self.assertFalse(is_eligible_ticker("00631L", cfg))
        self.assertFalse(is_eligible_ticker("00685L", cfg))
        self.assertFalse(is_eligible_ticker("00632R", cfg))
        self.assertFalse(is_eligible_ticker("00664R", cfg))
        self.assertFalse(is_eligible_ticker("00999X", cfg, name="測試台灣正2"))
        self.assertFalse(is_eligible_ticker("00998X", cfg, name="測試台灣反1"))
        self.assertFalse(is_eligible_ticker("3481", cfg))
        self.assertFalse(is_eligible_ticker("2330", cfg))
        self.assertEqual(cfg.min_price, 0.0)
        self.assertEqual(cfg.max_price, float("inf"))

        # 顯式允許槓反 ETF 或加入白名單時放行
        cfg_allow_lr = ScreenerConfig(exclude_leveraged_inverse=False)
        self.assertTrue(is_eligible_ticker("00631L", cfg_allow_lr))
        self.assertTrue(is_eligible_ticker("00632R", cfg_allow_lr))
        cfg_wl = ScreenerConfig(leveraged_etf_allowlist=("00631L",))
        self.assertTrue(is_eligible_ticker("00631L", cfg_wl))

        # 切回個股模式：僅保留一般上市 4 碼個股或白名單 ETF
        cfg_stocks = ScreenerConfig(etf_only=False)
        self.assertTrue(is_eligible_ticker("3481", cfg_stocks))
        self.assertFalse(is_eligible_ticker("00631L", cfg_stocks))
        self.assertFalse(is_eligible_ticker("0050", cfg_stocks))

        cfg_with_etf = ScreenerConfig(etf_only=False, leveraged_etf_allowlist=("00631L",))
        self.assertTrue(is_eligible_ticker("00631L", cfg_with_etf))  # 手動加入白名單才放行

    def test_run_intraday_screen_filters_and_scoring(self):
        cfg = ScreenerConfig(min_early_volume_lots=3000)
        pool = [
            Candidate("3704", "合勤控", prev_close=39.0, prev_volume_lots=25000),  # 合規
            Candidate("3481", "群創", prev_close=35.75, prev_volume_lots=80000),   # 大跌排除
            Candidate("2409", "友達", prev_close=26.0, prev_volume_lots=60000),    # 跳空 >= 3% 排除
            Candidate("2892", "第一金", prev_close=38.0, prev_volume_lots=40000),  # 量不足排除
            Candidate("9999", "飆股", prev_close=30.0, prev_volume_lots=30000),    # 漲幅 >= 6% 距漲停太近排除
        ]
        fake_rest = FakeRestStock([
            {"symbol": "3704", "openPrice": 39.2, "highPrice": 39.9, "lowPrice": 38.9, "lastPrice": 39.6, "tradeVolume": 5000},
            {"symbol": "3481", "openPrice": 34.9, "highPrice": 35.0, "lowPrice": 32.5, "lastPrice": 32.5, "tradeVolume": 19000},
            {"symbol": "2409", "openPrice": 26.85, "highPrice": 27.1, "lowPrice": 26.5, "lastPrice": 26.9, "tradeVolume": 9000},
            {"symbol": "2892", "openPrice": 38.1, "highPrice": 38.3, "lowPrice": 38.0, "lastPrice": 38.2, "tradeVolume": 1200},
            {"symbol": "9999", "openPrice": 30.5, "highPrice": 32.2, "lowPrice": 30.4, "lastPrice": 32.0, "tradeVolume": 8000},
        ])

        qualified = run_intraday_screen(pool, cfg, rest_stock=fake_rest)
        self.assertEqual([c.symbol for c in qualified], ["3704"])
        report = format_report(qualified, "intraday", cfg.top_n)
        self.assertIn("WATCHLIST=3704", report)

    def test_watchlist_file_freshness_and_monitor_resolve(self):
        logger = logging.getLogger("test_watchlist_resolve")
        with tempfile.TemporaryDirectory() as tmpdir:
            wl_path = Path(tmpdir) / "watchlist.txt"

            # 1. 今日名單 -> 正常載入並優先於 .env
            dt_today = datetime(2026, 12, 7, 9, 15, 10, tzinfo=TZ_TAIPEI)
            save_watchlist_file(["3704", "2892"], mode="intraday", path=wl_path, now_dt=dt_today)
            loaded, _ = load_watchlist_file(wl_path, expected_date="2026-12-07")
            self.assertEqual(loaded, ["3704", "2892"])

            syms, src = resolve_watchlist(
                cli_watchlist="",
                watchlist_file=str(wl_path),
                env_watchlist="3481,2409",
                today_str="2026-12-07",
                logger=logger,
            )
            self.assertEqual(syms, ["3704", "2892"])
            self.assertIn("watchlist.txt", src)

            # 2. 過期（昨日）名單 -> 自動略過並退回 .env
            syms_stale, src_stale = resolve_watchlist(
                cli_watchlist="",
                watchlist_file=str(wl_path),
                env_watchlist="3481,2409",
                today_str="2026-12-08",
                logger=logger,
            )
            self.assertEqual(syms_stale, ["3481", "2409"])
            self.assertIn(".env", src_stale)

            # 3. 命令列 --watchlist 最高優先
            syms_cli, _ = resolve_watchlist(
                cli_watchlist="00631L",
                watchlist_file=str(wl_path),
                env_watchlist="3481,2409",
                today_str="2026-12-07",
                logger=logger,
            )
            self.assertEqual(syms_cli, ["00631L"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
