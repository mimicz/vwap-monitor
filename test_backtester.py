#!/usr/bin/env python3
"""
fubon_vwap_backtester.py 單元測試（涵蓋 demo、真實量 VWAP、歷史 API 昨收推算、CSV 匯出入與成本試算）
"""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from fubon_vwap_backtester import (
    Bar,
    StrategyConfig,
    backtest_single_day,
    build_demo_datasets,
    compute_vwap_for_day,
    export_results_csv,
    fetch_bars_with_rest_stock,
    load_bars_from_csv,
)


class FakeAPIError(Exception):
    def __init__(self, msg: str, status_code: int):
        super().__init__(msg)
        self.status_code = status_code


class FakeHistorical:
    def __init__(self):
        self.calls = []
        self._fail_once = True

    def candles(self, **params):
        self.calls.append(dict(params))
        if self._fail_once and params.get("timeframe") == "5":
            self._fail_once = False
            raise FakeAPIError("Rate limited", status_code=429)

        if params.get("timeframe") == "D":
            # 驗證日 K 起始日已往前推 14 天，能涵蓋前一個交易日 2026-12-02
            return {
                "data": [
                    {"date": "2026-12-01", "close": 35.50},
                    {"date": "2026-12-02", "close": 36.00},
                    {"date": "2026-12-03", "close": 37.50},
                ]
            }

        # 單日 5 分 K（2026-12-03 跳空開高至 37.20，對昨收 36.00 為 +3.33%）
        return {
            "data": [
                {"date": "2026-12-03T09:00:00.000+08:00", "open": 37.20, "high": 37.40, "low": 37.00, "close": 37.10, "volume": 1000, "average": 37.20},
                {"date": "2026-12-03T09:05:00.000+08:00", "open": 37.10, "high": 37.20, "low": 36.90, "close": 36.95, "volume": 1000, "average": 37.05},
            ]
        }


class FakeRestStock:
    def __init__(self):
        self.historical = FakeHistorical()


class TestBacktester(unittest.TestCase):
    def test_demo_and_cost_rate_comparison(self):
        datasets = build_demo_datasets()
        cfg_default = StrategyConfig(cost_rate=0.004)
        cfg_discount = StrategyConfig(cost_rate=0.0024)

        cost_default = 0.0
        cost_discount = 0.0
        all_rules = set()
        for label, _, ref_p, bars in datasets:
            # 深拷貝避免 vwap 被覆寫互相干擾
            bars1 = [Bar(**vars(b)) for b in bars]
            bars2 = [Bar(**vars(b)) for b in bars]
            sigs1, trs1 = backtest_single_day(label, bars1, ref_p, cfg_default)
            sigs2, trs2 = backtest_single_day(label, bars2, ref_p, cfg_discount)
            self.assertGreater(len(sigs1), 0)
            self.assertEqual(len(sigs1), len(sigs2))
            all_rules.update(s.rule for s in sigs1)
            cost_default += sum(t.cost for t in trs1)
            cost_discount += sum(t.cost for t in trs2)

        # 確認新版 A級 / B級 起漲標籤與 3 折手續費確實降低交易成本
        self.assertIn("A級｜出量突破早盤高點", all_rules)
        self.assertIn("B級｜回踩均價線轉強", all_rules)
        self.assertLess(cost_discount, cost_default)

    def test_fetch_bars_fubon_single_day_prev_close_and_retry(self):
        fake_rest = FakeRestStock()
        # 將退避時間縮短以便快速測試
        import fubon_vwap_backtester as bt
        orig_sleep = bt.time.sleep
        bt.time.sleep = lambda _: None
        try:
            day_map = fetch_bars_with_rest_stock(fake_rest, "3481", "2026-12-03", "2026-12-03")
        finally:
            bt.time.sleep = orig_sleep

        self.assertIn("2026-12-03", day_map)
        ref_price, bars = day_map["2026-12-03"]
        # 關鍵：單日回測也必須正確抓到前一日收盤價 36.00，而非當日開盤 37.20
        self.assertEqual(ref_price, 36.00)
        self.assertEqual(len(bars), 2)
        # 確認日 K 查詢起始日有往前推 14 天
        daily_calls = [c for c in fake_rest.historical.calls if c.get("timeframe") == "D"]
        self.assertEqual(daily_calls[0]["from"], "2026-11-19")
        self.assertEqual(daily_calls[0]["sort"], "asc")

    def test_real_volume_vwap_and_csv_roundtrip(self):
        # 1. 有官方累計 average（富邦 5 分 K）：直接採用
        bars_official = [
            Bar("2026-12-03", "09:00", 38.8, 39.15, 37.65, 37.75, 7452, 38.12),
            Bar("2026-12-03", "09:05", 37.7, 38.0, 37.2, 37.3, 3983, 37.96),
        ]
        compute_vwap_for_day(bars_official)
        self.assertAlmostEqual(bars_official[1].vwap, 37.96, places=3)

        # 2. 無 average 但有真實量（本機 OHLCV CSV）：以 (H+L+C)/3 加權成交量累計計算
        bars = [
            Bar("2026-12-03", "09:00", 30.0, 31.0, 29.0, 30.0, 1000, 0.0),
            Bar("2026-12-03", "09:05", 30.0, 33.0, 31.0, 32.0, 3000, 0.0),
        ]
        compute_vwap_for_day(bars)
        # (30.0*1000 + 32.0*3000) / 4000 = 31.5
        self.assertAlmostEqual(bars[1].vwap, 31.5, places=3)

        with tempfile.TemporaryDirectory() as tmpdir:
            csv_in = Path(tmpdir) / "sample.csv"
            with csv_in.open("w", newline="", encoding="utf-8-sig") as fp:
                w = csv.writer(fp)
                w.writerow(["timestamp", "open", "high", "low", "close", "volume"])
                w.writerow(["2026-12-03T09:00:00", 30.0, 30.5, 29.8, 30.2, 1000])
                w.writerow(["2026-12-03T09:05:00", 30.2, 31.2, 30.2, 31.0, 3000])

            loaded = load_bars_from_csv(str(csv_in), ref_price=30.0)
            self.assertIn("2026-12-03", loaded)
            self.assertEqual(len(loaded["2026-12-03"][1]), 2)

            # 驗證 export_results_csv 同時產出訊號 CSV 與交易 CSV
            datasets = build_demo_datasets()
            _, _, ref_p, demo_bars = datasets[1]
            sigs, trs = backtest_single_day("2892", demo_bars, ref_p, StrategyConfig())
            out_csv = Path(tmpdir) / "backtest.csv"
            export_results_csv(str(out_csv), sigs, trs)
            self.assertTrue(out_csv.exists())
            self.assertTrue((Path(tmpdir) / "backtest_trades.csv").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
