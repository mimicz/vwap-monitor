#!/usr/bin/env python3
"""ETF 多週期研究腳本的資料處理測試：K 線標籤、除權息／分割、海外型 ETF 無漲跌幅限制。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import etf_multitf_ml as m
import fetch_twse_events as fe


def bars(date: str, minutes, price: float, volume: float = 10.0, ref: float = 0.0) -> pd.DataFrame:
    """指定分鐘（自 09:00 起算）的固定價 1 分 K，並附 13:30 收盤集合競價。"""
    idx = list(minutes) + [270]
    return pd.DataFrame({
        "date": date,
        "time": [f"{9 + i // 60:02d}:{i % 60:02d}" for i in idx],
        "min_idx": np.array(idx, dtype=np.int32),
        "open": price, "high": price, "low": price, "close": price,
        "volume": volume, "ref_price": ref or price,
    })


def days(n: int):
    return [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-06-01", periods=n)]


class ResampleLabelTest(unittest.TestCase):
    def test_bucket_label_is_bucket_start_when_first_minute_missing(self):
        df = bars("2026-06-01", [0, 1, 7, 8], 10.0)          # 09:05、09:06 無成交
        out = m.resample_day_symbol(df, 5)
        self.assertEqual(list(out["time"]), ["09:00", "09:05", "13:30"])
        self.assertEqual(list(out["min_idx"]), [0, 5, 270])


class ApplyEventsTest(unittest.TestCase):
    def setUp(self):
        self.raw = {"00662": pd.concat([
            bars("2026-11-16", [0, 1], 117.8),
            bars("2026-11-17", [0, 1], 23.56, ref=117.8),
        ], ignore_index=True)}
        self.events = {"ref": {"00662": {"2026-11-17": [117.8, 23.56]}},
                       "split": {"00662": {"2026-11-17": 5.0}}}

    def _day(self, d, col):
        df = m.apply_events(self.raw, self.events)["00662"]
        return df.loc[df["date"] == d, col].iloc[0]

    def test_ref_price_uses_official_reference_on_event_day(self):
        self.assertAlmostEqual(self._day("2026-11-17", "ref_price"), 23.56)

    def test_traded_prices_are_left_untouched(self):
        self.assertAlmostEqual(self._day("2026-11-16", "close"), 117.8)

    def test_pre_event_days_get_back_adjust_factors(self):
        self.assertAlmostEqual(self._day("2026-11-16", "px_adj"), 0.2)
        self.assertAlmostEqual(self._day("2026-11-16", "vol_adj"), 5.0)

    def test_event_day_itself_is_not_scaled(self):
        self.assertAlmostEqual(self._day("2026-11-17", "px_adj"), 1.0)
        self.assertAlmostEqual(self._day("2026-11-17", "vol_adj"), 1.0)

    def test_dividend_does_not_scale_volume(self):
        ev = {"ref": {"00662": {"2026-11-17": [117.8, 115.0]}}, "split": {}}
        df = m.apply_events(self.raw, ev)["00662"]
        self.assertAlmostEqual(df["vol_adj"].iloc[0], 1.0)
        self.assertAlmostEqual(df["px_adj"].iloc[0], 115.0 / 117.8)


class SplitFeatureTest(unittest.TestCase):
    """經濟價值不變的 1 拆 5：跨日特徵不應出現 -80% 的假訊號。"""

    @classmethod
    def setUpClass(cls):
        ds = days(30)
        split_day = ds[24]
        parts = []
        for i, d in enumerate(ds):
            post = i >= 24
            ref = 100.0 if i == 24 else (20.0 if post else 100.0)
            parts.append(bars(d, range(40), 20.0 if post else 100.0, volume=50.0 if post else 10.0, ref=ref))
        raw = {"00662": pd.concat(parts, ignore_index=True)}
        ev = {"ref": {"00662": {split_day: [100.0, 20.0]}}, "split": {"00662": {split_day: 5.0}}}
        adj = m.apply_events(raw, ev)["00662"]
        f = m.build_symbol_features("00662", m.resample_day_symbol(adj, 5), 5)
        cls.on_split = f[f["date"] == split_day].iloc[2]
        cls.after = f[f["date"] == ds[26]].iloc[2]

    def test_gap_pct_on_split_day(self):
        self.assertAlmostEqual(self.on_split["gap_pct"], 0.0, places=4)

    def test_prev_5d_ret_after_split(self):
        self.assertAlmostEqual(self.after["prev_5d_ret"], 0.0, places=4)

    def test_prev_ma20_dist_after_split(self):
        self.assertAlmostEqual(self.after["prev_ma20_dist"], 0.0, places=4)

    def test_rvol_same_time_after_split(self):
        self.assertAlmostEqual(self.after["rvol_same_time"], 1.0, places=4)


class PanelPrecisionTest(unittest.TestCase):
    def test_volume_ratio_just_below_threshold_is_not_rounded_up(self):
        """量比 15/10 因分母加 1e-9 略小於 1.5；面板若轉成 float32 會被進位而誤觸發規則。"""
        df = bars("2026-06-01", range(40), 10.0)
        df.loc[30, "volume"] = 15.0
        raw = m.apply_events({"0050": df}, {"ref": {}, "split": {}})
        panel = m.build_panel_for_tf(raw, 1)
        self.assertLess(float(panel.loc[30, "vol_ratio_10b"]), 1.5)


class PriceLimitTest(unittest.TestCase):
    """國外成分 ETF 沒有 10% 漲跌幅限制，超過 +10% 的單一價 K 棒仍可成交。"""

    def _short(self, sym):
        df = bars("2026-11-24", range(30), 12.0, ref=10.0)
        df["symbol"] = sym
        return m.compute_outcomes_panel(df, side=-1, tp_pct=None, sl_pct=None, max_hold_min=None, slip_ticks=0.0)

    def test_overseas_etf_is_not_treated_as_limit_locked(self):
        self.assertTrue(np.isfinite(self._short("009828")).any())

    def test_domestic_etf_is_still_limit_locked(self):
        self.assertFalse(np.isfinite(self._short("0050")).any())


class ParseEventsTest(unittest.TestCase):
    def test_parse_twse_payloads(self):
        ex = {"data": [["115年11月17日", "00892", "富邦台灣半導體", "34.17", "30.17", "4.0"],
                       ["115年11月17日", "2330", "台積電", "1,000.00", "990.00", "10"]]}
        split = {"data": [["115/11/17", "00662", "富邦NASDAQ", "分割", "117.80", "23.56"]]}
        fund = [{"基金代號": "00662", "是否包含國外成分股": "是"}, {"基金代號": "00892", "是否包含國外成分股": "否"}]
        ev = fe.parse_events(ex, split, fund, {"00662", "00892"})
        self.assertEqual(ev["ref"], {"00892": {"2026-11-17": [34.17, 30.17]}, "00662": {"2026-11-17": [117.8, 23.56]}})
        self.assertEqual(ev["split"], {"00662": {"2026-11-17": 5.0}})
        self.assertEqual(ev["overseas"], ["00662"])


if __name__ == "__main__":
    unittest.main()
