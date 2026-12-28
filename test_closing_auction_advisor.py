#!/usr/bin/env python3
"""closing_auction_advisor.py 單元測試（特徵一致性、缺歷史降級、尾部機率截斷、訊息格式）。"""

from __future__ import annotations

import unittest

from closing_auction_advisor import (
    AuctionAdvice, MAX_CALIBRATED_BIG_PROB, build_live_features,
    format_auction_advisory, score_symbol_auction,
)
from closing_auction_study import FEATURE_NAMES
from strategy_core import Candle


def _candles(d: str = "2026-12-23") -> list[Candle]:
    times = [
        "09:00", "09:15", "09:30", "09:45", "10:00", "10:30", "11:00", "11:30",
        "12:00", "12:30", "12:50", "13:00", "13:05", "13:10", "13:15", "13:20",
    ]
    cs = []
    for i, t in enumerate(times):
        px = 100.0 + (0.5 if t >= "13:10" else 0.0)
        cs.append(Candle(timestamp=f"{d}T{t}:00.000+08:00", open=px, high=px + 0.5, low=px - 0.5,
                         close=px, volume=100.0 + i, date=d, time=t))
    return cs


def _dummy_model(dir_w0: float = 0.0, vol_w0: float = 2.0) -> dict:
    n = len(FEATURE_NAMES)
    return {
        "feature_names": FEATURE_NAMES,
        "dir_model": {"means": [0.0] * n, "stds": [1.0] * n, "weights": [dir_w0] + [0.0] * n},
        "vol_model": {"means": [0.0] * n, "stds": [1.0] * n, "weights": [vol_w0] + [0.0] * n},
    }


class TestClosingAuctionAdvisor(unittest.TestCase):
    def test_build_live_features_without_prior_uses_fallback(self):
        cs = _candles()
        fb = [0.123] * len(FEATURE_NAMES)
        res = build_live_features(cs, 100.0, as_of_date="2026-12-23", prior=None, fallback_means=fb)
        self.assertIsNotNone(res)
        feats, p_now, _, _ = res
        self.assertEqual(len(feats), len(FEATURE_NAMES))
        self.assertAlmostEqual(p_now, 100.5)
        self.assertAlmostEqual(feats[FEATURE_NAMES.index("prev_abs_r_auc")], 0.123)

    def test_score_caps_extreme_vol_probability(self):
        # vol_w0 = 2.0 -> sigmoid(2.0) = 0.88 >> 0.10，應被校準截斷在 MAX_CALIBRATED_BIG_PROB
        adv = score_symbol_auction(
            "9999", _candles(), 100.0, _dummy_model(dir_w0=-1.0, vol_w0=2.0),
            as_of_date="2026-12-23", use_local_prior=False,
        )
        self.assertIsNotNone(adv)
        self.assertGreater(adv.p_big_raw, 0.8)
        self.assertAlmostEqual(adv.p_big_cal, MAX_CALIBRATED_BIG_PROB)
        self.assertFalse(adv.has_prior_history)
        self.assertGreater(adv.p_down, 0.7)

    def test_format_advisory_prioritizes_held_and_directions(self):
        advs = [
            AuctionAdvice("2344", "2026-12-23", 105.0, 0.28, 0.72, 0.08, 0.08, True, False, False),
            AuctionAdvice("2303", "2026-12-23", 86.0, 0.70, 0.30, 0.02, 0.02, True, False, False),
            AuctionAdvice("2892", "2026-12-23", 28.0, 0.50, 0.50, 0.01, 0.01, False, False, False),
        ]
        msg = format_auction_advisory(advs, manual_symbols={"2344"})
        self.assertIsNotNone(msg)
        self.assertIn("📌持股 2344", msg)
        self.assertIn("13:24 前先賣", msg)
        self.assertIn("13:24 前先買", msg)
        self.assertIn("甩尾≥1%約 8.0%", msg)
        self.assertIn("另有 1 檔觀察股", msg)
        self.assertIn("不可作獨立進場訊號", msg)

    def test_format_advisory_returns_none_when_all_neutral(self):
        advs = [AuctionAdvice("2892", "2026-12-23", 28.0, 0.52, 0.48, 0.02, 0.02, True, False, False)]
        self.assertIsNone(format_auction_advisory(advs, manual_symbols=set()))


if __name__ == "__main__":
    unittest.main()
