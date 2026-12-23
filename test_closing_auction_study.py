#!/usr/bin/env python3
"""closing_auction_study.py 單元測試：因果性（改 13:30 不影響特徵）、AUC/PR-AUC/Brier 與 L2 邏輯斯迴歸。"""

from __future__ import annotations

import unittest

from closing_auction_study import (
    _build_rows, brier_score, fit_logistic_l2, pr_auc, predict_proba, roc_auc,
)
from strategy_core import Candle


def _make_day(d: str, p20: float, p30: float) -> tuple[float, list[Candle]]:
    times = [
        "09:00", "09:15", "09:30", "09:45", "10:00", "10:30", "11:00", "11:30",
        "12:00", "12:30", "12:50", "13:00", "13:05", "13:10", "13:15", "13:20", "13:30",
    ]
    cs = []
    for t in times:
        px = p30 if t == "13:30" else (p20 if t == "13:20" else 20.0)
        cs.append(Candle(timestamp=f"{d}T{t}:00.000+08:00", open=px, high=px + 0.1, low=px - 0.1,
                         close=px, volume=100.0, date=d, time=t))
    return 20.0, cs


class TestClosingAuctionStudy(unittest.TestCase):
    def test_features_do_not_leak_1330_price(self):
        raw_a = {f"2026-01-{i:02d}": _make_day(f"2026-01-{i:02d}", 20.2, 20.2) for i in range(1, 15)}
        raw_b = dict(raw_a)
        # 只改最後一天 13:30 收盤價，該日的輸入特徵必須完全不變
        raw_b["2026-01-14"] = _make_day("2026-01-14", 20.2, 22.0)
        rows_a = _build_rows("2344", raw_a)
        rows_b = _build_rows("2344", raw_b)
        self.assertEqual(len(rows_a), len(rows_b))
        self.assertEqual(rows_a[-1].features, rows_b[-1].features)
        self.assertNotAlmostEqual(rows_a[-1].r_auc, rows_b[-1].r_auc)

    def test_metrics_and_logistic_regression(self):
        y = [0, 0, 1, 1]
        s = [0.1, 0.2, 0.8, 0.9]
        self.assertAlmostEqual(roc_auc(y, s), 1.0)
        self.assertAlmostEqual(pr_auc(y, s), 1.0)
        self.assertAlmostEqual(brier_score(y, [0.0, 0.0, 1.0, 1.0]), 0.0)
        # 平手測試
        self.assertAlmostEqual(roc_auc([0, 1], [0.5, 0.5]), 0.5)
        # 線性可分資料
        X = [[-2.0], [-1.5], [1.5], [2.0]]
        w = fit_logistic_l2(X, y, l2=0.5)
        probs = predict_proba(X, w)
        self.assertLess(probs[0], 0.2)
        self.assertGreater(probs[3], 0.8)


if __name__ == "__main__":
    unittest.main()
