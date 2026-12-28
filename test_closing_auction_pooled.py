#!/usr/bin/env python3
"""closing_auction_pooled.py 單元測試：日期切分無同日洩漏、快速 IRLS 與原版收斂一致。"""

from __future__ import annotations

import unittest

from closing_auction_pooled import daily_t_stat, fit_logistic_l2_fast, split_by_date_rows
from closing_auction_study import AuctionRow, fit_logistic_l2


class TestClosingAuctionPooled(unittest.TestCase):
    def test_split_by_date_keeps_same_day_together(self):
        rows = []
        for d in range(1, 11):
            ds = f"2026-01-{d:02d}"
            for sym in ("2344", "2303"):
                rows.append(AuctionRow(sym, ds, 20.0, 20.1, 100.0, 1000.0, 0.005, [0.0, 1.0]))
        is_r, oos_r, sp = split_by_date_rows(rows, frac=0.6)
        self.assertEqual(sp, "2026-01-07")
        is_dates = {r.date for r in is_r}
        oos_dates = {r.date for r in oos_r}
        self.assertTrue(is_dates.isdisjoint(oos_dates))
        self.assertEqual(len(is_r), 12)
        self.assertEqual(len(oos_r), 8)

    def test_fast_irls_matches_reference(self):
        X = [[-2.0, 0.5], [-1.0, -0.5], [1.0, 0.2], [2.0, -0.3], [0.5, 1.5], [-0.5, -1.5]]
        y = [0, 0, 1, 1, 1, 0]
        w_ref = fit_logistic_l2(X, y, l2=2.0)
        w_fast = fit_logistic_l2_fast(X, y, l2=2.0)
        for a, b in zip(w_ref, w_fast):
            self.assertAlmostEqual(a, b, places=4)

    def test_daily_t_stat(self):
        rows = [
            AuctionRow("A", "2026-01-01", 20, 20, 1, 10, 0, []),
            AuctionRow("B", "2026-01-01", 20, 20, 1, 10, 0, []),
            AuctionRow("A", "2026-01-02", 20, 20, 1, 10, 0, []),
            AuctionRow("B", "2026-01-02", 20, 20, 1, 10, 0, []),
            AuctionRow("A", "2026-01-03", 20, 20, 1, 10, 0, []),
            AuctionRow("B", "2026-01-03", 20, 20, 1, 10, 0, []),
        ]
        t_val, n_d = daily_t_stat(rows, [100, 100, -100, -100, 100, 100])
        self.assertEqual(n_d, 3)
        # daily=[200, -200, 200]: mean=200/3, sample sd=400/sqrt(3), t = (200/3)/(400/3) = 0.5
        self.assertAlmostEqual(t_val, 0.5, places=6)


if __name__ == "__main__":
    unittest.main()
