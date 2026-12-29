#!/usr/bin/env python3
"""reconcile_fills.py 單元測試（純運算，不連線）。"""

from __future__ import annotations

import unittest

import reconcile_fills as rc


def F(date, time, symbol, side, price, qty, order_type="Stock"):
    """模擬 logs/fills_fubon.csv 的一列（讀檔後都是字串）。"""
    return {"date": date, "filled_time": time, "stock_no": symbol, "buy_sell": side,
            "order_type": order_type, "filled_price": str(price), "filled_avg_price": str(price),
            "filled_qty": str(qty), "order_no": "o1", "filled_no": time}


def S(logged_at, symbol, direction, signal_type, close):
    return {"logged_at": logged_at, "symbol": symbol, "direction": direction,
            "signal_type": signal_type, "close": str(close)}


class TestBuildTrips(unittest.TestCase):
    def test_long_round_trip_with_scaled_entries(self):
        fills = [F("2026-12-14", "09:11:21.506", "2409", "Buy", 23.05, 1000),
                 F("2026-12-14", "09:11:21.506", "2409", "Buy", 23.05, 1000),
                 F("2026-12-14", "09:18:20.928", "2409", "Buy", 22.85, 1000),
                 F("2026-12-14", "09:18:20.928", "2409", "Buy", 22.90, 1000),
                 F("2026-12-14", "09:34:21.172", "2409", "Sell", 22.70, 4000)]
        trips, skipped = rc.build_trips(fills)
        self.assertEqual(len(trips), 1)
        t = trips[0]
        self.assertEqual((t.side, t.shares, t.residual), ("LONG", 4000, 0))
        self.assertAlmostEqual(t.entry_avg, 22.9625)
        self.assertAlmostEqual(t.exit_avg, 22.70)
        self.assertAlmostEqual(t.gross, -1050.0)
        self.assertEqual((t.entry_time, t.exit_time), ("09:11:21", "09:34:21"))

    def test_short_first_and_odd_lot_is_excluded(self):
        fills = [F("2026-12-11", "09:54:59.578", "2409", "Sell", 22.30, 1000, "DayTrade"),
                 F("2026-12-11", "09:57:30.776", "2409", "Sell", 22.35, 100),
                 F("2026-12-11", "11:45:25.356", "2409", "Buy", 22.50, 1000)]
        trips, skipped = rc.build_trips(fills)
        self.assertEqual(skipped, 1)
        self.assertEqual(len(trips), 1)
        t = trips[0]
        self.assertEqual((t.side, t.shares, t.residual), ("SHORT", 1000, 0))
        self.assertAlmostEqual(t.gross, -200.0)

    def test_overnight_leftover_is_reported_as_residual(self):
        fills = [F("2025-11-19", "09:11:00.000", "2515", "Buy", 15.63, 5000),
                 F("2025-11-19", "13:18:00.000", "2515", "Sell", 15.20, 1000)]
        trips, _ = rc.build_trips(fills)
        self.assertEqual((trips[0].shares, trips[0].residual), (1000, 4000))

    def test_position_flip_splits_into_two_trips(self):
        fills = [F("2026-12-01", "09:00:00.000", "1234", "Buy", 10.0, 2000),
                 F("2026-12-01", "10:00:00.000", "1234", "Sell", 10.5, 3000),
                 F("2026-12-01", "11:00:00.000", "1234", "Buy", 10.2, 1000)]
        trips, _ = rc.build_trips(fills)
        self.assertEqual([(t.side, t.shares) for t in trips], [("LONG", 2000), ("SHORT", 1000)])
        self.assertAlmostEqual(trips[0].gross, 1000.0)
        self.assertAlmostEqual(trips[1].gross, 300.0)

    def test_two_round_trips_same_day(self):
        fills = [F("2026-12-02", "09:30:00.000", "3481", "Buy", 20.0, 2000),
                 F("2026-12-02", "10:00:00.000", "3481", "Sell", 20.2, 2000),
                 F("2026-12-02", "11:00:00.000", "3481", "Buy", 20.1, 1000),
                 F("2026-12-02", "12:00:00.000", "3481", "Sell", 20.0, 1000)]
        trips, _ = rc.build_trips(fills)
        self.assertEqual(len(trips), 2)

    def test_buy_only_day_is_not_a_trip(self):
        trips, _ = rc.build_trips([F("2026-11-16", "10:33:07.842", "00922", "Buy", 36.07, 2000)])
        self.assertEqual(trips, [])


class TestCosts(unittest.TestCase):
    def test_long_stock_costs_with_discount(self):
        trips, _ = rc.build_trips([F("2026-12-14", "09:11:00.000", "2409", "Buy", 22.9625, 4000),
                                   F("2026-12-14", "09:34:00.000", "2409", "Sell", 22.70, 4000)])
        t = rc.apply_costs(trips[0], commission_discount=0.3)
        self.assertEqual((t.commission, t.tax), (39 + 38, 136))
        self.assertAlmostEqual(t.net, -1050.0 - 77 - 136)

    def test_short_tax_on_sell_side_and_min_commission(self):
        trips, _ = rc.build_trips([F("2026-12-11", "09:54:00.000", "2409", "Sell", 22.30, 1000),
                                   F("2026-12-11", "11:45:00.000", "2409", "Buy", 22.50, 1000)])
        t = rc.apply_costs(trips[0], commission_discount=0.3)
        self.assertEqual((t.commission, t.tax), (40, 33))
        self.assertAlmostEqual(t.net, -273.0)

    def test_tax_rate_by_symbol(self):
        self.assertEqual(rc.tax_rate("2409"), 0.0015)
        self.assertEqual(rc.tax_rate("00923"), 0.001)
        self.assertEqual(rc.tax_rate("00679B"), 0.0)


class TestSignalAlignment(unittest.TestCase):
    def setUp(self):
        trips, _ = rc.build_trips([F("2026-12-07", "10:13:30.123", "2610", "Buy", 21.35, 1000),
                                   F("2026-12-07", "13:24:00.000", "2610", "Sell", 21.16, 1000)])
        self.trip = trips[0]

    def test_matches_latest_same_direction_signal_before_entry(self):
        sigs = [S("2026-12-07 09:50:05", "2610", "LONG", "舊訊號", 21.20),
                S("2026-12-07 10:10:05", "2610", "LONG", "回踩均價線轉強", 21.30),
                S("2026-12-07 10:12:05", "2610", "SHORT", "反彈不過均價線續殺", 21.25),
                S("2026-12-07 10:15:05", "2610", "LONG", "之後的訊號", 21.40)]
        t = rc.align_signal(self.trip, sigs, window_min=30)
        self.assertEqual(t.signal_type, "回踩均價線轉強")
        self.assertEqual(t.delay_s, 205)
        self.assertAlmostEqual(t.slip_pct, (21.35 - 21.30) / 21.30 * 100)
        self.assertAlmostEqual(t.slip_ticks, 1.0)

    def test_no_signal_outside_window(self):
        t = rc.align_signal(self.trip, [S("2026-12-07 09:00:05", "2610", "LONG", "太早", 21.0)], window_min=30)
        self.assertEqual(t.signal_type, "")

    def test_short_slippage_positive_when_sold_below_signal(self):
        trips, _ = rc.build_trips([F("2026-12-11", "09:54:59.578", "2409", "Sell", 22.30, 1000),
                                   F("2026-12-11", "11:45:25.356", "2409", "Buy", 22.50, 1000)])
        t = rc.align_signal(trips[0], [S("2026-12-11 09:50:05", "2409", "SHORT", "反彈不過均價線續殺", 22.35)],
                            window_min=30)
        self.assertAlmostEqual(t.slip_ticks, 1.0)
        self.assertGreater(t.slip_pct, 0)

    def test_etf_slippage_uses_etf_tick_size(self):
        trips, _ = rc.build_trips([F("2026-12-29", "09:25:49.582", "00991A", "Buy", 11.30, 1000),
                                   F("2026-12-29", "10:54:05.364", "00991A", "Sell", 11.41, 1000)])
        t = rc.align_signal(trips[0], [S("2026-12-29 09:25:11", "00991A", "LONG", "A級｜出量突破早盤高點", 11.29)],
                            window_min=30)
        self.assertAlmostEqual(t.slip_ticks, 1.0)

    def test_category(self):
        self.assertEqual(rc.signal_category("2026-12-01", "", "2026-12-07"), "推播紀錄之前")
        self.assertEqual(rc.signal_category("2026-12-08", "", "2026-12-07"), "無對應推播")
        self.assertEqual(rc.signal_category("2026-12-08", "回踩均價線轉強", "2026-12-07"), "有對應推播")


class TestSummary(unittest.TestCase):
    def _trips(self, nets_by_day):
        out = []
        for day, nets in nets_by_day.items():
            for n in nets:
                t = rc.Trip(date=day, symbol="2409", side="LONG", entry_time="09:30:00", exit_time="10:00:00",
                            shares=1000, entry_avg=20.0, exit_avg=20.0)
                t.net = float(n)
                out.append(t)
        return out

    def test_core_statistics(self):
        m = rc.summarize(self._trips({"2026-12-01": [1000, -500, -3600, 200]}), max_loss=3500, daily_limit=10000)
        self.assertEqual(m["n"], 4)
        self.assertAlmostEqual(m["win_rate"], 0.5)
        self.assertAlmostEqual(m["avg_win"], 600)
        self.assertAlmostEqual(m["avg_loss"], 2050)
        self.assertAlmostEqual(m["be_win_rate"], 2050 / 2650)
        self.assertAlmostEqual(m["expectancy"], -725)
        self.assertEqual(m["max_loss"], -3600)
        self.assertEqual(m["trade_limit_breaches"], 1)

    def test_counts_entries_before_observation_window_ends(self):
        ts = self._trips({"2026-12-02": [-100, 200]})
        ts[0].entry_time = "09:10:24"
        m = rc.summarize(ts, max_loss=3500, daily_limit=10000, entry_start="09:20")
        self.assertEqual(m["early_entries"], 1)

    def test_daily_loss_limit_breaches(self):
        m = rc.summarize(self._trips({"2026-12-01": [-6000, -5000], "2026-12-02": [-9000]}),
                         max_loss=3500, daily_limit=10000)
        self.assertEqual(m["daily_limit_breaches"], 1)


if __name__ == "__main__":
    unittest.main()
