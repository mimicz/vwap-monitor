#!/usr/bin/env python3
"""
fubon_vwap_monitor.py 核心邏輯單元測試（不連線外部 API、不發送真實 LINE 推播）
"""

from __future__ import annotations

import csv
import tempfile
import unittest
from datetime import date, datetime
from pathlib import Path

from fubon_vwap_monitor import (
    TZ_TAIPEI,
    Candle,
    append_signals_to_csv,
    call_with_retry,
    evaluate_signals,
    extract_hhmm,
    is_trading_day,
    parse_candles_with_vwap,
    round_up_tw_tick,
    select_completed_candles,
)


class FakeAPIError(Exception):
    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code
        self.response_text = message


def make_bar(
    hhmm: str,
    o: float,
    h: float,
    l: float,
    c: float,
    v: float,
    vwap: float,
) -> Candle:
    return Candle(
        timestamp=f"2026-12-03T{hhmm}:00.000+08:00",
        open=o,
        high=h,
        low=l,
        close=c,
        volume=v,
        average=(h + l + c) / 3.0,
        vwap=vwap,
    )


class TestMonitorLogic(unittest.TestCase):
    def test_parse_candles_with_vwap(self):
        # 1. 有富邦官方累計 average 時，應直接採用官方累計 VWAP（不可二次加權平均）
        raw_official = [
            {"date": "2026-12-03T09:00:00.000+08:00", "open": 38.8, "high": 39.15, "low": 37.65, "close": 37.75, "volume": 7452, "average": 38.12},
            {"date": "2026-12-03T09:05:00.000+08:00", "open": 37.7, "high": 38.0, "low": 37.2, "close": 37.3, "volume": 3983, "average": 37.96},
        ]
        candles_official = parse_candles_with_vwap(raw_official)
        self.assertEqual(len(candles_official), 2)
        self.assertAlmostEqual(candles_official[0].vwap, 38.12, places=3)
        self.assertAlmostEqual(candles_official[1].vwap, 37.96, places=3)
        self.assertEqual(extract_hhmm(candles_official[1].timestamp), "09:05")

        # 2. 無 average 時，退回以每根典型價 (H+L+C)/3 乘以成交量累計計算 VWAP
        raw_no_avg = [
            {"date": "2026-12-03T09:00:00.000+08:00", "open": 30.0, "high": 31.0, "low": 29.0, "close": 30.0, "volume": 1000},
            {"date": "2026-12-03T09:05:00.000+08:00", "open": 30.0, "high": 33.0, "low": 31.0, "close": 32.0, "volume": 3000},
        ]
        candles_fallback = parse_candles_with_vwap(raw_no_avg)
        # tp0 = 30.0 (vol 1000), tp1 = 32.0 (vol 3000) -> (30*1000 + 32*3000)/4000 = 31.5
        self.assertAlmostEqual(candles_fallback[0].vwap, 30.0, places=3)
        self.assertAlmostEqual(candles_fallback[1].vwap, 31.5, places=3)

    def test_select_completed_candles(self):
        bars = [
            make_bar("09:15", 30.0, 30.5, 29.8, 30.2, 1000, 30.1),
            make_bar("09:20", 30.2, 30.6, 30.1, 30.5, 1100, 30.2),
            make_bar("09:25", 30.5, 30.5, 30.4, 30.45, 50, 30.21),
        ]
        # 09:25:05 應該剔除剛開的 09:25 K 棒
        dt_intraday = datetime(2026, 12, 3, 9, 25, 5, tzinfo=TZ_TAIPEI)
        completed = select_completed_candles(bars, dt_intraday)
        self.assertEqual(len(completed), 2)
        self.assertEqual(extract_hhmm(completed[-1].timestamp), "09:20")

        # 14:00 盤後不應剔除最後一根
        dt_after = datetime(2026, 12, 3, 14, 0, 5, tzinfo=TZ_TAIPEI)
        completed_after = select_completed_candles(bars, dt_after)
        self.assertEqual(len(completed_after), 3)

    def test_long_signal_a_and_b_grading_and_exclusive(self):
        quote = {"referencePrice": 30.0, "openPrice": 30.2, "avgPrice": 30.4}
        # 1. 同時符合回踩與突破早盤高點時，只回傳「A級｜出量突破早盤高點」且文案為「A級起漲」
        bars_breakout = [
            make_bar("09:00", 30.2, 30.6, 30.1, 30.5, 1000, 30.3),
            make_bar("09:05", 30.5, 30.8, 30.4, 30.7, 1000, 30.4),
            make_bar("09:10", 30.7, 30.9, 30.5, 30.6, 1000, 30.45),
            make_bar("09:15", 30.6, 30.7, 30.4, 30.5, 1000, 30.45),
            make_bar("09:20", 30.5, 31.2, 30.5, 31.1, 2000, 30.60),  # 動態振幅 3.67%、收盤強、VWAP上揚
        ]
        ts, events = evaluate_signals("3481", "群創", quote, bars_breakout)
        self.assertIsNotNone(ts)
        self.assertEqual([ev.signal_type for ev in events], ["A級｜出量突破早盤高點"])
        self.assertIn("【A級起漲｜出量突破早盤高點】", events[0].message)
        self.assertNotIn("王牌", events[0].message)
        # 31.10 * 1.01 = 31.411 -> 進位至台股合法 0.05 檔位 31.45
        self.assertIn("停利預估價：31.45（+1.0%）", events[0].message)

        # 2. 未過早盤高 30.9、前一根守在 VWAP 之上回踩 -> 僅回傳「B級｜回踩均價線轉強」
        bars_pullback = [
            make_bar("09:00", 30.2, 30.9, 30.1, 30.5, 1000, 30.3),
            make_bar("09:05", 30.5, 30.8, 30.4, 30.7, 1000, 30.4),
            make_bar("09:10", 30.7, 30.8, 30.5, 30.6, 1000, 30.45),
            make_bar("09:15", 30.6, 30.65, 30.4, 30.5, 1000, 30.45),  # close >= vwap, low <= vwap*1.003
            make_bar("09:20", 30.5, 30.8, 30.5, 30.75, 1400, 30.50),  # 動態振幅 2.67%、收盤上緣0.83、實體0.81%
        ]
        _, events_pb = evaluate_signals("3481", "群創", quote, bars_pullback)
        self.assertEqual([ev.signal_type for ev in events_pb], ["B級｜回踩均價線轉強"])
        self.assertIn("【B級起漲｜回踩均價線轉強】", events_pb[0].message)
        # 30.75 * 1.01 = 31.0575 -> 進位至 31.10
        self.assertIn("停利預估價：31.10（+1.0%）", events_pb[0].message)
        self.assertIn("僅建議第一批試單", events_pb[0].message)
        self.assertEqual(round_up_tw_tick(33.65 * 1.01), 34.00)
        self.assertEqual(round_up_tw_tick(52.00 * 1.01), 52.60)

        # 3. 開啟 a_only=True 時，略過 B 級回踩訊號，只放行 A 級突破
        _, events_pb_aonly = evaluate_signals("3481", "群創", quote, bars_pullback, a_only=True)
        self.assertEqual(events_pb_aonly, [])
        _, events_bo_aonly = evaluate_signals("3481", "群創", quote, bars_breakout, a_only=True)
        self.assertEqual([ev.signal_type for ev in events_bo_aonly], ["A級｜出量突破早盤高點"])

    def test_long_upper_shadow_suppresses_long_signals(self):
        # 還原 2026-12-07 華航 (2610) 10:50 真實情境：爆量 5.1x 急拉至 21.35 壓回 21.25 留長上影線
        quote = {"referencePrice": 21.15, "openPrice": 21.15, "avgPrice": 21.23}
        bars = [
            make_bar("09:00", 21.15, 21.45, 21.10, 21.25, 1000, 21.25),
            make_bar("09:05", 21.25, 21.30, 21.20, 21.25, 300, 21.24),
            make_bar("09:10", 21.25, 21.25, 21.20, 21.20, 300, 21.24),
            make_bar("10:45", 21.20, 21.20, 21.20, 21.20, 300, 21.23),  # 前一根在 VWAP 下方 0.03
            make_bar("10:50", 21.20, 21.35, 21.20, 21.25, 1530, 21.23), # 紅K站上VWAP，但量比5.1x且上影線0.10 > 實體0.05*1.5
        ]
        _, events = evaluate_signals("2610", "華航", quote, bars)
        # 只能發出「高檔爆量長上影線」，絕不同時發起漲訊號
        self.assertEqual([ev.signal_type for ev in events], ["高檔爆量長上影線"])
        self.assertEqual(events[0].direction, "WARN")

    def test_filters_block_reclaim_dead_range_after_1200_and_down_vwap(self):
        quote = {"referencePrice": 30.0, "openPrice": 30.1, "avgPrice": 30.3}
        # 1. 已移除單根「帶量站回均價線」（前一根收在 VWAP 下方、未突破早盤高）-> 不觸發
        bars_reclaim = [
            make_bar("09:00", 30.1, 30.8, 30.0, 30.3, 1000, 30.2),
            make_bar("09:05", 30.3, 30.5, 30.2, 30.4, 1000, 30.3),
            make_bar("09:10", 30.4, 30.5, 30.2, 30.3, 1000, 30.3),
            make_bar("09:15", 30.3, 30.35, 30.1, 30.2, 1000, 30.3),  # close < vwap
            make_bar("09:20", 30.2, 30.6, 30.2, 30.55, 1500, 30.35), # 未突破早盤高 30.8
        ]
        _, events_rc = evaluate_signals("2409", "友達", quote, bars_reclaim)
        self.assertEqual(events_rc, [])

        # 2. 11:30（12:00 前）允許起漲；12:00 後不再發新起漲訊號
        bars_1130 = [
            make_bar("09:00", 30.2, 30.6, 30.1, 30.5, 1000, 30.3),
            make_bar("09:05", 30.5, 30.8, 30.4, 30.7, 1000, 30.4),
            make_bar("09:10", 30.7, 30.9, 30.5, 30.6, 1000, 30.45),
            make_bar("11:25", 30.6, 30.7, 30.4, 30.5, 1000, 30.45),
            make_bar("11:30", 30.5, 31.2, 30.5, 31.1, 2000, 30.60),
        ]
        _, events_1130 = evaluate_signals("3481", "群創", quote, bars_1130)
        self.assertEqual([e.signal_type for e in events_1130], ["A級｜出量突破早盤高點"])

        bars_after_1200 = [
            make_bar("09:00", 30.2, 30.6, 30.1, 30.5, 1000, 30.3),
            make_bar("09:05", 30.5, 30.8, 30.4, 30.7, 1000, 30.4),
            make_bar("09:10", 30.7, 30.9, 30.5, 30.6, 1000, 30.45),
            make_bar("12:00", 30.6, 30.7, 30.4, 30.5, 1000, 30.45),
            make_bar("12:05", 30.5, 31.2, 30.5, 31.1, 2000, 30.60),
        ]
        _, events_late = evaluate_signals("3481", "群創", quote, bars_after_1200)
        self.assertEqual(events_late, [])

        # 3. 死魚盤（動態振幅 < 1.5%）-> 過濾不發訊號
        bars_dead = [
            make_bar("09:00", 30.0, 30.1, 29.95, 30.05, 1000, 30.02),
            make_bar("09:05", 30.05, 30.1, 29.95, 30.05, 1000, 30.03),
            make_bar("09:10", 30.05, 30.1, 29.95, 30.05, 1000, 30.03),
            make_bar("09:15", 30.05, 30.1, 29.98, 30.05, 1000, 30.03),
            make_bar("09:20", 30.05, 30.2, 30.05, 30.20, 2000, 30.08),  # 總振幅僅 (30.2-29.95)/30 = 0.83% < 1.5%
        ]
        _, events_dead = evaluate_signals("2610", "華航", quote, bars_dead)
        self.assertEqual(events_dead, [])

        # 4. VWAP 下彎（curr.vwap < 3根前 vwap）-> 不發做多起漲
        bars_down_vwap = [
            make_bar("09:00", 30.2, 30.9, 30.1, 30.5, 1000, 30.70),
            make_bar("09:05", 30.5, 30.8, 30.4, 30.7, 1000, 30.65),
            make_bar("09:10", 30.7, 30.8, 30.5, 30.6, 1000, 30.60),
            make_bar("09:15", 30.6, 30.65, 30.4, 30.55, 1000, 30.55),
            make_bar("09:20", 30.55, 30.85, 30.55, 30.80, 1600, 30.58),  # 30.58 < 09:05 的 30.65
        ]
        _, events_dv = evaluate_signals("3481", "群創", quote, bars_down_vwap)
        self.assertEqual(events_dv, [])

    def test_gap_up_filter_blocks_long_keeps_short(self):
        # 開盤跳空 +3.33% (>= +3.0%)，且前 9 根有 2 根收低於 VWAP -> 過濾器啟動
        quote = {"referencePrice": 30.0, "openPrice": 31.0, "avgPrice": 30.8}
        bars = [
            make_bar("09:00", 31.0, 31.2, 30.8, 30.9, 1000, 31.0),  # close < vwap (1)
            make_bar("09:05", 30.9, 31.0, 30.6, 30.7, 1000, 30.9),  # close < vwap (2)
            make_bar("09:10", 30.7, 31.1, 30.7, 31.0, 1000, 30.9),
            make_bar("09:15", 31.0, 31.1, 30.85, 30.95, 1000, 30.9),
            # 測試一：若是做多型態，應被過濾掉
            make_bar("09:20", 30.95, 31.4, 30.95, 31.3, 2000, 31.0),
        ]
        _, long_events = evaluate_signals("3481", "群創", quote, bars)
        self.assertEqual(long_events, [])

        # 測試二：已移除「帶量跌破均價線」地雷訊號，改由「反彈不過均價線續殺」在跳空過濾啟動時正常觸發
        bars[-1] = make_bar("09:20", 30.95, 31.0, 30.4, 30.5, 1600, 30.85)
        _, breakdown_events = evaluate_signals("3481", "群創", quote, bars)
        self.assertEqual(breakdown_events, [])

        bars_reject = [
            make_bar("09:00", 31.0, 31.2, 30.8, 30.9, 1000, 31.0),  # close < vwap (1)
            make_bar("09:05", 30.9, 31.0, 30.6, 30.7, 1000, 30.9),  # close < vwap (2)
            make_bar("09:10", 30.7, 30.9, 30.6, 30.7, 1000, 30.9),
            make_bar("09:15", 30.7, 30.88, 30.65, 30.75, 1000, 30.9),  # close < vwap, high >= vwap*0.996
            make_bar("09:20", 30.75, 30.75, 30.4, 30.45, 1400, 30.85), # 收黑破前低 30.65
        ]
        _, short_events = evaluate_signals("3481", "群創", quote, bars_reject)
        self.assertEqual(len(short_events), 1)
        self.assertEqual(short_events[0].signal_type, "反彈不過均價線續殺")
        self.assertTrue(short_events[0].gap_filter_active)
        self.assertIn("已自動關閉做多提醒", short_events[0].message)
        self.assertIn("空單停利參考", short_events[0].message)

    def test_short_reject_vwap_and_upper_shadow_warn(self):
        quote = {"referencePrice": 30.0, "openPrice": 30.0, "avgPrice": 30.2}
        # 反彈不過均價線續殺（動態振幅 (30.35-29.8)/30 = 1.83% >= 1.5%、VWAP 向下、收盤在下緣）
        bars_reject = [
            make_bar("09:00", 30.0, 30.35, 29.9, 30.2, 1000, 30.2),
            make_bar("09:05", 30.2, 30.3, 30.0, 30.1, 1000, 30.2),
            make_bar("09:10", 30.1, 30.2, 29.9, 30.0, 1000, 30.2),
            make_bar("09:15", 30.0, 30.15, 29.95, 30.05, 1000, 30.2),  # close < vwap, high >= vwap*0.996 (30.079)
            make_bar("09:20", 30.05, 30.05, 29.8, 29.85, 1100, 30.15), # 收黑破前低 29.95
        ]
        _, events = evaluate_signals("3481", "群創", quote, bars_reject)
        self.assertEqual([e.signal_type for e in events], ["反彈不過均價線續殺"])

        # 高檔爆量長上影線
        bars_shadow = [
            make_bar("09:00", 30.0, 30.2, 29.9, 30.1, 1000, 30.05),
            make_bar("09:05", 30.1, 30.3, 30.0, 30.2, 1000, 30.10),
            make_bar("09:10", 30.2, 30.4, 30.1, 30.3, 1000, 30.15),
            make_bar("09:15", 30.3, 30.5, 30.2, 30.4, 1000, 30.20),
            # body=0.05, upper_shadow=0.35 > max(0.075, 0.122), vol_ratio=2.0
            make_bar("09:20", 30.4, 30.8, 30.35, 30.45, 2000, 30.30),
        ]
        _, warn_events = evaluate_signals("3481", "群創", quote, bars_shadow)
        self.assertIn("高檔爆量長上影線", {e.signal_type for e in warn_events})

    def test_trading_day_checks(self):
        # 2026-12-03 星期四 -> 正常交易日
        ok, _ = is_trading_day(date(2026, 12, 3))
        self.assertTrue(ok)
        # 2026-12-05 星期六 -> 週末休市
        ok, reason = is_trading_day(date(2026, 12, 5))
        self.assertFalse(ok)
        self.assertIn("週六", reason)
        # 2026-05-01 勞動節 -> 國定休市日
        ok, reason = is_trading_day(date(2026, 5, 1))
        self.assertFalse(ok)
        self.assertIn("勞動節", reason)
        # 自訂颱風假
        ok, _ = is_trading_day(date(2026, 12, 3), extra_holidays={"2026-12-03"})
        self.assertFalse(ok)
        # 強制交易日覆寫
        ok, _ = is_trading_day(date(2026, 12, 5), force_trading_days={"2026-12-05"})
        self.assertTrue(ok)

    def test_call_with_retry_429_and_401(self):
        # 429 兩次後成功
        attempts = {"n": 0}
        sleeps: list[float] = []

        def flaky_429():
            attempts["n"] += 1
            if attempts["n"] <= 2:
                raise FakeAPIError("Too Many Requests", status_code=429)
            return {"ok": True}

        res = call_with_retry(flaky_429, action_label="test429", base_delay=1.0, sleep_fn=sleeps.append)
        self.assertEqual(res, {"ok": True})
        self.assertEqual(sleeps, [1.0, 2.0])

        # 401 觸發 reconnect 後成功
        reconnected = {"count": 0}
        attempts_401 = {"n": 0}

        def flaky_401():
            attempts_401["n"] += 1
            if attempts_401["n"] == 1:
                raise FakeAPIError("Unauthorized", status_code=401)
            return {"ok": "reconnected"}

        res2 = call_with_retry(
            flaky_401,
            action_label="test401",
            reconnect_fn=lambda: reconnected.__setitem__("count", reconnected["count"] + 1),
            sleep_fn=lambda _: None,
        )
        self.assertEqual(res2, {"ok": "reconnected"})
        self.assertEqual(reconnected["count"], 1)

        # 404 不重試直接失敗
        attempts_404 = {"n": 0}

        def fail_404():
            attempts_404["n"] += 1
            raise FakeAPIError("Not Found", status_code=404)

        with self.assertRaises(FakeAPIError):
            call_with_retry(fail_404, action_label="test404", sleep_fn=lambda _: None)
        self.assertEqual(attempts_404["n"], 1)

    def test_append_signals_to_csv(self):
        quote = {"referencePrice": 30.0, "openPrice": 30.1, "avgPrice": 30.4}
        bars = [
            make_bar("09:00", 30.1, 30.4, 30.0, 30.3, 1000, 30.2),
            make_bar("09:05", 30.3, 30.5, 30.2, 30.4, 1000, 30.3),
            make_bar("09:10", 30.4, 30.5, 30.2, 30.35, 1000, 30.3),
            make_bar("09:15", 30.35, 30.45, 30.25, 30.35, 1000, 30.3),
            make_bar("09:20", 30.35, 30.8, 30.35, 30.75, 1800, 30.40),  # A級出量突破早盤高 30.5
        ]
        _, events = evaluate_signals("2409", "友達", quote, bars)
        self.assertEqual([e.signal_type for e in events], ["A級｜出量突破早盤高點"])

        with tempfile.TemporaryDirectory() as tmpdir:
            dt = datetime(2026, 12, 3, 9, 25, 5, tzinfo=TZ_TAIPEI)
            p1 = append_signals_to_csv(events, line_sent=True, now_dt=dt, logs_dir=Path(tmpdir))
            p2 = append_signals_to_csv(events, line_sent=False, now_dt=dt, logs_dir=Path(tmpdir))
            self.assertEqual(p1, p2)

            with p1.open("r", encoding="utf-8-sig", newline="") as fp:
                rows = list(csv.reader(fp))
            # 1 header + 2 寫入（每次各 len(events) 筆）
            self.assertEqual(len(rows), 1 + 2 * len(events))
            self.assertEqual(rows[0][0], "logged_at")
            self.assertEqual(rows[1][3], "2409")
            self.assertEqual(rows[1][-1], "True")
            self.assertEqual(rows[-1][-1], "False")

    def test_windows_notify_xml_escaping_and_toggle(self):
        import os
        from windows_notify import build_toast_powershell_script, build_toast_xml, is_windows_notify_enabled

        xml_str = build_toast_xml("A級起漲 <3704> & '合勤控'", "收盤 40.65 > VWAP 39.89")
        self.assertIn("&lt;3704&gt;", xml_str)
        self.assertIn("&amp;", xml_str)
        self.assertIn("ToastGeneric", xml_str)

        ps = build_toast_powershell_script("標題'測試", "內文'換行\n第二行")
        self.assertIn("ToastNotificationManager", ps)
        self.assertIn("NotifyIcon", ps)

        orig = os.environ.get("ENABLE_WINDOWS_NOTIFY")
        try:
            os.environ["ENABLE_WINDOWS_NOTIFY"] = "false"
            self.assertFalse(is_windows_notify_enabled())
            os.environ["ENABLE_WINDOWS_NOTIFY"] = "true"
            self.assertTrue(is_windows_notify_enabled())
        finally:
            if orig is None:
                os.environ.pop("ENABLE_WINDOWS_NOTIFY", None)
            else:
                os.environ["ENABLE_WINDOWS_NOTIFY"] = orig

    def test_1m_volume_spike_detection_and_cooldown(self):
        import logging
        from fubon_vwap_monitor import (
            check_1m_vol_spikes_once,
            detect_1m_volume_spike,
            format_1m_volume_spike_message,
            seconds_until_next_1min_close,
            select_completed_1m_candles,
        )

        # 1. 剔除尚未收定的當下分鐘 K 棒（預設門檻：>=300張、前5分均>=5x、當日均量>=3x）
        bars = [
            make_bar("09:20", 11.20, 11.22, 11.19, 11.21, 60, 11.20),
            make_bar("09:21", 11.21, 11.22, 11.20, 11.21, 60, 11.20),
            make_bar("09:22", 11.21, 11.23, 11.20, 11.22, 60, 11.21),
            make_bar("09:23", 11.22, 11.23, 11.21, 11.22, 60, 11.21),
            make_bar("09:24", 11.22, 11.24, 11.21, 11.23, 60, 11.21),
            make_bar("09:25", 11.23, 11.30, 11.22, 11.28, 360, 11.23),  # 6.0x >= 5x 且 >=300張 且 6.0x >= 3x 當日均量
            make_bar("09:26", 11.28, 11.29, 11.27, 11.28, 5, 11.23),    # 未完成
        ]
        done = select_completed_1m_candles(bars, datetime(2026, 12, 31, 9, 26, 5, tzinfo=TZ_TAIPEI))
        self.assertEqual(extract_hhmm(done[-1].timestamp), "09:25")

        # 2. prev5 與 prev1 判定 + 最低張數防呆 + 當日均量濾網
        sp = detect_1m_volume_spike(done, multiplier=5.0, min_volume=300.0, baseline_mode="prev5", day_avg_multiplier=3.0)
        self.assertIsNotNone(sp)
        self.assertAlmostEqual(sp["vol_ratio"], 6.0)
        self.assertAlmostEqual(sp["day_vol_ratio"], 6.0)
        self.assertEqual(sp["bar_dir"], "紅K")
        self.assertIsNone(detect_1m_volume_spike(done, multiplier=5.0, min_volume=500.0, baseline_mode="prev5"))
        sp1 = detect_1m_volume_spike(done, multiplier=5.0, min_volume=300.0, baseline_mode="prev1")
        self.assertIsNotNone(sp1)

        # 2b. 早盤大量拉高當日均量時，冷清期的小幅反彈（即使 > 前5分 5x）應被當日均量門檻過濾
        quiet_bars = [
            make_bar("09:00", 6.20, 6.22, 6.18, 6.20, 1000, 6.20),
            make_bar("09:01", 6.20, 6.22, 6.18, 6.20, 1000, 6.20),
            make_bar("09:59", 6.20, 6.21, 6.20, 6.21, 16, 6.20),
            make_bar("10:00", 6.21, 6.21, 6.20, 6.21, 16, 6.20),
            make_bar("10:01", 6.21, 6.21, 6.20, 6.21, 16, 6.20),
            make_bar("10:02", 6.21, 6.21, 6.20, 6.21, 16, 6.20),
            make_bar("10:03", 6.21, 6.21, 6.20, 6.21, 16, 6.20),
            make_bar("10:04", 6.21, 6.21, 6.21, 6.21, 95, 6.20),   # 前5分 5.9x，但 <300張 且 < 當日均量 297張
        ]
        self.assertIsNone(detect_1m_volume_spike(quiet_bars))
        self.assertIsNone(detect_1m_volume_spike(quiet_bars, min_volume=50.0, day_avg_multiplier=3.0))

        # 3. 訊息內容與 1m 等待秒數
        msg = format_1m_volume_spike_message("00991A", "主動復華未來50", sp, ref_price=11.00)
        self.assertIn("1分K爆量觀察", msg)
        self.assertIn("6.0x", msg)
        self.assertIn("當日均量", msg)
        wait_s = seconds_until_next_1min_close(datetime(2026, 12, 31, 9, 25, 20, tzinfo=TZ_TAIPEI), buffer_seconds=5)
        self.assertAlmostEqual(wait_s, 45.0)

        # 4. 去重與冷卻防洗版（dry_run 不發真實推播）
        class FakeSession:
            def __init__(self, rows):
                self._rows = rows
            def fetch_candles_1m(self, symbol):
                return {"data": self._rows}
            def fetch_quote(self, symbol):
                return {"name": "主動復華未來50", "referencePrice": 11.0}

        raw_rows = [
            {"date": f"2026-12-31T09:{m:02d}:00.000+08:00", "open": 11.2, "high": 11.25, "low": 11.19, "close": 11.22, "volume": 60}
            for m in range(20, 25)
        ] + [
            {"date": "2026-12-31T09:25:00.000+08:00", "open": 11.22, "high": 11.30, "low": 11.21, "close": 11.28, "volume": 360},
            {"date": "2026-12-31T09:26:00.000+08:00", "open": 11.28, "high": 11.29, "low": 11.27, "close": 11.28, "volume": 5},
        ]
        last_ts, last_dt, stats = {}, {}, {"WARN": 0}
        lg = logging.getLogger("test_1m_spike")
        from unittest.mock import patch
        with patch("fubon_vwap_monitor.append_signals_to_csv"):
            n1 = check_1m_vol_spikes_once(
                FakeSession(raw_rows), ["00991A"], "", "", last_ts, last_dt, stats,
                dry_run=True, win_notify=False, telegram_notify=False,
                now_dt=datetime(2026, 12, 31, 9, 26, 5, tzinfo=TZ_TAIPEI), logger=lg,
            )
            # 同根重複檢查 -> 略過
            n2 = check_1m_vol_spikes_once(
                FakeSession(raw_rows), ["00991A"], "", "", last_ts, last_dt, stats,
                dry_run=True, win_notify=False, telegram_notify=False,
                now_dt=datetime(2026, 12, 31, 9, 26, 30, tzinfo=TZ_TAIPEI), logger=lg,
            )
            # 1 分鐘後再爆量 -> 冷卻中略過
            raw_rows2 = raw_rows[:-1] + [
                {"date": "2026-12-31T09:26:00.000+08:00", "open": 11.28, "high": 11.35, "low": 11.27, "close": 11.34, "volume": 300},
                {"date": "2026-12-31T09:27:00.000+08:00", "open": 11.34, "high": 11.35, "low": 11.33, "close": 11.34, "volume": 5},
            ]
            n3 = check_1m_vol_spikes_once(
                FakeSession(raw_rows2), ["00991A"], "", "", last_ts, last_dt, stats,
                dry_run=True, win_notify=False, telegram_notify=False,
                now_dt=datetime(2026, 12, 31, 9, 27, 5, tzinfo=TZ_TAIPEI), logger=lg,
            )
        self.assertEqual((n1, n2, n3), (1, 0, 0))

    def test_today_fills_sync_shares_and_readonly_guard(self):
        import re
        import tempfile
        from pathlib import Path
        from fubon_vwap_monitor import (
            AUTO_SYNC_BEGIN,
            AUTO_SYNC_END,
            ManualPosition,
            compute_open_positions_from_today_fills,
            load_positions_file,
            sync_positions_file_from_fills,
        )

        # 1. FIFO 配對（單位：股），僅採計當日；忽略非當日成交與無當日買進配對的 Stock 賣出（舊倉）
        fills = [
            # 昨日成交：應完全忽略
            {"date": "2026-12-30", "filled_time": "09:10:00", "stock_no": "0050", "buy_sell": "Buy", "order_type": "Stock", "filled_price": 60.0, "filled_qty": 1000, "order_no": "y1", "filled_no": "1"},
            # 當日 009816：買 1000 @13.10 -> 買 500 @13.30 -> 賣 1000 @13.40 => FIFO 剩 500 股 @13.30 (含零股)
            {"date": "2026-12-31", "filled_time": "09:20:00", "stock_no": "009816", "buy_sell": "Buy", "order_type": "Stock", "filled_price": 13.10, "filled_qty": 1000, "order_no": "a1", "filled_no": "1"},
            {"date": "2026-12-31", "filled_time": "09:40:00", "stock_no": "009816", "buy_sell": "Buy", "order_type": "Stock", "filled_price": 13.30, "filled_qty": 500, "order_no": "a2", "filled_no": "2"},
            {"date": "2026-12-31", "filled_time": "10:00:00", "stock_no": "009816", "buy_sell": "Sell", "order_type": "Stock", "filled_price": 13.40, "filled_qty": 1000, "order_no": "a3", "filled_no": "3"},
            # 當日 00922：單獨現股賣出 2000 -> 疑似賣既有庫存，略過
            {"date": "2026-12-31", "filled_time": "10:05:00", "stock_no": "00922", "buy_sell": "Sell", "order_type": "Stock", "filled_price": 33.10, "filled_qty": 2000, "order_no": "b1", "filled_no": "1"},
            # 當日 009828：現沖賣出 3000 @6.25 -> SHORT
            {"date": "2026-12-31", "filled_time": "10:10:00", "stock_no": "009828", "buy_sell": "Sell", "order_type": "DayTrade", "filled_price": 6.25, "filled_qty": 3000, "order_no": "c1", "filled_no": "1"},
            # 當日 00405A：買 8000 -> 賣 8000 => 已全數平倉
            {"date": "2026-12-31", "filled_time": "09:25:00", "stock_no": "00405A", "buy_sell": "Buy", "order_type": "Stock", "filled_price": 6.14, "filled_qty": 8000, "order_no": "d1", "filled_no": "1"},
            {"date": "2026-12-31", "filled_time": "10:15:00", "stock_no": "00405A", "buy_sell": "Sell", "order_type": "Stock", "filled_price": 6.20, "filled_qty": 8000, "order_no": "d2", "filled_no": "2"},
        ]
        open_pos, closed_sides, skipped = compute_open_positions_from_today_fills(fills, today_str="2026-12-31")
        self.assertEqual(
            open_pos,
            [
                ManualPosition("009816", "LONG", 13.30, 500, entry_time="09:40"),
                ManualPosition("009828", "SHORT", 6.25, 3000, entry_time="10:10"),
            ],
        )
        self.assertIn(("00405A", "LONG"), closed_sides)
        self.assertEqual(skipped, [("00922", 2000)])

        # 2. 寫入 positions.txt：手動已平倉自動加 # 註解、無交易手動行不動、不重複寫入、再次呼叫冪等
        with tempfile.TemporaryDirectory() as tmpdir:
            pf = Path(tmpdir) / "positions.txt"
            pf.write_text("# header\n00405A,long,6.14,8000\n2330,long,1000,1000\n", encoding="utf-8")
            changed, _ = sync_positions_file_from_fills(
                pf, open_pos, closed_sides, today_str="2026-12-31", now_hhmm="10:20"
            )
            self.assertTrue(changed)
            txt = pf.read_text(encoding="utf-8")
            self.assertIn("# [自動平倉 2026-12-31 10:20] 00405A,long,6.14,8000", txt)
            self.assertIn("2330,long,1000,1000", txt)
            self.assertIn(AUTO_SYNC_BEGIN, txt)
            self.assertIn("009816,long,13.3,500,09:40", txt)
            self.assertIn("009828,short,6.25,3000,10:10", txt)
            self.assertIn(AUTO_SYNC_END, txt)
            loaded = load_positions_file(pf)
            self.assertEqual(
                [(p.symbol, p.side, p.entry_price, p.shares) for p in loaded],
                [("2330", "LONG", 1000.0, 1000), ("009816", "LONG", 13.3, 500), ("009828", "SHORT", 6.25, 3000)],
            )
            # 冪等檢查
            changed2, _ = sync_positions_file_from_fills(
                pf, open_pos, closed_sides, today_str="2026-12-31", now_hhmm="10:25"
            )
            self.assertFalse(changed2)
            # 區塊外已有手動 009816 時不重複寫入
            pf2 = Path(tmpdir) / "positions2.txt"
            pf2.write_text("009816,long,13.3,500\n", encoding="utf-8")
            sync_positions_file_from_fills(
                pf2, open_pos, set(), today_str="2026-12-31", now_hhmm="10:20"
            )
            self.assertEqual([p.symbol for p in load_positions_file(pf2)].count("009816"), 1)

        # 3. 唯讀安全邊界：主監控不得出現下單 API 或 import Order
        src = Path("fubon_vwap_monitor.py").read_text(encoding="utf-8")
        for bad in ("place_order", "modify_price", "modify_quantity", "cancel_order",
                    "batch_place_order", "single_condition", "multi_condition"):
            self.assertNotIn(bad, src, f"監控程式不得出現 {bad}")
        self.assertIsNone(re.search(r"\bimport\s+.*\bOrder\b", src), "監控程式不得 import Order")


if __name__ == "__main__":
    unittest.main(verbosity=2)
