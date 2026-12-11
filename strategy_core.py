#!/usr/bin/env python3
"""
台股 5 分 K + VWAP 標準差通道策略共用核心 (strategy_core.py)
==========================================================================
用途：
  - 統一管理 Candle 資料結構、VWAP 與 ±1σ / +2σ 標準差通道計算、台股檔位進位與買賣訊號規則
  - 供 fubon_vwap_monitor.py（盤中監控）與 fubon_vwap_backtester.py（歷史回測）共同引用，
    徹底避免監控與回測規則各自演進而產生邏輯漂移。
  - 嚴格純運算模組，不含任何網路請求或下單邏輯。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple


@dataclass
class Candle:
    timestamp: str
    open: float
    high: float
    low: float
    close: float
    volume: float
    average: float = 0.0    # 官方累計成交均價（若無則為 0.0）
    vwap: float = 0.0       # 累計至該根 K 棒的成交量加權均價
    sigma: float = 0.0      # 累計成交量加權標準差（含 0.3% 最小波動保護）
    upper_1: float = 0.0    # VWAP + 1.0 * sigma
    upper_2: float = 0.0    # VWAP + 2.0 * sigma
    lower_1: float = 0.0    # VWAP - 1.0 * sigma
    lower_2: float = 0.0    # VWAP - 2.0 * sigma
    date: str = ""          # YYYY-MM-DD（選填，回測常用）
    time: str = ""          # HH:MM（選填，若未填則由 timestamp 解析）


@dataclass
class StrategyParams:
    entry_start_hhmm: str = "09:20"         # 早盤觀察期結束時間
    last_entry_hhmm: str = "12:00"          # 起漲（做多）開倉訊號截止時間
    short_end_hhmm: str = "11:00"           # 做空開倉截止時間（半年實測 11:05–12:00 空單勝率驟降；監控模式全天守護多單持倉）
    gap_filter_pct: float = 3.0             # 跳空開高出貨過濾門檻 (%)
    min_dynamic_range_pct: float = 1.5      # 截至當根之最低動態振幅 (%)
    min_sigma_ratio: float = 0.003          # 標準差下限比例 (VWAP * 0.3%)
    a_grade_only: bool = False              # True=僅放行 A 級起漲
    cap_b_grade_at_upper1: bool = True      # v2精華：僅對 B 級回踩加上 <= +1σ 反追高護欄（A 級不設限）
    floor_short_at_lower2: bool = True      # v3.1防呆：空單收盤已低於 -2σ 過冷帶時不發新做空訊號（避免空在地板）
    enable_breakdown_short: bool = False    # 半年回測實證「帶量跌破均價線」PF 僅 0.21，預設關閉改專注「反彈不過續殺」
    enable_upper2_alert: bool = True        # v2精華：觸及 +2σ 過熱帶時發出多單分批停利提醒
    enable_lower2_alert: bool = True        # v3對稱：觸及 -2σ 過冷帶時發出空單分批停利提醒


@dataclass
class RawSignal:
    direction: str          # "LONG" | "SHORT" | "WARN"
    signal_type: str        # 訊號中文分類名稱
    grade: str = ""         # "A" | "B" | ""
    vol_ratio: float = 1.0
    dyn_range_pct: float = 0.0
    gap_pct: float = 0.0
    gap_filter_active: bool = False


def extract_hhmm(ts: str) -> str:
    """從 ISO 時間字串取出 HH:MM（例如 2026-12-02T09:25:00.000+08:00 -> 09:25）。"""
    if "T" in ts and len(ts) >= 16:
        return ts.split("T", 1)[1][:5]
    if " " in ts and len(ts) >= 16:
        return ts.split(" ", 1)[1][:5]
    return ts[-5:] if len(ts) >= 5 else ts


def round_up_tw_tick(price: float) -> float:
    """依台股合法升降單位（Tick Size）將目標價向上進位至可委託價位。"""
    if price <= 0:
        return 0.0
    if price < 10.0:
        tick = 0.01
    elif price < 50.0:
        tick = 0.05
    elif price < 100.0:
        tick = 0.10
    elif price < 500.0:
        tick = 0.50
    elif price < 1000.0:
        tick = 1.00
    else:
        tick = 5.00
    steps = math.ceil(round(price / tick, 8))
    return round(steps * tick, 2)


def round_down_tw_tick(price: float) -> float:
    """依台股合法升降單位（Tick Size）將目標價向下取整至可委託價位（供空單停利參考用）。"""
    if price <= 0:
        return 0.0
    if price < 10.0:
        tick = 0.01
    elif price < 50.0:
        tick = 0.05
    elif price < 100.0:
        tick = 0.10
    elif price < 500.0:
        tick = 0.50
    elif price < 1000.0:
        tick = 1.00
    else:
        tick = 5.00
    steps = math.floor(round(price / tick, 8))
    return round(steps * tick, 2)


def compute_vwap_and_bands(
    candles: List[Candle],
    *,
    min_sigma_ratio: float = 0.003,
) -> List[Candle]:
    """
    針對單日 5 分 K 序列就地計算每根的累計 VWAP 與 ±1σ / +2σ 標準差通道：
    1. VWAP_t：若該根有富邦官方累計 `average > 0`，直接採用（零誤差，不二次加權平均）；
       否則以單根典型價 (H+L+C)/3 加權成交量累計（無真實量時退回早盤放量權重 U-VWAP）。
    2. 標準差 sigma_t：單根代表價 P_i 一律取單根典型價 `(H+L+C)/3`（絕不用累計 average 以免標準差被壓扁）。
       sigma_eff = max(sigma_t, VWAP_t * min_sigma_ratio)。
    """
    if not candles:
        return candles

    has_real_volume = any(b.volume > 0 for b in candles)
    cum_pv = 0.0
    cum_vol = 0.0
    tps: List[float] = []
    weights: List[float] = []

    for b in candles:
        hhmm = b.time or extract_hhmm(b.timestamp)
        if not b.time:
            b.time = hhmm
        if not b.date and len(b.timestamp) >= 10:
            b.date = b.timestamp[:10]

        typical_price = (b.high + b.low + b.close) / 3.0 if (b.high > 0 and b.low > 0) else b.close
        if has_real_volume:
            w = b.volume
        else:
            if hhmm <= "09:30":
                w = 3.0
            elif hhmm <= "10:30":
                w = 2.0
            elif hhmm >= "12:45":
                w = 1.5
            else:
                w = 1.0

        cum_pv += typical_price * w
        cum_vol += w
        fallback_vwap = (cum_pv / cum_vol) if cum_vol > 0 else typical_price

        vwap_val = b.average if b.average > 0 else fallback_vwap
        b.vwap = round(vwap_val, 3)

        tps.append(typical_price)
        weights.append(w)
        if cum_vol > 0:
            var = sum(wt * ((p - vwap_val) ** 2) for p, wt in zip(tps, weights)) / cum_vol
            raw_sigma = math.sqrt(max(0.0, var))
        else:
            raw_sigma = 0.0

        sigma_eff = max(raw_sigma, vwap_val * min_sigma_ratio)
        b.sigma = round(sigma_eff, 4)
        b.upper_1 = round(vwap_val + sigma_eff, 3)
        b.upper_2 = round(vwap_val + 2.0 * sigma_eff, 3)
        b.lower_1 = round(vwap_val - sigma_eff, 3)
        b.lower_2 = round(vwap_val - 2.0 * sigma_eff, 3)

    return candles


def evaluate_bar_signals(
    candles: List[Candle],
    idx: int,
    *,
    ref_price: float,
    open_price: float,
    early_high: float,
    params: StrategyParams,
    is_monitor_mode: bool = False,
    has_real_volume: Optional[bool] = None,
) -> Tuple[List[RawSignal], Optional[str]]:
    """
    對單一已收定 K 棒（索引 idx，且至少須 idx >= 1）依 v2 精華版規則判定訊號。
    回傳：(RawSignal 列表, 若因反追高護欄被略過的說明文字或 None)
    """
    if idx < 1 or idx >= len(candles):
        return [], None

    curr = candles[idx]
    prev = candles[idx - 1]
    bar_time = curr.time or extract_hhmm(curr.timestamp)
    real_vol = any(b.volume > 0 for b in candles[: idx + 1]) if has_real_volume is None else has_real_volume

    if bar_time and bar_time < params.entry_start_hhmm:
        return [], None

    # 截至 idx 的動態振幅與開盤跳空過濾
    window = candles[: idx + 1]
    day_high = max(b.high for b in window)
    day_low = min(b.low for b in window)
    base_ref = ref_price if ref_price > 0 else open_price
    dyn_range_pct = ((day_high - day_low) / base_ref * 100.0) if base_ref > 0 else 0.0

    gap_pct = ((open_price - ref_price) / ref_price * 100.0) if ref_price > 0 else 0.0
    early_below_vwap = sum(
        1 for b in window[:9] if (not b.time or b.time <= "09:45") and b.close < b.vwap
    )
    block_long = (gap_pct >= params.gap_filter_pct) and (early_below_vwap >= 2)

    if real_vol and idx >= 4:
        avg3 = sum(candles[j].volume for j in range(idx - 3, idx)) / 3.0
        vol_ratio = (curr.volume / avg3) if avg3 > 0 else 1.0
    else:
        vol_ratio = 1.5 if not real_vol else 1.0

    body = abs(curr.close - curr.open)
    bar_span = curr.high - curr.low
    upper_shadow = curr.high - max(curr.open, curr.close)
    lower_shadow = min(curr.open, curr.close) - curr.low
    is_red = curr.close > curr.open or (not real_vol and curr.close == curr.open and curr.close > prev.close)
    is_black = curr.close < curr.open or (not real_vol and curr.close == curr.open and curr.close < prev.close)
    close_pos = ((curr.close - curr.low) / bar_span) if bar_span > 0 else 0.5
    body_pct = (body / curr.close * 100.0) if curr.close > 0 else 0.0

    vwap_prev3 = candles[max(0, idx - 3)].vwap
    vwap_up_or_flat = curr.vwap >= vwap_prev3
    vwap_down_or_flat = curr.vwap <= vwap_prev3
    long_candle_strong = (not real_vol) or (close_pos >= 0.65 and body_pct >= 0.20)
    short_candle_strong = (not real_vol) or (close_pos <= 0.35 and body_pct >= 0.20)
    has_enough_range = (not real_vol) or (dyn_range_pct >= params.min_dynamic_range_pct)

    has_long_upper_shadow_warn = (
        real_vol
        and curr.close > curr.vwap
        and vol_ratio >= 1.8
        and upper_shadow > max(body * 1.5, curr.close * 0.004)
    )
    has_long_lower_shadow_warn = (
        real_vol
        and curr.close < curr.vwap
        and vol_ratio >= 1.8
        and lower_shadow > max(body * 1.5, curr.close * 0.004)
    )

    signals: List[RawSignal] = []
    skip_note: Optional[str] = None

    def push(direction: str, signal_type: str, grade: str = "") -> None:
        signals.append(
            RawSignal(
                direction=direction,
                signal_type=signal_type,
                grade=grade,
                vol_ratio=vol_ratio,
                dyn_range_pct=dyn_range_pct,
                gap_pct=gap_pct,
                gap_filter_active=block_long,
            )
        )

    # --- 一、起漲訊號（限 09:20–12:00 開倉時段；遇爆量長上影線抑制做多） ---
    long_time_ok = (not bar_time) or (params.entry_start_hhmm <= bar_time <= params.last_entry_hhmm)
    if (
        long_time_ok
        and not block_long
        and not has_long_upper_shadow_warn
        and vwap_up_or_flat
        and long_candle_strong
        and has_enough_range
    ):
        near_vwap_prev = prev.close >= prev.vwap and prev.low <= prev.vwap * 1.003

        # A級：出量突破早盤高點（不受 +1σ 上限限制，保留主升段動能）
        if (
            is_red
            and curr.close > curr.vwap
            and prev.close <= early_high
            and curr.close > early_high
            and vol_ratio >= 1.5
        ):
            push("LONG", "A級｜出量突破早盤高點", grade="A")
        # B級：回踩均價線轉強（v2精華：套用 <= +1σ 反追高護欄）
        elif (
            not params.a_grade_only
            and near_vwap_prev
            and is_red
            and curr.close > curr.vwap
            and curr.close > prev.high
            and vol_ratio >= 1.2
        ):
            if params.cap_b_grade_at_upper1 and curr.upper_1 > 0 and curr.close > curr.upper_1:
                skip_note = (
                    f"[略過 B 級追高：收盤 {curr.close:.2f} 已高於 +1σ 上軌 {curr.upper_1:.2f}]"
                )
            else:
                push("LONG", "B級｜回踩均價線轉強", grade="B")

    # --- 二、起跌／做空訊號（監控模式全天守護持倉；11:00 前可開空單；遇爆量長下影線抑制放空） ---
    short_time_ok = is_monitor_mode or (not bar_time) or (bar_time <= params.short_end_hhmm)
    if (
        short_time_ok
        and not has_long_lower_shadow_warn
        and vwap_down_or_flat
        and short_candle_strong
        and has_enough_range
    ):
        if (
            params.enable_breakdown_short
            and prev.close >= prev.vwap
            and curr.close < curr.vwap
            and is_black
            and vol_ratio >= 1.2
        ):
            push("SHORT", "帶量跌破均價線")
        elif (
            prev.close < prev.vwap
            and prev.high >= prev.vwap * 0.996
            and curr.close < curr.vwap
            and is_black
            and curr.close < prev.low
        ):
            in_short_open_win = (not bar_time) or (bar_time <= params.short_end_hhmm)
            if (
                params.floor_short_at_lower2
                and in_short_open_win
                and real_vol
                and curr.lower_2 > 0
                and curr.close <= curr.lower_2
            ):
                skip_note = (
                    f"[略過空單追空地板：收盤 {curr.close:.2f} 已低於 -2σ 下軌 {curr.lower_2:.2f}]"
                )
            else:
                push("SHORT", "反彈不過均價線續殺")

    # --- 三、轉弱／止跌／過熱／過冷停利警訊（WARN） ---
    if has_long_upper_shadow_warn:
        push("WARN", "高檔爆量長上影線")

    if has_long_lower_shadow_warn:
        push("WARN", "低檔爆量長下影線")

    has_long_signal = any(s.direction == "LONG" for s in signals)
    in_short_open_window = (not bar_time) or (bar_time <= params.short_end_hhmm)
    has_short_entry_signal = in_short_open_window and any(s.direction == "SHORT" for s in signals)

    if (
        params.enable_upper2_alert
        and not has_long_signal
        and real_vol
        and curr.upper_2 > 0
        and curr.close >= curr.upper_2
        and curr.close > curr.vwap
    ):
        push("WARN", "+2σ過熱帶｜分批停利參考")

    if (
        params.enable_lower2_alert
        and not has_short_entry_signal
        and real_vol
        and curr.lower_2 > 0
        and curr.close <= curr.lower_2
        and curr.close < curr.vwap
    ):
        push("WARN", "-2σ過冷帶｜空單分批停利參考")

    return signals, skip_note


@dataclass
class PositionExitDecision:
    action: str          # "TAKE_PROFIT" | "STOP_LOSS"
    signal_type: str     # 中文訊號類型
    pnl_pct: float       # 相對於進場成交價的毛損益百分比（正值=獲利）


# 向下相容別名
ShortExitDecision = PositionExitDecision


def evaluate_short_exit(
    curr: Candle,
    *,
    entry_price: float,
    vwap_ref: Optional[float] = None,
    tp_pct: float = 2.5,
    hard_stop_pct: float = 1.8,
    use_band_tp: bool = True,
    min_band_tp_profit_pct: float = 0.60,
) -> Optional[PositionExitDecision]:
    """
    評估已開立的當沖空單（先賣後買）是否觸發「買進回補」的停利或停損條件：
      1. 達標停利：跌幅（毛獲利）>= tp_pct（預設 2.5%）
      2. 通道 -2σ 停利：盤中觸及或收盤低於 -2σ 且毛獲利 >= min_band_tp_profit_pct（預設 0.60%，確保覆蓋稅費）
      3. 單筆硬停損：反彈虧損 <= -hard_stop_pct（預設 -1.8%）
      4. 站回 VWAP 停損：收盤重新站上均價線（空頭慣性破壞）
    """
    if entry_price <= 0 or curr.close <= 0:
        return None

    vwap_line = vwap_ref if (vwap_ref is not None and vwap_ref > 0) else curr.vwap
    pnl_pct = round((entry_price - curr.close) / entry_price * 100.0, 2)

    if pnl_pct >= tp_pct:
        return PositionExitDecision("TAKE_PROFIT", "空單停利回補｜達標停利", pnl_pct)

    if (
        use_band_tp
        and curr.lower_2 > 0
        and (curr.low <= curr.lower_2 or curr.close <= curr.lower_2)
        and pnl_pct >= min_band_tp_profit_pct
    ):
        return PositionExitDecision("TAKE_PROFIT", "空單停利回補｜觸及-2σ過冷帶", pnl_pct)

    if pnl_pct <= -hard_stop_pct:
        return PositionExitDecision("STOP_LOSS", "空單停損回補｜觸及單筆硬停損", pnl_pct)

    if vwap_line > 0 and curr.close > vwap_line:
        return PositionExitDecision("STOP_LOSS", "空單停損回補｜站回均價線VWAP", pnl_pct)

    return None


def evaluate_long_exit(
    curr: Candle,
    *,
    entry_price: float,
    vwap_ref: Optional[float] = None,
    tp_pct: float = 2.5,
    hard_stop_pct: float = 1.8,
    use_band_tp: bool = True,
    min_band_tp_profit_pct: float = 0.60,
) -> Optional[PositionExitDecision]:
    """
    評估已開立的當沖多單（先買後賣）是否觸發「賣出平倉」的停利或停損條件：
      1. 達標停利：漲幅（毛獲利）>= tp_pct（預設 2.5%）
      2. 通道 +2σ 停利：盤中觸及或收盤高於 +2σ 且毛獲利 >= min_band_tp_profit_pct（預設 0.60%）
      3. 單筆硬停損：下跌虧損 <= -hard_stop_pct（預設 -1.8%）
      4. 跌破 VWAP 停損：
         - 正常於 VWAP 之上進場時：收盤跌破 VWAP 即停損／鎖利
         - 若手動於 VWAP 之下搶反彈進場：跌破成本價且收在 VWAP 之下時觸發停損（避免剛進場瞬間誤觸發）
    """
    if entry_price <= 0 or curr.close <= 0:
        return None

    vwap_line = vwap_ref if (vwap_ref is not None and vwap_ref > 0) else curr.vwap
    pnl_pct = round((curr.close - entry_price) / entry_price * 100.0, 2)

    if pnl_pct >= tp_pct:
        return PositionExitDecision("TAKE_PROFIT", "多單停利賣出｜達標停利", pnl_pct)

    if (
        use_band_tp
        and curr.upper_2 > 0
        and (curr.high >= curr.upper_2 or curr.close >= curr.upper_2)
        and pnl_pct >= min_band_tp_profit_pct
    ):
        return PositionExitDecision("TAKE_PROFIT", "多單停利賣出｜觸及+2σ過熱帶", pnl_pct)

    if pnl_pct <= -hard_stop_pct:
        return PositionExitDecision("STOP_LOSS", "多單停損賣出｜觸及單筆硬停損", pnl_pct)

    if vwap_line > 0 and curr.close < vwap_line:
        if entry_price >= vwap_line or curr.close < entry_price:
            return PositionExitDecision("STOP_LOSS", "多單停損賣出｜跌破均價線VWAP", pnl_pct)

    return None
