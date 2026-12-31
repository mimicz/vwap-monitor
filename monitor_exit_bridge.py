#!/usr/bin/env python3
"""
監控程式的持倉出場判斷（monitor_exit_bridge.py）
==========================================================================
讓 fubon_vwap_monitor.py 對 positions.txt 的真實部位，改用 exit_rules.py 的出場規則
（與 exit_study.py 回測完全同一套函式）。

  - 預設 "legacy"：完全沿用原本的 evaluate_long_exit／evaluate_short_exit，行為不變。
  - 用 --exit-profile <名稱> 或 .env 的 EXIT_PROFILE=<名稱> 切換，名稱見 exit_rules.PRESETS。
    請先用 exit_study.py 在你的歷史資料上驗證過，再切換。

positions.txt 每行：代號,方向,成交均價[,股數[,進場時間HH:MM[,初始停損價]]]
  例：2409,多,30.15,6000,09:35,29.80
  - 進場時間：用來計算「進場後最高價」等移動停損；沒填則以監控第一次看到這筆部位的 K 棒為準。
  - 初始停損價：沒填時，用 0.25 × 近 20 日平均振幅（無快取時 1%），且至少 3 檔。

只做判斷與產生提醒文字，不下單。
"""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime
from typing import Dict, Optional, Sequence, Tuple

from exit_rules import PRESETS, ExitContext, ExitProfile, enforce_min_stop, evaluate_exit, initial_stop_price, target_price
from strategy_core import PositionExitDecision
from tw_market import round_to_tick

ACTIVE_PROFILE: str = "legacy"
COST_PCT: float = 0.0024
_FIRST_SEEN: Dict[tuple, str] = {}
_LAST_STOP_NOTIFIED: Dict[tuple, float] = {}
_RANGE_CACHE: Dict[str, Dict[str, float]] = {}


def available_profiles() -> list:
    return ["legacy"] + [k for k in PRESETS if k != "fixed_1pct"]


def configure(profile_name: str, cost_pct: Optional[float] = None) -> str:
    """設定使用中的出場規則；名稱不存在時退回 legacy 並回傳實際生效的名稱。"""
    global ACTIVE_PROFILE, COST_PCT
    name = (profile_name or "legacy").strip()
    ACTIVE_PROFILE = name if name in available_profiles() else "legacy"
    if cost_pct is not None and cost_pct >= 0:
        COST_PCT = cost_pct
    return ACTIVE_PROFILE


def describe_active() -> str:
    if ACTIVE_PROFILE == "legacy":
        return "legacy（原本的 +2.5%／+2σ 停利、1.8% 停損、破 VWAP）"
    return f"{ACTIVE_PROFILE}：{PRESETS[ACTIVE_PROFILE].desc}"


def _daily_range(symbol: str, ref_price: float) -> Optional[float]:
    """近 20 日平均振幅（%）× 昨收，當作日 ATR 的近似值；讀 rvol_cache 的波動度快取。"""
    today = datetime.now().strftime("%Y-%m-%d")
    if today not in _RANGE_CACHE:
        try:
            from rvol_cache import load_volatility_cache
            _RANGE_CACHE.clear()
            _RANGE_CACHE[today] = load_volatility_cache(today) or {}
        except Exception:  # noqa: BLE001
            _RANGE_CACHE[today] = {}
    pct = _RANGE_CACHE[today].get(symbol)
    return pct / 100.0 * ref_price if pct and ref_price > 0 else None


def _entry_index(candles: Sequence, entry_time: Optional[str], key: tuple) -> int:
    t = (entry_time or "").strip()[:5]
    if not t:
        t = _FIRST_SEEN.setdefault(key, candles[-1].time)
    idx = 0
    for j, c in enumerate(candles):
        if c.time <= t:
            idx = j
        else:
            break
    return idx


def evaluate_manual_exit(
    mp,
    candles: Sequence,
    *,
    ref_price: float,
    open_price: float,
) -> Tuple[Optional[PositionExitDecision], Optional[str]]:
    """
    回傳 (出場決策或 None, 停損調整提醒文字或 None)。
    mp 需有 symbol / side / entry_price / key()，可選 entry_time / init_stop。
    """
    if ACTIVE_PROFILE == "legacy" or len(candles) < 2:
        return None, None
    prof: ExitProfile = PRESETS[ACTIVE_PROFILE]
    side, entry = mp.side, float(mp.entry_price)
    key = mp.key()
    i = len(candles) - 1
    # 人工成交發生在某根 K 棒「之中」，那根的高低點可能在成交前就出現了，
    # 所以從成交那根的「下一根」開始追蹤最高／最低價與停損（沒填時間則從監控第一次看到部位的下一根開始）。
    e_idx = _entry_index(candles, getattr(mp, "entry_time", None), key) + 1

    daily = _daily_range(mp.symbol, ref_price)
    ctx = ExitContext(daily_atr=daily, day_open=open_price, prev_close=ref_price, cost_pct=COST_PCT, symbol=mp.symbol)

    user_stop = getattr(mp, "init_stop", None)
    if user_stop:
        init_stop = enforce_min_stop(side, entry, float(user_stop), prof.min_stop_ticks, symbol=mp.symbol)
    elif prof.init_stop in ("atr", "pct"):
        init_stop = initial_stop_price(prof, side, entry, None, ctx)
    else:
        fb = replace(prof, init_stop="atr", init_stop_value=0.25) if daily else replace(prof, init_stop="pct", init_stop_value=1.0)
        init_stop = initial_stop_price(fb, side, entry, None, ctx)

    s = 1 if side == "LONG" else -1
    curr = candles[i]
    pnl_pct = (curr.close - entry) / entry * 100.0 * s
    if i < e_idx:   # 還在成交那根：只提醒初始停損
        if key not in _LAST_STOP_NOTIFIED and init_stop is not None:
            _LAST_STOP_NOTIFIED[key] = init_stop
            tgt0 = target_price(prof, side, entry, init_stop, symbol=mp.symbol)
            tgt_txt = f"｜停利 {tgt0:.2f}" if tgt0 is not None else "｜不設停利，抱到出場條件成立"
            return None, (f"出場規則 {ACTIVE_PROFILE}：初始停損 {init_stop:.2f}{tgt_txt}\n"
                          f"建議在券商掛停損條件單，避免來不及手動停損。")
        return None, None

    # 上一根收盤時決定、本根要用的停損／停利
    if i - 1 >= e_idx:
        prev_st = evaluate_exit(prof, side=side, entry_price=entry, init_stop=init_stop,
                                candles=candles, entry_index=e_idx, i=i - 1, ctx=ctx)
        stop_for_bar, tgt, disaster = prev_st.stop, prev_st.target, prev_st.disaster_stop
    else:
        stop_for_bar, tgt = init_stop, target_price(prof, side, entry, init_stop, symbol=mp.symbol)
        disaster = None
        if prof.stop_on_close and init_stop is not None:
            raw = entry - s * prof.disaster_mult * abs(entry - init_stop)
            disaster = round_to_tick(raw, "down" if side == "LONG" else "up", symbol=mp.symbol)

    intrabar_stop = disaster if prof.stop_on_close else stop_for_bar
    if intrabar_stop is not None and ((side == "LONG" and curr.low <= intrabar_stop) or
                                      (side == "SHORT" and curr.high >= intrabar_stop)):
        kind = "災難停損" if prof.stop_on_close else "停損"
        return PositionExitDecision("STOP_LOSS" if pnl_pct <= 0 else "TAKE_PROFIT",
                                    f"[{ACTIVE_PROFILE}] 盤中觸及{kind} {intrabar_stop:.2f}", pnl_pct), None
    if tgt is not None and ((side == "LONG" and curr.high >= tgt) or (side == "SHORT" and curr.low <= tgt)):
        return PositionExitDecision("TAKE_PROFIT", f"[{ACTIVE_PROFILE}] 觸及停利 {tgt:.2f}", pnl_pct), None

    st = evaluate_exit(prof, side=side, entry_price=entry, init_stop=init_stop,
                       candles=candles, entry_index=e_idx, i=i, ctx=ctx)
    if st.close_exit:
        return PositionExitDecision("TAKE_PROFIT" if pnl_pct > 0 else "STOP_LOSS",
                                    f"[{ACTIVE_PROFILE}] {st.close_exit}", pnl_pct), None

    if prof.eod_time == "13:30" and curr.time >= "13:20":
        return PositionExitDecision("TAKE_PROFIT" if pnl_pct > 0 else "STOP_LOSS",
                                    f"[{ACTIVE_PROFILE}] 收盤集合競價出場（13:25 後只收限價 ROD，請掛可成交的限價單）",
                                    pnl_pct), None
    if prof.eod_time != "13:30" and curr.time >= prof.eod_time:
        return PositionExitDecision("TAKE_PROFIT" if pnl_pct > 0 else "STOP_LOSS",
                                    f"[{ACTIVE_PROFILE}] {prof.eod_time} 收盤前出場", pnl_pct), None

    info = None
    new_stop = st.disaster_stop if prof.stop_on_close else st.stop
    if new_stop is not None and _LAST_STOP_NOTIFIED.get(key) != new_stop and new_stop != init_stop:
        _LAST_STOP_NOTIFIED[key] = new_stop
        note = "；".join(st.notes[-2:]) if st.notes else ""
        tgt_txt = f"｜停利 {st.target:.2f}" if st.target is not None else ""
        info = (f"停損調整為 {new_stop:.2f}（初始 {init_stop:.2f}，最大有利 {st.mfe_r:.1f}R）{tgt_txt}"
                f"{'｜' + note if note else ''}\n若有在券商掛條件單，請同步更新停損價。")
    elif key not in _LAST_STOP_NOTIFIED and init_stop is not None:
        _LAST_STOP_NOTIFIED[key] = init_stop
        tgt_txt = f"｜停利 {st.target:.2f}" if st.target is not None else "｜不設停利，抱到出場條件成立"
        info = (f"出場規則 {ACTIVE_PROFILE}：初始停損 {init_stop:.2f}{tgt_txt}\n"
                f"建議在券商掛停損條件單，避免來不及手動停損。")
    return None, info
