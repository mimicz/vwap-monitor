#!/usr/bin/env python3
"""
台股 5 分 K + VWAP 當沖策略回測程式 (fubon_vwap_backtester.py)
==========================================================================
用途：
  - 以與盤中監控腳本 (fubon_vwap_monitor.py) 一致的邏輯，對歷史 5 分 K 進行逐根回測
  - 統計所有「起漲訊號」與「起跌訊號」的後續成立率，並模擬實際分批進場、VWAP 停損、
    目標停利與 11:30 時間停損後的淨損益（含手續費與當沖證交稅）

支援三種資料來源：
  1. --source fubon : 透過富邦新一代 API 抓取真實 5 分 K（含真實成交量計算精準 VWAP）
  2. --source csv   : 讀取本機 CSV 檔（支援完整 OHLCV 或僅 timestamp,close 欄位）
  3. --demo         : 內建 2026/12/02 群創(3481) 與 2026/12/03 第一金(2892) 範例立即試跑

使用範例：
  python fubon_vwap_backtester.py --demo
  python fubon_vwap_backtester.py --source fubon --symbol 2892 --date 2026-12-03
  python fubon_vwap_backtester.py --source fubon --symbol 3481 --start 2026-11-25 --end 2026-12-03
  python fubon_vwap_backtester.py --source csv --csv-path data/2892_20261203.csv --ref-price 37.90
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, TypeVar
from zoneinfo import ZoneInfo

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from strategy_core import (
    Candle,
    StrategyParams,
    compute_vwap_and_bands,
    evaluate_bar_signals,
)

TZ_TAIPEI = ZoneInfo("Asia/Taipei")
T = TypeVar("T")


@dataclass
class Bar:
    date: str       # YYYY-MM-DD
    time: str       # HH:MM
    open: float
    high: float
    low: float
    close: float
    volume: float
    average: float
    vwap: float = 0.0
    sigma: float = 0.0
    upper_1: float = 0.0
    upper_2: float = 0.0
    lower_1: float = 0.0
    lower_2: float = 0.0


@dataclass
class SignalRecord:
    date: str
    time: str
    direction: str  # "LONG" or "SHORT" or "WARN"
    rule: str
    price: float
    vwap: float
    max_favorable_pct: float
    max_adverse_pct: float
    succeeded: bool
    note: str


@dataclass
class TradeRecord:
    date: str
    symbol: str
    entry_time: str
    entry_avg: float
    lots: int
    added_on: bool
    exit_time: str
    exit_price: float
    exit_reason: str
    gross_pnl: float
    cost: float
    net_pnl: float
    side: str = "LONG"


@dataclass
class StrategyConfig:
    first_batch_budget: float = 190_000.0   # 單批固定金額（約 15~20 萬）
    addon_budget: float = 0.0               # 半年回測實證取消追高加碼可大幅降回撤（預設 0）
    cost_rate: float = 0.004                # 來回交易成本（0.4%，談到3折可改 0.0024）
    target_net_profit: float = 4_500.0      # 單趟目標淨利上限（元）
    tp_pct: float = 2.5                     # 單筆目標報酬率停利（%）
    use_band_tp: bool = True                # 觸及 ±2σ 通道且帳面獲利時停利
    hard_stop_pct: float = 1.8              # 單筆硬停損上限（%）
    max_single_loss: float = 3_500.0        # 單筆硬停損上限（元）
    max_daily_loss: float = 10_000.0        # 單日總虧損熔斷線（元）
    max_trades_per_day: int = 1             # 每檔每日最多進場次數（預設 1 筆防盤整反覆巴臉）
    entry_start_hhmm: str = "09:20"         # 早盤觀察期結束時間
    last_entry_hhmm: str = "12:00"          # 做多最晚開新倉時間
    short_end_hhmm: str = "11:00"           # 做空最晚開新倉時間（半年實測 11:00 截止 PF 1.60 遠優於 12:00）
    time_stop_hhmm: str = "13:15"           # 尾盤平倉時間（半年實測 13:15 遠優於 11:30）
    gap_filter_pct: float = 3.0             # 跳空開高過濾門檻 (%)
    min_dynamic_range_pct: float = 1.5      # 截至當下之最低動態振幅（%），排除死魚盤
    signal_eval_pct: float = 1.0            # 訊號成立評估標準：後續往有利方向走出 >= 1.0%
    trade_side: str = "both"                # "long" | "short" | "both"（雙向模擬）
    allow_short_trades: bool = True         # 向下相容欄位（與 trade_side 連動）
    a_grade_only: bool = False              # True=僅執行 A 級起漲
    allow_addon_on_b_grade: bool = False    # B 級預設不加碼
    cap_b_grade_at_upper1: bool = True      # v2精華：僅對 B 級回踩加上 <= +1σ 反追高護欄（A 級不設限）
    enable_breakdown_short: bool = False    # 半年回測實證「帶量跌破均價線」PF 僅 0.21，預設關閉
    enable_upper2_alert: bool = True        # 記錄 +2σ 過熱帶分批停利參考
    enable_lower2_alert: bool = True        # 記錄 -2σ 過冷帶空單分批停利參考


def _bars_to_candles(bars: List[Bar]) -> List[Candle]:
    return [
        Candle(
            timestamp=f"{b.date}T{b.time}:00.000+08:00",
            date=b.date,
            time=b.time,
            open=b.open,
            high=b.high,
            low=b.low,
            close=b.close,
            volume=b.volume,
            average=b.average,
            vwap=b.vwap,
            sigma=b.sigma,
            upper_1=b.upper_1,
            upper_2=b.upper_2,
            lower_1=b.lower_1,
            lower_2=b.lower_2,
        )
        for b in bars
    ]


def compute_vwap_for_day(bars: List[Bar]) -> List[Bar]:
    """
    委派共用核心 strategy_core.compute_vwap_and_bands 計算單日累計 VWAP 與 ±1σ / ±2σ 標準差通道。
    """
    candles = compute_vwap_and_bands(_bars_to_candles(bars))
    for b, c in zip(bars, candles):
        b.vwap = c.vwap
        b.sigma = c.sigma
        b.upper_1 = c.upper_1
        b.upper_2 = c.upper_2
        b.lower_1 = c.lower_1
        b.lower_2 = c.lower_2
    return bars


def backtest_single_day(
    symbol: str,
    bars: List[Bar],
    ref_price: float,
    cfg: StrategyConfig,
) -> Tuple[List[SignalRecord], List[TradeRecord]]:
    """對單一交易日的 5 分 K 序列執行訊號統計與模擬交易回測（與 fubon_vwap_monitor.py 共用核心）。"""
    if len(bars) < 6:
        return [], []

    bars = compute_vwap_for_day(bars)
    candles = _bars_to_candles(bars)
    has_real_volume = any(b.volume > 0 for b in bars)
    open_price = bars[0].open

    # 早盤（09:00–09:15，前 4 根）高低點，與 fubon_vwap_monitor.py 的 candles[:4] 一致
    early_bars = [b for b in bars if b.time < cfg.entry_start_hhmm] or bars[:4]
    early_high = max(b.high for b in early_bars)

    core_params = StrategyParams(
        entry_start_hhmm=cfg.entry_start_hhmm,
        last_entry_hhmm=cfg.last_entry_hhmm,
        short_end_hhmm=cfg.short_end_hhmm,
        gap_filter_pct=cfg.gap_filter_pct,
        min_dynamic_range_pct=cfg.min_dynamic_range_pct,
        a_grade_only=cfg.a_grade_only,
        cap_b_grade_at_upper1=cfg.cap_b_grade_at_upper1,
        enable_breakdown_short=cfg.enable_breakdown_short,
        enable_upper2_alert=cfg.enable_upper2_alert,
        enable_lower2_alert=cfg.enable_lower2_alert,
    )

    signals: List[SignalRecord] = []
    trades: List[TradeRecord] = []
    upper2_recorded_today = False
    lower2_recorded_today = False

    # 模擬持倉狀態（支援做多／做空／雙向，每檔每日限 max_trades_per_day 筆）
    in_pos = False
    pos_side = "LONG"
    pos_lots = 0
    pos_avg = 0.0
    entry_time = ""
    added_on = False
    pos_grade = ""
    daily_pnl = 0.0

    allow_long = cfg.trade_side in ("long", "both")
    allow_short = cfg.trade_side in ("short", "both") and cfg.allow_short_trades

    for i in range(1, len(bars)):
        curr = bars[i]

        # --- A. 呼叫共用核心偵測訊號（與盤中監控 100% 同步） ---
        raw_signals, _ = evaluate_bar_signals(
            candles,
            i,
            ref_price=ref_price,
            open_price=open_price,
            early_high=early_high,
            params=core_params,
            is_monitor_mode=False,
            has_real_volume=has_real_volume,
        )
        detected: List[Tuple[str, str]] = []
        for rs in raw_signals:
            # ±2σ 停利提醒每檔每日各只記一次，與盤中監控一致不洗版
            if rs.signal_type == "+2σ過熱帶｜分批停利參考":
                if upper2_recorded_today:
                    continue
                upper2_recorded_today = True
            elif rs.signal_type == "-2σ過冷帶｜空單分批停利參考":
                if lower2_recorded_today:
                    continue
                lower2_recorded_today = True
            detected.append((rs.direction, rs.signal_type))

        # 評估每個偵測到的訊號在後續（至收盤或下一次反轉）是否成立
        future_bars = bars[i + 1 :]
        for direction, rule in detected:
            if not future_bars:
                continue
            if direction == "LONG":
                max_fav = max((fb.high - curr.close) / curr.close * 100.0 for fb in future_bars)
                max_adv = min((fb.low - curr.close) / curr.close * 100.0 for fb in future_bars)
                reached = False
                for fb in future_bars:
                    if (fb.high - curr.close) / curr.close * 100.0 >= cfg.signal_eval_pct:
                        reached = True
                        break
                    if fb.close < fb.vwap:
                        break
                note = "成立（達標前守穩VWAP）" if reached else "不成立（達標前跌破VWAP）"
            elif direction == "WARN":
                if rule == "-2σ過冷帶｜空單分批停利參考":
                    max_fav = max((fb.high - curr.close) / curr.close * 100.0 for fb in future_bars)
                    max_adv = min((fb.low - curr.close) / curr.close * 100.0 for fb in future_bars)
                    reached = max_fav >= cfg.signal_eval_pct
                    note = "有效回補（後續反彈>=1%）" if reached else "輕微震盪（反彈<1%）"
                else:
                    max_fav = max((curr.close - fb.low) / curr.close * 100.0 for fb in future_bars)
                    max_adv = min((curr.close - fb.high) / curr.close * 100.0 for fb in future_bars)
                    reached = max_fav >= cfg.signal_eval_pct
                    note = "有效逃頂（後續回落>=1%）" if reached else "輕微震盪（回落<1%）"
            else:
                max_fav = max((curr.close - fb.low) / curr.close * 100.0 for fb in future_bars)
                max_adv = min((curr.close - fb.high) / curr.close * 100.0 for fb in future_bars)
                reached = False
                for fb in future_bars:
                    if (curr.close - fb.low) / curr.close * 100.0 >= cfg.signal_eval_pct:
                        reached = True
                        break
                    if fb.close > fb.vwap:
                        break
                note = "成立（壓在VWAP下續跌）" if reached else "不成立（反轉站回VWAP）"

            signals.append(
                SignalRecord(
                    date=curr.date,
                    time=curr.time,
                    direction=direction,
                    rule=rule,
                    price=curr.close,
                    vwap=curr.vwap,
                    max_favorable_pct=round(max_fav, 2),
                    max_adverse_pct=round(max_adv, 2),
                    succeeded=reached,
                    note=note,
                )
            )

        # --- B. 模擬實戰交易執行（固定部位、±2σ/13:15 出場、每檔每日限 max_trades_per_day 筆） ---
        if not in_pos:
            if (
                len(trades) < cfg.max_trades_per_day
                and curr.time >= cfg.entry_start_hhmm
                and daily_pnl > -cfg.max_daily_loss
            ):
                long_rules = (
                    [rule for d, rule in detected if d == "LONG"]
                    if (allow_long and curr.time <= cfg.last_entry_hhmm)
                    else []
                )
                short_rules = (
                    [rule for d, rule in detected if d == "SHORT"]
                    if (allow_short and curr.time <= cfg.short_end_hhmm)
                    else []
                )
                if long_rules:
                    lots = max(1, int(cfg.first_batch_budget // (curr.close * 1000)))
                    in_pos = True
                    pos_side = "LONG"
                    pos_lots = lots
                    pos_avg = curr.close
                    entry_time = curr.time
                    added_on = False
                    pos_grade = "A" if long_rules[0].startswith("A級") else "B"
                elif short_rules:
                    lots = max(1, int(cfg.first_batch_budget // (curr.close * 1000)))
                    in_pos = True
                    pos_side = "SHORT"
                    pos_lots = lots
                    pos_avg = curr.close
                    entry_time = curr.time
                    added_on = False
                    pos_grade = "S"
        else:
            # 1. 選擇性加碼（預設 addon_budget=0 不加碼）
            if pos_side == "LONG" and cfg.addon_budget > 0:
                can_addon = (pos_grade == "A") or cfg.allow_addon_on_b_grade
                if (
                    can_addon
                    and not added_on
                    and curr.close > pos_avg
                    and curr.close > early_high
                    and curr.close > curr.vwap
                    and curr.time <= cfg.last_entry_hhmm
                ):
                    add_lots = max(1, int(cfg.addon_budget // (curr.close * 1000)))
                    total_cost = pos_avg * pos_lots + curr.close * add_lots
                    pos_lots += add_lots
                    pos_avg = total_cost / pos_lots
                    added_on = True

            # 2. 檢查出場條件（多空對稱）
            if pos_side == "LONG":
                gross = (curr.close - pos_avg) * pos_lots * 1000
                pnl_pct = (curr.close - pos_avg) / pos_avg * 100.0
                vwap_broken = curr.close < curr.vwap
                band_hit = cfg.use_band_tp and curr.upper_2 > 0 and (curr.high >= curr.upper_2 or curr.close >= curr.upper_2)
                band_label = "通道+2σ停利"
                vwap_label = "跌破VWAP停損"
            else:
                gross = (pos_avg - curr.close) * pos_lots * 1000
                pnl_pct = (pos_avg - curr.close) / pos_avg * 100.0
                vwap_broken = curr.close > curr.vwap
                band_hit = cfg.use_band_tp and curr.lower_2 > 0 and (curr.low <= curr.lower_2 or curr.close <= curr.lower_2)
                band_label = "通道-2σ停利"
                vwap_label = "站回VWAP停損"

            est_cost = (pos_avg + curr.close) / 2.0 * pos_lots * 1000 * cfg.cost_rate
            net = gross - est_cost

            exit_reason = ""
            if pnl_pct >= cfg.tp_pct or net >= cfg.target_net_profit:
                exit_reason = "達標停利"
            elif band_hit and gross > est_cost:
                exit_reason = band_label
            elif pnl_pct <= -cfg.hard_stop_pct or net <= -cfg.max_single_loss:
                exit_reason = "觸及單筆硬停損"
            elif vwap_broken:
                exit_reason = vwap_label
            elif curr.time >= cfg.time_stop_hhmm:
                exit_reason = f"{cfg.time_stop_hhmm}平倉"

            if exit_reason:
                trades.append(
                    TradeRecord(
                        date=curr.date,
                        symbol=symbol,
                        entry_time=entry_time,
                        entry_avg=round(pos_avg, 3),
                        lots=pos_lots,
                        added_on=added_on,
                        exit_time=curr.time,
                        exit_price=curr.close,
                        exit_reason=exit_reason,
                        gross_pnl=round(gross, 0),
                        cost=round(est_cost, 0),
                        net_pnl=round(net, 0),
                        side=pos_side,
                    )
                )
                daily_pnl += net
                in_pos = False
                pos_lots = 0
                pos_avg = 0.0

    # 收盤前若仍有未平倉部位強制平倉
    if in_pos:
        last_bar = bars[-1]
        if pos_side == "LONG":
            gross = (last_bar.close - pos_avg) * pos_lots * 1000
        else:
            gross = (pos_avg - last_bar.close) * pos_lots * 1000
        est_cost = (pos_avg + last_bar.close) / 2.0 * pos_lots * 1000 * cfg.cost_rate
        net = gross - est_cost
        trades.append(
            TradeRecord(
                date=last_bar.date,
                symbol=symbol,
                entry_time=entry_time,
                entry_avg=round(pos_avg, 3),
                lots=pos_lots,
                added_on=added_on,
                exit_time=last_bar.time,
                exit_price=last_bar.close,
                exit_reason="收盤強制平倉",
                gross_pnl=round(gross, 0),
                cost=round(est_cost, 0),
                net_pnl=round(net, 0),
                side=pos_side,
            )
        )

    return signals, trades


def _call_with_retry(
    func: Callable[[], T],
    action_label: str,
    max_retries: int = 3,
    base_delay: float = 2.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> T:
    """針對富邦歷史行情 API 提供 429 限速與 5xx 暫時錯誤的指數退避重試。"""
    last_exc: Optional[Exception] = None
    for attempt in range(max_retries + 1):
        try:
            return func()
        except Exception as exc:
            last_exc = exc
            status_code = getattr(exc, "status_code", None)
            retryable = status_code == 429 or (isinstance(status_code, int) and status_code >= 500) or status_code is None
            if not retryable or attempt >= max_retries:
                raise
            delay = base_delay * (2 ** attempt)
            print(f"[{action_label}] API 暫時失敗（HTTP {status_code}），{delay:.1f} 秒後重試（第 {attempt + 1}/{max_retries} 次）...")
            sleep_fn(delay)
    assert last_exc is not None
    raise last_exc


def _parse_bar_items(raw_bars: List[dict]) -> Dict[str, List[Bar]]:
    grouped: Dict[str, List[Bar]] = {}
    for item in raw_bars:
        ts = str(item.get("date", ""))
        if len(ts) < 16:
            continue
        d_str = ts[:10]
        t_str = ts[11:16]
        o = float(item.get("open") or 0)
        h = float(item.get("high") or o)
        l = float(item.get("low") or o)
        c = float(item.get("close") or o)
        v = float(item.get("volume") or 0)
        avg = float(item.get("average") or 0)
        if c <= 0:
            continue
        grouped.setdefault(d_str, []).append(Bar(d_str, t_str, o, h, l, c, v, avg))
    return grouped


def fetch_bars_with_rest_stock(
    rest_stock: Any,
    symbol: str,
    start_date: str,
    end_date: str,
    *,
    dump_raw: bool = False,
    today_override: Optional[str] = None,
) -> Dict[str, Tuple[float, List[Bar]]]:
    """使用已初始化的富邦 rest_stock 抓取 5 分 K 與前一日收盤參考價（嚴格僅讀行情，無下單）。
    若查詢區間包含今日且 historical.candles 尚未入庫今日資料（常見於剛收盤時），
    自動改由 intraday.candles + intraday.quote 補抓今日完整 5 分 K。
    """
    start_dt = datetime.strptime(start_date, "%Y-%m-%d")
    daily_from = (start_dt - timedelta(days=14)).strftime("%Y-%m-%d")
    today_str = today_override or datetime.now(TZ_TAIPEI).strftime("%Y-%m-%d")

    raw_bars: List[dict] = []
    try:
        resp = _call_with_retry(
            lambda: rest_stock.historical.candles(
                **{"symbol": symbol, "from": start_date, "to": end_date, "timeframe": "5", "sort": "asc"}
            ),
            action_label=f"historical_5m:{symbol}",
        )
        raw_bars = resp.get("data", []) if isinstance(resp, dict) else []
    except Exception as exc:
        if getattr(exc, "status_code", None) == 404 and start_date <= today_str <= end_date:
            raw_bars = []
        else:
            raise

    daily_data: List[dict] = []
    try:
        daily_resp = _call_with_retry(
            lambda: rest_stock.historical.candles(
                **{"symbol": symbol, "from": daily_from, "to": end_date, "timeframe": "D", "sort": "asc"}
            ),
            action_label=f"historical_D:{symbol}",
        )
        daily_data = daily_resp.get("data", []) if isinstance(daily_resp, dict) else []
    except Exception as exc:
        if getattr(exc, "status_code", None) != 404:
            raise

    grouped = _parse_bar_items(raw_bars)
    intraday_ref_price: Optional[float] = None

    # 若查詢涵蓋今日但 historical 尚未入庫今日 5 分 K，自動改抓 intraday.candles + intraday.quote
    if start_date <= today_str <= end_date and today_str not in grouped and hasattr(rest_stock, "intraday"):
        intra_resp = _call_with_retry(
            lambda: rest_stock.intraday.candles(symbol=symbol, timeframe="5", sort="asc"),
            action_label=f"intraday_5m:{symbol}",
        )
        intra_bars = intra_resp.get("data", []) if isinstance(intra_resp, dict) else []
        intra_grouped = _parse_bar_items(intra_bars)
        if today_str in intra_grouped:
            grouped[today_str] = intra_grouped[today_str]
            quote_resp = _call_with_retry(
                lambda: rest_stock.intraday.quote(symbol=symbol),
                action_label=f"intraday_quote:{symbol}",
            )
            if isinstance(quote_resp, dict):
                ref_val = float(quote_resp.get("referencePrice") or quote_resp.get("previousClose") or 0)
                if ref_val > 0:
                    intraday_ref_price = ref_val
            if dump_raw:
                print(f"[INFO] {symbol} 今日 {today_str} 歷史庫尚未入庫，已自動改由 intraday.candles 補抓 {len(grouped[today_str])} 根 5 分 K。")

    if dump_raw:
        sample_5m = raw_bars[:2] + (["..."] if len(raw_bars) > 4 else []) + raw_bars[-2:] if raw_bars else []
        sample_d = daily_data[-3:] if daily_data else []
        print(
            "[RAW DUMP] historical.candles\n"
            + json.dumps(
                {
                    "symbol": symbol,
                    "range": {"from": start_date, "to": end_date, "daily_from": daily_from},
                    "5m_count": len(raw_bars),
                    "5m_sample": sample_5m,
                    "daily_count": len(daily_data),
                    "daily_tail": sample_d,
                    "intraday_fallback_today": today_str in grouped and intraday_ref_price is not None,
                },
                ensure_ascii=False,
                indent=2,
                default=str,
            )
        )

    daily_closes = {
        str(d["date"])[:10]: float(d["close"])
        for d in daily_data
        if isinstance(d, dict) and d.get("date") and d.get("close") is not None
    }
    sorted_dates = sorted(daily_closes.keys())

    result: Dict[str, Tuple[float, List[Bar]]] = {}
    for d_str, day_bars in sorted(grouped.items()):
        day_bars.sort(key=lambda b: b.time)
        if d_str == today_str and intraday_ref_price is not None:
            ref_p = intraday_ref_price
        else:
            prev_dates = [x for x in sorted_dates if x < d_str]
            ref_p = daily_closes[prev_dates[-1]] if prev_dates else day_bars[0].open
        result[d_str] = (ref_p, day_bars)
    return result


def load_bars_multi_from_fubon(
    symbols: List[str],
    start_date: str,
    end_date: str,
    *,
    dump_raw: bool = False,
) -> Dict[str, Dict[str, Tuple[float, List[Bar]]]]:
    """單次登入富邦 API，依序抓取多檔標的指定日期區間的真實 5 分 K 資料。"""
    from fubon_neo.sdk import FubonSDK

    fubon_id = os.getenv("FUBON_ID", "").strip()
    fubon_pw = os.getenv("FUBON_PASSWORD", "").strip()
    cert_path = os.getenv("FUBON_CERT_PATH", "").strip()
    cert_pw = os.getenv("FUBON_CERT_PASSWORD", "").strip()
    if not all([fubon_id, fubon_pw, cert_path, cert_pw]):
        raise RuntimeError("使用 --source fubon 需先於 .env 設定 FUBON_ID / PASSWORD / CERT_PATH / CERT_PASSWORD")
    if not Path(cert_path).exists():
        raise FileNotFoundError(f"找不到富邦憑證檔案：{cert_path}")

    sdk = None
    for attempt in range(3):
        try:
            sdk = FubonSDK()
            break
        except Exception as exc:
            if "IO error" in str(exc) and attempt < 2:
                print(f"[富邦連線] 初始化瞬斷（{exc}），2 秒後重試（第 {attempt + 1}/2 次）...")
                time.sleep(2.0)
                continue
            raise
    assert sdk is not None
    login_res = sdk.login(fubon_id, fubon_pw, cert_path, cert_pw)
    if not getattr(login_res, "is_success", False):
        raise RuntimeError(f"富邦 API 登入失敗：{login_res}")

    try:
        for attempt in range(3):
            try:
                sdk.init_realtime()
                break
            except Exception as exc:
                err_s = str(exc)
                if ("Dns Failed" in err_s or "IO error" in err_s or "11001" in err_s) and attempt < 2:
                    print(f"[富邦連線] 行情授權初始化瞬斷（{exc}），2 秒後重試（第 {attempt + 1}/2 次）...")
                    time.sleep(2.0)
                    continue
                raise
        rest_stock = sdk.marketdata.rest_client.stock
        return {
            sym: fetch_bars_with_rest_stock(rest_stock, sym, start_date, end_date, dump_raw=dump_raw)
            for sym in symbols
        }
    finally:
        try:
            sdk.logout()
        except Exception:
            pass
        try:
            if hasattr(sdk, "shutdown"):
                sdk.shutdown()
        except Exception:
            pass


def load_bars_from_fubon(
    symbol: str,
    start_date: str,
    end_date: str,
    *,
    dump_raw: bool = False,
) -> Dict[str, Tuple[float, List[Bar]]]:
    """透過富邦新一代 API 取得單一標的指定日期區間的真實 5 分 K 資料。"""
    return load_bars_multi_from_fubon([symbol], start_date, end_date, dump_raw=dump_raw).get(symbol, {})


def load_bars_from_csv(csv_path: str, ref_price: float) -> Dict[str, Tuple[float, List[Bar]]]:
    """
    讀取本機 CSV。支援兩種格式：
      1) date,time,open,high,low,close,volume（或 timestamp,open,high,low,close,volume）
      2) timestamp,close（簡化切片格式）
    """
    grouped: Dict[str, List[Bar]] = {}
    with open(csv_path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        prev_c: Optional[float] = None
        for row in reader:
            ts = (row.get("timestamp") or row.get("datetime") or "").strip()
            if ts and len(ts) >= 16:
                d_str, t_str = ts[:10], ts[11:16]
            else:
                d_str = (row.get("date") or "2026-01-01").strip()[:10]
                t_str = (row.get("time") or "09:00").strip()[:5]

            c = float(row["close"])
            o = float(row["open"]) if row.get("open") else (prev_c if prev_c is not None else c)
            h = float(row["high"]) if row.get("high") else max(o, c)
            l = float(row["low"]) if row.get("low") else min(o, c)
            v = float(row["volume"]) if row.get("volume") else 0.0
            avg = float(row["average"]) if row.get("average") else 0.0
            grouped.setdefault(d_str, []).append(Bar(d_str, t_str, o, h, l, c, v, avg))
            prev_c = c

    return {d: (ref_price if ref_price > 0 else bs[0].open, bs) for d, bs in sorted(grouped.items())}


def build_demo_datasets() -> List[Tuple[str, str, float, List[Bar]]]:
    """內建 12/02 群創(3481) 與 12/03 第一金(2892) 5 分鐘切片資料供免金鑰立即驗證。"""
    def make_bars(date_str: str, pts: List[Tuple[str, float]]) -> List[Bar]:
        bars: List[Bar] = []
        for idx, (t, p) in enumerate(pts):
            prev_p = pts[idx - 1][1] if idx > 0 else p
            bars.append(Bar(date_str, t, prev_p, max(prev_p, p), min(prev_p, p), p, 0.0, 0.0))
        return bars

    innolux_1202 = [
        ("09:00", 37.15), ("09:05", 37.35), ("09:10", 37.40), ("09:15", 37.05),
        ("09:20", 37.10), ("09:25", 37.40), ("09:30", 37.20), ("09:35", 37.20),
        ("09:40", 37.10), ("09:45", 37.30), ("09:50", 37.60), ("09:55", 37.40),
        ("10:00", 37.20), ("10:05", 37.20), ("10:10", 36.90), ("10:15", 36.55),
        ("10:20", 36.50), ("10:25", 36.45), ("10:30", 36.10), ("10:35", 36.05),
        ("10:40", 36.50), ("10:45", 36.45), ("10:50", 36.45), ("10:55", 36.10),
        ("11:00", 36.30), ("11:05", 36.20), ("11:10", 35.95), ("11:15", 35.65),
        ("11:20", 35.85), ("11:25", 35.90), ("11:30", 36.10), ("11:35", 35.75),
        ("11:40", 35.60), ("11:45", 35.75), ("11:50", 35.85), ("11:55", 36.15),
        ("12:00", 36.10), ("12:05", 36.20), ("12:10", 35.85), ("12:15", 35.75),
        ("12:20", 35.60), ("12:25", 35.55), ("12:30", 35.65), ("12:35", 35.75),
        ("12:40", 35.70), ("12:45", 35.50), ("12:50", 35.30), ("12:55", 35.15),
        ("13:00", 35.10), ("13:05", 35.45), ("13:10", 35.25), ("13:15", 35.35),
        ("13:20", 35.30), ("13:25", 35.50), ("13:30", 35.60),
    ]
    first_fin_1203 = [
        ("09:00", 37.60), ("09:05", 38.00), ("09:10", 37.85), ("09:15", 38.20),
        ("09:20", 38.25), ("09:25", 38.30), ("09:30", 37.80), ("09:35", 37.60),
        ("09:40", 37.55), ("09:45", 37.80), ("09:50", 37.70), ("09:55", 37.85),
        ("10:00", 37.85), ("10:05", 37.80), ("10:10", 37.80), ("10:15", 37.85),
        ("10:20", 37.85), ("10:25", 37.85), ("10:30", 37.90), ("10:35", 38.00),
        ("10:40", 38.25), ("10:45", 38.25), ("10:50", 38.35), ("10:55", 38.55),
        ("11:00", 38.55), ("11:05", 38.75), ("11:10", 38.90), ("11:15", 38.90),
        ("11:20", 38.75), ("11:25", 38.80), ("11:30", 38.70), ("11:35", 38.80),
        ("11:40", 38.90), ("11:45", 38.95), ("11:50", 38.95), ("11:55", 38.90),
        ("12:00", 38.90), ("12:05", 38.85), ("12:10", 38.70), ("12:15", 38.20),
        ("12:20", 38.05), ("12:25", 38.50), ("12:30", 38.45), ("12:35", 38.55),
        ("12:40", 38.70), ("12:45", 38.95), ("12:50", 38.90), ("12:55", 38.95),
        ("13:00", 38.90), ("13:05", 38.95), ("13:10", 38.30), ("13:15", 38.35),
        ("13:20", 37.90), ("13:25", 38.10), ("13:30", 37.90),
    ]
    return [
        ("3481 群創", "2026-12-02", 36.00, make_bars("2026-12-02", innolux_1202)),
        ("2892 第一金", "2026-12-03", 37.90, make_bars("2026-12-03", first_fin_1203)),
    ]


def print_report(label: str, signals: List[SignalRecord], trades: List[TradeRecord]) -> None:
    print("=" * 78)
    print(f"回測標的：{label}")
    print("=" * 78)
    print("【訊號成立統計】")
    if not signals:
        print("  （無觸發訊號）")
    else:
        for s in signals:
            mark = "✔" if s.succeeded else "✘"
            tag = "起漲" if s.direction == "LONG" else ("警訊" if s.direction == "WARN" else "起跌")
            print(
                f"  {mark} [{s.date} {s.time}] {tag}｜{s.rule:<13} "
                f"價 {s.price:>6.2f} / VWAP {s.vwap:>6.2f}｜"
                f"最大順勢 {s.max_favorable_pct:>+5.2f}%｜{s.note}"
            )
        long_sigs = [s for s in signals if s.direction == "LONG"]
        short_sigs = [s for s in signals if s.direction == "SHORT"]
        warn_sigs = [s for s in signals if s.direction == "WARN"]
        long_ok = sum(1 for s in long_sigs if s.succeeded)
        short_ok = sum(1 for s in short_sigs if s.succeeded)
        dir_total = len(long_sigs) + len(short_sigs)
        rate_str = f"{(long_ok + short_ok) / dir_total * 100:.1f}%" if dir_total > 0 else "N/A"
        warn_str = f"｜轉弱警訊：{len(warn_sigs)}筆" if warn_sigs else ""
        print(
            f"  --> 起漲成立：{long_ok}/{len(long_sigs)}｜"
            f"起跌成立：{short_ok}/{len(short_sigs)}｜"
            f"總成立率：{(long_ok + short_ok)}/{dir_total} ({rate_str}){warn_str}"
        )

    print("\n【模擬實戰交易（含稅費）】")
    if not trades:
        print("  （未進場交易）")
    else:
        total_net = 0.0
        for tr in trades:
            total_net += tr.net_pnl
            action = "放空" if tr.side == "SHORT" else "買進"
            addon_str = "（含順勢加碼）" if tr.added_on else "（單批固定部位）"
            print(
                f"  • {tr.entry_time} {action} {tr.lots} 張均價 {tr.entry_avg:.3f} {addon_str} -> "
                f"{tr.exit_time} @ {tr.exit_price:.2f} [{tr.exit_reason}]｜"
                f"毛利 {tr.gross_pnl:>+7.0f}｜成本 {tr.cost:>5.0f}｜淨損益 {tr.net_pnl:>+7.0f} 元"
            )
        print(f"  --> 累計模擬淨損益：{total_net:>+,.0f} 元\n")


def print_summary(
    day_count: int,
    signals: List[SignalRecord],
    trades: List[TradeRecord],
    cost_rate: float,
) -> None:
    """多日／多標的回測時印出整體彙總統計。"""
    print("=" * 78)
    print(f"整體回測彙總（共 {day_count} 個交易日／樣本，成本費率 {cost_rate * 100:.2f}%）")
    print("=" * 78)
    if signals:
        long_s = [s for s in signals if s.direction == "LONG"]
        short_s = [s for s in signals if s.direction == "SHORT"]
        warn_s = [s for s in signals if s.direction == "WARN"]
        long_ok = sum(1 for s in long_s if s.succeeded)
        short_ok = sum(1 for s in short_s if s.succeeded)
        total_ok = long_ok + short_ok
        dir_n = len(long_s) + len(short_s)
        rate = f"{total_ok / dir_n * 100:.1f}%" if dir_n > 0 else "N/A"
        warn_info = f"（另含轉弱警訊 {len(warn_s)} 筆）" if warn_s else ""
        print(
            f"  訊號總計：{dir_n} 筆｜起漲成立 {long_ok}/{len(long_s)}｜"
            f"起跌成立 {short_ok}/{len(short_s)}｜總成立率 {rate}{warn_info}"
        )
    else:
        print("  訊號總計：0 筆")

    if trades:
        win_cnt = sum(1 for t in trades if t.net_pnl > 0)
        total_gross = sum(t.gross_pnl for t in trades)
        total_cost = sum(t.cost for t in trades)
        total_net = sum(t.net_pnl for t in trades)
        print(
            f"  模擬交易：{len(trades)} 筆｜勝率 {win_cnt}/{len(trades)} ({win_cnt / len(trades) * 100:.1f}%)｜"
            f"毛利 {total_gross:>+,.0f}｜成本 {total_cost:>,.0f}｜累計淨損益 {total_net:>+,.0f} 元"
        )
    else:
        print("  模擬交易：0 筆")
    print()


def export_results_csv(path: str, signals: List[SignalRecord], trades: List[TradeRecord]) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["date", "time", "direction", "rule", "price", "vwap", "max_favorable_pct", "max_adverse_pct", "succeeded", "note"])
        for s in signals:
            writer.writerow([s.date, s.time, s.direction, s.rule, s.price, s.vwap, s.max_favorable_pct, s.max_adverse_pct, s.succeeded, s.note])
    print(f"已匯出訊號回測明細至：{out_path}")

    if trades:
        trades_path = out_path.with_name(f"{out_path.stem}_trades{out_path.suffix or '.csv'}")
        with trades_path.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(["date", "symbol", "side", "entry_time", "entry_avg", "lots", "added_on", "exit_time", "exit_price", "exit_reason", "gross_pnl", "cost", "net_pnl"])
            for tr in trades:
                writer.writerow([tr.date, tr.symbol, tr.side, tr.entry_time, tr.entry_avg, tr.lots, tr.added_on, tr.exit_time, tr.exit_price, tr.exit_reason, tr.gross_pnl, tr.cost, tr.net_pnl])
        print(f"已匯出模擬交易明細至：{trades_path}")


def print_v1_v2_comparison(
    entries: List[Tuple[str, float, List[Bar]]],
    cfg_new: StrategyConfig,
) -> None:
    """並列比較舊版 v1（可加碼＋11:30平倉＋無通道護欄）與最新 v3 雙向精華版績效。"""
    cfg_v1 = StrategyConfig(
        cost_rate=cfg_new.cost_rate,
        addon_budget=190_000.0,
        target_net_profit=3_000.0,
        tp_pct=99.0,
        use_band_tp=False,
        time_stop_hhmm="11:30",
        max_trades_per_day=99,
        trade_side="long",
        allow_short_trades=False,
        a_grade_only=cfg_new.a_grade_only,
        allow_addon_on_b_grade=cfg_new.allow_addon_on_b_grade,
        cap_b_grade_at_upper1=False,
        enable_breakdown_short=True,
        enable_upper2_alert=False,
        enable_lower2_alert=False,
    )

    def _run(cfg: StrategyConfig) -> dict:
        all_t: List[TradeRecord] = []
        for sym, ref_p, raw_bars in entries:
            cloned = [Bar(**vars(b)) for b in raw_bars]
            _, trs = backtest_single_day(sym, cloned, ref_p, cfg)
            all_t.extend(trs)
        n = len(all_t)
        wins = [t.net_pnl for t in all_t if t.net_pnl > 0]
        losses = [t.net_pnl for t in all_t if t.net_pnl <= 0]
        sum_win = sum(wins)
        sum_loss = abs(sum(losses))
        pf = (sum_win / sum_loss) if sum_loss > 0 else (float("inf") if sum_win > 0 else 0.0)
        tot_net = sum(t.net_pnl for t in all_t)
        return {
            "count": n,
            "win_rate": (len(wins) / n * 100.0) if n else 0.0,
            "avg_net": (tot_net / n) if n else 0.0,
            "worst": min((t.net_pnl for t in all_t), default=0.0),
            "total_net": tot_net,
            "pf": pf,
        }

    m1 = _run(cfg_v1)
    m2 = _run(cfg_new)

    print("=" * 98)
    print(f"【舊版 v1 vs 最新 v3 精華版對照】（共 {len(entries)} 個樣本，成本費率 {cfg_new.cost_rate * 100:.2f}%，方向：{cfg_new.trade_side}）")
    print("=" * 98)
    print(f"{'版本':<26} | {'交易次數':>6} | {'勝率':>7} | {'平均單筆':>9} | {'最大單筆虧損':>10} | {'累計淨損益':>10} | {'獲利因子':>7}")
    print("-" * 98)
    for lbl, m in [
        ("舊版 v1（加碼+11:30平+無護欄）", m1),
        ("最新 v3（固定單+±2σ/13:15）", m2),
    ]:
        pf_s = "∞" if m["pf"] == float("inf") else f"{m['pf']:.2f}"
        print(
            f"{lbl:<26} | {m['count']:>6} | {m['win_rate']:>6.1f}% | "
            f"{m['avg_net']:>+9,.0f} | {m['worst']:>+10,.0f} | {m['total_net']:>+10,.0f} | {pf_s:>7}"
        )
    print()


def main() -> int:
    parser = argparse.ArgumentParser(description="台股 5 分 K + VWAP 當沖策略回測工具")
    parser.add_argument("--demo", action="store_true", help="執行內建 12/02 群創與 12/03 第一金範例回測")
    parser.add_argument("--source", choices=["fubon", "csv"], default="csv", help="資料來源")
    parser.add_argument("--symbol", default="2892", help="股票代號（如 2892、3481）")
    parser.add_argument("--date", help="單日回測日期 YYYY-MM-DD（--source fubon 用）")
    parser.add_argument("--start", help="區間起始日期 YYYY-MM-DD")
    parser.add_argument("--end", help="區間結束日期 YYYY-MM-DD")
    parser.add_argument("--csv-path", help="本機 CSV 路徑（--source csv 用）")
    parser.add_argument("--ref-price", type=float, default=0.0, help="昨收參考價（CSV 單日回測選填）")
    parser.add_argument("--cost-rate", type=float, default=0.004, help="來回交易成本比例（預設 0.004 即 0.4%，3折請設 0.0024）")
    parser.add_argument("--side", choices=["long", "short", "both"], default="both", help="交易模擬方向（預設 both=雙向）")
    parser.add_argument("--max-trades-day", type=int, default=1, help="每檔每日最多進場筆數（預設 1）")
    parser.add_argument("--time-stop", default="13:15", help="尾盤平倉時間 HH:MM（預設 13:15）")
    parser.add_argument("--addon-budget", type=float, default=0.0, help="順勢加碼金額（預設 0 不加碼）")
    parser.add_argument("--a-only", action="store_true", help="僅回測 A 級起漲訊號")
    parser.add_argument("--addon-b", action="store_true", help="允許 B 級起漲也執行加碼（需搭配 --addon-budget > 0）")
    parser.add_argument("--compare-v1", action="store_true", help="並列比較舊版 v1 與最新 v3 精華版績效")
    parser.add_argument("--export-csv", help="匯出訊號明細至指定 CSV 檔案（同時產出 *_trades.csv）")
    parser.add_argument("--dump-raw", action="store_true", help="搭配 --source fubon 印出歷史行情原始欄位結構")
    args = parser.parse_args()

    cfg = StrategyConfig(
        cost_rate=args.cost_rate,
        trade_side=args.side,
        allow_short_trades=(args.side in ("short", "both")),
        max_trades_per_day=args.max_trades_day,
        time_stop_hhmm=args.time_stop,
        addon_budget=args.addon_budget,
        a_grade_only=args.a_only,
        allow_addon_on_b_grade=args.addon_b,
    )
    all_signals: List[SignalRecord] = []
    all_trades: List[TradeRecord] = []
    compare_entries: List[Tuple[str, float, List[Bar]]] = []
    sample_count = 0

    if args.demo:
        datasets = build_demo_datasets()
        sample_count = len(datasets)
        for label, _, ref_p, bars in datasets:
            compare_entries.append((label, ref_p, [Bar(**vars(b)) for b in bars]))
            sigs, trs = backtest_single_day(label, bars, ref_p, cfg)
            print_report(label, sigs, trs)
            all_signals.extend(sigs)
            all_trades.extend(trs)
    elif args.source == "fubon":
        today_tw = datetime.now(TZ_TAIPEI).strftime("%Y-%m-%d")
        start = args.start or args.date or today_tw
        end = args.end or args.date or start
        symbols = [s.strip() for s in args.symbol.split(",") if s.strip()]
        multi_map = load_bars_multi_from_fubon(symbols, start, end, dump_raw=args.dump_raw)
        for sym in symbols:
            day_map = multi_map.get(sym, {})
            if not day_map:
                print(f"[提示] 查無 {sym} 於 {start} ~ {end} 的 5 分 K 資料（請確認日期是否為交易日或代號是否正確）。")
                continue
            sample_count += len(day_map)
            for d_str, (ref_p, bars) in day_map.items():
                compare_entries.append((sym, ref_p, [Bar(**vars(b)) for b in bars]))
                sigs, trs = backtest_single_day(sym, bars, ref_p, cfg)
                print_report(f"{sym} ({d_str}｜昨收參考 {ref_p:.2f})", sigs, trs)
                all_signals.extend(sigs)
                all_trades.extend(trs)
    else:
        if not args.csv_path:
            parser.error("使用 --source csv 時必須提供 --csv-path，或改加 --demo 試跑範例。")
        day_map = load_bars_from_csv(args.csv_path, args.ref_price)
        if not day_map:
            print(f"[提示] CSV 檔案無有效 K 棒資料：{args.csv_path}")
            return 0
        sample_count = len(day_map)
        for d_str, (ref_p, bars) in day_map.items():
            compare_entries.append((args.symbol, ref_p, [Bar(**vars(b)) for b in bars]))
            sigs, trs = backtest_single_day(args.symbol, bars, ref_p, cfg)
            print_report(f"{args.symbol} ({d_str})", sigs, trs)
            all_signals.extend(sigs)
            all_trades.extend(trs)

    if sample_count > 1:
        print_summary(sample_count, all_signals, all_trades, cfg.cost_rate)

    if args.compare_v1 and compare_entries:
        print_v1_v2_comparison(compare_entries, cfg)

    if args.export_csv and (all_signals or all_trades):
        export_results_csv(args.export_csv, all_signals, all_trades)

    return 0


if __name__ == "__main__":
    sys.exit(main())