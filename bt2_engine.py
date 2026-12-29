#!/usr/bin/env python3
"""
當沖回測引擎 v2 (bt2_engine.py)
==========================================================================
跟舊版 fubon_vwap_backtester.py 的差別（都是為了讓回測更接近實盤）：
  1. 成交時點：訊號在 K 棒「收定後」才知道，預設在「下一根開盤」成交（--fill-mode next_open）。
     也可切回舊版假設（訊號 K 棒收盤價成交、無滑價）做對照。
  2. 滑價：市價／觸價單依台股檔位加上不利滑價（預設 1 檔）；限價停利單不計滑價。
  3. 盤中停損：停損價在 K 棒內被觸及就出場；開盤直接跳空穿越則以開盤價成交。
     同一根 K 棒同時碰到停損與停利時，一律保守當作先停損。
  4. 真實成本：手續費（折扣、最低 20 元、各邊分開算）＋ 當沖證交稅 0.15%（只課賣出那一邊）。
  5. 只用「盤前已知」的資訊選股（前一日量、前 20 日振幅、前 14 日 ATR／量能基準），避免偷看未來。

純運算模組，不含任何網路請求或下單邏輯。
"""

from __future__ import annotations

import csv
import math
import random
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from strategy_core import Candle, compute_vwap_and_bands
from tw_market import CostModel, apply_slippage, breakeven_win_rate, tick_size

# ---------------------------------------------------------------------------
# 資料結構
# ---------------------------------------------------------------------------


@dataclass
class DayData:
    symbol: str
    date: str
    ref_price: float
    candles: List[Candle]
    # ---- 以下皆為「開盤前」即可得知的資訊 ----
    prev_volume: Optional[float] = None        # 前一日成交量（5 分 K 加總；富邦分 K 單位為「張」）
    avg_range_20d: Optional[float] = None      # 前 20 日平均日振幅（%）
    atr14: Optional[float] = None              # 前 14 日 ATR（元）
    cumvol_baseline: Optional[Dict[str, float]] = None  # 前 N 日各時點「開盤累計量」平均（算 RVOL 用）
    noise_baseline: Optional[Dict[str, float]] = None   # 前 14 日各時點 |收盤/開盤 − 1| 平均（噪音邊界用）
    tags: Dict[str, bool] = field(default_factory=dict)  # 選股結果標記（例如 orb_selected）

    def cum_volume(self, i: int) -> float:
        return sum(c.volume for c in self.candles[: i + 1])

    def rvol_at(self, i: int) -> Optional[float]:
        """同時段相對量能：今日開盤累計量 ÷ 前 N 日同時段累計量平均。"""
        if not self.cumvol_baseline or i < 0 or i >= len(self.candles):
            return None
        base = self.cumvol_baseline.get(self.candles[i].time)
        if not base or base <= 0:
            return None
        return self.cum_volume(i) / base


@dataclass
class EntryIntent:
    side: str                      # "LONG" | "SHORT"
    label: str                     # 訊號名稱
    order: str = "market"          # market=下一根開盤市價｜stop=觸價單
    trigger: float = 0.0           # 觸價單觸發價
    expire_time: str = "13:00"     # 觸價單有效至此 K 棒（含）
    stop_loss: Optional[float] = None    # 絕對停損價（盤中觸價）
    take_profit: Optional[float] = None  # 絕對停利價（限價）
    sl_pct: Optional[float] = None       # 相對成交價的停損 %（成交後換算）
    tp_pct: Optional[float] = None       # 相對成交價的停利 %
    sl_dist: Optional[float] = None      # 相對成交價的停損距離（元，例如 ATR × 0.1）
    tp_r: Optional[float] = None         # 停利 = 成交價 ± tp_r × 初始風險
    min_sl_ticks: float = 0.0            # 停損至少離成交價幾檔
    entry_slip_ticks: Optional[float] = None  # 進場滑價檔數（None = 用 CostModel 設定；0 = 參與集合競價）
    signal_index: int = -1


@dataclass
class Position:
    side: str
    label: str
    signal_time: str
    entry_index: int
    entry_time: str
    entry_price: float
    shares: int
    stop_loss: Optional[float]
    take_profit: Optional[float]
    risk_per_share: float
    via_stop_order: bool
    initial_stop: Optional[float] = None
    mfe: float = 0.0   # 最大有利（%）
    mae: float = 0.0   # 最大不利（%）


@dataclass
class Trade:
    strategy: str
    symbol: str
    date: str
    side: str
    label: str
    signal_time: str
    entry_time: str
    entry_price: float
    exit_time: str
    exit_price: float
    exit_reason: str
    shares: int
    gross: float
    commission: int
    tax: int
    net: float
    ret_pct: float
    r_multiple: Optional[float]
    mfe_pct: float
    mae_pct: float
    bars_held: int


@dataclass
class EngineConfig:
    notional: float = 190_000.0          # 每筆固定金額
    cost: CostModel = field(default_factory=CostModel)
    fill_mode: str = "next_open"         # next_open（實盤）｜signal_close（舊版假設）
    time_exit: str = "13:15"             # 此 K 棒收盤時強制出場（13:15 那根收在 13:20）
    max_trades_per_day: int = 1          # 每檔每日最多進場次數
    allow_whole_lots_only: bool = True   # True=整張（1000 股）
    intrabar_model: str = "ohlc_path"    # ohlc_path=依紅黑 K 推估走法｜pessimistic=同根都碰到一律先停損
    lock_penalty_pct: float = 3.0        # 收盤仍漲（跌）停鎖死、無法平倉時，額外不利 %（估計券差／隔日跳空）
    lot_slice: Optional[Tuple[float, float]] = None  # 分批出場用：取總張數的 (起, 迄) 比例，各批張數加總 = 總張數
    limit_fill: str = "through"          # 限價停利成交條件：through=價格要穿過停利價 1 檔（排隊不一定輪到你）｜touch=碰到就成交


class Strategy:
    """策略介面：只能看到「截至第 i 根收盤」的資料。"""

    name = "base"
    description = ""
    entry_start = "09:20"
    entry_end = "12:00"

    def wants_day(self, day: DayData) -> bool:
        return True

    def preopen_entry(self, day: DayData) -> Optional[EntryIntent]:
        """開盤集合競價一結束就知道的資訊（開盤價、昨收）決定的進場，於第一根 K 棒開盤成交。"""
        return None

    def entry_signal(self, day: DayData, i: int) -> Optional[EntryIntent]:
        return None

    def build_intent(self, day: DayData, i: int, side: str, label: str) -> EntryIntent:
        """給「隨機進場對照組」用：在第 i 根用同一套停損停利規則建立進場意圖。"""
        return EntryIntent(side=side, label=label, signal_index=i)

    def exit_signal(self, day: DayData, i: int, pos: Position, cfg: EngineConfig) -> Optional[str]:
        """收盤判斷的出場（例如收盤跌破 VWAP），於下一根開盤執行。"""
        return None


# ---------------------------------------------------------------------------
# 資料載入與盤前資訊
# ---------------------------------------------------------------------------


def load_symbol_csv(path: Path) -> Dict[str, Tuple[float, List[Candle]]]:
    """
    讀取單一標的 5 分 K CSV（fetch_data_fubon.py 產出格式）：
      date,time,open,high,low,close,volume,average,ref_price
    回傳 {date: (ref_price, candles)}，candles 依時間排序。
    """
    grouped: Dict[str, List[Candle]] = {}
    refs: Dict[str, float] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            d = (row.get("date") or "").strip()[:10]
            t = (row.get("time") or "").strip()[:5]
            if not d or not t:
                continue
            c = float(row.get("close") or 0)
            if c <= 0:
                continue
            o = float(row.get("open") or c)
            h = float(row.get("high") or max(o, c))
            low = float(row.get("low") or min(o, c))
            v = float(row.get("volume") or 0)
            avg = float(row.get("average") or 0)
            grouped.setdefault(d, []).append(
                Candle(timestamp=f"{d}T{t}:00.000+08:00", open=o, high=h, low=low, close=c,
                       volume=v, average=avg, date=d, time=t)
            )
            rp = float(row.get("ref_price") or 0)
            if rp > 0:
                refs[d] = rp
    out: Dict[str, Tuple[float, List[Candle]]] = {}
    for d in sorted(grouped):
        cs = sorted(grouped[d], key=lambda x: x.time)
        out[d] = (refs.get(d, 0.0), cs)
    return out


def _cumvol_profile(candles: Sequence[Candle]) -> List[Tuple[str, float]]:
    prof: List[Tuple[str, float]] = []
    cum = 0.0
    for c in candles:
        cum += c.volume
        prof.append((c.time, cum))
    return prof


def _cum_at(profile: List[Tuple[str, float]], t: str) -> Optional[float]:
    val = None
    for tm, cv in profile:
        if tm <= t:
            val = cv
        else:
            break
    return val


def build_days(
    symbol: str,
    raw: Dict[str, Tuple[float, List[Candle]]],
    *,
    rvol_lookback: int = 14,
    atr_lookback: int = 14,
    range_lookback: int = 20,
    min_history: int = 10,
) -> List[DayData]:
    """把原始 5 分 K 轉成 DayData，並只用「前幾天」的資料算出盤前資訊。"""
    dates = sorted(raw)
    daily: List[Dict[str, float]] = []   # 依日期排序的日線（由 5 分 K 彙總）
    profiles: List[List[Tuple[str, float]]] = []
    moves: List[Dict[str, float]] = []
    days: List[DayData] = []

    for k, d in enumerate(dates):
        ref_p, cs = raw[d]
        if not cs:
            continue
        prev_close = daily[-1]["close"] if daily else 0.0
        if ref_p <= 0:
            ref_p = prev_close if prev_close > 0 else cs[0].open

        day = DayData(symbol=symbol, date=d, ref_price=ref_p, candles=compute_vwap_and_bands(cs))

        if len(daily) >= min_history:
            day.prev_volume = daily[-1]["volume"]
            rng = daily[-range_lookback:]
            day.avg_range_20d = statistics.fmean(x["range_pct"] for x in rng)
            trs = daily[-atr_lookback:]
            day.atr14 = statistics.fmean(x["tr"] for x in trs)
            base: Dict[str, float] = {}
            recent_prof = profiles[-rvol_lookback:]
            times = sorted({c.time for c in cs} | {tm for p in recent_prof for tm, _ in p})
            for tm in times:
                vals = [v for v in (_cum_at(p, tm) for p in recent_prof) if v is not None and v > 0]
                if vals:
                    base[tm] = statistics.fmean(vals)
            day.cumvol_baseline = base
            nb: Dict[str, List[float]] = {}
            for p_moves in moves[-rvol_lookback:]:
                for tm, mv in p_moves.items():
                    nb.setdefault(tm, []).append(mv)
            day.noise_baseline = {tm: statistics.fmean(v) for tm, v in nb.items() if v}

        days.append(day)

        # 今日收盤後才加入歷史（給之後的日子用）
        hi = max(c.high for c in cs)
        lo = min(c.low for c in cs)
        cl = cs[-1].close
        pc = ref_p if ref_p > 0 else cs[0].open
        tr = max(hi - lo, abs(hi - pc), abs(lo - pc))
        daily.append({
            "high": hi, "low": lo, "close": cl, "volume": sum(c.volume for c in cs),
            "range_pct": (hi - lo) / pc * 100.0 if pc > 0 else 0.0, "tr": tr,
        })
        profiles.append(_cumvol_profile(cs))
        o0 = cs[0].open if cs[0].open > 0 else cs[0].close
        moves.append({c.time: abs(c.close / o0 - 1.0) for c in cs} if o0 > 0 else {})
    return days


def load_universe(data_dir: Path, symbols: Optional[Iterable[str]] = None, **kw) -> Dict[str, List[DayData]]:
    out: Dict[str, List[DayData]] = {}
    files = sorted(data_dir.glob("*.csv"))
    wanted = {s.strip() for s in symbols} if symbols else None
    for fp in files:
        sym = fp.stem.split("_")[0]
        if wanted and sym not in wanted:
            continue
        raw = load_symbol_csv(fp)
        if raw:
            out[sym] = build_days(sym, raw, **kw)
    return out


@dataclass
class UniverseFilter:
    """盤前選股條件（只用開盤前已知資訊），預設比照 fubon_stock_screener.py。"""
    min_price: float = 20.0
    max_price: float = 40.0
    min_prev_volume: float = 20_000.0    # 富邦分 K 的量是「張」
    min_avg_range_20d: float = 3.5       # %
    enabled: bool = True

    def passes(self, day: DayData) -> bool:
        if not self.enabled:
            return True
        if not (self.min_price <= day.ref_price <= self.max_price):
            return False
        if day.prev_volume is None or day.prev_volume < self.min_prev_volume:
            return False
        if day.avg_range_20d is None or day.avg_range_20d < self.min_avg_range_20d:
            return False
        return True


def tag_top_rvol(
    universe: Dict[str, List[DayData]],
    *,
    tag: str,
    at_time: str,
    top_n: int,
    min_rvol: float,
    day_filter: Callable[[DayData], bool],
) -> int:
    """每天在通過盤前條件的標的中，挑 at_time 當下 RVOL 最高的前 top_n 檔（且 RVOL >= min_rvol）。"""
    by_date: Dict[str, List[Tuple[float, DayData]]] = {}
    for days in universe.values():
        for day in days:
            if not day_filter(day):
                continue
            idx = None
            for j, c in enumerate(day.candles):
                if c.time <= at_time:
                    idx = j
                else:
                    break
            if idx is None:
                continue
            rv = day.rvol_at(idx)
            if rv is None or rv < min_rvol:
                continue
            by_date.setdefault(day.date, []).append((rv, day))
    count = 0
    for lst in by_date.values():
        lst.sort(key=lambda x: x[0], reverse=True)
        for _, day in lst[:top_n]:
            day.tags[tag] = True
            count += 1
    return count


# ---------------------------------------------------------------------------
# 逐根模擬
# ---------------------------------------------------------------------------


def _shares_for(price: float, cfg: EngineConfig) -> int:
    if price <= 0:
        return 0
    if cfg.allow_whole_lots_only:
        lots = max(1, int(cfg.notional // (price * 1000)))
        if cfg.lot_slice is not None:
            a, b = cfg.lot_slice
            lots = round(lots * b) - round(lots * a)   # 可能為 0：這一批不下單
        return lots * 1000
    return max(1, int(cfg.notional // price))


def _limit_locked(bar: Candle, ref_price: float, side: str, symbol: Optional[str] = None) -> bool:
    """整根 K 棒都鎖在漲停（空單回補買不到）或跌停（多單賣不掉）。"""
    if ref_price <= 0 or bar.high != bar.low:
        return False
    from tw_market import round_to_tick
    if side == "SHORT":
        return bar.low >= round_to_tick(ref_price * 1.10, "down", symbol=symbol)
    return bar.high <= round_to_tick(ref_price * 0.90, "up", symbol=symbol)


def _make_trade(strategy: Strategy, day: DayData, pos: Position, exit_index: int, exit_time: str,
                exit_price: float, reason: str, cfg: EngineConfig) -> Trade:
    sign = 1 if pos.side == "LONG" else -1
    gross = (exit_price - pos.entry_price) * pos.shares * sign
    commission, tax = cfg.cost.round_trip(pos.side, pos.entry_price, exit_price, pos.shares)
    net = gross - commission - tax
    notional = pos.entry_price * pos.shares
    risk = pos.risk_per_share * pos.shares
    return Trade(
        strategy=strategy.name, symbol=day.symbol, date=day.date, side=pos.side, label=pos.label,
        signal_time=pos.signal_time, entry_time=pos.entry_time, entry_price=round(pos.entry_price, 4),
        exit_time=exit_time, exit_price=round(exit_price, 4), exit_reason=reason, shares=pos.shares,
        gross=round(gross, 1), commission=commission, tax=tax, net=round(net, 1),
        ret_pct=round(net / notional * 100.0, 4) if notional > 0 else 0.0,
        r_multiple=round(net / risk, 3) if risk > 0 else None,
        mfe_pct=round(pos.mfe, 3), mae_pct=round(pos.mae, 3),
        bars_held=exit_index - pos.entry_index,
    )


def _resolve_levels(
    intent: EntryIntent,
    fill: float,
    side: str,
    symbol: Optional[str] = None,
) -> Tuple[Optional[float], Optional[float]]:
    sl, tp = intent.stop_loss, intent.take_profit
    if intent.sl_pct is not None:
        sl = fill * (1 - intent.sl_pct / 100.0) if side == "LONG" else fill * (1 + intent.sl_pct / 100.0)
    if intent.sl_dist is not None and intent.sl_dist > 0:
        sl = fill - intent.sl_dist if side == "LONG" else fill + intent.sl_dist
    if sl is not None and intent.min_sl_ticks > 0:
        need = intent.min_sl_ticks * tick_size(fill, symbol=symbol)
        if side == "LONG" and fill - sl < need:
            sl = fill - need
        elif side == "SHORT" and sl - fill < need:
            sl = fill + need
    if intent.tp_pct is not None:
        tp = fill * (1 + intent.tp_pct / 100.0) if side == "LONG" else fill * (1 - intent.tp_pct / 100.0)
    if intent.tp_r is not None and sl is not None and abs(fill - sl) > 0:
        tp = fill + intent.tp_r * abs(fill - sl) if side == "LONG" else fill - intent.tp_r * abs(fill - sl)
    return sl, tp


def run_day(strategy: Strategy, day: DayData, cfg: EngineConfig) -> List[Trade]:
    trades: List[Trade] = []
    bars = day.candles
    if len(bars) < 3 or not strategy.wants_day(day):
        return trades

    slip = cfg.cost.slippage_ticks
    pos: Optional[Position] = None
    pending_entry: Optional[EntryIntent] = None
    pending_exit: Optional[str] = None
    n_entries = 0

    def open_position(intent: EntryIntent, i: int, fill: float, via_stop: bool) -> Position:
        sl, tp = _resolve_levels(intent, fill, intent.side, symbol=day.symbol)
        risk = abs(fill - sl) if sl is not None else 0.0
        sig_t = bars[intent.signal_index].time if 0 <= intent.signal_index < len(bars) else bars[i].time
        return Position(
            side=intent.side, label=intent.label, signal_time=sig_t, entry_index=i,
            entry_time=bars[i].time, entry_price=fill, shares=_shares_for(fill, cfg),
            stop_loss=sl, take_profit=tp, risk_per_share=risk, via_stop_order=via_stop,
            initial_stop=sl,
        )

    pre = strategy.preopen_entry(day)
    if pre is not None:
        pre.signal_index = 0
        pending_entry = pre
        n_entries += 1

    for i, bar in enumerate(bars):
        # (a) 上一根收盤決定的出場：本根開盤市價執行
        if pos is not None and pending_exit and not _limit_locked(bar, day.ref_price, pos.side, symbol=day.symbol):
            px = apply_slippage(bar.open, slip, -1 if pos.side == "LONG" else +1, symbol=day.symbol)
            trades.append(_make_trade(strategy, day, pos, i, bar.time, px, pending_exit, cfg))
            pos, pending_exit = None, None

        # (b) 上一根收盤決定的進場
        if pos is None and pending_entry is not None:
            it = pending_entry
            adverse = +1 if it.side == "LONG" else -1
            if bar.time >= cfg.time_exit:
                pending_entry = None
            elif it.order == "market":
                slip_e = it.entry_slip_ticks if it.entry_slip_ticks is not None else slip
                pos = open_position(it, i, apply_slippage(bar.open, slip_e, adverse, symbol=day.symbol), False)
                pos = pos if pos.shares > 0 else None
                pending_entry = None
            elif it.order == "stop":
                if bar.time > it.expire_time:
                    pending_entry = None
                elif it.side == "LONG" and bar.high >= it.trigger:
                    pos = open_position(it, i, apply_slippage(max(it.trigger, bar.open), slip, adverse, symbol=day.symbol), True)
                    pos = pos if pos.shares > 0 else None
                    pending_entry = None
                elif it.side == "SHORT" and bar.low <= it.trigger:
                    pos = open_position(it, i, apply_slippage(min(it.trigger, bar.open), slip, adverse, symbol=day.symbol), True)
                    pos = pos if pos.shares > 0 else None
                    pending_entry = None

        # (c) 盤中停損／停利
        #     K 棒內的走法用常見假設：收紅 K 為 開→低→高→收、收黑 K 為 開→高→低→收。
        #     觸價單在本根成交時，只計算「成交之後」才走到的高低點，避免把成交前的低點算成停損。
        if pos is not None:
            ep = pos.entry_price
            post_high, post_low = bar.high, bar.low
            bullish = bar.close >= bar.open
            if pos.entry_index == i and pos.via_stop_order:
                if pos.side == "LONG" and bar.open < ep:
                    post_low = min(ep, bar.close) if bullish else bar.low
                elif pos.side == "SHORT" and bar.open > ep:
                    post_high = max(ep, bar.close) if not bullish else bar.high
            # 限價停利：價格只「碰到」停利價時，排隊不一定輪到你，預設要穿過 1 檔才算成交
            tp_buf = tick_size(pos.take_profit, symbol=day.symbol) if (pos.take_profit is not None and cfg.limit_fill == "through") else 0.0
            if pos.side == "LONG":
                pos.mfe = max(pos.mfe, (post_high - ep) / ep * 100.0)
                pos.mae = min(pos.mae, (post_low - ep) / ep * 100.0)
                hit_sl = pos.stop_loss is not None and post_low <= pos.stop_loss
                hit_tp = pos.take_profit is not None and post_high >= pos.take_profit + tp_buf - 1e-9
                sl_first = bullish            # 紅 K 先走低點
            else:
                pos.mfe = max(pos.mfe, (ep - post_low) / ep * 100.0)
                pos.mae = min(pos.mae, (ep - post_high) / ep * 100.0)
                hit_sl = pos.stop_loss is not None and post_high >= pos.stop_loss
                hit_tp = pos.take_profit is not None and post_low <= pos.take_profit - tp_buf + 1e-9
                sl_first = not bullish        # 黑 K 先走高點
            if pos.entry_index == i and pos.via_stop_order:
                sl_first = False              # 觸價成交後，依上述走法有利方向的極值會先出現
            if hit_sl and hit_tp and cfg.intrabar_model == "pessimistic":
                sl_first = True
            if hit_sl and hit_tp:
                hit_sl, hit_tp = sl_first, not sl_first

            gapped = pos.entry_index < i   # 本根開盤前就持有，才有「跳空穿越」的問題
            if _limit_locked(bar, day.ref_price, pos.side, symbol=day.symbol):
                hit_sl = hit_tp = False   # 鎖死整根，掛單成交不了
            if hit_sl:
                sl = pos.stop_loss  # type: ignore[assignment]
                if pos.side == "LONG":
                    raw = min(sl, bar.open) if gapped else sl
                    px = apply_slippage(raw, slip, -1, symbol=day.symbol)
                else:
                    raw = max(sl, bar.open) if gapped else sl
                    px = apply_slippage(raw, slip, +1, symbol=day.symbol)
                trades.append(_make_trade(strategy, day, pos, i, bar.time, px, "盤中停損", cfg))
                pos, pending_exit = None, None
            elif hit_tp:
                tp = pos.take_profit  # type: ignore[assignment]
                if pos.side == "LONG":
                    px = max(tp, bar.open) if gapped else tp
                else:
                    px = min(tp, bar.open) if gapped else tp
                trades.append(_make_trade(strategy, day, pos, i, bar.time, px, "限價停利", cfg))
                pos, pending_exit = None, None

        # (d) 收盤時：時間出場／策略出場訊號
        if pos is not None:
            if bar.time >= cfg.time_exit and _limit_locked(bar, day.ref_price, pos.side, symbol=day.symbol):
                pass   # 鎖死，等下一根；收盤仍鎖死時於迴圈後處理
            elif bar.time >= cfg.time_exit:
                # 13:30 那根是收盤集合競價：單一價格撮合，不另計買賣價差滑價
                eod_slip = 0.0 if bar.time >= "13:30" else slip
                px = apply_slippage(bar.close, eod_slip, -1 if pos.side == "LONG" else +1, symbol=day.symbol)
                trades.append(_make_trade(strategy, day, pos, i, bar.time, px, f"{cfg.time_exit}時間出場", cfg))
                pos = None
            else:
                reason = strategy.exit_signal(day, i, pos, cfg)
                if reason:
                    if cfg.fill_mode == "signal_close":
                        trades.append(_make_trade(strategy, day, pos, i, bar.time, bar.close, reason, cfg))
                        pos = None
                    else:
                        pending_exit = reason

        # (e) 收盤時：新進場訊號
        if (
            pos is None
            and pending_entry is None
            and n_entries < cfg.max_trades_per_day
            and bar.time < cfg.time_exit
        ):
            intent = strategy.entry_signal(day, i)
            if intent is not None:
                intent.signal_index = i
                n_entries += 1
                if cfg.fill_mode == "signal_close" and intent.order == "market":
                    pos = open_position(intent, i, bar.close, False)
                    pos = pos if pos.shares > 0 else None
                else:
                    pending_entry = intent

    if pos is not None:
        last = bars[-1]
        if _limit_locked(last, day.ref_price, pos.side, symbol=day.symbol):
            pen = cfg.lock_penalty_pct / 100.0
            px = last.close * (1 + pen) if pos.side == "SHORT" else last.close * (1 - pen)
            trades.append(_make_trade(strategy, day, pos, len(bars) - 1, last.time, px, "漲跌停鎖死無法平倉（估計）", cfg))
        else:
            last_slip = 0.0 if last.time >= "13:30" else slip
            px = apply_slippage(last.close, last_slip, -1 if pos.side == "LONG" else +1, symbol=day.symbol)
            trades.append(_make_trade(strategy, day, pos, len(bars) - 1, last.time, px, "收盤強制平倉", cfg))
    return trades


def run_strategy(strategy: Strategy, days: Iterable[DayData], cfg: EngineConfig) -> List[Trade]:
    out: List[Trade] = []
    for day in days:
        out.extend(run_day(strategy, day, cfg))
    out.sort(key=lambda t: (t.date, t.entry_time, t.symbol))
    return out


# ---------------------------------------------------------------------------
# 隨機進場對照組：同一天、同一檔、同方向、同出場規則，只把進場時間打亂
# ---------------------------------------------------------------------------


class RandomTimingStrategy(Strategy):
    def __init__(self, base: Strategy, schedule: Dict[Tuple[str, str], List[Tuple[int, str]]]):
        self.base = base
        self.name = f"{base.name}_隨機"
        self.schedule = schedule
        self.entry_start = base.entry_start
        self.entry_end = base.entry_end

    def wants_day(self, day: DayData) -> bool:
        return (day.symbol, day.date) in self.schedule

    def entry_signal(self, day: DayData, i: int) -> Optional[EntryIntent]:
        for idx, side in self.schedule.get((day.symbol, day.date), []):
            if idx == i:
                it = self.base.build_intent(day, i, side, "隨機進場")
                it.order = "market"
                return it
        return None

    def exit_signal(self, day: DayData, i: int, pos: Position, cfg: EngineConfig) -> Optional[str]:
        return self.base.exit_signal(day, i, pos, cfg)


def random_benchmark(
    base: Strategy,
    actual: List[Trade],
    day_index: Dict[Tuple[str, str], DayData],
    cfg: EngineConfig,
    *,
    runs: int = 200,
    seed: int = 42,
) -> List[float]:
    """回傳每次隨機模擬的「平均每筆淨損益」列表。"""
    rng = random.Random(seed)
    results: List[float] = []
    for _ in range(runs):
        schedule: Dict[Tuple[str, str], List[Tuple[int, str]]] = {}
        for tr in actual:
            day = day_index.get((tr.symbol, tr.date))
            if day is None:
                continue
            cands = [j for j, c in enumerate(day.candles)
                     if base.entry_start <= c.time <= base.entry_end and c.time < cfg.time_exit and j >= 1]
            if not cands:
                continue
            schedule.setdefault((tr.symbol, tr.date), []).append((rng.choice(cands), tr.side))
        rs = RandomTimingStrategy(base, schedule)
        trs = run_strategy(rs, [day_index[k] for k in schedule], cfg)
        if trs:
            results.append(statistics.fmean(t.net for t in trs))
    return results


# ---------------------------------------------------------------------------
# 績效統計
# ---------------------------------------------------------------------------


def max_drawdown(values: Sequence[float]) -> float:
    peak = 0.0
    cum = 0.0
    mdd = 0.0
    for v in values:
        cum += v
        peak = max(peak, cum)
        mdd = min(mdd, cum - peak)
    return mdd


def summarize(trades: Sequence[Trade]) -> Dict[str, float]:
    n = len(trades)
    if n == 0:
        return {"n": 0}
    nets = [t.net for t in trades]
    wins = [x for x in nets if x > 0]
    losses = [-x for x in nets if x <= 0]
    avg_win = statistics.fmean(wins) if wins else 0.0
    avg_loss = statistics.fmean(losses) if losses else 0.0
    gross_sum = sum(t.gross for t in trades)
    cost_sum = sum(t.commission + t.tax for t in trades)
    sd = statistics.stdev(nets) if n > 1 else 0.0
    rs = [t.r_multiple for t in trades if t.r_multiple is not None]
    # 同一天的多筆交易受同一個大盤影響、彼此相關，逐筆算 t 值會高估顯著性；
    # 改把每天的損益加總，用「每日損益」的變異估計每筆期望值的標準誤。
    by_day: Dict[str, float] = {}
    by_month: Dict[str, float] = {}
    for t in trades:
        by_day[t.date] = by_day.get(t.date, 0.0) + t.net
        mkey = t.date[:7]
        by_month[mkey] = by_month.get(mkey, 0.0) + t.net
    daily = list(by_day.values())
    n_days = len(daily)
    n_months = len(by_month)
    win_days = sum(1 for x in daily if x > 0)
    win_months = sum(1 for x in by_month.values() if x > 0)
    sd_daily = statistics.stdev(daily) if n_days > 1 else 0.0
    se_exp_daily = (n_days / n) * sd_daily / math.sqrt(n_days) if n_days > 1 else float("nan")
    return {
        "n": n,
        "win_rate": len(wins) / n,
        "avg_win": avg_win,
        "avg_loss": avg_loss,
        "payoff": (avg_win / avg_loss) if avg_loss > 0 else float("inf"),
        "be_win_rate": breakeven_win_rate(avg_win, avg_loss),
        "expectancy": statistics.fmean(nets),
        "expectancy_pct": statistics.fmean(t.ret_pct for t in trades),
        "gross_per_trade": gross_sum / n,
        "cost_per_trade": cost_sum / n,
        "total_net": sum(nets),
        "pf": (sum(wins) / sum(losses)) if losses and sum(losses) > 0 else float("inf"),
        "max_dd": max_drawdown(nets),
        "t_stat": (statistics.fmean(nets) / (sd / math.sqrt(n))) if sd > 0 else 0.0,
        "n_days": n_days,
        "avg_trades_per_day": n / n_days,
        "win_day_rate": win_days / n_days,
        "n_months": n_months,
        "win_month_rate": win_months / n_months,
        "se_expectancy_daily": se_exp_daily,
        "t_stat_daily": (statistics.fmean(nets) / se_exp_daily) if (n_days > 1 and se_exp_daily > 0) else 0.0,
        "avg_r": statistics.fmean(rs) if rs else float("nan"),
        "avg_mfe": statistics.fmean(t.mfe_pct for t in trades),
        "avg_mae": statistics.fmean(t.mae_pct for t in trades),
    }


def apply_daily_loss_cap(trades: Sequence[Trade], max_daily_loss: float = 10_000.0) -> Tuple[List[Trade], int]:
    """
    模擬單日虧損停手上限（預設 -10,000 元）：
    只以「新進場前已經平倉（exit_time <= entry_time）」的當日已實現損益判斷，避免偷看未來損益。
    一旦當日已實現損益 <= -max_daily_loss，該日後續新進場不再執行；隔日歸零重置。
    回傳 (保留的交易列表, 觸發停手的交易日數)。
    """
    if max_daily_loss <= 0:
        return list(trades), 0
    by_day: Dict[str, List[Trade]] = {}
    for t in trades:
        by_day.setdefault(t.date, []).append(t)
    kept: List[Trade] = []
    days_stopped = 0
    for d in sorted(by_day):
        day_trades = sorted(by_day[d], key=lambda t: (t.entry_time, t.symbol, t.exit_time))
        taken: List[Trade] = []
        hit = False
        for t in day_trades:
            realized = sum(prev.net for prev in taken if prev.exit_time <= t.entry_time)
            if realized <= -max_daily_loss:
                hit = True
                continue
            taken.append(t)
            kept.append(t)
        if hit:
            days_stopped += 1
    return kept, days_stopped


def split_by_date(trades: Sequence[Trade], split_date: Optional[str]) -> Tuple[List[Trade], List[Trade]]:
    if not split_date:
        return list(trades), []
    return [t for t in trades if t.date < split_date], [t for t in trades if t.date >= split_date]


def breakdown(trades: Sequence[Trade], key: Callable[[Trade], str]) -> Dict[str, Dict[str, float]]:
    groups: Dict[str, List[Trade]] = {}
    for t in trades:
        groups.setdefault(key(t), []).append(t)
    return {k: summarize(v) for k, v in sorted(groups.items())}


def export_trades(path: Path, trades: Sequence[Trade]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = list(Trade.__dataclass_fields__.keys())
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for t in trades:
            w.writerow([getattr(t, c) for c in cols])


__all__ = [
    "DayData", "EntryIntent", "Position", "Trade", "EngineConfig", "Strategy", "UniverseFilter",
    "load_symbol_csv", "build_days", "load_universe", "tag_top_rvol", "run_day", "run_strategy",
    "random_benchmark", "summarize", "apply_daily_loss_cap", "split_by_date", "breakdown", "export_trades",
    "max_drawdown", "tick_size",
]
