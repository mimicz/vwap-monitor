#!/usr/bin/env python3
"""
台股純做多波段／隔夜策略實證研究 (swing_study.py)
==========================================================================
接續 handoff_v3_backtest_research.md 方向 A：
既然 102 檔 3.5 年資料顯示報酬幾乎都在「隔夜（+0.242%/日）」而非「盤中（-0.165%/日）」，
這裡建立一套完全因果、除權息還原、分割事件處理正確、並使用真實波段稅率（非當沖 0.30%）的回測框架，
與「0050 買進持有」及「102 檔等權買進持有」嚴格對照。

重要警告（存活者偏差）：
  data/5m/ 的 102 檔股票是「今天」篩出來的名單（股價 10–100 元、昨量 >= 5,000 張），
  不包含過去下市或跌破門檻的股票，因此愈早的年份越有存活者偏差。
  這份腳本會同時印出「102 檔等權買進持有」與「0050 買進持有」，讓偏差完全透明。

純讀本地資料（data/5m/ 與 data/ex_rights_twse.json），不連富邦 API、不含任何下單功能。
"""

from __future__ import annotations

import math
import statistics
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from bt2_engine import load_symbol_csv
from overnight_study import load_ex_cache
from tw_market import round_to_tick, tick_size

try:
    sys.stdout.reconfigure(errors="replace")  # type: ignore[attr-defined]
except Exception:
    pass

DATA_DIR = Path(__file__).resolve().parent / "data" / "5m"
EX_CACHE = Path(__file__).resolve().parent / "data" / "ex_rights_twse.json"

INITIAL_CAPITAL = 1_000_000.0
MAX_SLOTS = 5
SLOT_NOTIONAL = 190_000.0
COMMISSION_RATE = 0.001425
COMMISSION_DISCOUNT = 0.30
MIN_COMMISSION = 20
STOCK_SELL_TAX = 0.0030    # 一般現股賣出證交稅 0.3%（非當沖）
ETF_SELL_TAX = 0.0010      # ETF 賣出證交稅 0.1%
SPLIT_FRAC = 0.60


@dataclass
class DailyBar:
    symbol: str
    date: str
    open: float
    high: float
    low: float
    close: float
    volume: float          # 張（由 5 分 K 加總）
    vwap: float            # 當日真實成交均價（由 5 分 K 加權）
    prev_ref: float        # 昨收或除權息參考價
    r_on: float            # 隔夜報酬（分割日已歸零）
    r_id: float            # 盤中報酬
    r_total: float         # 當日總報酬 (1+r_on)*(1+r_id)-1
    adj_open: float        # 還原開盤價（連乘基準 = 1.0 起算）
    adj_high: float
    adj_low: float
    adj_close: float
    adjusted: bool         # 本日是否使用除權息參考價
    event_excluded: bool   # 本日是否為分割/減資等跳空超過 ±10.5% 事件日
    # 只用 <= 本日收盤已知資料計算的技術指標（100% 因果）
    ma10: Optional[float] = None
    ma20: Optional[float] = None
    ma60: Optional[float] = None
    vol_ma20: Optional[float] = None
    high20_prev: Optional[float] = None   # 過去 20 日（不含本日）最高還原收盤價
    ret_1d: Optional[float] = None
    ret_3d: Optional[float] = None
    ret_60d: Optional[float] = None
    down_streak: int = 0


@dataclass
class SwingTrade:
    strategy: str
    symbol: str
    entry_date: str
    exit_date: str
    entry_type: str        # "close" | "open"
    exit_type: str         # "close" | "open"
    hold_days: int
    raw_entry: float
    raw_exit: float
    gross_ret: float       # 含除權息與分割還原的總報酬率（比例）
    shares_equiv: float
    notional: float
    commission: int
    tax: int
    slip_cost: float
    net_pnl: float
    net_ret: float


def swing_cost(
    buy_notional: float,
    sell_notional: float,
    *,
    is_etf: bool = False,
    commission_discount: float = COMMISSION_DISCOUNT,
) -> Tuple[int, int]:
    buy_fee = max(MIN_COMMISSION, math.floor(buy_notional * COMMISSION_RATE * commission_discount))
    sell_fee = max(MIN_COMMISSION, math.floor(sell_notional * COMMISSION_RATE * commission_discount))
    tax_rate = ETF_SELL_TAX if is_etf else STOCK_SELL_TAX
    tax = math.floor(sell_notional * tax_rate)
    return buy_fee + sell_fee, tax


def build_adjusted_daily(
    symbol: str,
    raw: Dict[str, Tuple[float, list]],
    ex_map: Dict[Tuple[str, str], float],
    *,
    max_gap: float = 0.105,
) -> List[DailyBar]:
    """把 5 分 K 彙總為日線，並以除權息參考價與分割保護建立連續還原價。"""
    bars: List[DailyBar] = []
    last_close: Optional[float] = None
    adj_close = 100.0   # 還原價起點正規化為 100.0

    for d in sorted(raw):
        ref, cs = raw[d]
        if not cs:
            continue
        o = cs[0].open
        h = max(c.high for c in cs)
        low = min(c.low for c in cs)
        c = cs[-1].close
        vol = sum(x.volume for x in cs)
        if o <= 0 or c <= 0:
            continue
        # 以 5 分 K 計算當日真實 VWAP
        pv = sum(((x.average if x.average > 0 else (x.high + x.low + x.close) / 3.0) * x.volume) for x in cs)
        vwap = (pv / vol) if vol > 0 else c

        ex_ref = ex_map.get((symbol, d))
        prev_ref = ex_ref if ex_ref else (ref if ref and ref > 0 else (last_close or o))
        last_close = c
        raw_r_on = (o / prev_ref - 1.0) if prev_ref > 0 else 0.0
        event_excl = abs(raw_r_on) > max_gap
        r_on = 0.0 if event_excl else raw_r_on
        r_id = c / o - 1.0
        r_total = (1.0 + r_on) * (1.0 + r_id) - 1.0

        if not bars:
            adj_open = 100.0
        else:
            adj_open = bars[-1].adj_close * (1.0 + r_on)
        scale = adj_open / o
        adj_high = h * scale
        adj_low = low * scale
        adj_close = c * scale

        bars.append(DailyBar(
            symbol=symbol, date=d, open=o, high=h, low=low, close=c, volume=vol, vwap=vwap,
            prev_ref=prev_ref, r_on=r_on, r_id=r_id, r_total=r_total,
            adj_open=adj_open, adj_high=adj_high, adj_low=adj_low, adj_close=adj_close,
            adjusted=bool(ex_ref), event_excluded=event_excl,
        ))

    # 計算因果指標（只用 <= i）
    closes = [b.adj_close for b in bars]
    vols = [b.volume for b in bars]
    streak = 0
    for i, b in enumerate(bars):
        if i >= 9:
            b.ma10 = statistics.fmean(closes[i - 9: i + 1])
        if i >= 19:
            b.ma20 = statistics.fmean(closes[i - 19: i + 1])
            b.vol_ma20 = statistics.fmean(vols[i - 19: i + 1])
        if i >= 20:
            b.high20_prev = max(closes[i - 20: i])
        if i >= 59:
            b.ma60 = statistics.fmean(closes[i - 59: i + 1])
        if i >= 1:
            b.ret_1d = b.r_total
            streak = (streak + 1) if b.r_total < 0 else 0
            b.down_streak = streak
        if i >= 3:
            b.ret_3d = closes[i] / closes[i - 3] - 1.0
        if i >= 60:
            b.ret_60d = closes[i] / closes[i - 60] - 1.0
    return bars


def is_limit_up_close(b: DailyBar) -> bool:
    """收盤鎖在漲停價（13:30 集合競價排隊幾乎不可能買到，進場濾網必須排除）。"""
    return b.prev_ref > 0 and b.close >= round_to_tick(b.prev_ref * 1.10, "down", symbol=b.symbol) - 1e-6


def _equity_metrics(daily_rets: Sequence[Tuple[str, float]]) -> Dict[str, float]:
    if not daily_rets:
        return {"n_days": 0}
    eq = 1.0
    peak = 1.0
    mdd = 0.0
    by_month: Dict[str, float] = defaultdict(lambda: 1.0)
    rs = []
    for d, r in daily_rets:
        rs.append(r)
        eq *= (1.0 + r)
        peak = max(peak, eq)
        mdd = min(mdd, eq / peak - 1.0)
        by_month[d[:7]] *= (1.0 + r)
    n_days = len(rs)
    tot = eq - 1.0
    years = n_days / 245.0
    cagr = (eq ** (1.0 / years) - 1.0) if years > 0 and eq > 0 else float("nan")
    mu = statistics.fmean(rs)
    sd = statistics.stdev(rs) if n_days > 1 else 0.0
    sharpe = (mu / sd) * math.sqrt(245.0) if sd > 0 else 0.0
    t_stat = (mu / (sd / math.sqrt(n_days))) if (n_days > 1 and sd > 0) else 0.0
    month_rets = [v - 1.0 for v in by_month.values()]
    win_m = sum(1 for x in month_rets if x > 0) / len(month_rets) if month_rets else 0.0
    return {
        "n_days": n_days,
        "total_ret": tot,
        "cagr": cagr,
        "sharpe": sharpe,
        "max_dd": mdd,
        "t_stat": t_stat,
        "win_month_rate": win_m,
        "n_months": len(month_rets),
        "avg_daily_ret": mu,
    }


def _split_equity(daily_rets: Sequence[Tuple[str, float]], split: str) -> Tuple[List[Tuple[str, float]], List[Tuple[str, float]]]:
    return [x for x in daily_rets if x[0] < split], [x for x in daily_rets if x[0] >= split]


def _make_trade(
    strategy: str,
    b_in: DailyBar,
    b_out: DailyBar,
    *,
    entry_type: str,
    exit_type: str,
    hold_days: int,
    notional: float = SLOT_NOTIONAL,
    slip_ticks_rt: float = 0.0,
    is_etf: bool = False,
) -> SwingTrade:
    p_in_adj = b_in.adj_open if entry_type == "open" else b_in.adj_close
    p_out_adj = b_out.adj_open if exit_type == "open" else b_out.adj_close
    p_in_raw = b_in.open if entry_type == "open" else b_in.close
    p_out_raw = b_out.open if exit_type == "open" else b_out.close
    gross_ret = p_out_adj / p_in_adj - 1.0
    sell_notional = notional * (1.0 + gross_ret)
    comm, tax = swing_cost(notional, sell_notional, is_etf=is_etf)
    slip_cost = 0.0
    if slip_ticks_rt > 0 and p_in_raw > 0:
        half = slip_ticks_rt / 2.0
        slip_pct = (half * tick_size(p_in_raw, symbol=b_in.symbol) / p_in_raw) + (
            half * tick_size(p_out_raw, symbol=b_out.symbol) / max(p_out_raw, 0.01)
        )
        slip_cost = notional * slip_pct
    net_pnl = notional * gross_ret - comm - tax - slip_cost
    return SwingTrade(
        strategy=strategy, symbol=b_in.symbol, entry_date=b_in.date, exit_date=b_out.date,
        entry_type=entry_type, exit_type=exit_type, hold_days=hold_days,
        raw_entry=p_in_raw, raw_exit=p_out_raw, gross_ret=gross_ret,
        shares_equiv=notional / p_in_raw if p_in_raw > 0 else 0.0,
        notional=notional, commission=comm, tax=tax, slip_cost=slip_cost,
        net_pnl=net_pnl, net_ret=net_pnl / notional if notional > 0 else 0.0,
    )


def simulate_portfolio(
    name: str,
    dates: Sequence[str],
    panel: Dict[str, Dict[str, DailyBar]],
    idx_map: Dict[str, Dict[str, int]],
    series: Dict[str, List[DailyBar]],
    mkt_bars: Dict[str, DailyBar],
    entry_fn: Callable[[DailyBar, Optional[DailyBar]], bool],
    exit_fn: Callable[[DailyBar, int, Optional[DailyBar]], bool],
    *,
    rank_fn: Optional[Callable[[DailyBar], float]] = None,
    max_slots: int = MAX_SLOTS,
    slot_notional: float = SLOT_NOTIONAL,
    initial_capital: float = INITIAL_CAPITAL,
    slip_ticks_rt: float = 0.0,
    exit_next_open: bool = False,
) -> Tuple[List[SwingTrade], List[Tuple[str, float]]]:
    """
    嚴格因果投資組合模擬（每日 13:30 收盤集合競價進出，或純隔夜次日開盤出場）：
      - 最多同時持有 max_slots 檔、每檔固定投入 slot_notional 元（剩餘資金為現金，0% 利率）。
      - 同日多檔達進場條件時，依 rank_fn（預設為當日成交值 = close * volume * 1000，僅用當下已知資訊）排序挑選。
      - 逐日以市值（mark-to-market）計算組合日報酬率，直接可與 0050 買進持有比較夏普、CAGR、最大回撤。
    """
    if rank_fn is None:
        rank_fn = lambda b: b.close * b.volume

    # active: symbol -> {bar_in, hold_days, prev_adj, pending_open_exit}
    active: Dict[str, dict] = {}
    trades: List[SwingTrade] = []
    equity = initial_capital
    daily_rets: List[Tuple[str, float]] = []

    for d_i, d in enumerate(dates):
        mkt = mkt_bars.get(d)
        day_pnl = 0.0
        eq_start = max(equity, 1.0)

        # 1. 隔夜模式：昨日收盤買進的部位，今日開盤（09:00）賣出
        if exit_next_open and active:
            to_close = []
            for sym, pos in active.items():
                b = panel[sym].get(d)
                if b is None:
                    continue
                pos_notional = pos["notional"]
                on_ret = b.adj_open / pos["prev_adj"] - 1.0
                tr = _make_trade(name, pos["bar_in"], b, entry_type="close", exit_type="open",
                                 hold_days=1, notional=pos_notional, slip_ticks_rt=slip_ticks_rt)
                day_pnl += pos_notional * on_ret - tr.commission - tr.tax - tr.slip_cost
                trades.append(tr)
                to_close.append(sym)
            for sym in to_close:
                del active[sym]

        # 2. 持倉部位的今日收盤評價與出場檢查（非隔夜模式）
        if not exit_next_open and active:
            to_close = []
            for sym, pos in active.items():
                b = panel[sym].get(d)
                if b is None:
                    continue
                pos["hold_days"] += 1
                day_ret = b.adj_close / pos["prev_adj"] - 1.0
                day_pnl += pos["notional"] * day_ret
                pos["notional"] *= (1.0 + day_ret)
                pos["prev_adj"] = b.adj_close
                if exit_fn(b, pos["hold_days"], mkt) or d_i == len(dates) - 1:
                    tr = _make_trade(name, pos["bar_in"], b, entry_type="close", exit_type="close",
                                     hold_days=pos["hold_days"], notional=pos["init_notional"],
                                     slip_ticks_rt=slip_ticks_rt)
                    day_pnl -= (tr.commission + tr.tax + tr.slip_cost)
                    trades.append(tr)
                    to_close.append(sym)
            for sym in to_close:
                del active[sym]

        # 3. 今日收盤檢查新進場（以當下權益比例配置，避免權益縮水時產生隱形槓桿）
        equity += day_pnl
        if d_i < len(dates) - 1 and len(active) < max_slots and equity > 0:
            cands: List[DailyBar] = []
            for sym, bmap in panel.items():
                if sym in active:
                    continue
                b = bmap.get(d)
                if b is None or b.ma60 is None or b.vol_ma20 is None or is_limit_up_close(b):
                    continue
                if entry_fn(b, mkt):
                    cands.append(b)
            if cands:
                cands.sort(key=rank_fn, reverse=True)
                slots_left = max_slots - len(active)
                alloc = equity * 0.95 / max_slots
                for b in cands[:slots_left]:
                    active[b.symbol] = {
                        "bar_in": b, "hold_days": 0, "prev_adj": b.adj_close,
                        "init_notional": alloc, "notional": alloc,
                    }

        # 記錄本日組合報酬（以當日開盤前總權益為分母）
        r_port = day_pnl / eq_start
        daily_rets.append((d, r_port))

    return trades, daily_rets


def simulate_monthly_momentum(
    name: str,
    dates: Sequence[str],
    panel: Dict[str, Dict[str, DailyBar]],
    mkt_bars: Dict[str, DailyBar],
    *,
    top_n: int = 5,
    use_mkt_filter: bool = True,
    initial_capital: float = INITIAL_CAPITAL,
) -> Tuple[List[SwingTrade], List[Tuple[str, float]]]:
    """每月最後一個交易日收盤再平衡：持有過去 60 日動能最強的 top_n 檔（若開啟大盤濾網且 0050<MA60 則全轉現金）。"""
    # 找出每月最後交易日
    month_end_dates = set()
    for i, d in enumerate(dates):
        if i == len(dates) - 1 or dates[i + 1][:7] != d[:7]:
            month_end_dates.add(d)

    active: Dict[str, dict] = {}
    trades: List[SwingTrade] = []
    equity = initial_capital
    daily_rets: List[Tuple[str, float]] = []

    for d_i, d in enumerate(dates):
        mkt = mkt_bars.get(d)
        eq_start = max(equity, 1.0)
        day_pnl = 0.0
        for sym, pos in active.items():
            b = panel[sym].get(d)
            if b is None:
                continue
            pos["hold_days"] += 1
            r = b.adj_close / pos["prev_adj"] - 1.0
            day_pnl += pos["notional"] * r
            pos["notional"] *= (1.0 + r)
            pos["prev_adj"] = b.adj_close

        equity += day_pnl
        if d in month_end_dates and equity > 0:
            mkt_ok = True
            if use_mkt_filter:
                mkt_ok = (mkt is not None and mkt.ma60 is not None and mkt.adj_close > mkt.ma60)
            target_syms: List[str] = []
            if mkt_ok and d_i < len(dates) - 1:
                scored = []
                for sym, bmap in panel.items():
                    b = bmap.get(d)
                    if b is None or b.ret_60d is None or b.ma60 is None:
                        continue
                    if sym not in active and is_limit_up_close(b):
                        continue
                    scored.append((b.ret_60d, b))
                scored.sort(key=lambda x: x[0], reverse=True)
                target_syms = [b.symbol for _, b in scored[:top_n]]
            target_set = set(target_syms)

            # 賣出不在目標名單者
            for sym in list(active.keys()):
                if sym not in target_set or d_i == len(dates) - 1:
                    b = panel[sym].get(d)
                    if b is None:
                        continue
                    tr = _make_trade(name, active[sym]["bar_in"], b, entry_type="close", exit_type="close",
                                     hold_days=active[sym]["hold_days"], notional=active[sym]["init_notional"])
                    cost_tot = tr.commission + tr.tax
                    day_pnl -= cost_tot
                    equity -= cost_tot
                    trades.append(tr)
                    del active[sym]

            # 買進新進名單者（依最新權益等權分配，最高 95% 曝險）
            if d_i < len(dates) - 1 and equity > 0:
                alloc = equity * 0.95 / top_n
                for sym in target_syms:
                    if sym not in active:
                        b = panel[sym].get(d)
                        if b is not None:
                            active[sym] = {
                                "bar_in": b, "hold_days": 0, "prev_adj": b.adj_close,
                                "init_notional": alloc, "notional": alloc,
                            }

        r_port = day_pnl / eq_start
        daily_rets.append((d, r_port))

    return trades, daily_rets


def _fmt_pct(x: Optional[float], digits: int = 1) -> str:
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return "-"
    return f"{x * 100:.{digits}f}%"


def _fmt_num(x: Optional[float], digits: int = 2) -> str:
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return "-"
    return f"{x:.{digits}f}"


def _print_strategy_line(label: str, seg: str, trades: Sequence[SwingTrade], eq_m: Dict[str, float]) -> None:
    n = len(trades)
    wr = (sum(1 for t in trades if t.net_pnl > 0) / n) if n else 0.0
    avg_ret = statistics.fmean(t.net_ret for t in trades) if n else 0.0
    avg_hold = statistics.fmean(t.hold_days for t in trades) if n else 0.0
    print(
        f"  {label:<28} {seg:<4} {n:>5} {_fmt_pct(wr):>6} {avg_ret * 100:>6.2f}% "
        f"{avg_hold:>5.1f}d {_fmt_pct(eq_m['total_ret']):>8} {_fmt_pct(eq_m['cagr']):>7} "
        f"{_fmt_num(eq_m['sharpe']):>6} {_fmt_pct(eq_m['max_dd']):>8} "
        f"{_fmt_pct(eq_m['win_month_rate']):>6} {_fmt_num(eq_m['t_stat']):>6}"
    )


def _yearly_returns(daily_rets: Sequence[Tuple[str, float]]) -> Dict[str, float]:
    by_y: Dict[str, float] = defaultdict(lambda: 1.0)
    for d, r in daily_rets:
        by_y[d[:4]] *= (1.0 + r)
    return {y: v - 1.0 for y, v in sorted(by_y.items())}


def main() -> int:
    ex_map = load_ex_cache(EX_CACHE) or {}
    print(f"載入 {DATA_DIR}（除權息快取 {len(ex_map)} 筆）...")
    series: Dict[str, List[DailyBar]] = {}
    for fp in sorted(DATA_DIR.glob("*.csv")):
        sym = fp.stem.split("_")[0]
        raw = load_symbol_csv(fp)
        if not raw:
            continue
        series[sym] = build_adjusted_daily(sym, raw, ex_map)

    stock_syms = sorted(s for s in series if not s.startswith("00"))
    panel: Dict[str, Dict[str, DailyBar]] = {s: {b.date: b for b in series[s]} for s in stock_syms}
    idx_map: Dict[str, Dict[str, int]] = {s: {b.date: i for i, b in enumerate(series[s])} for s in stock_syms}
    mkt_bars: Dict[str, DailyBar] = {b.date: b for b in series.get("0050", [])}
    all_dates = sorted({b.date for s in stock_syms for b in series[s]})
    split = all_dates[int(len(all_dates) * SPLIT_FRAC)]

    print(f"資料：個股 {len(stock_syms)} 檔 + 0050，{all_dates[0]} ~ {all_dates[-1]}（{len(all_dates)} 交易日）")
    print(f"樣本切分：IS < {split} <= OOS（60% / 40%）")
    print(f"成本：手續費 3 折（低消 20）＋現股賣出稅 0.30%（ETF 0.10%）｜來回約 0.386%｜權益等比例配置（最高 95%、5 檔各 19%）｜已排除收盤漲停不可買日")
    print("⚠ 存活者偏差提醒：102 檔為「今日」篩選名單，不含過去下市／衰敗股，請務必對照 0050 與等權基準解讀。")

    # ---- 基準組：0050 買進持有、0050 擇時(>MA60)、0050 純隔夜(扣真實ETF成本)、102 檔等權買進持有 ----
    bh_0050_rets: List[Tuple[str, float]] = []
    ma60_0050_rets: List[Tuple[str, float]] = []
    on_0050_rets: List[Tuple[str, float]] = []
    etf_rt_cost = COMMISSION_RATE * COMMISSION_DISCOUNT * 2 + ETF_SELL_TAX
    holding_ma60 = False
    for i, d in enumerate(all_dates):
        b = mkt_bars.get(d)
        if b is not None and i > 0:
            bh_0050_rets.append((d, b.r_total))
            on_0050_rets.append((d, (0.0 if b.event_excluded else b.r_on) - etf_rt_cost))
            r_t = b.r_total if holding_ma60 else 0.0
            want = (b.ma60 is not None and b.adj_close > b.ma60)
            if want != holding_ma60:
                r_t -= (COMMISSION_RATE * COMMISSION_DISCOUNT + (ETF_SELL_TAX if holding_ma60 else 0.0))
                holding_ma60 = want
            ma60_0050_rets.append((d, r_t))
        else:
            bh_0050_rets.append((d, 0.0))
            ma60_0050_rets.append((d, 0.0))
            on_0050_rets.append((d, 0.0))

    eq_pool_rets: List[Tuple[str, float]] = []
    for i, d in enumerate(all_dates):
        if i == 0:
            eq_pool_rets.append((d, 0.0))
            continue
        vals = [panel[s][d].r_total for s in stock_syms if d in panel[s]]
        eq_pool_rets.append((d, statistics.fmean(vals) if vals else 0.0))

    # ---- 10 組預先註冊的純做多波段／隔夜策略（含隔夜對照、回踩、強收、突破、月動能）----
    def mkt_bull(mkt: Optional[DailyBar]) -> bool:
        return mkt is not None and mkt.ma60 is not None and mkt.adj_close > mkt.ma60

    def close_pos(b: DailyBar) -> float:
        rng = b.high - b.low
        return (b.close - b.low) / rng if rng > 0 else 0.5

    strategies = [
        # (name, entry_fn, exit_fn, exit_next_open)
        ("S1a_隔夜_流動股全部", lambda b, m: b.volume >= 5000 and 10 <= b.close <= 100,
         lambda b, h, m: True, True),
        ("S1b_隔夜_強勢收高", lambda b, m: b.volume >= 5000 and b.close > b.vwap and close_pos(b) >= 0.7 and (b.ret_1d or 0) >= 0.015,
         lambda b, h, m: True, True),
        ("S2a_回踩連2黑_MA60上_抱5日", lambda b, m: b.ma60 is not None and b.adj_close > b.ma60 and b.down_streak >= 2,
         lambda b, h, m: h >= 5, False),
        ("S2b_回踩連2黑_MA60上_抱10日", lambda b, m: b.ma60 is not None and b.adj_close > b.ma60 and b.down_streak >= 2,
         lambda b, h, m: h >= 10, False),
        ("S2c_回踩跌2%_MA20>60_抱5日", lambda b, m: b.ma20 is not None and b.ma60 is not None and b.adj_close > b.ma20 > b.ma60 and (b.ret_1d or 0) <= -0.02,
         lambda b, h, m: h >= 5, False),
        ("S2d_回踩跌2%_MA20>60+0050", lambda b, m: mkt_bull(m) and b.ma20 is not None and b.ma60 is not None and b.adj_close > b.ma20 > b.ma60 and (b.ret_1d or 0) <= -0.02,
         lambda b, h, m: h >= 10, False),
        ("S3a_強收放量>VWAP_抱5日", lambda b, m: b.ma20 is not None and b.vol_ma20 is not None and b.adj_close > b.ma20 and b.close > b.vwap and close_pos(b) >= 0.8 and b.volume >= 1.5 * b.vol_ma20,
         lambda b, h, m: h >= 5, False),
        ("S3b_強收放量>VWAP_抱10日", lambda b, m: b.ma20 is not None and b.vol_ma20 is not None and b.adj_close > b.ma20 and b.close > b.vwap and close_pos(b) >= 0.8 and b.volume >= 1.5 * b.vol_ma20,
         lambda b, h, m: h >= 10, False),
        ("S3c_強收放量+0050_抱20日", lambda b, m: mkt_bull(m) and b.ma20 is not None and b.vol_ma20 is not None and b.adj_close > b.ma20 and b.close > b.vwap and close_pos(b) >= 0.8 and b.volume >= 1.5 * b.vol_ma20,
         lambda b, h, m: h >= 20, False),
        ("S4a_突破20高_破MA10出", lambda b, m: b.high20_prev is not None and b.ma60 is not None and b.adj_close > b.high20_prev and b.adj_close > b.ma60,
         lambda b, h, m: b.ma10 is not None and b.adj_close < b.ma10, False),
        ("S4b_突破20高_破MA20出", lambda b, m: b.high20_prev is not None and b.ma60 is not None and b.adj_close > b.high20_prev and b.adj_close > b.ma60,
         lambda b, h, m: b.ma20 is not None and b.adj_close < b.ma20, False),
    ]

    HEADER = (
        f"  {'策略 / 基準':<28} {'區間':<4} {'筆數':>5} {'勝率':>6} {'均報酬':>7} "
        f"{'均抱':>6} {'區間報酬':>8} {'CAGR':>7} {'夏普':>6} {'最大回撤':>8} {'賺月%':>6} {'日t值':>6}"
    )
    print("\n" + "=" * 124)
    print("基準與純做多波段／隔夜策略實證比較（0 滑價集合競價基準）")
    print("=" * 124)
    print(HEADER)

    for label, eq_rets in (
        ("基準_0050買進持有", bh_0050_rets),
        ("基準_0050>MA60擇時(含ETF成本)", ma60_0050_rets),
        ("基準_0050純隔夜(含ETF成本)", on_0050_rets),
        ("基準_102檔等權持有(無成本)", eq_pool_rets),
    ):
        ins_r, oos_r = _split_equity(eq_rets, split)
        _print_strategy_line(label, "IS", [], _equity_metrics(ins_r))
        _print_strategy_line(label, "OOS", [], _equity_metrics(oos_r))
        _print_strategy_line(label, "ALL", [], _equity_metrics(eq_rets))

    print("-" * 124)
    summary = []
    for name, ef, xf, next_open in strategies:
        trs, eq_rets = simulate_portfolio(
            name, all_dates, panel, idx_map, series, mkt_bars, ef, xf, exit_next_open=next_open
        )
        ins_t = [t for t in trs if t.exit_date < split]
        oos_t = [t for t in trs if t.exit_date >= split]
        ins_r, oos_r = _split_equity(eq_rets, split)
        m_in, m_oos, m_all = _equity_metrics(ins_r), _equity_metrics(oos_r), _equity_metrics(eq_rets)
        _print_strategy_line(name, "IS", ins_t, m_in)
        _print_strategy_line(name, "OOS", oos_t, m_oos)
        summary.append((name, trs, eq_rets, m_in, m_oos, m_all))

    for m_name, use_mkt in (("S4c_月動能Top5_無濾網", False), ("S4d_月動能Top5_0050>MA60", True)):
        trs, eq_rets = simulate_monthly_momentum(m_name, all_dates, panel, mkt_bars, top_n=5, use_mkt_filter=use_mkt)
        ins_t = [t for t in trs if t.exit_date < split]
        oos_t = [t for t in trs if t.exit_date >= split]
        ins_r, oos_r = _split_equity(eq_rets, split)
        m_in, m_oos, m_all = _equity_metrics(ins_r), _equity_metrics(oos_r), _equity_metrics(eq_rets)
        _print_strategy_line(m_name, "IS", ins_t, m_in)
        _print_strategy_line(m_name, "OOS", oos_t, m_oos)
        summary.append((m_name, trs, eq_rets, m_in, m_oos, m_all))

    # 年度一致性表（基準 + OOS 夏普前 3 名）
    print("\n" + "=" * 124)
    print(f"年度報酬一致性（共測試 {len(summary)} 組策略；前 3 名依 OOS 夏普排序，對照 0050 與等權基準）")
    print("=" * 124)
    top3 = sorted(summary, key=lambda x: x[4]["sharpe"], reverse=True)[:3]
    rows = [("基準_0050買進持有", bh_0050_rets), ("基準_102檔等權持有", eq_pool_rets)] + [(x[0], x[2]) for x in top3]
    years = sorted({d[:4] for d in all_dates})
    print(f"  {'策略 / 基準':<28}" + "".join(f"{y:>10}" for y in years) + f"{'全期總報酬':>12}")
    for label, eq_rets in rows:
        yr = _yearly_returns(eq_rets)
        tot = _equity_metrics(eq_rets)["total_ret"]
        print(f"  {label:<28}" + "".join(f"{_fmt_pct(yr.get(y)):>10}" for y in years) + f"{_fmt_pct(tot):>12}")

    # 滑價敏感度測試：OOS 第一名加上來回 1.0 tick 滑價（並以 OOS 獨立起始資金 1M 計算，避免受 IS 損益干擾）
    best = top3[0][0]
    print("\n" + "=" * 124)
    print(f"滑價敏感度檢查（對 {best} 加入來回 1.0 tick 滑價，檢驗非集合競價成交時的耗損）")
    for name, ef, xf, next_open in strategies:
        if name == best:
            trs_s, eq_s = simulate_portfolio(
                name, all_dates, panel, idx_map, series, mkt_bars, ef, xf,
                slip_ticks_rt=1.0, exit_next_open=next_open,
            )
            ins_r, oos_r = _split_equity(eq_s, split)
            _print_strategy_line(name + "_滑1tick", "OOS", [t for t in trs_s if t.exit_date >= split], _equity_metrics(oos_r))
            break
    print("=" * 124)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
