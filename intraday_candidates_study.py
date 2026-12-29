#!/usr/bin/env python3
"""
當沖候選策略實證驗證 (intraday_candidates_study.py)
==========================================================================
依 handoff_v3_backtest_research.md 規劃，嚴格驗證三個純做多（long-only）當沖候選方向：
  - B-A：RVOL 選股 ＋ 開盤 5 分鐘區間突破（ORB），加上大盤濾網（0050 首根收紅且站上昨收）、
         較寬 ATR 停損（0.25/0.50）與區間另一端停損，尾盤 13:30 收盤集合競價出場。
  - B-B：強勢股回踩 VWAP 限價低接（嚴格「穿價 1 檔」才算成交：low <= limit - 1 tick），
         比較破 VWAP 出場 vs 固定停損＋13:30 收盤出場。
  - B-C：指數 ETF（0050 / 00631L）尾盤動能（12:00 / 12:30 觀察日內漲幅，下一根進場，13:30 出場）。

驗證標準：
  - 使用本地 data/5m/ 3.5 年真實 5 分 K，完全不連富邦 API、不含任何下單功能。
  - 預設真實成本：手續費 3 折（低消 20 元）、滑價 1.5 檔（實盤平均 1.33 檔）、
    股票當沖稅 0.15% / ETF 稅 0.10%、13:30 收盤集合競價出場不另計買賣價差滑價。
  - 60% 樣本內（IS）/ 40% 樣本外（OOS）；只看 OOS：n >= 30、期望值 > 0、
    日損益 t_stat_daily >= 2，並與隨機進場對照組比較（t >= 2）。
  - 明列測試參數總組合數，避免多重檢定偏誤。
"""

from __future__ import annotations

import math
import random
import statistics
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from bt2_engine import (
    DayData, EngineConfig, EntryIntent, Position, Strategy, Trade, UniverseFilter,
    apply_daily_loss_cap, load_universe, random_benchmark, run_strategy,
    split_by_date, summarize, tag_top_rvol,
)
from bt2_strategies import OrbStrategy
from tw_market import CostModel, apply_slippage, round_to_tick, tick_size

try:
    sys.stdout.reconfigure(errors="replace")  # type: ignore[attr-defined]
except Exception:
    pass

DATA_DIR = Path(__file__).resolve().parent / "data" / "5m"
NOTIONAL = 190_000.0
COMMISSION_DISCOUNT = 0.30
SLIPPAGE_TICKS = 1.5
STOCK_TAX = 0.0015
ETF_TAX = 0.0010
SPLIT_FRAC = 0.60


def _split_date(days: Sequence[DayData], frac: float = SPLIT_FRAC) -> str:
    dates = sorted({d.date for d in days})
    return dates[int(len(dates) * frac)]


def _fmt_money(x: Optional[float]) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "-"
    return f"{x:,.0f}"


def _fmt_pct(x: Optional[float], digits: int = 1) -> str:
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return "-"
    return f"{x * 100:.{digits}f}%"


def _fmt_num(x: Optional[float], digits: int = 2) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "-"
    if isinstance(x, float) and math.isinf(x):
        return "∞"
    return f"{x:.{digits}f}"


def _print_row(name: str, seg: str, m: Dict[str, float]) -> None:
    if not m or m.get("n", 0) == 0:
        print(f"  {name:<30} {seg:<4} {0:>5}  （無交易）")
        return
    print(
        f"  {name:<30} {seg:<4} {int(m['n']):>5} {_fmt_pct(m['win_rate']):>6} "
        f"{_fmt_num(m['payoff']):>5} {_fmt_money(m['expectancy']):>8} "
        f"{m['expectancy_pct']:>6.3f}% {_fmt_num(m['pf']):>5} "
        f"{_fmt_money(m['total_net']):>10} {_fmt_money(m['max_dd']):>10} "
        f"{_fmt_num(m.get('t_stat_daily')):>6} "
        f"{_fmt_num(m.get('avg_trades_per_day'), 2):>5} "
        f"{_fmt_pct(m.get('win_day_rate')):>6} {_fmt_pct(m.get('win_month_rate')):>6}"
    )


HEADER = (
    f"  {'策略 / 參數':<30} {'區間':<4} {'筆數':>5} {'勝率':>6} {'盈虧比':>5} "
    f"{'每筆期望':>8} {'期望%':>7} {'PF':>5} {'累計淨利':>10} {'最大回撤':>10} "
    f"{'日t值':>6} {'日筆':>5} {'賺日%':>6} {'賺月%':>6}"
)


# ---------------------------------------------------------------------------
# B-A：ORB 純做多 + RVOL + 大盤濾網 + 較寬停損 + 13:30 出場
# ---------------------------------------------------------------------------


class FilteredOrbStrategy(OrbStrategy):
    def __init__(self, *, name: str, market_ok_dates: Optional[set] = None, **kw):
        super().__init__(allow_short=False, **kw)
        self.name = name
        self.market_ok_dates = market_ok_dates

    def wants_day(self, day: DayData) -> bool:
        if self.market_ok_dates is not None and day.date not in self.market_ok_dates:
            return False
        return super().wants_day(day)


def _compute_0050_first_green(days_0050: Sequence[DayData]) -> set:
    """因果大盤濾網：0050 第一根 5 分 K（09:00–09:05）收紅（close > open）。"""
    ok = set()
    for d in days_0050:
        if d.candles and d.candles[0].time == "09:00" and d.candles[0].close > d.candles[0].open:
            ok.add(d.date)
    return ok


def run_ba(universe: Dict[str, List[DayData]], stock_days: List[DayData], split: str) -> Tuple[int, List[dict]]:
    print("\n" + "=" * 124)
    print("【B-A】RVOL 選股 ＋ 開盤 5 分鐘區間突破（ORB 純做多）｜13:30 收盤集合競價出場")
    print("=" * 124)
    print(HEADER)
    uf = UniverseFilter(min_price=10.0, max_price=100.0, min_prev_volume=10_000.0, min_avg_range_20d=2.5)
    mkt_ok = _compute_0050_first_green(universe.get("0050", []))
    cfg = EngineConfig(
        notional=NOTIONAL,
        cost=CostModel(commission_discount=COMMISSION_DISCOUNT, day_trade_tax_rate=STOCK_TAX,
                       slippage_ticks=SLIPPAGE_TICKS),
        fill_mode="next_open",
        time_exit="13:30",
        max_trades_per_day=1,
        limit_fill="through",
    )
    day_index = {(d.symbol, d.date): d for d in stock_days}
    combos = 0
    results = []

    for top_n in (5, 10):
        tag = f"orb_rvol_top{top_n}"
        tag_top_rvol(
            {s: ds for s, ds in universe.items() if not s.startswith("00")},
            tag=tag, at_time="09:00", top_n=top_n, min_rvol=1.5, day_filter=uf.passes,
        )
        specs = [
            ("atr", 0.25, None, f"top{top_n}_atr0.25_noMkt"),
            ("atr", 0.50, None, f"top{top_n}_atr0.50_noMkt"),
            ("atr", 0.25, mkt_ok, f"top{top_n}_atr0.25_0050紅"),
            ("atr", 0.50, mkt_ok, f"top{top_n}_atr0.50_0050紅"),
            ("range", 0.0, mkt_ok, f"top{top_n}_range_0050紅"),
        ]
        for stop_mode, atr_frac, mkt_filter, label in specs:
            combos += 1
            strat = FilteredOrbStrategy(
                name=label, stop_mode=stop_mode, atr_frac=atr_frac,
                entry_expire="11:00", require_tag=tag, market_ok_dates=mkt_filter,
            )
            trades = run_strategy(strat, stock_days, cfg)
            ins, oos = split_by_date(trades, split)
            m_in, m_oos = summarize(ins), summarize(oos)
            _print_row(label, "IS", m_in)
            _print_row(label, "OOS", m_oos)
            beat_t = None
            if m_oos.get("n", 0) >= 30 and m_oos.get("expectancy", 0) > 0:
                rnd = random_benchmark(strat, oos, day_index, cfg, runs=50, seed=42)
                if rnd:
                    rnd_mean = statistics.fmean(rnd)
                    rnd_sd = statistics.pstdev(rnd)
                    se_act = m_oos.get("se_expectancy_daily", float("nan"))
                    diff = m_oos["expectancy"] - rnd_mean
                    beat_t = diff / math.sqrt(se_act ** 2 + rnd_sd ** 2) if (se_act > 0 or rnd_sd > 0) else 0.0
                    print(f"    ↳ OOS 隨機對照：隨機 {_fmt_money(rnd_mean)} 元｜差異 {_fmt_money(diff)} 元｜t={beat_t:.2f}")
            capped, hit_days = apply_daily_loss_cap(oos, 10_000.0)
            mc = summarize(capped)
            results.append({
                "group": "B-A", "name": label, "is": m_in, "oos": m_oos,
                "beat_t": beat_t, "cap_oos_net": mc.get("total_net", 0.0), "cap_hit_days": hit_days,
            })
    return combos, results


# ---------------------------------------------------------------------------
# B-B：強勢股回踩 VWAP 限價買進（嚴格穿價 1 檔成交）
# ---------------------------------------------------------------------------


def simulate_vwap_limit_day(
    day: DayData,
    cfg: EngineConfig,
    *,
    min_up_pct: float,
    exit_mode: str,   # vwap_break | sl_1.5 | sl_1.0
    max_wait_bars: int = 3,
    strategy_name: str = "vwap_limit",
) -> List[Trade]:
    """
    嚴格因果模擬：
      1. 在第 i 根收盤（09:20 <= time <= 11:30）檢查：
         - 股價強勢：close >= ref_price * (1 + min_up_pct/100)
         - 站在 VWAP 之上：close > vwap
         - 早盤已突破：截至第 i 根的最高價 > 09:00–09:15 最高價
      2. 在下一根起掛「限價買單」於 floor_to_tick(vwap[i])，有效期 max_wait_bars 根。
      3. 成交條件（嚴格穿價）：bar.low <= limit_price - tick_size(limit_price)。
         成交價 = min(limit_price, bar.open)（開盤即低於掛單價則以開盤價成交，仍需穿價）。
      4. 出場：
         - vwap_break：收盤跌破 VWAP → 下一根開盤市價出場（滑價 1.5 檔）
         - sl_1.5 / sl_1.0：盤中觸及固定停損 % → 市價停損（滑價 1.5 檔）
         - 皆有 13:30 收盤集合競價出場（滑價 0）。
    """
    bars = day.candles
    if len(bars) < 8 or day.ref_price <= 0:
        return []
    early = [c for c in bars if c.time < "09:20"]
    if not early:
        return []
    early_high = max(c.high for c in early)
    slip = cfg.cost.slippage_ticks

    def _shares(price: float) -> int:
        lots = max(1, int(cfg.notional // (price * 1000)))
        return lots * 1000

    pending_limit: Optional[float] = None
    pending_expire_idx = -1
    sig_idx = -1
    pos: Optional[dict] = None
    pending_exit: Optional[str] = None
    entered = False
    running_high = 0.0

    for i, bar in enumerate(bars):
        # (a) 執行上一根決定的收盤出場
        if pos is not None and pending_exit is not None:
            px = apply_slippage(bar.open, slip, -1, symbol=day.symbol)
            return [_build_limit_trade(strategy_name, day, pos, i, bar.time, px, pending_exit, cfg)]

        # (b) 檢查限價買單成交（嚴格穿價 1 檔）
        if pos is None and pending_limit is not None and not entered:
            if i > pending_expire_idx or bar.time >= "13:00":
                pending_limit = None
            else:
                buf = tick_size(pending_limit, symbol=day.symbol)
                if bar.low <= pending_limit - buf + 1e-9:
                    fill = min(pending_limit, bar.open) if bar.open < pending_limit else pending_limit
                    sl_pct = 1.5 if exit_mode == "sl_1.5" else (1.0 if exit_mode == "sl_1.0" else None)
                    sl = round_to_tick(fill * (1.0 - sl_pct / 100.0), "down", symbol=day.symbol) if sl_pct else None
                    pos = {
                        "entry_idx": i, "entry_time": bar.time, "entry_price": fill,
                        "sig_time": bars[sig_idx].time, "shares": _shares(fill),
                        "sl": sl, "mfe": 0.0, "mae": 0.0,
                    }
                    entered = True
                    pending_limit = None

        # (c) 盤中停損檢查
        if pos is not None:
            ep = pos["entry_price"]
            pos["mfe"] = max(pos["mfe"], (bar.high - ep) / ep * 100.0)
            pos["mae"] = min(pos["mae"], (bar.low - ep) / ep * 100.0)
            if pos["sl"] is not None and bar.low <= pos["sl"]:
                gapped = pos["entry_idx"] < i
                raw = min(pos["sl"], bar.open) if gapped else pos["sl"]
                px = apply_slippage(raw, slip, -1, symbol=day.symbol)
                return [_build_limit_trade(strategy_name, day, pos, i, bar.time, px, "盤中停損", cfg)]

        # (d) 13:30 收盤集合競價出場 或 收盤破 VWAP 出場
        if pos is not None:
            if bar.time >= "13:30":
                return [_build_limit_trade(strategy_name, day, pos, i, bar.time, bar.close, "13:30時間出場", cfg)]
            if exit_mode == "vwap_break" and bar.close < bar.vwap:
                pending_exit = "收盤跌破VWAP"

        # (e) 更新日內高點 & 評估掛單
        running_high = max(running_high, bar.high)
        if (
            not entered
            and pos is None
            and pending_limit is None
            and "09:20" <= bar.time <= "11:30"
            and bar.vwap > 0
            and bar.close >= day.ref_price * (1.0 + min_up_pct / 100.0)
            and bar.close > bar.vwap
            and running_high > early_high
        ):
            lim = round_to_tick(bar.vwap, "down", symbol=day.symbol)
            # 只有當掛單價低於目前收盤至少 1 檔才掛限價低接
            if lim <= bar.close - tick_size(bar.close, symbol=day.symbol) + 1e-9:
                pending_limit = lim
                pending_expire_idx = i + max_wait_bars
                sig_idx = i

    if pos is not None:
        last = bars[-1]
        last_slip = 0.0 if last.time >= "13:30" else slip
        px = apply_slippage(last.close, last_slip, -1, symbol=day.symbol)
        return [_build_limit_trade(strategy_name, day, pos, len(bars) - 1, last.time, px, "收盤強制平倉", cfg)]
    return []


def _build_limit_trade(
    name: str, day: DayData, pos: dict, exit_idx: int, exit_time: str,
    exit_price: float, reason: str, cfg: EngineConfig,
) -> Trade:
    ep = pos["entry_price"]
    sh = pos["shares"]
    gross = (exit_price - ep) * sh
    commission, tax = cfg.cost.round_trip("LONG", ep, exit_price, sh)
    net = gross - commission - tax
    notional = ep * sh
    return Trade(
        strategy=name, symbol=day.symbol, date=day.date, side="LONG", label="VWAP限價低接",
        signal_time=pos["sig_time"], entry_time=pos["entry_time"], entry_price=round(ep, 4),
        exit_time=exit_time, exit_price=round(exit_price, 4), exit_reason=reason, shares=sh,
        gross=round(gross, 1), commission=commission, tax=tax, net=round(net, 1),
        ret_pct=round(net / notional * 100.0, 4) if notional > 0 else 0.0,
        r_multiple=None, mfe_pct=round(pos["mfe"], 3), mae_pct=round(pos["mae"], 3),
        bars_held=exit_idx - pos["entry_idx"],
    )


def _bb_random_timing(
    trades: Sequence[Trade],
    day_index: Dict[Tuple[str, str], DayData],
    cfg: EngineConfig,
    exit_mode: str,
    runs: int = 100,
    seed: int = 42,
) -> List[float]:
    """同日同檔同出場規則，但改成隨機進場時間（市價+滑價）做基準對照。"""
    rng = random.Random(seed)
    slip = cfg.cost.slippage_ticks
    out: List[float] = []
    for _ in range(runs):
        nets = []
        for tr in trades:
            day = day_index.get((tr.symbol, tr.date))
            if day is None:
                continue
            bars = day.candles
            cands = [j for j, c in enumerate(bars) if "09:25" <= c.time <= "11:45"]
            if not cands:
                continue
            ei = rng.choice(cands)
            ep = apply_slippage(bars[ei].open, slip, +1, symbol=day.symbol)
            sh = max(1, int(cfg.notional // (ep * 1000))) * 1000
            sl_pct = 1.5 if exit_mode == "sl_1.5" else (1.0 if exit_mode == "sl_1.0" else None)
            sl = round_to_tick(ep * (1.0 - sl_pct / 100.0), "down", symbol=day.symbol) if sl_pct else None
            exit_px = None
            pending_exit = False
            for j in range(ei, len(bars)):
                b = bars[j]
                if pending_exit:
                    exit_px = apply_slippage(b.open, slip, -1, symbol=day.symbol)
                    break
                if sl is not None and b.low <= sl:
                    exit_px = apply_slippage(min(sl, b.open) if j > ei else sl, slip, -1, symbol=day.symbol)
                    break
                if b.time >= "13:30":
                    exit_px = b.close
                    break
                if exit_mode == "vwap_break" and b.close < b.vwap:
                    pending_exit = True
            if exit_px is None:
                exit_px = bars[-1].close
            comm, tax = cfg.cost.round_trip("LONG", ep, exit_px, sh)
            nets.append((exit_px - ep) * sh - comm - tax)
        if nets:
            out.append(statistics.fmean(nets))
    return out


def run_bb(stock_days: List[DayData], split: str) -> Tuple[int, List[dict]]:
    print("\n" + "=" * 124)
    print("【B-B】強勢股回踩 VWAP 限價低接（嚴格穿價 1 檔：low <= limit - 1 tick）｜13:30 收盤集合競價出場")
    print("=" * 124)
    print(HEADER)
    uf = UniverseFilter(min_price=10.0, max_price=100.0, min_prev_volume=10_000.0, min_avg_range_20d=2.5)
    elig = [d for d in stock_days if uf.passes(d)]
    cfg = EngineConfig(
        notional=NOTIONAL,
        cost=CostModel(commission_discount=COMMISSION_DISCOUNT, day_trade_tax_rate=STOCK_TAX,
                       slippage_ticks=SLIPPAGE_TICKS),
        fill_mode="next_open",
        time_exit="13:30",
        max_trades_per_day=1,
        limit_fill="through",
    )
    day_index = {(d.symbol, d.date): d for d in elig}
    combos = 0
    results = []
    for min_up in (1.5, 2.5):
        for ex_mode in ("vwap_break", "sl_1.5", "sl_1.0"):
            combos += 1
            label = f"up{min_up:.1f}%_{ex_mode}"
            trades: List[Trade] = []
            for d in elig:
                trades.extend(simulate_vwap_limit_day(d, cfg, min_up_pct=min_up, exit_mode=ex_mode, strategy_name=label))
            trades.sort(key=lambda t: (t.date, t.entry_time, t.symbol))
            ins, oos = split_by_date(trades, split)
            m_in, m_oos = summarize(ins), summarize(oos)
            _print_row(label, "IS", m_in)
            _print_row(label, "OOS", m_oos)
            beat_t = None
            if m_oos.get("n", 0) >= 30 and m_oos.get("expectancy", 0) > 0:
                rnd = _bb_random_timing(oos, day_index, cfg, ex_mode, runs=50, seed=42)
                if rnd:
                    rnd_mean = statistics.fmean(rnd)
                    rnd_sd = statistics.pstdev(rnd)
                    se_act = m_oos.get("se_expectancy_daily", float("nan"))
                    diff = m_oos["expectancy"] - rnd_mean
                    beat_t = diff / math.sqrt(se_act ** 2 + rnd_sd ** 2) if (se_act > 0 or rnd_sd > 0) else 0.0
                    print(f"    ↳ OOS 隨機對照：隨機 {_fmt_money(rnd_mean)} 元｜差異 {_fmt_money(diff)} 元｜t={beat_t:.2f}")
            capped, hit_days = apply_daily_loss_cap(oos, 10_000.0)
            mc = summarize(capped)
            results.append({
                "group": "B-B", "name": label, "is": m_in, "oos": m_oos,
                "beat_t": beat_t, "cap_oos_net": mc.get("total_net", 0.0), "cap_hit_days": hit_days,
            })
    return combos, results


# ---------------------------------------------------------------------------
# B-C：指數 ETF（0050 / 00631L）尾盤動能
# ---------------------------------------------------------------------------


class LateMomentumStrategy(Strategy):
    def __init__(self, name: str, check_time: str, min_ret_pct: float):
        self.name = name
        self.check_time = check_time
        self.min_ret_pct = min_ret_pct
        self.entry_start = check_time
        self.entry_end = "13:00"

    def entry_signal(self, day: DayData, i: int) -> Optional[EntryIntent]:
        bars = day.candles
        if i == 0 or bars[i].time != self.check_time:
            return None
        o0 = bars[0].open
        if o0 <= 0:
            return None
        ret_pct = (bars[i].close / o0 - 1.0) * 100.0
        if ret_pct >= self.min_ret_pct:
            return EntryIntent(side="LONG", label=f"尾盤動能>={self.min_ret_pct}%", signal_index=i)
        return None


def run_bc(universe: Dict[str, List[DayData]], split: str) -> Tuple[int, List[dict]]:
    print("\n" + "=" * 124)
    print("【B-C】指數 ETF（0050 / 00631L）尾盤動能｜ETF 證交稅 0.10%｜13:30 收盤集合競價出場")
    print("=" * 124)
    print(HEADER)
    combos = 0
    results = []
    for sym in ("0050", "00631L"):
        days = universe.get(sym, [])
        if not days:
            continue
        cfg = EngineConfig(
            notional=NOTIONAL,
            cost=CostModel(commission_discount=COMMISSION_DISCOUNT, day_trade_tax_rate=ETF_TAX,
                           slippage_ticks=SLIPPAGE_TICKS),
            fill_mode="next_open",
            time_exit="13:30",
            max_trades_per_day=1,
            limit_fill="through",
        )
        day_index = {(d.symbol, d.date): d for d in days}
        for check_time in ("12:00", "12:30"):
            for thr in (0.0, 0.5):
                combos += 1
                label = f"{sym}_{check_time}_>={thr:.1f}%"
                strat = LateMomentumStrategy(label, check_time, thr)
                trades = run_strategy(strat, days, cfg)
                ins, oos = split_by_date(trades, split)
                m_in, m_oos = summarize(ins), summarize(oos)
                _print_row(label, "IS", m_in)
                _print_row(label, "OOS", m_oos)
                beat_t = None
                if m_oos.get("n", 0) >= 30 and m_oos.get("expectancy", 0) > 0:
                    rnd = random_benchmark(strat, oos, day_index, cfg, runs=50, seed=42)
                    if rnd:
                        rnd_mean = statistics.fmean(rnd)
                        rnd_sd = statistics.pstdev(rnd)
                        se_act = m_oos.get("se_expectancy_daily", float("nan"))
                        diff = m_oos["expectancy"] - rnd_mean
                        beat_t = diff / math.sqrt(se_act ** 2 + rnd_sd ** 2) if (se_act > 0 or rnd_sd > 0) else 0.0
                        print(f"    ↳ OOS 隨機對照：隨機 {_fmt_money(rnd_mean)} 元｜差異 {_fmt_money(diff)} 元｜t={beat_t:.2f}")
                capped, hit_days = apply_daily_loss_cap(oos, 10_000.0)
                mc = summarize(capped)
                results.append({
                    "group": "B-C", "name": label, "is": m_in, "oos": m_oos,
                    "beat_t": beat_t, "cap_oos_net": mc.get("total_net", 0.0), "cap_hit_days": hit_days,
                })
    return combos, results


def main() -> int:
    print(f"載入 {DATA_DIR} 中...")
    universe = load_universe(DATA_DIR)
    stock_days = [d for s, ds in universe.items() if not s.startswith("00") for d in ds]
    dates = sorted({d.date for d in stock_days})
    split = _split_date(stock_days, SPLIT_FRAC)
    print(f"資料：共 {len(universe)} 檔（個股 {len(universe) - 2} 檔 + 0050/00631L），"
          f"{dates[0]} ~ {dates[-1]}（{len(dates)} 交易日）")
    print(f"樣本切分：IS < {split} <= OOS（60% / 40%）")
    print(f"假設：每筆金額 {NOTIONAL:,.0f} 元｜手續費 3 折（低消 20）｜滑價 {SLIPPAGE_TICKS} 檔｜"
          f"股票稅 0.15% / ETF 稅 0.10%｜限價單嚴格穿價 1 檔｜13:30 集合競價出場零滑價")

    c1, r1 = run_ba(universe, stock_days, split)
    c2, r2 = run_bb(stock_days, split)
    c3, r3 = run_bc(universe, split)
    total_combos = c1 + c2 + c3
    all_r = r1 + r2 + r3

    print("\n" + "=" * 124)
    print(f"彙總：共測試 {total_combos} 組參數（多重檢定提醒：門檻應嚴格遵守 OOS n>=30、淨期望>0、日t>=2、勝隨機t>=2）")
    passed = [
        r for r in all_r
        if r["oos"].get("n", 0) >= 30
        and r["oos"].get("expectancy", 0) > 0
        and r["oos"].get("t_stat_daily", 0) >= 2.0
        and (r["beat_t"] is not None and r["beat_t"] >= 2.0)
    ]
    if passed:
        print(f"通過全部門檻（{len(passed)} 組）：")
        for r in passed:
            print(f"  - [{r['group']}] {r['name']} | OOS n={int(r['oos']['n'])} "
                  f"期望={r['oos']['expectancy']:,.0f} 元 日t={r['oos']['t_stat_daily']:.2f} "
                  f"勝隨機t={r['beat_t']:.2f}")
    else:
        print("通過全部門檻：0 組（無任一候選組合同時滿足 OOS n>=30、淨期望>0、日t>=2 且顯著贏過隨機進場）。")
    print("=" * 124)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
