#!/usr/bin/env python3
"""
虧損加碼規則的真實資料回測 (scaling_study.py)
==========================================================================
每天固定在 09:25、10:25、11:25、12:25 做決定，13:25 掛收盤集合競價全部出清。
  策略 1 average_down：09:25 開 1 張；之後「有賺」就全部平倉，否則同方向加碼 2、4、8 張。
  策略 2 flip_double ：09:25 開 1 張；之後每個時點都平倉，「有賺」就收工，否則反向開 2、4、8 張。
  對照   hold_one    ：09:25 開 1 張，抱到收盤。
「有賺」兩種定義：price＝現價比平均成本有利；net＝現在平倉的話，扣完手續費、稅、滑價仍是淨賺。
09:25 的方向三種：long（一律做多）、momentum（09:25 價格高於開盤就做多，否則做空）、random（隨機）。

成交假設：各時點用那一分鐘開始的 5 分 K 開盤價成交，再加不利滑價（預設 1.5 檔）；13:25 掛收盤集合競價，
以 13:30 那根收盤價成交、不計價差。手續費依折數（每筆最低 20 元）、當沖稅只課賣出邊。
限制：未模擬漲跌停鎖死、先賣後買資格、券差；空單一律假設可以先賣。

純讀檔與計算，不連線、不下單。
用法：.venv\\Scripts\\python.exe scaling_study.py --commission-discount 0.3 --slippage-ticks 1.5
"""

from __future__ import annotations

import argparse
import random
import statistics
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from tw_market import CostModel, apply_slippage

CHECKPOINTS = ("09:25", "10:25", "11:25", "12:25")
SIZES = (1, 2, 4, 8)


@dataclass
class Result:
    net: float
    exit_step: int     # 在第幾個時點出場（0 = 09:25 … 4 = 收盤）
    max_lots: int      # 單一時間最大持有張數
    lots_traded: int   # 當天總共買賣過幾張（單邊）


def checkpoint_prices(candles: Sequence, times: Sequence[str] = CHECKPOINTS) -> List[float]:
    """各時點的成交參考價：那一分鐘開始的 K 棒開盤價（沒有就用下一根）；最後加上收盤價。"""
    out: List[float] = []
    for t in times:
        bar = next((c for c in candles if c.time >= t), None)
        out.append(bar.open if bar is not None else candles[-1].close)
    out.append(candles[-1].close)
    return out


def _fill(p: float, side_of_order: int, cost: CostModel, final: bool) -> float:
    """side_of_order：+1 買進、-1 賣出。最後一個時點是收盤集合競價，不計滑價。"""
    return p if final else apply_slippage(p, cost.slippage_ticks, side_of_order)


def average_down(prices: Sequence[float], *, side: int, cost: CostModel, rule: str = "price") -> Result:
    shares, entry_value, fees, lots_traded = 0, 0.0, 0.0, 0
    last = len(prices) - 1
    for k, p in enumerate(prices):
        if k > 0:
            final = k == last
            exit_px = _fill(p, -side, cost, final)
            exit_value = exit_px * shares
            if side > 0:
                exit_fees = cost.commission(exit_value) + cost.tax(exit_value)
                net_if_close = exit_value - entry_value - fees - exit_fees
            else:
                exit_fees = cost.commission(exit_value)
                net_if_close = entry_value - exit_value - fees - exit_fees
            avg = entry_value / shares
            won = (side * (p - avg) > 0) if rule == "price" else (net_if_close > 0)
            if final or won:
                return Result(net_if_close, k, shares // 1000, lots_traded + shares // 1000)
        lots = SIZES[k]
        px = _fill(p, side, cost, False)
        notional = px * lots * 1000
        fees += cost.commission(notional) + (cost.tax(notional) if side < 0 else 0)
        entry_value += notional
        shares += lots * 1000
        lots_traded += lots
    raise AssertionError("prices 至少要有 2 個時點")


def _leg_net(side: int, p_in: float, p_out: float, lots: int, cost: CostModel, final: bool) -> Tuple[float, float]:
    sh = lots * 1000
    entry = _fill(p_in, side, cost, False)
    exit_ = _fill(p_out, -side, cost, final)
    buy, sell = (entry, exit_) if side > 0 else (exit_, entry)
    gross = (sell - buy) * sh
    fees = cost.commission(buy * sh) + cost.commission(sell * sh) + cost.tax(sell * sh)
    return gross - fees, side * (p_out - entry)


def flip_double(prices: Sequence[float], *, side: int, cost: CostModel, rule: str = "price") -> Result:
    total, max_lots, lots_traded = 0.0, 0, 0
    last = len(prices) - 1
    for k in range(last):
        lots = SIZES[k]
        max_lots = max(max_lots, lots)
        lots_traded += 2 * lots
        net, favourable = _leg_net(side, prices[k], prices[k + 1], lots, cost, k + 1 == last)
        total += net
        won = (favourable > 0) if rule == "price" else (net > 0)
        if won or k + 1 == last:
            return Result(total, k + 1, max_lots, lots_traded)
        side = -side
    raise AssertionError("prices 至少要有 2 個時點")


def hold_one(prices: Sequence[float], *, side: int, cost: CostModel) -> Result:
    net, _ = _leg_net(side, prices[0], prices[-1], 1, cost, True)
    return Result(net, len(prices) - 1, 1, 2)


def direction(rule: str, candles: Sequence, p_first: float, rng: Optional[random.Random]) -> int:
    if rule == "long":
        return 1
    if rule == "momentum":
        return 1 if p_first >= candles[0].open else -1
    if rule == "random":
        assert rng is not None
        return rng.choice((1, -1))
    raise ValueError(rule)


# ---------------------------------------------------------------------------
# 報表
# ---------------------------------------------------------------------------


def _stats(rows: List[Tuple[str, Result]]) -> Dict[str, float]:
    nets = [r.net for _, r in rows]
    wins = [x for x in nets if x > 0]
    losses = [-x for x in nets if x <= 0]
    by_day: Dict[str, List[float]] = defaultdict(list)
    by_month: Dict[str, List[float]] = defaultdict(list)
    for d, r in rows:
        by_day[d].append(r.net)
        by_month[d[:7]].append(r.net)
    daily = [statistics.fmean(v) for v in by_day.values()]
    sd = statistics.stdev(daily) if len(daily) > 1 else 0.0
    return {
        "n": len(nets),
        "mean": statistics.fmean(nets),
        "win": len(wins) / len(nets),
        "avg_win": statistics.fmean(wins) if wins else 0.0,
        "avg_loss": statistics.fmean(losses) if losses else 0.0,
        "worst": min(nets),
        "p_10k": sum(1 for x in nets if x < -10_000) / len(nets),
        "max15": sum(1 for _, r in rows if r.max_lots >= 8) / len(rows),
        "t_daily": statistics.fmean(daily) / (sd / len(daily) ** 0.5) if sd > 0 else 0.0,
        "pos_month": sum(1 for v in by_month.values() if statistics.fmean(v) > 0) / len(by_month),
        "lots": statistics.fmean(r.lots_traded for _, r in rows),
    }


def main(argv: Optional[List[str]] = None) -> int:
    from bt2_engine import UniverseFilter, load_universe

    ap = argparse.ArgumentParser(description="虧損加碼規則（策略 1、2）的真實資料回測")
    ap.add_argument("--data-dir", default=str(Path(__file__).resolve().parent / "data" / "5m"))
    ap.add_argument("--commission-discount", type=float, default=0.3)
    ap.add_argument("--slippage-ticks", type=float, default=1.5)
    ap.add_argument("--min-price", type=float, default=10.0)
    ap.add_argument("--max-price", type=float, default=100.0)
    ap.add_argument("--min-prev-volume", type=float, default=5000.0)
    a = ap.parse_args(argv)

    cost = CostModel(commission_discount=a.commission_discount, slippage_ticks=a.slippage_ticks)
    uf = UniverseFilter(a.min_price, a.max_price, a.min_prev_volume, 0.0)
    uni = load_universe(Path(a.data_dir))
    days = [d for sym, ds in uni.items() if not sym.startswith("00") for d in ds
            if uf.passes(d) and len(d.candles) >= 20 and d.candles[0].time == "09:00"]
    if not days:
        print("[錯誤] 沒有可用資料，請先執行 fetch_data_fubon.py")
        return 1
    print("=" * 118)
    print(f"資料：{len(uni)} 檔中的個股、{len(days)} 個「標的×交易日」（股價 {a.min_price:g}～{a.max_price:g}、昨量 ≥ {a.min_prev_volume:,.0f} 張）"
          f"｜手續費 {a.commission_discount * 10:g} 折＋當沖稅 0.15%｜盤中時點滑價 {a.slippage_ticks:g} 檔、收盤競價不計")
    print("每一列 = 每個標的、每天照規則做一次（1 張起）；元為單位")
    print("=" * 118)
    head = (f"  {'做法':<18}{'次數':>7}{'每次期望':>9}{'賺錢比例':>8}{'平均賺':>8}{'平均賠':>8}{'最差':>9}"
            f"{'虧>1萬':>7}{'開到8張':>8}{'日t值':>7}{'賺錢月':>7}{'平均張數':>8}")
    methods: List[Tuple[str, Callable]] = [
        ("策略1 價格有賺", lambda ps, s: average_down(ps, side=s, cost=cost, rule="price")),
        ("策略1 淨賺才賣", lambda ps, s: average_down(ps, side=s, cost=cost, rule="net")),
        ("策略2 價格有賺", lambda ps, s: flip_double(ps, side=s, cost=cost, rule="price")),
        ("策略2 淨賺才賣", lambda ps, s: flip_double(ps, side=s, cost=cost, rule="net")),
        ("對照 1張抱到收盤", lambda ps, s: hold_one(ps, side=s, cost=cost)),
    ]
    yearly: Dict[Tuple[str, str], Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    for dir_rule in ("long", "momentum", "random"):
        rng = random.Random(42)
        print(f"\n【09:25 方向：{ {'long': '一律做多', 'momentum': '跟著開盤 25 分鐘的方向', 'random': '隨機'}[dir_rule] }】")
        print(head)
        results: Dict[str, List[Tuple[str, Result]]] = defaultdict(list)
        for d in days:
            ps = checkpoint_prices(d.candles)
            s = direction(dir_rule, d.candles, ps[0], rng)
            for label, fn in methods:
                r = fn(ps, s)
                results[label].append((d.date, r))
                yearly[(dir_rule, label)][d.date[:4]].append(r.net)
        for label, _ in methods:
            m = _stats(results[label])
            print(f"  {label:<18}{m['n']:>7,}{m['mean']:>9,.0f}{m['win']:>8.0%}{m['avg_win']:>8,.0f}{m['avg_loss']:>8,.0f}"
                  f"{m['worst']:>9,.0f}{m['p_10k']:>7.1%}{m['max15']:>8.0%}{m['t_daily']:>7.1f}{m['pos_month']:>7.0%}"
                  f"{m['lots']:>8.1f}")
    print("\n每年的每次期望（元）：")
    years = sorted({y for v in yearly.values() for y in v})
    print(f"  {'方向／做法':<28}" + "".join(f"{y:>9}" for y in years))
    for (dir_rule, label), v in yearly.items():
        print(f"  {dir_rule + '／' + label:<28}" + "".join(f"{statistics.fmean(v[y]):>9,.0f}" for y in years))
    print("\n註：「開到8張」= 當天最大部位曾到 8 張以上（策略 1 為累計 15 張）；「賺錢月」= 該月平均每次期望 > 0 的月份比例。")
    print("限制：未模擬漲跌停鎖死、先賣後買資格與券差；股票池是今天的名單（存活者偏差）。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
